#!/usr/bin/env python3
"""
MSM analysis for Girsanov-reweighted metadynamics trajectories (alanine dipeptide).

This script converts the COLVAR and ReweightingFactors.txt files produced by
run_metad_girsanov_openmm.py into deeptime-compatible arrays, stabilizes the
log weights, computes implied timescales, and constructs a coarse-grained MSM
between the standard alanine backbone states (C7eq, C7ax, alphaR, alphaL).
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from deeptime.markov import GirsanovReweightingEstimator, TransitionCountEstimator
from deeptime.markov._transition_counting import TransitionCountModel
from deeptime.markov.msm import MarkovStateModel
from deeptime.plots import plot_ck_test


K_BOLTZMANN_KJMOL = 8.31446261815324e-3  # kJ mol^-1 K^-1

DEFAULT_STATE_BOXES = {
    "C7eq": {"phi": [-2.94, -0.52], "psi": [0.52, 2.94]},
    "C7ax": {"phi": [0.52, 2.94], "psi": [-2.94, -0.52]},
    "alphaR": {"phi": [-2.94, -0.52], "psi": [-2.94, -0.52]},
    "alphaL": {"phi": [0.52, 2.94], "psi": [0.52, 2.94]},
}


@dataclass
class AnalysisConfig:
    colvar_file: Path
    weights_file: Path
    analysis_dir: Path
    gridsize: int
    lagtimes: List[int]
    kinetics_lag: int
    reversible: bool
    clip_quantile: float
    pad_fraction: float
    clip_to_pi: bool
    temperature: float
    frame_dt_override: float | None
    state_boxes_path: Path | None
    Ms_are_dimensionless: bool
    lagtime_mode: str
    ck_multiples: List[int]
    network_threshold: float


def parse_args() -> AnalysisConfig:
    parser = argparse.ArgumentParser(
        description="Analyse alanine MetaD output using Girsanov reweighting."
    )
    parser.add_argument(
        "--colvar",
        default=Path("COLVAR"),
        type=Path,
        help="PLUMED COLVAR file containing phi/psi in radians.",
    )
    parser.add_argument(
        "--weights",
        default=Path("outputMD/ReweightingFactors.txt"),
        type=Path,
        help="Output file from ReweightingReporter (contains columns M and g).",
    )
    parser.add_argument(
        "--analysis-dir",
        default=Path("analysis_MD"),
        type=Path,
        help="Directory where processed arrays and plots will be stored.",
    )
    parser.add_argument(
        "--gridsize",
        type=int,
        default=100,
        help="Number of bins along phi and psi used for discretization.",
    )
    parser.add_argument(
        "--lagtimes",
        type=int,
        nargs="+",
        default=[1, 3, 5, 7, 9, 10],
        help="Lag times (in frames) for the implied-timescale scan.",
    )
    parser.add_argument(
        "--kinetics-lag",
        type=int,
        default=5,
        help="Lag time (in frames) used to build the MSM for MFPTs.",
    )
    parser.add_argument(
        "--clip-quantile",
        type=float,
        default=0.995,
        help="Quantile used to clip exp(M) before re-normalisation.",
    )
    parser.add_argument(
        "--pad-fraction",
        type=float,
        default=0.05,
        help="Padding added to the phi/psi bounds before discretization.",
    )
    parser.add_argument(
        "--no-clip-to-pi",
        dest="clip_to_pi",
        action="store_false",
        help="Disable clipping phi/psi bounds to +/- pi.",
    )
    parser.set_defaults(clip_to_pi=True)
    parser.add_argument(
        "--temperature",
        type=float,
        default=300.0,
        help="Simulation temperature in kelvin.",
    )
    parser.add_argument(
        "--frame-dt-ps",
        dest="frame_dt_ps",
        type=float,
        default=None,
        help="Override the COLVAR sampling interval (ps).",
    )
    parser.add_argument(
        "--state-boxes",
        type=Path,
        default=None,
        help="JSON file describing the phi/psi boxes that define metastable states.",
    )
    parser.add_argument(
        "--M-dimensionless",
        action="store_true",
        help="Set this flag if column 0 in ReweightingFactors.txt is already dimensionless.",
    )
    parser.add_argument(
        "--lagtime-mode",
        choices=["sliding", "sample"],
        default="sliding",
        help="Count-mode used while building transition matrices.",
    )
    parser.add_argument(
        "--ck-multiples",
        type=int,
        nargs="+",
        default=[1, 2, 3],
        help="Multiples of --kinetics-lag (in frames) to evaluate in the CK test.",
    )
    parser.add_argument(
        "--network-threshold",
        type=float,
        default=0.05,
        help="Minimum macro transition probability shown in the network plot.",
    )
    args = parser.parse_args()
    return AnalysisConfig(
        colvar_file=args.colvar,
        weights_file=args.weights,
        analysis_dir=args.analysis_dir,
        gridsize=args.gridsize,
        lagtimes=args.lagtimes,
        kinetics_lag=args.kinetics_lag,
        reversible=True,
        clip_quantile=args.clip_quantile,
        pad_fraction=args.pad_fraction,
        clip_to_pi=args.clip_to_pi,
        temperature=args.temperature,
        frame_dt_override=args.frame_dt_ps,
        state_boxes_path=args.state_boxes,
        Ms_are_dimensionless=args.M_dimensionless,
        lagtime_mode=args.lagtime_mode,
        ck_multiples=args.ck_multiples,
        network_threshold=args.network_threshold,
    )


def read_colvar(path: Path) -> pd.DataFrame:
    """Read a PLUMED COLVAR file, inferring the column names."""
    names = None
    with path.open() as handle:
        for line in handle:
            if line.startswith("#!") and "FIELDS" in line:
                fields = line.strip().split()[2:]
                names = fields
                break
    if names is None:
        names = ["time", "phi", "psi"]
    df = pd.read_csv(
        path,
        sep=r"\s+",
        comment="#",
        header=None,
        names=names,
        engine="python",
    )
    return df


def infer_frame_spacing_ps(df: pd.DataFrame) -> float | None:
    if "time" not in df.columns or len(df["time"]) < 2:
        return None
    dt = np.diff(df["time"].to_numpy())
    dt = dt[~np.isnan(dt)]
    if len(dt) == 0:
        return None
    return float(np.median(dt))


def discretize_dihedrals(
    traj: np.ndarray,
    gridsize: int,
    pad_fraction: float,
    clip_to_pi: bool,
) -> Tuple[np.ndarray, Dict[str, float]]:
    min2d = traj.min(axis=0).copy()
    max2d = traj.max(axis=0).copy()
    span = np.clip(max2d - min2d, 1e-6, None)
    min2d -= pad_fraction * span
    max2d += pad_fraction * span
    if clip_to_pi:
        min2d = np.maximum(min2d, np.array([-math.pi, -math.pi]))
        max2d = np.minimum(max2d, np.array([math.pi, math.pi]))
    phi_edges = np.linspace(min2d[0], max2d[0], gridsize + 1)
    psi_edges = np.linspace(min2d[1], max2d[1], gridsize + 1)
    phi_idx = np.clip(np.digitize(traj[:, 0], phi_edges) - 1, 0, gridsize - 1)
    psi_idx = np.clip(np.digitize(traj[:, 1], psi_edges) - 1, 0, gridsize - 1)
    dtraj = (phi_idx * gridsize + psi_idx).astype(np.int64)
    grid_info = {
        "grid_size": gridsize,
        "phi_edges": phi_edges.tolist(),
        "psi_edges": psi_edges.tolist(),
        "phi_min": float(min2d[0]),
        "phi_max": float(max2d[0]),
        "psi_min": float(min2d[1]),
        "psi_max": float(max2d[1]),
        "pad_fraction": pad_fraction,
        "clipped_to_pi": clip_to_pi,
    }
    return dtraj, grid_info


def load_reweighting_factors(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(path, sep=r"\s+", comment="#", header=None)
    if df.shape[1] == 1:
        M = df.iloc[:, 0].to_numpy(float)
        g = np.zeros_like(M)
    else:
        M = df.iloc[:, 0].to_numpy(float)
        g = df.iloc[:, 1].to_numpy(float)
    return M, g


def align_length(array: np.ndarray, target_len: int) -> np.ndarray:
    if len(array) == target_len:
        return array
    idx = np.linspace(0, len(array) - 1, target_len).round().astype(int)
    return array[idx]


def stabilise_log_weights(
    M: np.ndarray,
    temperature: float,
    clip_quantile: float,
    already_dimensionless: bool,
) -> np.ndarray:
    if already_dimensionless:
        M_dimless = np.asarray(M, dtype=float)
    else:
        kbt = K_BOLTZMANN_KJMOL * temperature
        M_dimless = np.asarray(M, dtype=float) / (kbt + 1e-30)
    shifted = M_dimless - np.min(M_dimless)
    if clip_quantile is not None:
        cap = np.quantile(shifted, clip_quantile)
        shifted = np.minimum(shifted, cap)
    shifted = np.minimum(shifted, 50.0)
    shifted = np.maximum(shifted, 0.0)
    return shifted


def ensure_state_boxes(path: Path | None) -> Dict[str, Dict[str, List[float]]]:
    if path is None:
        return DEFAULT_STATE_BOXES
    with path.open() as handle:
        data = json.load(handle)
    for name, spec in data.items():
        for key in ("phi", "psi"):
            if key not in spec or len(spec[key]) != 2:
                raise ValueError(f"State {name} must define '{key}' as [min, max].")
    return data


def build_macro_assignments(
    grid_info: Dict[str, float],
    state_boxes: Dict[str, Dict[str, List[float]]],
) -> Tuple[np.ndarray, List[str]]:
    gridsize = grid_info["grid_size"]
    phi_edges = np.array(grid_info["phi_edges"])
    psi_edges = np.array(grid_info["psi_edges"])
    phi_centers = 0.5 * (phi_edges[:-1] + phi_edges[1:])
    psi_centers = 0.5 * (psi_edges[:-1] + psi_edges[1:])
    assignments = np.full(gridsize * gridsize, -1, dtype=int)
    state_names = list(state_boxes.keys())
    for idx in range(assignments.size):
        phi_idx = idx // gridsize
        psi_idx = idx % gridsize
        phi = phi_centers[phi_idx]
        psi = psi_centers[psi_idx]
        for state_idx, name in enumerate(state_names):
            phi_min, phi_max = state_boxes[name]["phi"]
            psi_min, psi_max = state_boxes[name]["psi"]
            if (
                phi_min <= phi <= phi_max
                and psi_min <= psi <= psi_max
            ):
                assignments[idx] = state_idx
                break
    if not np.any(assignments >= 0):
        raise ValueError("No grid cells fall inside the provided state boxes.")
    return assignments, state_names


def fit_msm(
    dtraj: np.ndarray,
    lagtime: int,
    reversible: bool,
    lagtime_mode: str,
    temperature: float,
    g_factors: np.ndarray | None = None,
    M_factors: np.ndarray | None = None,
):
    trajectories = [dtraj.astype(int)]
    if g_factors is None or M_factors is None:
        counts = (
            TransitionCountEstimator(lagtime=lagtime, count_mode=lagtime_mode)
            .fit(trajectories)
            .fetch_model()
        )
    else:
        beta = 1.0 / (K_BOLTZMANN_KJMOL * temperature + 1e-30)
        scaled = beta * np.asarray(g_factors, dtype=float)
        scaled -= np.max(scaled)
        g_weights = np.exp(scaled)
        g_weights /= np.mean(g_weights) + 1e-30
        M_values = np.asarray(M_factors, dtype=float)
        counts = (
            GirsanovReweightingEstimator(lagtime=lagtime, count_mode=lagtime_mode)
            .fit(trajectories, reweighting_factors=(g_weights, M_values))
            .fetch_model()
        )
    counts = counts.submodel_largest()
    matrix = counts.count_matrix
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    matrix = np.asarray(matrix, dtype=float)
    matrix += 1e-12
    matrix_full = counts.count_matrix_full
    if hasattr(matrix_full, "toarray"):
        matrix_full = matrix_full.toarray()
    hist_full = counts.state_histogram_full
    prepared_counts = TransitionCountModel(
        count_matrix=matrix,
        counting_mode=counts.counting_mode,
        lagtime=counts.lagtime,
        state_histogram=counts.state_histogram,
        state_symbols=counts.state_symbols,
        count_matrix_full=matrix_full,
        state_histogram_full=hist_full,
    )
    if reversible:
        matrix = 0.5 * (matrix + matrix.T)
    row_sums = matrix.sum(axis=1, keepdims=True)
    row_sums[row_sums <= 0] = 1.0
    transition_matrix = matrix / row_sums
    msm = MarkovStateModel(
        transition_matrix,
        reversible=reversible,
        count_model=prepared_counts,
        lagtime=lagtime,
    )
    return msm, prepared_counts


def coarse_grain_transition_matrix(
    msm,
    assignments: np.ndarray,
    state_symbols: np.ndarray,
    n_macro: int,
) -> Tuple[np.ndarray, np.ndarray]:
    T = np.asarray(msm.transition_matrix, dtype=float)
    pi = np.asarray(msm.stationary_distribution, dtype=float)
    macro_counts = np.zeros((n_macro, n_macro), dtype=float)
    macro_pi = np.zeros(n_macro, dtype=float)
    for local_idx, micro in enumerate(state_symbols):
        macro = assignments[micro]
        if macro < 0:
            continue
        macro_pi[macro] += pi[local_idx]
    for i, micro_i in enumerate(state_symbols):
        macro_i = assignments[micro_i]
        if macro_i < 0 or macro_pi[macro_i] <= 0:
            continue
        for j, micro_j in enumerate(state_symbols):
            macro_j = assignments[micro_j]
            if macro_j < 0:
                continue
            macro_counts[macro_i, macro_j] += pi[i] * T[i, j]
    macro_T = np.zeros_like(macro_counts)
    for macro in range(n_macro):
        row_sum = macro_counts[macro, :].sum()
        if row_sum > 0:
            macro_T[macro, :] = macro_counts[macro, :] / row_sum
    return macro_T, macro_pi


def hitting_times(P: np.ndarray, target: int) -> np.ndarray:
    n = P.shape[0]
    A = np.eye(n) - P
    b = np.ones(n)
    A[target, :] = 0.0
    A[target, target] = 1.0
    b[target] = 0.0
    try:
        h = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        h, *_ = np.linalg.lstsq(A, b, rcond=None)
    return h


def compute_pairwise_kinetics(
    macro_T: np.ndarray,
    macro_pi: np.ndarray,
    state_names: List[str],
    lagtime: int,
    frame_dt_ps: float,
) -> List[Dict[str, float]]:
    results = []
    time_per_step_ps = lagtime * frame_dt_ps
    for i, name_i in enumerate(state_names):
        if macro_pi[i] <= 0:
            continue
        for j, name_j in enumerate(state_names):
            if i == j or macro_pi[j] <= 0:
                continue
            h = hitting_times(macro_T, j)
            mfpt_steps = float(h[i])
            if not np.isfinite(mfpt_steps):
                continue
            mfpt_ps = mfpt_steps * time_per_step_ps
            mfpt_ns = mfpt_ps / 1000.0
            rate_ns = 1.0 / mfpt_ns if mfpt_ns > 0 else np.nan
            results.append(
                {
                    "from": name_i,
                    "to": name_j,
                    "mfpt_ps": mfpt_ps,
                    "mfpt_ns": mfpt_ns,
                    "rate_ns^-1": rate_ns,
                }
            )
    return results


def msm_timescales(msm, modes: int) -> np.ndarray:
    values = np.full(modes, np.nan)
    try:
        ts = np.asarray(msm.timescales(k=modes), dtype=float)
    except Exception:
        return values
    count = min(modes, len(ts))
    if count:
        values[:count] = ts[:count]
    return values


def compute_free_energy_surface(
    traj: np.ndarray, grid_info: Dict[str, Any], temperature: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    phi_edges = np.array(grid_info["phi_edges"])
    psi_edges = np.array(grid_info["psi_edges"])
    hist, _, _ = np.histogram2d(
        traj[:, 0],
        traj[:, 1],
        bins=[phi_edges, psi_edges],
    )
    hist = hist.T  # match psi on vertical axis
    prob = hist / np.sum(hist)
    min_nonzero = prob[prob > 0].min() if np.any(prob > 0) else 1e-12
    prob = np.where(prob > 0, prob, min_nonzero)
    fel = -K_BOLTZMANN_KJMOL * temperature * np.log(prob)
    fel -= np.min(fel)
    return fel, phi_edges, psi_edges


def plot_fel(fel: np.ndarray, phi_edges: np.ndarray, psi_edges: np.ndarray, out: Path):
    extent = [phi_edges[0], phi_edges[-1], psi_edges[0], psi_edges[-1]]
    plt.figure()
    plt.imshow(
        fel,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap="viridis",
    )
    plt.colorbar(label="Free energy (kJ/mol)")
    plt.xlabel("phi (rad)")
    plt.ylabel("psi (rad)")
    plt.title("Free energy landscape")
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()


def plot_state_map(
    assignments: np.ndarray,
    grid_info: Dict[str, Any],
    state_names: List[str],
    out: Path,
):
    gridsize = grid_info["grid_size"]
    mat = assignments.reshape((gridsize, gridsize))
    cmap = plt.get_cmap("tab10", len(state_names))
    masked = np.ma.masked_where(mat < 0, mat)
    extent = [
        grid_info["phi_edges"][0],
        grid_info["phi_edges"][-1],
        grid_info["psi_edges"][0],
        grid_info["psi_edges"][-1],
    ]
    plt.figure()
    plt.imshow(masked, origin="lower", extent=extent, aspect="auto", cmap=cmap)
    cbar = plt.colorbar(
        ticks=np.arange(len(state_names)),
        label="Macro state",
    )
    cbar.ax.set_yticklabels(state_names)
    plt.xlabel("phi (rad)")
    plt.ylabel("psi (rad)")
    plt.title("State assignments on the grid")
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()


def plot_fel_with_states(
    fel: np.ndarray,
    phi_edges: np.ndarray,
    psi_edges: np.ndarray,
    state_boxes: Dict[str, Dict[str, List[float]]],
    out: Path,
):
    extent = [phi_edges[0], phi_edges[-1], psi_edges[0], psi_edges[-1]]
    plt.figure()
    plt.imshow(
        fel,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap="viridis",
    )
    for name, box in state_boxes.items():
        phi_min, phi_max = box["phi"]
        psi_min, psi_max = box["psi"]
        rect = plt.Rectangle(
            (phi_min, psi_min),
            phi_max - phi_min,
            psi_max - psi_min,
            linewidth=1.5,
            edgecolor="white",
            facecolor="none",
        )
        plt.gca().add_patch(rect)
        plt.text(
            0.5 * (phi_min + phi_max),
            0.5 * (psi_min + psi_max),
            name,
            color="white",
            ha="center",
            va="center",
            fontsize=8,
            weight="bold",
        )
    plt.colorbar(label="Free energy (kJ/mol)")
    plt.xlabel("phi (rad)")
    plt.ylabel("psi (rad)")
    plt.title("Free energy with macro-state boxes")
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()


def state_box_centers(state_boxes: Dict[str, Dict[str, List[float]]]) -> Dict[str, Tuple[float, float]]:
    centers = {}
    for name, box in state_boxes.items():
        phi_min, phi_max = box["phi"]
        psi_min, psi_max = box["psi"]
        centers[name] = (0.5 * (phi_min + phi_max), 0.5 * (psi_min + psi_max))
    return centers


def plot_pcca_on_fel(
    fel: np.ndarray,
    phi_edges: np.ndarray,
    psi_edges: np.ndarray,
    grid_info: Dict[str, Any],
    msm,
    n_macros: int,
    out: Path,
):
    gridsize = grid_info["grid_size"]
    try:
        clustering = msm.pcca(n_macros)
    except Exception as exc:
        print(f"[warn] skipping PCCA overlay: {exc}")
        return
    if msm.count_model is None:
        symbols = np.arange(msm.transition_matrix.shape[0], dtype=int)
    else:
        symbols = np.asarray(msm.count_model.state_symbols, dtype=int)
    assigned = np.full(gridsize * gridsize, -1, dtype=int)
    state_labels = clustering.assignments
    for idx, symbol in enumerate(symbols):
        assigned[symbol] = state_labels[idx]
    matrix = assigned.reshape((gridsize, gridsize))
    extent = [phi_edges[0], phi_edges[-1], psi_edges[0], psi_edges[-1]]
    plt.figure()
    plt.imshow(
        fel,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap="gray_r",
        alpha=0.7,
    )
    cmap = plt.get_cmap("tab10", n_macros)
    masked = np.ma.masked_where(matrix < 0, matrix)
    plt.imshow(
        masked,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap=cmap,
        alpha=0.5,
    )
    plt.xlabel("phi (rad)")
    plt.ylabel("psi (rad)")
    plt.title("PCCA clustered FEL")
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()


def plot_network_on_fel(
    fel: np.ndarray,
    phi_edges: np.ndarray,
    psi_edges: np.ndarray,
    state_names: List[str],
    centers: Dict[str, Tuple[float, float]],
    macro_T: np.ndarray,
    macro_pi: np.ndarray,
    threshold: float,
    out: Path,
):
    extent = [phi_edges[0], phi_edges[-1], psi_edges[0], psi_edges[-1]]
    plt.figure(figsize=(6, 5))
    ax = plt.gca()
    ax.imshow(
        fel,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap="viridis",
        alpha=0.6,
    )
    node_positions = {name: centers.get(name, (0.0, 0.0)) for name in state_names}
    sizes = 8000 * np.asarray(macro_pi) + 300
    for idx, name in enumerate(state_names):
        x, y = node_positions[name]
        ax.scatter(x, y, s=sizes[idx], edgecolor="white", facecolor="tab:orange", zorder=3)
        ax.text(x, y, name, color="black", ha="center", va="center", zorder=4, fontsize=9, weight="bold")
    for i, name_i in enumerate(state_names):
        x_i, y_i = node_positions[name_i]
        for j, name_j in enumerate(state_names):
            if i == j:
                continue
            prob = macro_T[i, j]
            if prob < threshold:
                continue
            x_j, y_j = node_positions[name_j]
            ax.annotate(
                "",
                xy=(x_j, y_j),
                xytext=(x_i, y_i),
                arrowprops=dict(
                    arrowstyle="->",
                    lw=2 * prob,
                    color="white",
                    alpha=0.8,
                ),
            )
            mid_x = 0.5 * (x_i + x_j)
            mid_y = 0.5 * (y_i + y_j)
            ax.text(
                mid_x,
                mid_y,
                f"{prob:.2f}",
                color="white",
                fontsize=7,
                ha="center",
                va="center",
            )
    ax.set_xlabel("phi (rad)")
    ax.set_ylabel("psi (rad)")
    ax.set_title("Macro-state network on FEL")
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()




def scan_implied_timescales(
    dtraj: np.ndarray,
    lagtimes: Iterable[int],
    lagtime_mode: str,
    reversible: bool,
    temperature: float,
    g_factors: np.ndarray,
    M_factors: np.ndarray,
    modes: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute implied timescales with and without Girsanov reweighting."""
    lag_list = list(lagtimes)
    its_unw = np.full((len(lag_list), modes), np.nan)
    its_rw = np.full((len(lag_list), modes), np.nan)
    data = [dtraj.astype(int)]
    beta = 1.0 / (K_BOLTZMANN_KJMOL * temperature + 1e-30)
    scaled = beta * np.asarray(g_factors, dtype=float)
    scaled -= np.max(scaled)
    g_weights = np.exp(scaled)
    g_list = [g_weights]
    M_list = [np.asarray(M_factors, dtype=float)]
    for idx, tau in enumerate(lag_list):
        try:
            msm_unw, _ = fit_msm(
                dtraj,
                tau,
                reversible,
                lagtime_mode,
                temperature,
                None,
                None,
            )
            its_unw[idx, :] = msm_timescales(msm_unw, modes)
        except Exception as exc:
            print(f"[warn] ITS (unweighted) failed at lag {tau}: {exc}")
        try:
            msm_rw, _ = fit_msm(
                dtraj,
                tau,
                reversible,
                lagtime_mode,
                temperature,
                g_factors,
                M_factors,
            )
            its_rw[idx, :] = msm_timescales(msm_rw, modes)
        except Exception as exc:
            print(f"[warn] ITS (reweighted) failed at lag {tau}: {exc}")
    return its_unw, its_rw


def plot_its(
    lagtimes: Iterable[int],
    its_unw: np.ndarray,
    its_rw: np.ndarray,
    out_file: Path,
) -> None:
    lag = np.asarray(list(lagtimes), dtype=float)
    plt.figure()
    modes = min(its_unw.shape[1], its_rw.shape[1])
    for mode in range(modes):
        plt.plot(
            lag,
            its_unw[:, mode],
            "o-",
            label=f"unweighted mode {mode + 1}",
        )
        plt.plot(
            lag,
            its_rw[:, mode],
            "o--",
            label=f"reweighted mode {mode + 1}",
        )
    plt.xlabel("lag (frames)")
    plt.ylabel("ITS (frames)")
    plt.title("Implied timescales")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_file, dpi=150)
    plt.close()


def run_analysis(cfg: AnalysisConfig) -> None:
    cfg.analysis_dir.mkdir(exist_ok=True)
    colvar = read_colvar(cfg.colvar_file)
    if not {"phi", "psi"}.issubset(colvar.columns):
        raise ValueError("COLVAR needs at least phi and psi columns.")
    phi = colvar["phi"].to_numpy(float)
    psi = colvar["psi"].to_numpy(float)
    traj = np.column_stack([phi, psi])
    np.save(cfg.analysis_dir / "traj.npy", traj)
    frame_dt_ps = cfg.frame_dt_override or infer_frame_spacing_ps(colvar)
    if frame_dt_ps is None:
        raise ValueError(
            "Could not infer frame spacing from COLVAR; please pass --frame-dt-ps."
        )
    print(f"[info] frame spacing ~ {frame_dt_ps:.5f} ps")
    dtraj, grid_info = discretize_dihedrals(
        traj,
        cfg.gridsize,
        cfg.pad_fraction,
        cfg.clip_to_pi,
    )
    fel, phi_edges, psi_edges = compute_free_energy_surface(
        traj,
        grid_info,
        cfg.temperature,
    )
    plot_fel(fel, phi_edges, psi_edges, cfg.analysis_dir / "fel.png")
    state_boxes = ensure_state_boxes(cfg.state_boxes_path)
    assignments, state_names = build_macro_assignments(grid_info, state_boxes)
    plot_state_map(
        assignments,
        grid_info,
        state_names,
        cfg.analysis_dir / "state_map.png",
    )
    plot_fel_with_states(
        fel,
        phi_edges,
        psi_edges,
        state_boxes,
        cfg.analysis_dir / "fel_states.png",
    )
    M_raw, g_raw = load_reweighting_factors(cfg.weights_file)
    target_len = min(len(g_raw), len(M_raw))
    dtraj = align_length(dtraj, target_len)
    traj = align_length(traj, target_len)
    np.save(cfg.analysis_dir / f"discretized_{cfg.gridsize}.npy", dtraj)
    np.save(cfg.analysis_dir / "traj.npy", traj)
    logM = stabilise_log_weights(
        M_raw[:target_len],
        cfg.temperature,
        cfg.clip_quantile,
        cfg.Ms_are_dimensionless,
    )
    g = g_raw[:target_len]
    np.save(cfg.analysis_dir / "M_factors.npy", logM)
    np.save(cfg.analysis_dir / "g_factors.npy", g)
    (cfg.analysis_dir / "grid_metadata.json").write_text(
        json.dumps(grid_info, indent=2)
    )
    its_unw, its_rw = scan_implied_timescales(
        dtraj,
        cfg.lagtimes,
        cfg.lagtime_mode,
        cfg.reversible,
        cfg.temperature,
        g,
        logM,
    )
    np.save(cfg.analysis_dir / f"its_unwght_{cfg.gridsize}.npy", its_unw)
    np.save(cfg.analysis_dir / f"its_rwght_{cfg.gridsize}.npy", its_rw)
    plot_its(
        cfg.lagtimes,
        its_unw,
        its_rw,
        cfg.analysis_dir / "its_mode1.png",
    )
    msm_rw, _ = fit_msm(
        dtraj,
        cfg.kinetics_lag,
        cfg.reversible,
        cfg.lagtime_mode,
        cfg.temperature,
        g,
        logM,
    )
    if msm_rw.count_model is not None:
        state_symbols = np.asarray(msm_rw.count_model.state_symbols, dtype=int)
    else:
        state_symbols = np.arange(msm_rw.transition_matrix.shape[0], dtype=int)
    macro_T, macro_pi = coarse_grain_transition_matrix(
        msm_rw, assignments, state_symbols, len(state_names)
    )
    plot_pcca_on_fel(
        fel,
        phi_edges,
        psi_edges,
        grid_info,
        msm_rw,
        len(state_names),
        cfg.analysis_dir / "fel_pcca.png",
    )
    centers = state_box_centers(state_boxes)
    plot_network_on_fel(
        fel,
        phi_edges,
        psi_edges,
        state_names,
        centers,
        macro_T,
        macro_pi,
        cfg.network_threshold,
        cfg.analysis_dir / "network.png",
    )
    ck_models = []
    for mult in cfg.ck_multiples:
        if mult <= 1:
            continue
        lag = cfg.kinetics_lag * mult
        try:
            msm_ck, _ = fit_msm(
                dtraj,
                lag,
                cfg.reversible,
                cfg.lagtime_mode,
                cfg.temperature,
                g,
                logM,
            )
            ck_models.append(msm_ck)
        except Exception as exc:
            print(f"[warn] CK model failed at lag {lag}: {exc}")
    if ck_models:
        try:
            ck_result = msm_rw.ck_test(
                ck_models,
                n_metastable_sets=len(state_names),
                include_lag0=True,
            )
            grid = plot_ck_test(ck_result, xlabel="lag (frames)")
            grid.figure.savefig(cfg.analysis_dir / "ck_test.png", dpi=200)
            plt.close(grid.figure)
        except Exception as exc:
            print(f"[warn] CK test plotting failed: {exc}")
    kinetics = compute_pairwise_kinetics(
        macro_T,
        macro_pi,
        state_names,
        cfg.kinetics_lag,
        frame_dt_ps,
    )
    populations = [
        {"state": name, "probability": float(prob)}
        for name, prob in zip(state_names, macro_pi)
    ]
    pd.DataFrame(populations).to_csv(
        cfg.analysis_dir / "state_populations.csv", index=False
    )
    if kinetics:
        pd.DataFrame(kinetics).to_csv(
            cfg.analysis_dir / "kinetics.csv", index=False
        )
    config_payload = asdict(cfg)
    for key in ("colvar_file", "weights_file", "analysis_dir", "state_boxes_path"):
        value = config_payload.get(key)
        if value is not None:
            config_payload[key] = str(value)
    summary = {
        "config": config_payload,
        "frame_dt_ps": frame_dt_ps,
        "grid_info": grid_info,
        "states": state_boxes,
        "state_populations": populations,
        "kinetics": kinetics,
    }
    (cfg.analysis_dir / "analysis_summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    print(f"[done] Results stored in {cfg.analysis_dir}")


def main() -> None:
    cfg = parse_args()
    run_analysis(cfg)


if __name__ == "__main__":
    main()
