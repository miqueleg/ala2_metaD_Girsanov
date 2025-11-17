#!/usr/bin/env python3
"""
Convenience wrapper to launch a metadynamics run with the Girsanov integrator.

The script only assumes Amber inputs (inpcrd + prmtop) and a PLUMED file.  It
uses the forked reweightingtools API so that all outputs (COLVAR, HILLS, DCD,
ReweightingFactors.txt) appear in the same layout described in the tutorial.

Example
-------
RWGHTSoftware $ python run_metad_girsanov_openmm.py \\
    --platform CUDA \\
    --prmtop ala2_tip3p.prmtop \\
    --inpcrd ala2_tip3p.inpcrd \\
    --plumed plumed.dat \\
    --equil-steps 50000 \\
    --production-steps 5000000
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from openmm import OpenMMException
from openmm.unit import kelvin, picoseconds, femtoseconds

from reweightingtools.simulation.openmmSimulation.api import (
    openMM_biased_simulation,
)


@dataclass
class SimulationConfig:
    """Container for the inputs required by openMM_biased_simulation."""

    forcefield_dir: Path
    input_dir: Path
    plumed_dir: Path
    output_dir: Path
    prmtop_stem: str
    inpcrd_stem: str
    plumed_file: str
    platform: str
    equil_steps: int
    prod_steps: int
    nstxout: int
    integrator_scheme: str = "LangevinWithGirsanov"
    integrator_splitting: str = "R V O V R"
    temperature: float = 300.0
    collision_rate: float = 2.0
    timestep_fs: float = 1.0
    hills_file: str = "HILLS"
    colvar_file: str = "COLVAR"


def parse_args() -> SimulationConfig:
    parser = argparse.ArgumentParser(
        description=(
            "Run a Girsanov metadynamics job using Amber inpcrd/prmtop inputs."
        )
    )
    parser.add_argument(
        "--forcefield-dir",
        default=".",
        type=Path,
        help="Directory that holds the force-field XML files (default: current repo).",
    )
    parser.add_argument(
        "--input-dir",
        default=Path("inputMD"),
        type=Path,
        help="Directory that already contains <name>.prmtop and <name>.inpcrd.",
    )
    parser.add_argument(
        "--plumed-dir",
        default=Path("plumedMD"),
        type=Path,
        help="Directory with PLUMED inputs (COLVAR, HILLS, plumed.dat).",
    )
    parser.add_argument(
        "--output-dir",
        default=Path("outputMD"),
        type=Path,
        help="Destination directory for trajectories, log, and reweighting factors.",
    )
    parser.add_argument(
        "--prmtop",
        required=True,
        type=Path,
        help="Path to the Amber prmtop file (.prmtop). Must reside inside --input-dir.",
    )
    parser.add_argument(
        "--inpcrd",
        required=True,
        type=Path,
        help="Path to the Amber coordinates file (.inpcrd). Must reside inside --input-dir.",
    )
    parser.add_argument(
        "--plumed",
        required=True,
        type=Path,
        help="PLUMED steering file stored inside --plumed-dir (for example plumed.dat).",
    )
    parser.add_argument(
        "--platform",
        default="CUDA",
        help="OpenMM platform (CUDA, OpenCL, CPU).",
    )
    parser.add_argument(
        "--equil-steps",
        dest="equil_steps",
        default=50_000,
        type=int,
        help="Number of Langevin equilibration steps before metadynamics.",
    )
    parser.add_argument(
        "--production-steps",
        dest="prod_steps",
        default=5_000_000,
        type=int,
        help="Number of biased production steps.",
    )
    parser.add_argument(
        "--nstxout",
        default=1000,
        type=int,
        help="Reporter stride for coordinates, COLVAR, and reweighting factors.",
    )
    parser.add_argument(
        "--temperature",
        default=300.0,
        type=float,
        help="Thermostat temperature in kelvin.",
    )
    parser.add_argument(
        "--collision-rate",
        default=2.0,
        type=float,
        help="Collision rate in 1/ps for the Langevin integrator.",
    )
    parser.add_argument(
        "--timestep-fs",
        default=1.0,
        type=float,
        help="Integrator time step in femtoseconds.",
    )
    parser.add_argument(
        "--hills-file",
        default="HILLS",
        help="Name of the PLUMED HILLS file to read from plumedMD/.",
    )
    parser.add_argument(
        "--colvar-file",
        default="COLVAR",
        help="Name of the PLUMED COLVAR output file.",
    )
    args = parser.parse_args()

    def _stem(path: Path) -> str:
        return path.stem

    return SimulationConfig(
        forcefield_dir=args.forcefield_dir,
        input_dir=args.input_dir,
        plumed_dir=args.plumed_dir,
        output_dir=args.output_dir,
        prmtop_stem=_stem(args.prmtop),
        inpcrd_stem=_stem(args.inpcrd),
        plumed_file=args.plumed.name,
        platform=args.platform,
        equil_steps=args.equil_steps,
        prod_steps=args.prod_steps,
        nstxout=args.nstxout,
        temperature=args.temperature,
        collision_rate=args.collision_rate,
        timestep_fs=args.timestep_fs,
        hills_file=args.hills_file,
        colvar_file=args.colvar_file,
    )


def _with_trailing_sep(path: Path) -> str:
    text = str(path)
    return text if text.endswith("/") else text + "/"


def run_simulation(cfg: SimulationConfig) -> None:
    if not cfg.input_dir.exists():
        raise FileNotFoundError(f"Missing input directory {cfg.input_dir}")
    if not cfg.plumed_dir.exists():
        raise FileNotFoundError(f"Missing PLUMED directory {cfg.plumed_dir}")
    if not cfg.forcefield_dir.exists():
        raise FileNotFoundError(f"Missing force-field directory {cfg.forcefield_dir}")
    cfg.output_dir.mkdir(exist_ok=True)
    prmtop_path = cfg.input_dir / f"{cfg.prmtop_stem}.prmtop"
    inpcrd_path = cfg.input_dir / f"{cfg.inpcrd_stem}.inpcrd"
    plumed_path = cfg.plumed_dir / cfg.plumed_file
    missing = [
        path for path in (prmtop_path, inpcrd_path, plumed_path) if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"Could not find required input files: {', '.join(str(p) for p in missing)}"
        )

    try:
        openMM_biased_simulation(
            forcefield=_with_trailing_sep(cfg.forcefield_dir),
            inputMD=_with_trailing_sep(cfg.input_dir),
            plumedMD=_with_trailing_sep(cfg.plumed_dir),
            outputMD=_with_trailing_sep(cfg.output_dir),
            equisteps=cfg.equil_steps,
            nsteps=cfg.prod_steps,
            integrator_scheme=cfg.integrator_scheme,
            integrator_splitting=cfg.integrator_splitting,
            nstxout=cfg.nstxout,
            PlatformByNamen=cfg.platform,
            inpcrdprmtop=True,
            prmtop_input=cfg.prmtop_stem,
            inpcrd_input=cfg.inpcrd_stem,
            plumed_file=cfg.plumed_file,
            hills_file=cfg.hills_file,
            colvar_file=cfg.colvar_file,
            temperature=cfg.temperature * kelvin,
            collision_rate=cfg.collision_rate / picoseconds,
            timestep=cfg.timestep_fs * femtoseconds,
            dcd_output=True,
            data_output=True,
        )
    except SystemExit as exc:
        message = str(exc)
        if "simulation with plumed bias is finished" in message.lower():
            print(f"[info] {message}")
        else:
            raise


def main() -> None:
    cfg = parse_args()
    print("[info] launching OpenMM through reweightingtools with:")
    for field, value in cfg.__dict__.items():
        print(f"    {field}: {value}")
    run_simulation(cfg)


if __name__ == "__main__":
    main()
