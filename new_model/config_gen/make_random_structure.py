#!/usr/bin/env python3
"""Generate lightly pre-relaxed random Fe-B-Si structures.

Atoms are placed in a periodic cubic cell with a minimum-distance constraint.
The atomic positions are then relaxed for only a few ASE/FIRE steps using the
MACE-MPA-0 foundation model. All accepted structures are written to one
multi-frame extended XYZ file.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

try:
    import torch
    from ase import Atoms
    from ase.io import write
    from ase.optimize import FIRE
    from mace.calculators import mace_mp
except ImportError as exc:
    raise SystemExit(
        "Required packages are missing. Install them with:\n"
        "  python -m pip install numpy ase mace-torch\n"
        f"Original error: {exc}"
    ) from exc


# =============================================================================
# Input parameters (edit this section before running)
# =============================================================================

# Cubic cell length [Angstrom]
#alat = 8.61
#alat = 9.15
alat = 8.61 #esto es para la estructura de prueba

# Atomic species and numbers of atoms
atom_types = ["Fe", "B", "Si"]
atom_counts = [20, 17, 17]
num_atoms = sum(atom_counts)

# Treat cutoff as an atomic radius [Angstrom]. In the initial structure,
# atomic centers are separated by at least 2 * cutoff.
cutoff = 1.0

# Number of structures to generate
nstr = 10

# Pre-relaxation settings using ASE (FIRE)
nstep = 10                 # Maximum number of steps; avoid full relaxation
fmax = 0.8                 # Loose convergence threshold [eV/Angstrom]
fire_dt = 0.05             # FIRE update parameter, not physical MD time
fire_maxstep = 0.05        # Maximum atomic displacement per step [Angstrom]

#nombre del archivo de salida
file_name = f'test_batch/Fe{atom_counts[0]}B{atom_counts[1]}Si{atom_counts[2]}_{alat}'


# =============================================================================
# Internal settings (normally no need to edit)
# =============================================================================

FOUNDATION_MODEL = "medium-mpa-0"
OUTPUT_FILE = f"{file_name}.xyz"
RANDOM_SEED = 20260803

MAX_POSITION_TRIALS = 20_000
MAX_PACKING_RESTARTS = 100
MAX_STRUCTURE_RETRIES = 20
FORCE_ABORT = 1_000.0             # Safety limit [eV/Angstrom]
FINAL_DISTANCE_FRACTION = 0.75    # Final distance floor / (2 * cutoff)


class UnsafeStructureError(RuntimeError):
    """Raised when a structure has unsafe distances, forces, or energy."""


def validate_parameters() -> None:
    """Validate user-editable parameters before starting calculations."""
    if alat <= 0.0:
        raise ValueError("alat must be positive.")
    if cutoff <= 0.0:
        raise ValueError("cutoff must be positive.")
    if not atom_types or len(atom_types) != len(atom_counts):
        raise ValueError("atom_types and atom_counts must have the same length.")
    if len(set(atom_types)) != len(atom_types):
        raise ValueError("atom_types must not contain duplicate species.")
    if any(not isinstance(count, int) or count < 0 for count in atom_counts):
        raise ValueError("Every value in atom_counts must be a non-negative integer.")
    if num_atoms != sum(atom_counts) or num_atoms <= 0:
        raise ValueError("num_atoms must equal sum(atom_counts) and be positive.")
    if not isinstance(nstr, int) or nstr <= 0:
        raise ValueError("nstr must be a positive integer.")
    if not isinstance(nstep, int) or nstep < 0:
        raise ValueError("nstep must be a non-negative integer.")
    if fmax <= 0.0 or fire_dt <= 0.0 or fire_maxstep <= 0.0:
        raise ValueError("FIRE parameters must be positive.")
    if FORCE_ABORT <= fmax:
        raise ValueError("FORCE_ABORT must be greater than fmax.")
    if not 0.0 < FINAL_DISTANCE_FRACTION <= 1.0:
        raise ValueError("FINAL_DISTANCE_FRACTION must be in (0, 1].")

    minimum_separation = 2.0 * cutoff
    maximum_mic_distance = np.sqrt(3.0) * alat / 2.0
    if num_atoms > 1 and minimum_separation > maximum_mic_distance:
        raise ValueError(
            "The requested minimum separation is impossible in this periodic cell."
        )


def minimum_image_displacements(
    position: np.ndarray, existing_positions: np.ndarray
) -> np.ndarray:
    """Return displacement vectors using the minimum image convention."""
    displacement = position - existing_positions
    displacement -= alat * np.rint(displacement / alat)
    return displacement


def generate_random_atoms(rng: np.random.Generator) -> Atoms:
    """Generate one periodic random structure satisfying the distance limit."""
    symbols = [
        symbol
        for symbol, count in zip(atom_types, atom_counts)
        for _ in range(count)
    ]
    minimum_separation = 2.0 * cutoff

    for _ in range(MAX_PACKING_RESTARTS):
        rng.shuffle(symbols)
        positions: list[np.ndarray] = []

        for _symbol in symbols:
            for _ in range(MAX_POSITION_TRIALS):
                candidate = rng.random(3) * alat

                if not positions:
                    positions.append(candidate)
                    break

                existing = np.asarray(positions)
                distances = np.linalg.norm(
                    minimum_image_displacements(candidate, existing), axis=1
                )
                if np.all(distances >= minimum_separation):
                    positions.append(candidate)
                    break
            else:
                break
        else:
            return Atoms(
                symbols=symbols,
                positions=np.asarray(positions),
                cell=[alat, alat, alat],
                pbc=True,
            )

    raise RuntimeError(
        "Could not generate a structure satisfying the minimum-distance "
        "constraint. Increase alat, reduce cutoff, or reduce the atom count."
    )


def minimum_distance(atoms: Atoms) -> float:
    """Return the shortest interatomic distance under periodic boundaries."""
    if len(atoms) < 2:
        return float("inf")

    distances = atoms.get_all_distances(mic=True)
    atom_pairs = distances[np.triu_indices(len(atoms), k=1)]
    return float(np.min(atom_pairs))


def maximum_force(forces: np.ndarray) -> float:
    """Return the largest atomic force-vector norm."""
    return float(np.max(np.linalg.norm(forces, axis=1)))


def checked_forces(atoms: Atoms) -> float:
    """Calculate forces and reject non-finite or extremely large values."""
    forces = np.asarray(atoms.get_forces(), dtype=float)

    if not np.all(np.isfinite(forces)):
        raise UnsafeStructureError("Non-finite force detected.")

    largest_force = maximum_force(forces)
    if largest_force > FORCE_ABORT:
        raise UnsafeStructureError(
            f"Maximum force {largest_force:.3f} eV/Angstrom exceeds the "
            f"safety limit {FORCE_ABORT:.3f} eV/Angstrom."
        )
    return largest_force


def relax_structure(atoms: Atoms, calculator) -> dict[str, object]:
    """Lightly relax atomic positions while keeping the cell fixed."""
    atoms.calc = calculator
    initial_fmax = checked_forces(atoms)

    optimizer = FIRE(
        atoms,
        dt=fire_dt,
        maxstep=fire_maxstep,
        logfile=None,
    )

    def force_guard() -> None:
        checked_forces(atoms)

    optimizer.attach(force_guard, interval=1)
    converged = bool(optimizer.run(fmax=fmax, steps=nstep))

    final_fmax = checked_forces(atoms)
    energy = float(atoms.get_potential_energy())
    if not np.isfinite(energy):
        raise UnsafeStructureError("Non-finite potential energy detected.")

    atoms.wrap()
    final_minimum_distance = minimum_distance(atoms)
    distance_floor = FINAL_DISTANCE_FRACTION * 2.0 * cutoff
    if final_minimum_distance < distance_floor:
        raise UnsafeStructureError(
            f"Final minimum distance {final_minimum_distance:.3f} Angstrom is "
            f"below the safety limit {distance_floor:.3f} Angstrom."
        )

    return {
        "initial_fmax": initial_fmax,
        "final_fmax": final_fmax,
        "energy": energy,
        "steps": int(optimizer.nsteps),
        "converged": converged,
        "minimum_distance": final_minimum_distance,
    }


def add_metadata(
    atoms: Atoms,
    structure_id: int,
    result: dict[str, object],
) -> None:
    """Store a compact calculation summary in the extended XYZ header."""
    atoms.info.update(
        {
            "structure_id": structure_id,
            "initial_fmax_eV_A": result["initial_fmax"],
            "final_fmax_eV_A": result["final_fmax"],
            "mace_energy_eV": result["energy"],
            'config_type': atoms.get_chemical_formula(), #esto loa grege yo para tener el nombre de la estructura
        }
    )


def main() -> None:
    """Generate, relax, validate, and write all requested structures."""
    validate_parameters()
    rng = np.random.default_rng(RANDOM_SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading MACE foundation model: {FOUNDATION_MODEL}")
    print(f"Device: {device}")
    calculator = mace_mp(
        model=FOUNDATION_MODEL,
        device=device,
        default_dtype="float32",
        dispersion=False,
    )

    print(f"Atoms per structure: {num_atoms}")
    print(f"Structures to generate: {nstr}")
    print(f"Initial minimum separation: {2.0 * cutoff:.3f} Angstrom")

    structures: list[Atoms] = []
    for structure_id in range(1, nstr + 1):
        for retry in range(1, MAX_STRUCTURE_RETRIES + 1):
            atoms = generate_random_atoms(rng)

            try:
                result = relax_structure(atoms, calculator)
            except UnsafeStructureError as exc:
                print(
                    f"[{structure_id:04d}] Rejected "
                    f"({retry}/{MAX_STRUCTURE_RETRIES}): {exc}"
                )
                continue

            add_metadata(atoms, structure_id, result)

            # Keep only coordinates and scalar metadata in the output file.
            atoms.calc = None
            structures.append(atoms)
            print(
                f"[{structure_id:04d}] Accepted: "
                f"steps={result['steps']}, "
                f"fmax={result['final_fmax']:.3f} eV/Angstrom, "
                f"dmin={result['minimum_distance']:.3f} Angstrom"
            )
            break
        else:
            raise RuntimeError(
                f"Failed to obtain a safe structure for structure_id="
                f"{structure_id} after {MAX_STRUCTURE_RETRIES} attempts."
            )

    write(OUTPUT_FILE, structures, format="extxyz")
    print(f"Wrote {len(structures)} structures to {Path(OUTPUT_FILE).resolve()}")


if __name__ == "__main__":
    main()