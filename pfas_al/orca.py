"""ORCA text I/O and ZPE-corrected BDEs (energies in Hartree)."""

from pathlib import Path
import math
import re

HARTREE_TO_KCAL = 627.509474
_NUMBER = r"[-+]?\d+(?:\.\d*)?(?:[EeDd][-+]?\d+)?"


def _last_value(path, pattern, *, require_terminated=True):
    text = Path(path).read_text()
    if require_terminated and "ORCA TERMINATED NORMALLY" not in text:
        raise ValueError(f"ORCA did not terminate normally: {path}")
    matches = re.findall(pattern, text)
    if not matches:
        raise ValueError(f"Required energy not found: {path}")
    value = float(matches[-1].replace("D", "E").replace("d", "e"))
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite energy: {path}")
    return value


def extract_energy(path, *, require_terminated=True):
    return _last_value(
        path, rf"FINAL SINGLE POINT ENERGY\s+({_NUMBER})", require_terminated=require_terminated
    )


def extract_zpe(path, *, require_terminated=True):
    return _last_value(
        path,
        rf"Zero point energy\s*(?:\.\.\.|=|:)??\s*({_NUMBER})\s*Eh",
        require_terminated=require_terminated,
    )


def calculate_bde(
    parent_energy, parent_zpe, fragment_energy, fragment_zpe, fluorine_energy, fluorine_zpe=0.0
):
    values = (
        parent_energy,
        parent_zpe,
        fragment_energy,
        fragment_zpe,
        fluorine_energy,
        fluorine_zpe,
    )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("All energy terms must be finite")
    bde = (
        fragment_energy + fragment_zpe + fluorine_energy + fluorine_zpe - parent_energy - parent_zpe
    ) * HARTREE_TO_KCAL
    if bde < 0:
        raise ValueError(f"Negative BDE: {bde:.3f} kcal/mol")
    return bde


def xyz_coordinates(path):
    lines = Path(path).read_text().splitlines()
    if not lines:
        raise ValueError(f"Empty XYZ file: {path}")
    count = int(lines[0])
    coordinates = lines[2:]
    if count < 1 or len(coordinates) != count:
        raise ValueError(f"XYZ atom count mismatch: {path}")
    for line in coordinates:
        fields = line.split()
        if len(fields) != 4 or not all(math.isfinite(float(x)) for x in fields[1:]):
            raise ValueError(f"Invalid XYZ coordinate: {line}")
    return "\n".join(coordinates)


def write_input(
    path,
    coordinates,
    *,
    method="M062X def2-TZVP TightSCF DefGrid3",
    charge=0,
    multiplicity=1,
    nprocs=12,
):
    if multiplicity < 1 or nprocs < 1:
        raise ValueError("Multiplicity and nprocs must be positive")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"! {method.lstrip('! ')}\n%pal nprocs {nprocs} end\n"
        f"* xyz {charge} {multiplicity}\n{coordinates}\n*\n"
    )
    return path
