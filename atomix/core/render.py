"""Deterministic rendering of VASP inputs from a normalized request.

The renderer is the only component that produces input file content. It takes a
normalized `Request` plus an ASE structure and returns a `RenderedPlan` holding
every intended file as text, in memory. **It writes nothing.** Writing is the
separate concern of the write preflight and writer.

Determinism is the contract here: the same normalized request, the same
input-structure bytes, and the same Atomix and dependency versions must produce
byte-identical output across repeated runs. That means a fixed INCAR tag order,
species order taken from first appearance in the structure, one locale
independent float formatter, and no timestamps, absolute paths, usernames,
hostnames, or random identifiers in any rendered scientific file.

See `docs/vasp_input_contract_0.3.md`.
"""

from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from atomix.core.diagnostics import Diagnostic
from atomix.core.request import Request

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ase import Atoms

MANIFEST_NAME = "atomix-input.json"

#: Written in this order, independent of filesystem order.
FILE_ORDER = ("POSCAR", "INCAR", "KPOINTS", MANIFEST_NAME)

#: Mechanical defaults. These do not infer the material's physics; every
#: scientific choice stays a required request field.
PREC = "Accurate"
ALGO = "Normal"
LREAL = ".FALSE."
LWAVE = ".FALSE."
LCHARG = ".FALSE."

_GGA = {"PBE": "PE"}
_IVDW = {"none": None, "d3-zero": 11, "d3-bj": 12}
_ISPIN = {"unpolarized": 1, "collinear": 2}
_ISMEAR = {"gaussian": 0, "fermi": -1, "methfessel-paxton": 1, "tetrahedron": -5}


@dataclass(frozen=True, slots=True)
class RenderedPlan:
    """Every intended file as text, plus the hashes that verify a write.

    `files` is ordered per `FILE_ORDER`. `manifest_sha256` is computed over the
    manifest text and reported separately, because the manifest never contains a
    hash of itself.
    """

    files: dict[str, str]
    manifest_sha256: str

    def sha256(self, name: str) -> str:
        """Return the SHA-256 of one rendered file."""
        return _sha256(self.files[name])

    def digest(self, name: str) -> str:
        """Return the hash to report for `name`.

        Identical to `sha256` for every file but the manifest, whose hash is
        precomputed and carried separately because the manifest never contains
        a hash of itself. Callers reporting or verifying a whole plan use this
        so the exception lives in one place.
        """
        return self.manifest_sha256 if name == MANIFEST_NAME else self.sha256(name)

    def preview(self) -> str:
        """Return the full canonical preview text for dry-run display."""
        blocks = []
        for name in FILE_ORDER:
            blocks.append(f"--- {name}  sha256={self.digest(name)}\n{self.files[name]}")
        return "\n".join(blocks)


def format_float(value: float) -> str:
    """Format a float locale-independently and reproducibly.

    Uses repr-style shortest round-trip formatting, then normalizes the two
    cases that would otherwise vary:

    - an integral value always keeps one decimal place (``520`` renders
      ``520.0``);
    - scientific notation uses conventional INCAR style, an uppercase ``E``
      with an explicit sign and an exponent zero-padded to at least two digits
      (``1e-06`` renders ``1E-06``).

    The result always round-trips through ``float()``.
    """
    if value == int(value) and abs(value) < 1e16:
        return f"{int(value)}.0"
    text = repr(float(value))
    if "e" in text:
        mantissa, _, exponent = text.partition("e")
        exp = int(exponent)
        return f"{mantissa}E{'-' if exp < 0 else '+'}{abs(exp):02d}"
    return text


def species_order(atoms: Atoms) -> list[str]:
    """Return unique species in order of first appearance in the structure."""
    seen: list[str] = []
    for symbol in atoms.get_chemical_symbols():
        if symbol not in seen:
            seen.append(symbol)
    return seen


def render(
    request: Request,
    atoms: Atoms,
    *,
    source_bytes: bytes,
    warnings: list[Diagnostic] | None = None,
) -> RenderedPlan:
    """Render every intended file for `request`.

    Parameters
    ----------
    request : Request
        A normalized request that has already passed validation.
    atoms : Atoms
        The structure named by the request.
    source_bytes : bytes
        Exact bytes of the source structure file, hashed into the manifest so a
        later run can prove it started from the same input.
    warnings : list of Diagnostic, optional
        Validation warnings, copied unchanged into the manifest.

    Returns
    -------
    RenderedPlan
        In-memory files only. Nothing is written.
    """
    order = species_order(atoms)
    files = {
        "POSCAR": _render_poscar(request, atoms, order),
        "INCAR": _render_incar(request, atoms, order),
        "KPOINTS": _render_kpoints(request),
    }
    manifest = _render_manifest(
        request,
        atoms,
        order,
        files,
        source_bytes=source_bytes,
        warnings=warnings or [],
    )
    files[MANIFEST_NAME] = manifest
    ordered = {name: files[name] for name in FILE_ORDER}
    return RenderedPlan(files=ordered, manifest_sha256=_sha256(manifest))


def _render_incar(request: Request, atoms: Atoms, order: list[str]) -> str:
    """Render INCAR in the contract's fixed tag order.

    Every tag comes from a typed request field or a fixed default in the
    contract. There is no override escape hatch.
    """
    lines: list[str] = []

    if request.calculation.system is not None:
        lines.append(f"SYSTEM = {request.calculation.system}")

    lines.append(f"GGA = {_GGA[request.method.functional]}")

    ivdw = _IVDW[request.method.dispersion]
    if ivdw is not None:
        lines.append(f"IVDW = {ivdw}")

    lines.append(f"ENCUT = {format_float(request.method.encut_ev)}")
    lines.append(f"PREC = {PREC}")
    lines.append(f"EDIFF = {format_float(request.electronic.ediff_ev)}")
    lines.append(f"ALGO = {ALGO}")
    lines.append(f"LREAL = {LREAL}")
    lines.append(f"ISPIN = {_ISPIN[request.method.spin]}")

    if request.method.initial_magmoms is not None:
        moments = " ".join(format_float(m) for m in request.method.initial_magmoms)
        lines.append(f"MAGMOM = {moments}")

    lines.append(f"ISMEAR = {_ISMEAR[request.electronic.occupation]}")
    if request.electronic.sigma_ev is not None:
        lines.append(f"SIGMA = {format_float(request.electronic.sigma_ev)}")

    lines.append(f"LWAVE = {LWAVE}")
    lines.append(f"LCHARG = {LCHARG}")

    if request.calculation.type == "static":
        lines.append("IBRION = -1")
        lines.append("NSW = 0")
    else:
        params = request.type_parameters
        assert params is not None  # guaranteed by the request schema for relax
        lines.append("IBRION = 2")
        lines.append(f"NSW = {params.max_steps}")
        lines.append(f"EDIFFG = {format_float(-abs(params.force_tolerance_ev_per_a))}")
        lines.append("ISIF = 2")

    return _text(lines)


def _render_poscar(request: Request, atoms: Atoms, order: list[str]) -> str:
    """Render POSCAR with species in first-appearance order.

    Selective dynamics is emitted only when the structure carries a FixAtoms
    constraint, and then it is emitted exactly, never approximated. Validation
    has already rejected any constraint that cannot be serialized losslessly.
    """
    symbols = atoms.get_chemical_symbols()
    indices = [i for species in order for i, s in enumerate(symbols) if s == species]
    counts = [sum(1 for s in symbols if s == species) for species in order]

    fixed = _fixed_indices(atoms)
    lines = [request.calculation.system or "atomix"]
    lines.append("1.0")
    for row in atoms.get_cell()[:]:
        lines.append("  " + " ".join(f"{format_float(float(v)):>20}" for v in row))
    lines.append("  " + " ".join(f"{s:>4}" for s in order))
    lines.append("  " + " ".join(f"{c:>4}" for c in counts))

    if fixed is not None:
        lines.append("Selective dynamics")
    lines.append("Cartesian")

    positions = atoms.get_positions()
    for index in indices:
        coords = " ".join(f"{format_float(float(v)):>20}" for v in positions[index])
        if fixed is not None:
            flag = "F F F" if index in fixed else "T T T"
            lines.append(f"  {coords}  {flag}")
        else:
            lines.append(f"  {coords}")

    return _text(lines)


def _render_kpoints(request: Request) -> str:
    """Render an explicit KPOINTS mesh. Automatic density is outside 0.3."""
    scheme = "Gamma" if request.kpoints.centering == "gamma" else "Monkhorst-Pack"
    mesh = " ".join(str(n) for n in request.kpoints.mesh)
    shift = " ".join(str(n) for n in request.kpoints.shift)
    return _text(["Automatic mesh", "0", scheme, f"  {mesh}", f"  {shift}"])


def _render_manifest(
    request: Request,
    atoms: Atoms,
    order: list[str],
    files: dict[str, str],
    *,
    source_bytes: bytes,
    warnings: list[Diagnostic],
) -> str:
    """Render the provenance manifest.

    Sorted keys and two-space indentation. Records hashes for POSCAR, INCAR,
    and KPOINTS only; the manifest never hashes itself.
    """
    labels = dict(request.potcar.labels)
    manifest: dict[str, Any] = {
        "schema_version": request.schema_version,
        "atomix_version": _atomix_version(),
        "python_version": platform.python_version(),
        "dependency_versions": _dependency_versions(),
        "normalized_request": request.to_dict(),
        "source_structure_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "species_order": order,
        "potcar": {
            "family": request.potcar.family,
            "declarations": [{"species": species, "label": labels[species]} for species in order],
            "potcar_written": False,
        },
        "warnings": [w.to_dict() for w in warnings],
        "file_sha256": {name: _sha256(files[name]) for name in ("POSCAR", "INCAR", "KPOINTS")},
        "user_responsibilities": (
            "Cutoff, k-points, smearing, and cell size remain the user's convergence "
            "and stability responsibility. Atomix does not verify them."
        ),
    }
    return json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def _fixed_indices(atoms: Atoms) -> set[int] | None:
    """Return indices held fixed by a FixAtoms constraint, or None if unconstrained."""
    for constraint in atoms.constraints:
        if type(constraint).__name__ == "FixAtoms":
            return {int(i) for i in constraint.get_indices()}
    return None


def _dependency_versions() -> dict[str, str | None]:
    """Record dependency versions, using None for anything not installed."""
    versions: dict[str, str | None] = {}
    for name, module in (("ase", "ase"), ("pymatgen", "pymatgen"), ("pyyaml", "yaml")):
        try:
            versions[name] = __import__(module).__version__
        except Exception:
            versions[name] = None
    return versions


def _atomix_version() -> str:
    from atomix import __version__

    return str(__version__)


def _text(lines: list[str]) -> str:
    """Join as UTF-8 text with Unix newlines and exactly one final newline."""
    return "\n".join(lines) + "\n"


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
