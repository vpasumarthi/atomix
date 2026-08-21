"""Scientific and cross-field validation of a normalized request.

Validation is pure. It receives a normalized `Request` and an ASE `Atoms`
structure, returns diagnostics, and does not inspect the output destination,
create directories, write files, call a model, inspect POTCARs, or invoke a
scheduler. Write preflight is separate and reports collisions using the same
`Diagnostic` shape.

Structural problems (unknown fields, wrong scalar types, unknown enums,
malformed schema version, unsafe structure paths) are rejected earlier, when the
request is parsed, and surface as `RequestError`. Use `diagnostic_from_request_error`
to render one of those in this module's format so a caller shows a single
uniform report.

What this module proves is schema validity, internal consistency,
serializability, and the declared safety boundaries. It never claims a
calculation will converge or is scientifically correct.
"""

from __future__ import annotations

import math
import re
import unicodedata
from typing import TYPE_CHECKING, Any

from atomix.core.diagnostics import Diagnostic, error, sort_diagnostics, warning
from atomix.core.request import Request, RequestError

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ase import Atoms

#: An element symbol plus at most one alphanumeric variant suffix: Pt, Ti_pv, W_sv.
POTCAR_LABEL_PATTERN = re.compile(r"^[A-Z][a-z]?(?:_[A-Za-z0-9]+)?$")

#: Occupation schemes that require a finite, positive smearing width.
#: Tetrahedron is deliberately absent: it must have sigma_ev null.
SMEARING_OCCUPATIONS = ("gaussian", "fermi", "methfessel-paxton")

MAX_SYSTEM_LABEL_CODE_POINTS = 80


def diagnostic_from_request_error(exc: RequestError) -> Diagnostic:
    """Render a parse failure as a diagnostic.

    Lets a caller present structural and scientific failures in one report
    rather than two formats.
    """
    return error(exc.code, exc.field, str(exc))


def validate(request: Request, atoms: Atoms) -> list[Diagnostic]:
    """Validate a normalized request against its structure.

    Parameters
    ----------
    request : Request
        A well-formed request, already parsed.
    atoms : Atoms
        The structure named by `request.structure.path`, already read.

    Returns
    -------
    list[Diagnostic]
        Canonically ordered. Empty means no findings at all; use
        `diagnostics.has_errors` to decide whether writing may proceed.
    """
    found: list[Diagnostic] = []

    found.extend(_check_system_label(request))
    found.extend(_check_method(request))
    found.extend(_check_structure(atoms))
    found.extend(_check_kpoints(request))
    found.extend(_check_occupation(request))
    found.extend(_check_spin(request, atoms))
    found.extend(_check_potcar(request, atoms))
    found.extend(_check_constraints(atoms))
    found.extend(_standing_warnings(request))

    return sort_diagnostics(found)


def _check_system_label(request: Request) -> list[Diagnostic]:
    label = request.calculation.system
    if label is None:
        return []

    field = "calculation.system"
    if len(label) > MAX_SYSTEM_LABEL_CODE_POINTS:
        return [
            error(
                "system_label_too_long",
                field,
                f"must be at most {MAX_SYSTEM_LABEL_CODE_POINTS} Unicode code points, "
                f"got {len(label)}",
            )
        ]
    if any(unicodedata.category(ch) == "Cc" for ch in label):
        return [
            error("system_label_control_character", field, "must not contain control characters")
        ]
    return []


def _check_method(request: Request) -> list[Diagnostic]:
    if request.method.encut_ev <= 0:
        return [
            error(
                "nonpositive_encut",
                "method.encut_ev",
                f"must be greater than zero, got {request.method.encut_ev}",
            )
        ]
    return []


def _check_structure(atoms: Atoms) -> list[Diagnostic]:
    found: list[Diagnostic] = []
    field = "structure.path"

    if len(atoms) == 0:
        found.append(error("empty_structure", field, "structure contains zero atoms"))

    positions = atoms.get_positions()
    if not _all_finite(positions):
        found.append(error("non_finite_coordinates", field, "structure has non-finite coordinates"))

    cell = atoms.get_cell()
    cell_array = cell[:]
    if not _all_finite(cell_array):
        found.append(error("non_finite_cell", field, "structure has a non-finite cell"))
        return found

    pbc = atoms.get_pbc()
    if not all(bool(axis) for axis in pbc):
        # VASP treats the cell as periodic regardless, so a nonperiodic axis
        # would silently mean something other than what the user declared.
        found.append(
            error(
                "nonperiodic_axis",
                field,
                f"all three axes must be periodic; got pbc={tuple(bool(a) for a in pbc)}",
            )
        )

    volume = float(abs(cell.volume))
    if not math.isfinite(volume) or volume <= 0.0:
        found.append(
            error(
                "singular_cell",
                field,
                f"cell must have positive volume, got {volume}",
            )
        )

    return found


def _check_kpoints(request: Request) -> list[Diagnostic]:
    found: list[Diagnostic] = []
    mesh = request.kpoints.mesh

    if request.electronic.occupation == "tetrahedron":
        if request.calculation.type != "static":
            found.append(
                error(
                    "tetrahedron_not_static",
                    "electronic.occupation",
                    "tetrahedron occupation is supported only for static calculations",
                )
            )
        if mesh == (1, 1, 1):
            found.append(
                error(
                    "tetrahedron_single_kpoint",
                    "kpoints.mesh",
                    "tetrahedron occupation requires more than a single k-point",
                )
            )
    return found


def _check_occupation(request: Request) -> list[Diagnostic]:
    occupation = request.electronic.occupation
    sigma = request.electronic.sigma_ev
    field = "electronic.sigma_ev"

    if occupation == "tetrahedron":
        if sigma is not None:
            return [
                error(
                    "sigma_with_tetrahedron",
                    field,
                    "must be null when occupation is tetrahedron",
                )
            ]
        return []

    if occupation in SMEARING_OCCUPATIONS:
        if sigma is None:
            return [error("missing_sigma", field, f"required when occupation is {occupation}")]
        if not math.isfinite(sigma) or sigma <= 0:
            return [
                error(
                    "nonpositive_sigma",
                    field,
                    f"must be a finite number greater than zero, got {sigma}",
                )
            ]
    return []


def _check_spin(request: Request, atoms: Atoms) -> list[Diagnostic]:
    spin = request.method.spin
    moments = request.method.initial_magmoms
    field = "method.initial_magmoms"

    if spin == "unpolarized":
        if moments is not None:
            return [
                error(
                    "magmoms_with_unpolarized_spin",
                    field,
                    "must be null when spin is unpolarized",
                )
            ]
        return []

    # collinear
    if moments is None:
        return [error("missing_magmoms", field, "required when spin is collinear")]
    if len(moments) != len(atoms):
        return [
            error(
                "magmom_count_mismatch",
                field,
                f"expected exactly one moment per atom ({len(atoms)}), got {len(moments)}",
            )
        ]
    if not all(math.isfinite(m) for m in moments):
        return [error("non_finite_magmom", field, "all initial moments must be finite")]
    return []


def _check_potcar(request: Request, atoms: Atoms) -> list[Diagnostic]:
    found: list[Diagnostic] = []
    field = "potcar.labels"

    declared = {species for species, _ in request.potcar.labels}
    present = set(atoms.get_chemical_symbols())

    missing = sorted(present - declared)
    extra = sorted(declared - present)
    if missing:
        found.append(
            error(
                "potcar_labels_missing_species",
                field,
                f"must cover every structure species; missing: {', '.join(missing)}",
            )
        )
    if extra:
        found.append(
            error(
                "potcar_labels_extra_species",
                field,
                f"declares species absent from the structure: {', '.join(extra)}",
            )
        )

    for species, label in request.potcar.labels:
        if not POTCAR_LABEL_PATTERN.match(label):
            found.append(
                error(
                    "malformed_potcar_label",
                    f"{field}.{species}",
                    f"{label!r} is not an element symbol with at most one variant suffix",
                )
            )
            continue
        leading = label.split("_", 1)[0]
        if leading != species:
            found.append(
                error(
                    "potcar_label_element_mismatch",
                    f"{field}.{species}",
                    f"label {label!r} declares element {leading!r}, expected {species!r}",
                )
            )
    return found


def _check_constraints(atoms: Atoms) -> list[Diagnostic]:
    """Only FixAtoms can be serialized losslessly as selective dynamics.

    Constraints are never dropped silently; anything else is an error.
    """
    unsupported = sorted(
        {type(c).__name__ for c in atoms.constraints if type(c).__name__ != "FixAtoms"}
    )
    if unsupported:
        return [
            error(
                "unsupported_constraint",
                "structure.path",
                f"cannot losslessly serialize constraint(s): {', '.join(unsupported)}",
            )
        ]
    return []


def _standing_warnings(request: Request) -> list[Diagnostic]:
    """Warnings this contract always emits, plus two conditional ones.

    The first two are unconditional on purpose: they state the boundary of what
    validation proves, so a passing dry run cannot be mistaken for a scientific
    endorsement.
    """
    found = [
        warning(
            "encut_unchecked",
            "method.encut_ev",
            "Atomix cannot check ENCUT against POTCAR ENMAX under this contract; "
            "verify it against your selected datasets",
        ),
        warning(
            "convergence_not_implied",
            "",
            "no cutoff, k-point, occupation, magnetic-state, force, or finite-size "
            "convergence is implied by a valid request",
        ),
    ]

    moments = request.method.initial_magmoms
    if moments:
        net = sum(moments)
        if math.isfinite(net) and abs(net) > 0.0:
            found.append(
                warning(
                    "nonzero_net_magnetization",
                    "method.initial_magmoms",
                    f"net initial moment is {net}; flagged for review, not interpreted as intent",
                )
            )

    if any(n == 1 for n in request.kpoints.mesh):
        found.append(
            warning(
                "single_point_mesh_direction",
                "kpoints.mesh",
                f"mesh {list(request.kpoints.mesh)} has a one-point direction; "
                "flagged for review, not interpreted as intent",
            )
        )

    return found


def _all_finite(values: Any) -> bool:
    return all(math.isfinite(float(v)) for v in values.ravel())
