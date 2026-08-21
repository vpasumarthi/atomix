"""Versioned request schema for deterministic VASP input generation.

The request is the single source of truth for calculation parameters. Every
generation path normalizes to it before validation, and no other component may
carry a parallel parameter model. See `docs/vasp_input_contract_0.3.md`.

Scope of this module (contract stage 1): structural parsing, normalization,
equality, and loading a request document. It rejects unknown fields, wrong
types, and invalid enum values, because those can be decided from the request
alone.

It does **not** perform scientific or cross-field validation. Rules that need
the structure or compare fields against each other, such as POTCAR labels
covering the structure species, `sigma_ev` being required unless occupation is
tetrahedron, or `initial_magmoms` being required when spin is collinear, belong
to the validator and are applied there. A `Request` built by this module is
well-formed, not yet approved for rendering.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

SCHEMA_VERSION = "atomix.vasp-input/0.3"

CALCULATION_TYPES = ("static", "relax", "aimd")
FUNCTIONALS = ("PBE",)
DISPERSIONS = ("none", "d3-zero", "d3-bj")
SPINS = ("unpolarized", "collinear")
OCCUPATIONS = ("gaussian", "fermi", "methfessel-paxton", "tetrahedron")
CENTERINGS = ("gamma", "monkhorst-pack")
POTCAR_FAMILIES = ("PBE_52", "PBE_54")
OPTIMIZERS = ("conjugate-gradient",)
CELL_TREATMENTS = ("fixed",)


class RequestError(ValueError):
    """A request document is not well-formed.

    Raised for unknown fields, missing required fields, wrong types, invalid
    enum values, and unsafe structure paths. Scientific validation failures are
    reported by the validator instead, as diagnostics rather than exceptions.

    Carries `code` and `field` so a caller can render a parse failure in the
    same canonical diagnostic shape the validator emits, rather than presenting
    two different error formats to the user.
    """

    def __init__(self, message: str, *, code: str = "malformed_request", field: str = "") -> None:
        super().__init__(message)
        self.code = code
        self.field = field


class _Missing:
    """Sentinel distinguishing 'absent' from a legitimate None default."""

    def __repr__(self) -> str:
        return "<missing>"


_MISSING = _Missing()


def _require_mapping(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise RequestError(
            f"{where}: expected a mapping, got {type(value).__name__}",
            code="wrong_type",
            field=where,
        )
    return value


def _take(data: dict[str, Any], key: str, where: str, *, default: Any = _MISSING) -> Any:
    """Pop `key` from `data`, or return `default` when one is supplied."""
    if key in data:
        return data.pop(key)
    if default is _MISSING:
        raise RequestError(
            f"{where}: missing required field '{key}'",
            code="missing_field",
            field=f"{where}.{key}",
        )
    return default


def _reject_extras(data: dict[str, Any], where: str) -> None:
    """Extra fields are errors. Silent ignore is forbidden by the contract."""
    if data:
        unknown = ", ".join(sorted(data))
        raise RequestError(
            f"{where}: unknown field(s): {unknown}",
            code="unknown_field",
            field=f"{where}.{sorted(data)[0]}",
        )


def _as_enum(value: Any, allowed: tuple[str, ...], where: str) -> str:
    if not isinstance(value, str):
        raise RequestError(
            f"{where}: expected a string, got {type(value).__name__}",
            code="wrong_type",
            field=where,
        )
    if value not in allowed:
        raise RequestError(
            f"{where}: {value!r} is not one of {', '.join(allowed)}",
            code="unknown_enum",
            field=where,
        )
    return value


def _as_float(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RequestError(
            f"{where}: expected a number, got {type(value).__name__}",
            code="wrong_type",
            field=where,
        )
    if not math.isfinite(float(value)):
        raise RequestError(
            f"{where}: expected a finite number, got {value}",
            code="non_finite_number",
            field=where,
        )
    return float(value)


def _as_positive_int(value: Any, where: str) -> int:
    # bool is a subclass of int, so it is excluded first and separately; mypy
    # cannot narrow Any through a combined `isinstance(...) or not isinstance(...)`.
    if isinstance(value, bool):
        raise RequestError(f"{where}: expected an integer, got bool")
    if not isinstance(value, int):
        raise RequestError(f"{where}: expected an integer, got {type(value).__name__}")
    if value <= 0:
        raise RequestError(f"{where}: expected a positive integer, got {value}")
    return value


@dataclass(frozen=True, slots=True)
class Calculation:
    """What kind of calculation to run."""

    type: str
    system: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Calculation:
        where = "calculation"
        data = dict(_require_mapping(data, where))
        type_ = _as_enum(_take(data, "type", where), CALCULATION_TYPES, f"{where}.type")
        system = _take(data, "system", where, default=None)
        if system is not None:
            if not isinstance(system, str):
                raise RequestError(f"{where}.system: expected a string")
            if "\n" in system:
                raise RequestError(f"{where}.system: must not contain a newline")
        _reject_extras(data, where)
        return cls(type=type_, system=system)

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, "system": self.system}


@dataclass(frozen=True, slots=True)
class Structure:
    """Where the input structure comes from.

    `path` is normalized to a POSIX path relative to `base_dir`, never an
    absolute host path, so a manifest stays portable.
    """

    path: str

    @classmethod
    def from_dict(cls, data: dict[str, Any], base_dir: Path) -> Structure:
        where = "structure"
        data = dict(_require_mapping(data, where))
        raw = _take(data, "path", where)
        _reject_extras(data, where)
        if not isinstance(raw, str):
            raise RequestError(f"{where}.path: expected a string")
        return cls(path=_normalize_structure_path(raw, base_dir))

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path}


def _normalize_structure_path(raw: str, base_dir: Path) -> str:
    """Resolve `raw` against `base_dir` and confirm it stays inside it.

    A relative path is required, and neither `..` nor a symlink may escape
    `base_dir`.
    """
    where = "structure.path"
    candidate = PurePosixPath(raw.replace("\\", "/"))
    if candidate.is_absolute():
        raise RequestError(f"{where}: must be relative, got {raw!r}")

    root = base_dir.resolve()
    resolved = (root / candidate).resolve()
    try:
        relative = resolved.relative_to(root)
    except ValueError:
        raise RequestError(f"{where}: {raw!r} resolves outside base_dir {root}") from None
    return relative.as_posix()


@dataclass(frozen=True, slots=True)
class Method:
    """Exchange-correlation and basis choices."""

    functional: str
    encut_ev: float
    dispersion: str
    spin: str
    initial_magmoms: tuple[float, ...] | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Method:
        where = "method"
        data = dict(_require_mapping(data, where))
        functional = _as_enum(_take(data, "functional", where), FUNCTIONALS, f"{where}.functional")
        encut_ev = _as_float(_take(data, "encut_ev", where), f"{where}.encut_ev")
        dispersion = _as_enum(_take(data, "dispersion", where), DISPERSIONS, f"{where}.dispersion")
        spin = _as_enum(_take(data, "spin", where), SPINS, f"{where}.spin")
        magmoms_raw = _take(data, "initial_magmoms", where, default=None)
        _reject_extras(data, where)

        magmoms: tuple[float, ...] | None = None
        if magmoms_raw is not None:
            if not isinstance(magmoms_raw, (list, tuple)):
                raise RequestError(f"{where}.initial_magmoms: expected a list")
            magmoms = tuple(
                _as_float(m, f"{where}.initial_magmoms[{i}]") for i, m in enumerate(magmoms_raw)
            )
        return cls(
            functional=functional,
            encut_ev=encut_ev,
            dispersion=dispersion,
            spin=spin,
            initial_magmoms=magmoms,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "functional": self.functional,
            "encut_ev": self.encut_ev,
            "dispersion": self.dispersion,
            "spin": self.spin,
            "initial_magmoms": list(self.initial_magmoms)
            if self.initial_magmoms is not None
            else None,
        }


@dataclass(frozen=True, slots=True)
class Electronic:
    """Electronic convergence and smearing."""

    ediff_ev: float
    occupation: str
    sigma_ev: float | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Electronic:
        where = "electronic"
        data = dict(_require_mapping(data, where))
        ediff_ev = _as_float(_take(data, "ediff_ev", where, default=1.0e-6), f"{where}.ediff_ev")
        occupation = _as_enum(_take(data, "occupation", where), OCCUPATIONS, f"{where}.occupation")
        sigma_raw = _take(data, "sigma_ev", where, default=None)
        _reject_extras(data, where)
        sigma_ev = None if sigma_raw is None else _as_float(sigma_raw, f"{where}.sigma_ev")
        return cls(ediff_ev=ediff_ev, occupation=occupation, sigma_ev=sigma_ev)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ediff_ev": self.ediff_ev,
            "occupation": self.occupation,
            "sigma_ev": self.sigma_ev,
        }


@dataclass(frozen=True, slots=True)
class Kpoints:
    """Explicit k-point mesh. Automatic density selection is outside 0.3."""

    mesh: tuple[int, int, int]
    centering: str
    shift: tuple[int, int, int] = (0, 0, 0)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Kpoints:
        where = "kpoints"
        data = dict(_require_mapping(data, where))
        mesh_raw = _take(data, "mesh", where)
        centering = _as_enum(_take(data, "centering", where), CENTERINGS, f"{where}.centering")
        shift_raw = _take(data, "shift", where, default=[0, 0, 0])
        _reject_extras(data, where)

        if not isinstance(mesh_raw, (list, tuple)) or len(mesh_raw) != 3:
            raise RequestError(f"{where}.mesh: expected three integers")
        na, nb, nc = (_as_positive_int(v, f"{where}.mesh[{i}]") for i, v in enumerate(mesh_raw))

        if not isinstance(shift_raw, (list, tuple)) or len(shift_raw) != 3:
            raise RequestError(f"{where}.shift: expected three integers")
        if tuple(shift_raw) != (0, 0, 0):
            raise RequestError(f"{where}.shift: only [0, 0, 0] is supported in 0.3")

        return cls(mesh=(na, nb, nc), centering=centering, shift=(0, 0, 0))

    def to_dict(self) -> dict[str, Any]:
        return {
            "mesh": list(self.mesh),
            "centering": self.centering,
            "shift": list(self.shift),
        }


@dataclass(frozen=True, slots=True)
class Potcar:
    """POTCAR provenance only.

    Atomix never locates, reads, or writes POTCAR contents in 0.3. These fields
    are recorded in the manifest so a user can verify what they supplied.
    """

    family: str
    labels: tuple[tuple[str, str], ...]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Potcar:
        where = "potcar"
        data = dict(_require_mapping(data, where))
        family = _as_enum(_take(data, "family", where), POTCAR_FAMILIES, f"{where}.family")
        labels_raw = _require_mapping(_take(data, "labels", where), f"{where}.labels")
        _reject_extras(data, where)

        labels = []
        for species in sorted(labels_raw):
            label = labels_raw[species]
            if not isinstance(label, str):
                raise RequestError(f"{where}.labels.{species}: expected a string")
            labels.append((species, label))
        return cls(family=family, labels=tuple(labels))

    def to_dict(self) -> dict[str, Any]:
        return {"family": self.family, "labels": {k: v for k, v in self.labels}}


@dataclass(frozen=True, slots=True)
class RelaxParameters:
    """Fixed-cell ionic relaxation settings."""

    max_steps: int = 100
    force_tolerance_ev_per_a: float = 0.02
    optimizer: str = "conjugate-gradient"
    cell: str = "fixed"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RelaxParameters:
        where = "type_parameters"
        data = dict(_require_mapping(data, where))
        max_steps = _as_positive_int(
            _take(data, "max_steps", where, default=100), f"{where}.max_steps"
        )
        tolerance = _as_float(
            _take(data, "force_tolerance_ev_per_a", where, default=0.02),
            f"{where}.force_tolerance_ev_per_a",
        )
        optimizer = _as_enum(
            _take(data, "optimizer", where, default="conjugate-gradient"),
            OPTIMIZERS,
            f"{where}.optimizer",
        )
        cell = _as_enum(
            _take(data, "cell", where, default="fixed"), CELL_TREATMENTS, f"{where}.cell"
        )
        _reject_extras(data, where)
        if tolerance <= 0:
            raise RequestError(f"{where}.force_tolerance_ev_per_a: expected a positive number")
        return cls(
            max_steps=max_steps,
            force_tolerance_ev_per_a=tolerance,
            optimizer=optimizer,
            cell=cell,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_steps": self.max_steps,
            "force_tolerance_ev_per_a": self.force_tolerance_ev_per_a,
            "optimizer": self.optimizer,
            "cell": self.cell,
        }


@dataclass(frozen=True, slots=True)
class Request:
    """A well-formed, normalized calculation request.

    Construct with `Request.from_dict` or `load_request`. Frozen, so equality
    compares normalized content and a request can be safely shared.
    """

    schema_version: str
    calculation: Calculation
    structure: Structure
    method: Method
    electronic: Electronic
    kpoints: Kpoints
    potcar: Potcar
    type_parameters: RelaxParameters | None = field(default=None)

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, base_dir: Path) -> Request:
        """Build a request from a mapping.

        Parameters
        ----------
        data : dict
            The request document. Not mutated.
        base_dir : Path
            Directory that `structure.path` resolves against and must stay
            inside. Required explicitly, so an in-memory caller cannot silently
            inherit the process working directory.
        """
        where = "request"
        data = dict(_require_mapping(data, where))

        version = _take(data, "schema_version", where)
        if version != SCHEMA_VERSION:
            raise RequestError(
                f"{where}.schema_version: expected {SCHEMA_VERSION!r}, got {version!r}"
            )

        calculation = Calculation.from_dict(_take(data, "calculation", where))
        structure = Structure.from_dict(_take(data, "structure", where), base_dir)
        method = Method.from_dict(_take(data, "method", where))
        electronic = Electronic.from_dict(_take(data, "electronic", where))
        kpoints = Kpoints.from_dict(_take(data, "kpoints", where))
        potcar = Potcar.from_dict(_take(data, "potcar", where))
        type_params_raw = _take(data, "type_parameters", where, default={})
        _reject_extras(data, where)

        type_parameters = _build_type_parameters(calculation.type, type_params_raw)
        return cls(
            schema_version=SCHEMA_VERSION,
            calculation=calculation,
            structure=structure,
            method=method,
            electronic=electronic,
            kpoints=kpoints,
            potcar=potcar,
            type_parameters=type_parameters,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the normalized request as a plain, JSON-serializable mapping.

        This is what the manifest records as `normalized_request`, and what a
        `--request` JSON document can be built from to re-render identically.
        """
        return {
            "schema_version": self.schema_version,
            "calculation": self.calculation.to_dict(),
            "structure": self.structure.to_dict(),
            "method": self.method.to_dict(),
            "electronic": self.electronic.to_dict(),
            "kpoints": self.kpoints.to_dict(),
            "potcar": self.potcar.to_dict(),
            "type_parameters": (
                self.type_parameters.to_dict() if self.type_parameters is not None else {}
            ),
        }


def _build_type_parameters(calc_type: str, raw: Any) -> RelaxParameters | None:
    """Discriminate `type_parameters` on the calculation type."""
    if calc_type == "static":
        data = _require_mapping(raw, "type_parameters")
        if data:
            unknown = ", ".join(sorted(data))
            raise RequestError(
                f"type_parameters: must be empty for a static calculation, got: {unknown}"
            )
        return None
    if calc_type == "relax":
        return RelaxParameters.from_dict(raw)
    # AIMD generation is in 0.3 scope, but its ensemble, thermostat, supported
    # VASP version range, and MDALGO/SMASS mapping are not decided. Accepting a
    # candidate shape here would let unreviewed defaults reach a renderer.
    raise RequestError(
        "calculation.type: 'aimd' is blocked until the AIMD ensemble, thermostat, "
        "supported VASP version range, and MDALGO/SMASS mapping are approved; "
        "see docs/vasp_input_contract_0.3.md",
        code="unsupported_choice",
        field="calculation.type",
    )


def load_request(path: Path | str, *, base_dir: Path | None = None) -> Request:
    """Load a request document from a YAML or JSON file.

    The format is selected by file extension: `.yaml`/`.yml` or `.json`.

    Parameters
    ----------
    path : Path or str
        The request document.
    base_dir : Path, optional
        Directory that `structure.path` resolves against. Defaults to the
        resolved parent of the request file, per the contract.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8")

    if suffix == ".json":
        data = json.loads(text)
    elif suffix in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore[import-untyped]
        except ModuleNotFoundError:  # pragma: no cover - depends on the science extra
            raise RequestError(
                "reading a YAML request requires PyYAML; install the 'science' extra "
                "or supply a .json request"
            ) from None
        data = yaml.safe_load(text)
    else:
        raise RequestError(
            f"{path.name}: unsupported request format {suffix!r}; expected .yaml, .yml, or .json"
        )

    if data is None:
        raise RequestError(f"{path.name}: request document is empty")
    return Request.from_dict(data, base_dir=base_dir or path.parent)
