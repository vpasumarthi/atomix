"""Orchestration behind `atomix generate`.

This module owns only sequencing and presentation. It assembles schema-shaped
data from CLI flags and hands every semantic question to `Request.from_dict`,
so there is exactly one place that knows what a request means. It never picks a
scientific value: a field the user did not supply is simply absent, and the
schema reports it missing.

The pipeline is identical in both modes:

    parse -> read structure once -> validate + write preflight -> render

`--dry-run` stops after rendering and prints the full preview. Write mode
continues into the atomic writer with the same `RenderedPlan`, so a preview can
never disagree with what lands on disk. Neither mode calls an LLM, VASP, or a
scheduler.

Write preflight runs in dry-run too. It is read-only, so it breaks no dry-run
guarantee, and without it a dry run could report "valid" for a request whose
write is certain to fail on an existing destination.

See `docs/vasp_input_contract_0.3.md`.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import click

from atomix.core.diagnostics import Diagnostic, error, has_errors, sort_diagnostics

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ase import Atoms

    from atomix.core.render import RenderedPlan
    from atomix.core.request import Request

#: Printed in both modes. Atomix never locates, reads, or writes POTCAR content.
POTCAR_NOTICE = "POTCAR: required; user must supply and verify manually"

#: Flags that build a request directly. Supplying any of these alongside
#: --request is an error rather than a merge, so one command line can never
#: describe two different requests.
_REQUEST_FLAGS = (
    "structure",
    "type",
    "system",
    "functional",
    "encut",
    "dispersion",
    "spin",
    "magmoms",
    "ediff",
    "occupation",
    "sigma",
    "kpoints",
    "centering",
    "potcar_family",
    "potcar_labels",
    "max_steps",
    "force_tolerance",
    "optimizer",
    "cell",
)

#: Relaxation settings live under `type_parameters`, keyed by their schema name.
_RELAX_FLAGS = {
    "max_steps": "max_steps",
    "force_tolerance": "force_tolerance_ev_per_a",
    "optimizer": "optimizer",
    "cell": "cell",
}


class _FlagError(ValueError):
    """A flag's own encoding is wrong, before the schema ever sees it.

    Only for syntax the CLI invents and the schema cannot know about, such as
    the `SPECIES=LABEL` form of `--potcar-label`. Anything expressible as
    request data is passed through unchecked instead.
    """

    def __init__(self, message: str, *, code: str, field: str) -> None:
        super().__init__(message)
        self.code = code
        self.field = field


def run_generate(
    request_path: Path | None,
    flags: dict[str, Any],
    output: Path,
    *,
    dry_run: bool,
) -> bool:
    """Run the generate pipeline and print its report.

    Returns
    -------
    bool
        True when nothing blocked. False means at least one error diagnostic
        was reported and, in write mode, that nothing was written.
    """
    supplied = [name for name in _REQUEST_FLAGS if _is_supplied(flags.get(name))]

    click.echo(f"atomix generate{' (dry run)' if dry_run else ''}")

    if request_path is not None and supplied:
        # Fail before any read or write. Merging the two forms would let a
        # request document and a command line silently disagree.
        joined = ", ".join(f"--{name.replace('_', '-')}" for name in supplied)
        return _fail(
            error(
                "conflicting_options",
                "",
                f"--request is mutually exclusive with parameter flags, but {joined} "
                "was also supplied; use one form or the other",
            )
        )
    if request_path is None and not supplied:
        return _fail(
            error(
                "missing_option",
                "",
                "supply either --request REQUEST.yaml or the parameter flags "
                "describing the calculation",
            )
        )

    source = str(request_path) if request_path is not None else "parameter flags"
    click.echo(f"Request: {source}")

    try:
        request, base_dir = _resolve_request(request_path, flags)
    except _FlagError as exc:
        return _fail(error(exc.code, exc.field, str(exc)))

    if isinstance(request, Diagnostic):
        return _fail(request)

    click.echo(f"Structure: {request.structure.path}")
    click.echo(f"Output: {output}")

    structure_path = base_dir / request.structure.path
    try:
        atoms, source_bytes = _read_structure(structure_path)
    except _FlagError as exc:
        return _fail(error(exc.code, exc.field, str(exc)))

    from atomix.core.validate import validate
    from atomix.core.write import preflight

    findings = validate(request, atoms)
    diagnostics = sort_diagnostics([*findings, *preflight(output)])
    _echo_diagnostics(diagnostics)

    if has_errors(diagnostics):
        click.echo("\nNo files were rendered.")
        return False

    from atomix.core.render import render

    plan = render(
        request,
        atoms,
        source_bytes=source_bytes,
        # Only validation warnings reach the manifest. Preflight findings
        # describe the destination, which must not enter a deterministic file.
        warnings=[d for d in findings if d.level == "warning"],
    )

    if dry_run:
        _echo_file_list(plan, "Files")
        click.echo(f"\n{POTCAR_NOTICE}")
        click.echo(f"\n{plan.preview()}")
        return True

    from atomix.core.write import WriteError, write_plan

    try:
        written = write_plan(plan, output)
    except WriteError as exc:
        return _fail(error(exc.code, exc.field, str(exc)))

    _echo_file_list(plan, f"Wrote {written}")
    click.echo(f"\n{POTCAR_NOTICE}")
    return True


def _resolve_request(
    request_path: Path | None, flags: dict[str, Any]
) -> tuple[Request | Diagnostic, Path]:
    """Return the normalized request, or a diagnostic explaining why not.

    A parse failure comes back as a `Diagnostic` rather than an exception so the
    caller renders structural and scientific findings in one format.
    """
    from atomix.core.request import Request, RequestError, load_request
    from atomix.core.validate import diagnostic_from_request_error

    if request_path is not None:
        base_dir = request_path.parent.resolve()
        try:
            return load_request(request_path, base_dir=base_dir), base_dir
        except RequestError as exc:
            return diagnostic_from_request_error(exc), base_dir
        except OSError as exc:
            return (
                error("unreadable_request", "", f"cannot read {request_path}: {exc}"),
                base_dir,
            )
        except ValueError as exc:
            # A malformed YAML or JSON document never reaches the schema.
            return (
                error("malformed_request", "", f"{request_path} is not valid YAML or JSON: {exc}"),
                base_dir,
            )

    structure = flags.get("structure")
    if structure is None:
        # --structure is not purely request data: it also anchors base_dir,
        # which is a CLI concept the schema has no way to report on.
        return (
            error(
                "missing_option",
                "structure.path",
                "--structure is required when the parameter flags are used",
            ),
            Path.cwd(),
        )

    base_dir = Path(structure).resolve().parent
    data = _build_request_data(flags, Path(structure).name)
    try:
        return Request.from_dict(data, base_dir=base_dir), base_dir
    except RequestError as exc:
        return diagnostic_from_request_error(exc), base_dir


def _build_request_data(flags: dict[str, Any], structure_name: str) -> dict[str, Any]:
    """Assemble a schema-shaped mapping from CLI flags.

    Nothing here decides whether a value is legal, present, or consistent. A
    flag the user omitted is left out of the mapping entirely, so the schema
    reports it missing with its own code and field rather than the CLI
    substituting a value.
    """
    from atomix.core.request import SCHEMA_VERSION

    calculation: dict[str, Any] = {}
    _put(calculation, "type", flags.get("type"))
    _put(calculation, "system", flags.get("system"))

    method: dict[str, Any] = {}
    _put(method, "functional", flags.get("functional"))
    _put(method, "encut_ev", flags.get("encut"))
    _put(method, "dispersion", flags.get("dispersion"))
    _put(method, "spin", flags.get("spin"))
    magmoms = flags.get("magmoms") or ()
    if magmoms:
        method["initial_magmoms"] = list(magmoms)

    electronic: dict[str, Any] = {}
    _put(electronic, "ediff_ev", flags.get("ediff"))
    _put(electronic, "occupation", flags.get("occupation"))
    _put(electronic, "sigma_ev", flags.get("sigma"))

    kpoints: dict[str, Any] = {}
    mesh = flags.get("kpoints")
    if mesh is not None:
        kpoints["mesh"] = _parse_mesh(mesh)
    _put(kpoints, "centering", flags.get("centering"))

    potcar: dict[str, Any] = {}
    _put(potcar, "family", flags.get("potcar_family"))
    labels = flags.get("potcar_labels") or ()
    if labels:
        potcar["labels"] = _parse_labels(labels)

    type_parameters: dict[str, Any] = {}
    for flag, schema_key in _RELAX_FLAGS.items():
        _put(type_parameters, schema_key, flags.get(flag))

    return {
        "schema_version": SCHEMA_VERSION,
        "calculation": calculation,
        "structure": {"path": structure_name},
        "method": method,
        "electronic": electronic,
        "kpoints": kpoints,
        "potcar": potcar,
        "type_parameters": type_parameters,
    }


def _put(target: dict[str, Any], key: str, value: Any) -> None:
    """Record a flag only when it was supplied, so omission stays visible."""
    if value is not None:
        target[key] = value


def _parse_mesh(text: str) -> list[Any]:
    """Split `15,15,15` into schema values without judging them.

    An entry that is not an integer is passed through as the original string,
    so the schema reports `wrong_type` on the exact element rather than the CLI
    inventing a parallel error.
    """
    parts = [part.strip() for part in text.split(",")]
    values: list[Any] = []
    for part in parts:
        try:
            values.append(int(part))
        except ValueError:
            values.append(part)
    return values


def _parse_labels(labels: tuple[str, ...]) -> dict[str, str]:
    """Decode repeated `SPECIES=LABEL` options into the schema's mapping."""
    decoded: dict[str, str] = {}
    for item in labels:
        species, separator, label = item.partition("=")
        if not separator or not species.strip():
            raise _FlagError(
                f"--potcar-label expects SPECIES=LABEL, got {item!r}",
                code="malformed_option",
                field="potcar.labels",
            )
        species = species.strip()
        if species in decoded:
            raise _FlagError(
                f"--potcar-label was given twice for {species!r}; declare each species once",
                code="malformed_option",
                field=f"potcar.labels.{species}",
            )
        decoded[species] = label.strip()
    return decoded


def _read_structure(path: Path) -> tuple[Atoms, bytes]:
    """Read the structure once, keeping the exact source bytes.

    The bytes are hashed into the manifest, so a later run can prove it started
    from the same input. Reading here rather than in `validate` keeps validation
    pure.
    """
    try:
        source_bytes = path.read_bytes()
    except OSError as exc:
        raise _FlagError(
            f"cannot read structure {path}: {exc}",
            code="unreadable_structure",
            field="structure.path",
        ) from None

    from ase.io import read as ase_read

    try:
        atoms = ase_read(str(path))
    except Exception as exc:
        raise _FlagError(
            f"cannot parse structure {path}: {exc}",
            code="unreadable_structure",
            field="structure.path",
        ) from None

    if isinstance(atoms, list):
        raise _FlagError(
            f"{path} holds {len(atoms)} structures; 0.3 supports exactly one",
            code="unsupported_choice",
            field="structure.path",
        )
    return atoms, source_bytes


def _echo_diagnostics(diagnostics: list[Diagnostic]) -> None:
    errors = sum(d.level == "error" for d in diagnostics)
    warnings = len(diagnostics) - errors
    click.echo(f"\nDiagnostics: {errors} error(s), {warnings} warning(s)")
    for diagnostic in diagnostics:
        click.echo(f"  {_format(diagnostic)}")


def _echo_file_list(plan: RenderedPlan, heading: str) -> None:
    from atomix.core.render import FILE_ORDER

    width = max(len(name) for name in FILE_ORDER)
    click.echo(f"\n{heading}:")
    for name in FILE_ORDER:
        click.echo(f"  {name.ljust(width)}  sha256={plan.digest(name)}")


def _format(diagnostic: Diagnostic) -> str:
    location = f" ({diagnostic.field})" if diagnostic.field else ""
    return f"[{diagnostic.level}] {diagnostic.code}{location}: {diagnostic.message}"


def _fail(diagnostic: Diagnostic) -> bool:
    """Report a single blocking finding in the same shape as the full report."""
    _echo_diagnostics([diagnostic])
    click.echo("\nNo files were rendered.")
    return False


def _is_supplied(value: Any) -> bool:
    if isinstance(value, tuple):
        return len(value) > 0
    return value is not None
