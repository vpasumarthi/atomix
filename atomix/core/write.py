"""Write preflight and atomic writing of a rendered plan.

Writing is deliberately separate from rendering so dry-run and write mode share
one render path and cannot drift: dry-run stops after `render`, write mode
continues here with the identical `RenderedPlan`.

The write is all-or-nothing. Files go to a uniquely named temporary sibling
directory on the same filesystem, every file is read back and hash-verified
against the preview, and only then is the directory renamed into place. Any
failure before the rename removes the tool-created temporary directory and
leaves the destination absent, so a partial calculation directory is never left
behind.

There is no overwrite or force option in 0.3. An existing destination is an
error, including an empty directory.

See `docs/vasp_input_contract_0.3.md`.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from pathlib import Path

from atomix.core.diagnostics import Diagnostic, error, has_errors, sort_diagnostics
from atomix.core.render import FILE_ORDER, MANIFEST_NAME, RenderedPlan


class WriteError(RuntimeError):
    """A rendered plan could not be written.

    Carries `code` and `field` so a failure renders in the same canonical
    diagnostic shape as validation findings.
    """

    def __init__(self, message: str, *, code: str = "write_failed", field: str = "") -> None:
        super().__init__(message)
        self.code = code
        self.field = field


def preflight(destination: Path | str) -> list[Diagnostic]:
    """Check a destination without touching the filesystem beyond stat calls.

    Read-only. Reports collisions and path errors using the same `Diagnostic`
    structure validation uses, so a caller shows one uniform report.

    Parameters
    ----------
    destination : Path or str
        The calculation directory to create. It must not already exist.

    Returns
    -------
    list[Diagnostic]
        Canonically ordered; empty when the destination is writable.
    """
    destination = Path(destination)
    field = "output"
    found: list[Diagnostic] = []

    if destination.exists() or destination.is_symlink():
        kind = "directory" if destination.is_dir() else "path"
        found.append(
            error(
                "destination_exists",
                field,
                f"{destination} already exists as a {kind}; 0.3 never overwrites, "
                "so choose a destination that does not exist",
            )
        )
        return sort_diagnostics(found)

    parent = destination.parent
    if not parent.exists():
        found.append(
            error(
                "missing_parent_directory",
                field,
                f"parent directory {parent} does not exist; Atomix creates the "
                "calculation directory but not the path leading to it",
            )
        )
    elif not parent.is_dir():
        found.append(
            error("parent_not_a_directory", field, f"parent path {parent} is not a directory")
        )
    elif not os.access(parent, os.W_OK):
        found.append(
            error("parent_not_writable", field, f"parent directory {parent} is not writable")
        )

    return sort_diagnostics(found)


def write_plan(plan: RenderedPlan, destination: Path | str) -> Path:
    """Write a rendered plan atomically.

    Parameters
    ----------
    plan : RenderedPlan
        Files already rendered and validated. Not re-rendered here.
    destination : Path or str
        Directory to create. Must not exist.

    Returns
    -------
    Path
        The created destination.

    Raises
    ------
    WriteError
        If preflight reports an error, if a written file does not match its
        preview hash, or if the rename fails. The destination is left absent in
        every failure case.
    """
    destination = Path(destination)

    diagnostics = preflight(destination)
    if has_errors(diagnostics):
        first = next(d for d in diagnostics if d.level == "error")
        raise WriteError(first.message, code=first.code, field=first.field)

    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.atomix-", dir=destination.parent))
    try:
        # mkdtemp is 0700 by design; match what os.mkdir would have produced so
        # the renamed directory is not surprisingly private.
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(staging, 0o777 & ~umask)

        for name in FILE_ORDER:
            (staging / name).write_text(plan.files[name], encoding="utf-8", newline="\n")

        _verify(plan, staging)

        # Narrow the window between preflight and rename. This cannot close it
        # fully: POSIX rename replaces an empty directory, so a destination
        # created concurrently after this check could still be consumed.
        if destination.exists() or destination.is_symlink():
            raise WriteError(
                f"{destination} appeared while writing; nothing was written",
                code="destination_exists",
                field="output",
            )

        os.rename(staging, destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    return destination


def _verify(plan: RenderedPlan, staging: Path) -> None:
    """Read every written file back and compare it to the preview hash.

    Guards against a truncated or encoding-mangled write reaching the
    destination, which is the failure a hash in the manifest would otherwise
    only reveal much later.
    """
    for name in FILE_ORDER:
        written = (staging / name).read_bytes()
        actual = hashlib.sha256(written).hexdigest()
        expected = plan.manifest_sha256 if name == MANIFEST_NAME else plan.sha256(name)
        if actual != expected:
            raise WriteError(
                f"{name} does not match its preview hash "
                f"(expected {expected}, wrote {actual}); nothing was written",
                code="write_verification_failed",
                field="output",
            )
