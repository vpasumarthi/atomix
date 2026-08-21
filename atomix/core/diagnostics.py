"""Canonical diagnostic records shared by validation and write preflight.

A diagnostic has deterministic fields so dry-run output, the manifest, and the
write preflight all speak one format:

    {"level": "error", "code": "unknown_enum", "field": "method.functional",
     "message": "..."}

Errors block preview-as-valid and all writes. Warnings are displayed in dry-run
and copied unchanged to the manifest. See `docs/vasp_input_contract_0.3.md`.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

Level = Literal["error", "warning"]

_LEVEL_ORDER: dict[str, int] = {"error": 0, "warning": 1}


@dataclass(frozen=True, slots=True)
class Diagnostic:
    """One validation finding.

    Parameters
    ----------
    level : {"error", "warning"}
        Errors block writes; warnings do not.
    code : str
        Stable machine-readable identifier. Callers may branch on it, so it is
        part of the contract surface and must not be reworded casually.
    field : str
        Dotted path into the request, or "" when the finding is about the
        structure or the request as a whole.
    message : str
        Human-readable explanation. Free to reword.
    """

    level: Level
    code: str
    field: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "code": self.code,
            "field": self.field,
            "message": self.message,
        }


def error(code: str, field: str, message: str) -> Diagnostic:
    """Build an error diagnostic."""
    return Diagnostic(level="error", code=code, field=field, message=message)


def warning(code: str, field: str, message: str) -> Diagnostic:
    """Build a warning diagnostic."""
    return Diagnostic(level="warning", code=code, field=field, message=message)


def sort_diagnostics(diagnostics: Iterable[Diagnostic]) -> list[Diagnostic]:
    """Return diagnostics in canonical order.

    Ordering is `(level: error before warning, field, code)`, so identical
    inputs always produce an identical report.
    """
    return sorted(
        diagnostics,
        key=lambda d: (_LEVEL_ORDER.get(d.level, 99), d.field, d.code),
    )


def has_errors(diagnostics: Iterable[Diagnostic]) -> bool:
    """Return True when any diagnostic blocks preview-as-valid and writing."""
    return any(d.level == "error" for d in diagnostics)
