"""Tests for scientific and cross-field request validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from ase import Atoms
from ase.constraints import FixAtoms

from atomix.core.diagnostics import has_errors, sort_diagnostics, warning
from atomix.core.request import Request, RequestError
from atomix.core.validate import diagnostic_from_request_error, validate
from tests.test_request import minimal_static


@pytest.fixture
def base_dir(tmp_path: Path) -> Path:
    (tmp_path / "POSCAR.source").write_text("placeholder\n", encoding="utf-8")
    return tmp_path


@pytest.fixture
def pt_atoms() -> Atoms:
    return Atoms("Pt2", positions=[(0, 0, 0), (1.4, 1.4, 1.4)], cell=[2.8, 2.8, 2.8], pbc=True)


def build(base_dir: Path, **overrides: Any) -> Request:
    """Build a request from the minimal static document with nested overrides."""
    data = minimal_static()
    for dotted, value in overrides.items():
        section, _, key = dotted.partition("__")
        if key:
            data[section][key] = value
        else:
            data[section] = value
    return Request.from_dict(data, base_dir=base_dir)


def codes(diagnostics: list[Any], level: str = "error") -> set[str]:
    return {d.code for d in diagnostics if d.level == level}


class TestCleanRequest:
    def test_valid_request_has_no_errors(self, base_dir: Path, pt_atoms: Atoms) -> None:
        found = validate(build(base_dir), pt_atoms)

        assert not has_errors(found)

    def test_boundary_warnings_are_always_emitted(self, base_dir: Path, pt_atoms: Atoms) -> None:
        """A passing dry run must never read as a scientific endorsement."""
        found = validate(build(base_dir), pt_atoms)

        assert {"encut_unchecked", "convergence_not_implied"} <= codes(found, "warning")

    def test_diagnostics_are_canonically_ordered(self, base_dir: Path, pt_atoms: Atoms) -> None:
        request = build(base_dir, method__encut_ev=-1.0, electronic__occupation="tetrahedron")

        found = validate(request, pt_atoms)

        assert found == sort_diagnostics(found)
        levels = [d.level for d in found]
        assert levels == sorted(levels, key=lambda level: 0 if level == "error" else 1)

    def test_validation_is_pure(self, base_dir: Path, pt_atoms: Atoms) -> None:
        request = build(base_dir)
        before = sorted(p.name for p in base_dir.iterdir())

        first = validate(request, pt_atoms)
        second = validate(request, pt_atoms)

        assert first == second
        assert sorted(p.name for p in base_dir.iterdir()) == before


class TestStructure:
    def test_zero_atoms_is_an_error(self, base_dir: Path) -> None:
        empty = Atoms(cell=[2.8, 2.8, 2.8], pbc=True)

        assert "empty_structure" in codes(validate(build(base_dir), empty))

    def test_nonperiodic_axis_is_an_error(self, base_dir: Path) -> None:
        slab = Atoms("Pt", positions=[(0, 0, 0)], cell=[2.8, 2.8, 2.8], pbc=(True, True, False))

        assert "nonperiodic_axis" in codes(validate(build(base_dir), slab))

    def test_zero_volume_cell_is_an_error(self, base_dir: Path) -> None:
        flat = Atoms("Pt", positions=[(0, 0, 0)], cell=[2.8, 2.8, 0.0], pbc=True)

        assert "singular_cell" in codes(validate(build(base_dir), flat))


class TestOccupation:
    def test_missing_sigma_for_gaussian_is_an_error(self, base_dir: Path, pt_atoms: Atoms) -> None:
        request = build(base_dir, electronic={"ediff_ev": 1e-6, "occupation": "gaussian"})

        assert "missing_sigma" in codes(validate(request, pt_atoms))

    def test_nonpositive_sigma_is_an_error(self, base_dir: Path, pt_atoms: Atoms) -> None:
        request = build(
            base_dir, electronic={"ediff_ev": 1e-6, "occupation": "gaussian", "sigma_ev": 0.0}
        )

        assert "nonpositive_sigma" in codes(validate(request, pt_atoms))

    def test_sigma_with_tetrahedron_is_an_error(self, base_dir: Path, pt_atoms: Atoms) -> None:
        request = build(
            base_dir,
            electronic={"ediff_ev": 1e-6, "occupation": "tetrahedron", "sigma_ev": 0.05},
        )

        assert "sigma_with_tetrahedron" in codes(validate(request, pt_atoms))

    def test_tetrahedron_outside_static_is_an_error(self, base_dir: Path, pt_atoms: Atoms) -> None:
        data = minimal_static()
        data["calculation"]["type"] = "relax"
        data["electronic"] = {"ediff_ev": 1e-6, "occupation": "tetrahedron"}
        request = Request.from_dict(data, base_dir=base_dir)

        assert "tetrahedron_not_static" in codes(validate(request, pt_atoms))

    @pytest.mark.parametrize("scheme", ["gaussian", "fermi", "methfessel-paxton"])
    def test_every_smearing_scheme_requires_sigma(
        self, base_dir: Path, pt_atoms: Atoms, scheme: str
    ) -> None:
        request = build(base_dir, electronic={"ediff_ev": 1e-6, "occupation": scheme})

        assert "missing_sigma" in codes(validate(request, pt_atoms))

    @pytest.mark.parametrize("scheme", ["gaussian", "fermi", "methfessel-paxton"])
    def test_every_smearing_scheme_accepts_positive_sigma(
        self, base_dir: Path, pt_atoms: Atoms, scheme: str
    ) -> None:
        request = build(
            base_dir, electronic={"ediff_ev": 1e-6, "occupation": scheme, "sigma_ev": 0.05}
        )

        assert not has_errors(validate(request, pt_atoms))

    def test_tetrahedron_with_single_kpoint_is_an_error(
        self, base_dir: Path, pt_atoms: Atoms
    ) -> None:
        request = build(
            base_dir,
            electronic={"ediff_ev": 1e-6, "occupation": "tetrahedron"},
            kpoints={"mesh": [1, 1, 1], "centering": "gamma", "shift": [0, 0, 0]},
        )

        assert "tetrahedron_single_kpoint" in codes(validate(request, pt_atoms))


class TestSpin:
    def test_collinear_without_moments_is_an_error(self, base_dir: Path, pt_atoms: Atoms) -> None:
        request = build(
            base_dir,
            method={
                "functional": "PBE",
                "encut_ev": 520,
                "dispersion": "none",
                "spin": "collinear",
            },
        )

        assert "missing_magmoms" in codes(validate(request, pt_atoms))

    def test_wrong_moment_count_is_an_error(self, base_dir: Path, pt_atoms: Atoms) -> None:
        request = build(
            base_dir,
            method={
                "functional": "PBE",
                "encut_ev": 520,
                "dispersion": "none",
                "spin": "collinear",
                "initial_magmoms": [1.0],
            },
        )

        assert "magmom_count_mismatch" in codes(validate(request, pt_atoms))

    def test_moments_with_unpolarized_spin_is_an_error(
        self, base_dir: Path, pt_atoms: Atoms
    ) -> None:
        request = build(
            base_dir,
            method={
                "functional": "PBE",
                "encut_ev": 520,
                "dispersion": "none",
                "spin": "unpolarized",
                "initial_magmoms": [0.0, 0.0],
            },
        )

        assert "magmoms_with_unpolarized_spin" in codes(validate(request, pt_atoms))

    def test_nonzero_net_moment_warns_without_blocking(
        self, base_dir: Path, pt_atoms: Atoms
    ) -> None:
        request = build(
            base_dir,
            method={
                "functional": "PBE",
                "encut_ev": 520,
                "dispersion": "none",
                "spin": "collinear",
                "initial_magmoms": [1.0, 1.0],
            },
        )

        found = validate(request, pt_atoms)

        assert "nonzero_net_magnetization" in codes(found, "warning")
        assert not has_errors(found)


class TestPotcar:
    def test_labels_must_cover_every_species(self, base_dir: Path) -> None:
        alloy = Atoms(
            "PtNi", positions=[(0, 0, 0), (1.4, 1.4, 1.4)], cell=[2.8, 2.8, 2.8], pbc=True
        )

        assert "potcar_labels_missing_species" in codes(validate(build(base_dir), alloy))

    def test_extra_declared_species_is_an_error(self, base_dir: Path, pt_atoms: Atoms) -> None:
        request = build(base_dir, potcar={"family": "PBE_54", "labels": {"Pt": "Pt", "Ni": "Ni"}})

        assert "potcar_labels_extra_species" in codes(validate(request, pt_atoms))

    def test_label_element_must_match_its_key(self, base_dir: Path, pt_atoms: Atoms) -> None:
        request = build(base_dir, potcar={"family": "PBE_54", "labels": {"Pt": "Ni_pv"}})

        assert "potcar_label_element_mismatch" in codes(validate(request, pt_atoms))

    @pytest.mark.parametrize("label", ["Pt/", "Pt.", "Pt_pv_sv", "pt", "Pt "])
    def test_malformed_labels_are_rejected(
        self, base_dir: Path, pt_atoms: Atoms, label: str
    ) -> None:
        request = build(base_dir, potcar={"family": "PBE_54", "labels": {"Pt": label}})

        assert "malformed_potcar_label" in codes(validate(request, pt_atoms))

    def test_variant_suffix_is_accepted(self, base_dir: Path) -> None:
        ti = Atoms("Ti", positions=[(0, 0, 0)], cell=[2.8, 2.8, 2.8], pbc=True)
        request = build(base_dir, potcar={"family": "PBE_54", "labels": {"Ti": "Ti_pv"}})

        assert not has_errors(validate(request, ti))


class TestConstraints:
    def test_fixatoms_is_supported(self, base_dir: Path, pt_atoms: Atoms) -> None:
        pt_atoms.set_constraint(FixAtoms(indices=[0]))

        assert not has_errors(validate(build(base_dir), pt_atoms))

    def test_other_constraints_are_rejected_not_dropped(
        self, base_dir: Path, pt_atoms: Atoms
    ) -> None:
        from ase.constraints import FixBondLength

        pt_atoms.set_constraint(FixBondLength(0, 1))

        assert "unsupported_constraint" in codes(validate(build(base_dir), pt_atoms))


class TestSystemLabel:
    def test_overlong_label_is_an_error(self, base_dir: Path, pt_atoms: Atoms) -> None:
        request = build(base_dir, calculation={"type": "static", "system": "x" * 81})

        assert "system_label_too_long" in codes(validate(request, pt_atoms))

    def test_control_character_is_an_error(self, base_dir: Path, pt_atoms: Atoms) -> None:
        request = build(base_dir, calculation={"type": "static", "system": "bulk\tPt"})

        assert "system_label_control_character" in codes(validate(request, pt_atoms))


class TestRequestErrorBridging:
    def test_parse_failure_renders_as_a_diagnostic(self, base_dir: Path) -> None:
        data = minimal_static()
        data["scheduler"] = {"queue": "debug"}

        with pytest.raises(RequestError) as excinfo:
            Request.from_dict(data, base_dir=base_dir)

        diagnostic = diagnostic_from_request_error(excinfo.value)

        assert diagnostic.level == "error"
        assert diagnostic.code == "unknown_field"
        assert diagnostic.field == "request.scheduler"

    def test_bridged_diagnostic_sorts_with_validator_output(
        self, base_dir: Path, pt_atoms: Atoms
    ) -> None:
        data = minimal_static()
        del data["method"]["encut_ev"]

        with pytest.raises(RequestError) as excinfo:
            Request.from_dict(data, base_dir=base_dir)

        bridged = diagnostic_from_request_error(excinfo.value)
        combined = sort_diagnostics([warning("w", "z.field", "later"), bridged])

        assert combined[0] is bridged
