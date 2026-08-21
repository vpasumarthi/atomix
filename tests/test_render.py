"""Tests for deterministic VASP input rendering.

Golden expectations here are reviewed text written by hand, not snapshots
regenerated from the implementation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from ase import Atoms
from ase.constraints import FixAtoms, FixBondLength

from atomix.core.diagnostics import warning
from atomix.core.render import (
    FILE_ORDER,
    MANIFEST_NAME,
    RenderedPlan,
    format_float,
    render,
    species_order,
)
from atomix.core.request import Request
from tests.test_request import minimal_static

SOURCE_BYTES = b"placeholder structure bytes\n"


@pytest.fixture
def base_dir(tmp_path: Path) -> Path:
    (tmp_path / "POSCAR.source").write_text("placeholder\n", encoding="utf-8")
    return tmp_path


@pytest.fixture
def pt_atoms() -> Atoms:
    return Atoms("Pt2", positions=[(0, 0, 0), (1.4, 1.4, 1.4)], cell=[2.8, 2.8, 2.8], pbc=True)


def build(base_dir: Path, **overrides: Any) -> Request:
    data = minimal_static()
    for dotted, value in overrides.items():
        section, _, key = dotted.partition("__")
        if key:
            data[section][key] = value
        else:
            data[section] = value
    return Request.from_dict(data, base_dir=base_dir)


def plan(base_dir: Path, atoms: Atoms, **overrides: Any) -> RenderedPlan:
    return render(build(base_dir, **overrides), atoms, source_bytes=SOURCE_BYTES)


def incar_tags(text: str) -> list[str]:
    return [line.split("=")[0].strip() for line in text.splitlines() if "=" in line]


class TestFloatFormatter:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [(520, "520.0"), (520.0, "520.0"), (0.05, "0.05"), (-0.02, "-0.02"), (0.0, "0.0")],
    )
    def test_common_values(self, value: float, expected: str) -> None:
        assert format_float(value) == expected

    def test_small_magnitudes_stay_round_trippable(self) -> None:
        assert float(format_float(1.0e-6)) == 1.0e-6

    @pytest.mark.parametrize(
        ("value", "expected"),
        [(1.0e-6, "1E-06"), (1.0e-100, "1E-100"), (1.0e20, "1E+20"), (1.5e-3, "0.0015")],
    )
    def test_scientific_notation_uses_incar_style(self, value: float, expected: str) -> None:
        """Uppercase E, explicit sign, exponent padded to at least two digits."""
        assert format_float(value) == expected

    @pytest.mark.parametrize("value", [1.0e-6, 1.0e-100, 1.0e20, 520.0, 0.05, -0.02, 1.5e-3])
    def test_every_formatted_value_round_trips(self, value: float) -> None:
        assert float(format_float(value)) == value

    def test_negative_zero_does_not_leak_a_sign(self) -> None:
        assert format_float(-0.0) == "0.0"


class TestPurity:
    def test_render_writes_nothing(self, base_dir: Path, pt_atoms: Atoms) -> None:
        before = sorted(p.name for p in base_dir.iterdir())

        plan(base_dir, pt_atoms)

        assert sorted(p.name for p in base_dir.iterdir()) == before

    def test_repeated_renders_are_byte_identical(self, base_dir: Path, pt_atoms: Atoms) -> None:
        first = plan(base_dir, pt_atoms)
        second = plan(base_dir, pt_atoms)

        assert first.files == second.files
        assert first.manifest_sha256 == second.manifest_sha256

    def test_files_are_in_contract_order(self, base_dir: Path, pt_atoms: Atoms) -> None:
        assert tuple(plan(base_dir, pt_atoms).files) == FILE_ORDER

    def test_every_file_ends_with_exactly_one_newline(
        self, base_dir: Path, pt_atoms: Atoms
    ) -> None:
        for text in plan(base_dir, pt_atoms).files.values():
            assert text.endswith("\n")
            assert not text.endswith("\n\n")

    def test_no_absolute_paths_in_scientific_files(self, base_dir: Path, pt_atoms: Atoms) -> None:
        rendered = plan(base_dir, pt_atoms)

        for name in ("POSCAR", "INCAR", "KPOINTS"):
            assert str(base_dir) not in rendered.files[name]


class TestIncar:
    def test_static_golden_incar(self, base_dir: Path, pt_atoms: Atoms) -> None:
        expected = (
            "SYSTEM = bulk-Pt\n"
            "GGA = PE\n"
            "ENCUT = 520.0\n"
            "PREC = Accurate\n"
            "EDIFF = 1E-06\n"
            "ALGO = Normal\n"
            "LREAL = .FALSE.\n"
            "ISPIN = 1\n"
            "ISMEAR = 0\n"
            "SIGMA = 0.05\n"
            "LWAVE = .FALSE.\n"
            "LCHARG = .FALSE.\n"
            "IBRION = -1\n"
            "NSW = 0\n"
        )

        assert plan(base_dir, pt_atoms).files["INCAR"] == expected

    def test_relax_golden_incar_tail(self, base_dir: Path, pt_atoms: Atoms) -> None:
        rendered = plan(base_dir, pt_atoms, calculation={"type": "relax", "system": "bulk-Pt"})

        assert rendered.files["INCAR"].endswith("IBRION = 2\nNSW = 100\nEDIFFG = -0.02\nISIF = 2\n")

    def test_tag_order_is_stable(self, base_dir: Path, pt_atoms: Atoms) -> None:
        rendered = plan(
            base_dir,
            pt_atoms,
            method={
                "functional": "PBE",
                "encut_ev": 520,
                "dispersion": "d3-bj",
                "spin": "collinear",
                "initial_magmoms": [1.0, -1.0],
            },
        )

        assert incar_tags(rendered.files["INCAR"]) == [
            "SYSTEM",
            "GGA",
            "IVDW",
            "ENCUT",
            "PREC",
            "EDIFF",
            "ALGO",
            "LREAL",
            "ISPIN",
            "MAGMOM",
            "ISMEAR",
            "SIGMA",
            "LWAVE",
            "LCHARG",
            "IBRION",
            "NSW",
        ]

    @pytest.mark.parametrize(
        ("dispersion", "expected"),
        [("none", None), ("d3-zero", "IVDW = 11"), ("d3-bj", "IVDW = 12")],
    )
    def test_dispersion_mapping(
        self, base_dir: Path, pt_atoms: Atoms, dispersion: str, expected: str | None
    ) -> None:
        data = minimal_static()
        data["method"]["dispersion"] = dispersion
        text = render(
            Request.from_dict(data, base_dir=base_dir), pt_atoms, source_bytes=SOURCE_BYTES
        ).files["INCAR"]

        if expected is None:
            assert "IVDW" not in text
        else:
            assert expected in text

    @pytest.mark.parametrize(
        ("occupation", "ismear"),
        [("gaussian", 0), ("fermi", -1), ("methfessel-paxton", 1), ("tetrahedron", -5)],
    )
    def test_occupation_maps_to_ismear(
        self, base_dir: Path, pt_atoms: Atoms, occupation: str, ismear: int
    ) -> None:
        electronic: dict[str, Any] = {"ediff_ev": 1e-6, "occupation": occupation}
        if occupation != "tetrahedron":
            electronic["sigma_ev"] = 0.05

        text = plan(base_dir, pt_atoms, electronic=electronic).files["INCAR"]

        assert f"ISMEAR = {ismear}" in text

    def test_tetrahedron_omits_sigma(self, base_dir: Path, pt_atoms: Atoms) -> None:
        text = plan(
            base_dir, pt_atoms, electronic={"ediff_ev": 1e-6, "occupation": "tetrahedron"}
        ).files["INCAR"]

        assert "SIGMA" not in text

    def test_collinear_spin_emits_magmom(self, base_dir: Path, pt_atoms: Atoms) -> None:
        text = plan(
            base_dir,
            pt_atoms,
            method={
                "functional": "PBE",
                "encut_ev": 520,
                "dispersion": "none",
                "spin": "collinear",
                "initial_magmoms": [1.0, -1.0],
            },
        ).files["INCAR"]

        assert "ISPIN = 2" in text
        assert "MAGMOM = 1.0 -1.0" in text

    def test_ediffg_is_rendered_negative(self, base_dir: Path, pt_atoms: Atoms) -> None:
        """A positive force tolerance must still render as a negative EDIFFG."""
        data = minimal_static()
        data["calculation"]["type"] = "relax"
        data["type_parameters"] = {"force_tolerance_ev_per_a": 0.05}
        text = render(
            Request.from_dict(data, base_dir=base_dir), pt_atoms, source_bytes=SOURCE_BYTES
        ).files["INCAR"]

        assert "EDIFFG = -0.05" in text


class TestKpoints:
    def test_gamma_golden_kpoints(self, base_dir: Path, pt_atoms: Atoms) -> None:
        expected = "Automatic mesh\n0\nGamma\n  15 15 15\n  0 0 0\n"

        assert plan(base_dir, pt_atoms).files["KPOINTS"] == expected

    def test_monkhorst_pack_scheme_name(self, base_dir: Path, pt_atoms: Atoms) -> None:
        rendered = plan(
            base_dir,
            pt_atoms,
            kpoints={"mesh": [4, 4, 4], "centering": "monkhorst-pack", "shift": [0, 0, 0]},
        )

        assert "Monkhorst-Pack" in rendered.files["KPOINTS"]


class TestPoscar:
    def test_species_order_follows_first_appearance(self, base_dir: Path) -> None:
        alloy = Atoms(
            "NiPtNi",
            positions=[(0, 0, 0), (1.4, 0, 0), (0, 1.4, 0)],
            cell=[4.0, 4.0, 4.0],
            pbc=True,
        )

        assert species_order(alloy) == ["Ni", "Pt"]
        poscar = plan(
            base_dir, alloy, potcar={"family": "PBE_54", "labels": {"Ni": "Ni", "Pt": "Pt"}}
        )
        lines = poscar.files["POSCAR"].splitlines()

        assert lines[5].split() == ["Ni", "Pt"]
        assert lines[6].split() == ["2", "1"]

    def test_no_selective_dynamics_without_constraints(
        self, base_dir: Path, pt_atoms: Atoms
    ) -> None:
        assert "Selective dynamics" not in plan(base_dir, pt_atoms).files["POSCAR"]

    def test_fixatoms_renders_selective_dynamics(self, base_dir: Path, pt_atoms: Atoms) -> None:
        pt_atoms.set_constraint(FixAtoms(indices=[0]))

        poscar = plan(base_dir, pt_atoms).files["POSCAR"]

        assert "Selective dynamics" in poscar
        assert "F F F" in poscar
        assert "T T T" in poscar

    def test_constraints_are_never_dropped_silently(self, base_dir: Path, pt_atoms: Atoms) -> None:
        """Validation rejects this; the renderer must not quietly ignore it either."""
        pt_atoms.set_constraint(FixBondLength(0, 1))

        poscar = plan(base_dir, pt_atoms).files["POSCAR"]

        assert "Selective dynamics" not in poscar


class TestManifest:
    def test_manifest_is_sorted_and_indented(self, base_dir: Path, pt_atoms: Atoms) -> None:
        text = plan(base_dir, pt_atoms).files[MANIFEST_NAME]

        assert text == json.dumps(json.loads(text), sort_keys=True, indent=2) + "\n"

    def test_manifest_hashes_only_the_three_scientific_files(
        self, base_dir: Path, pt_atoms: Atoms
    ) -> None:
        manifest = json.loads(plan(base_dir, pt_atoms).files[MANIFEST_NAME])

        assert set(manifest["file_sha256"]) == {"POSCAR", "INCAR", "KPOINTS"}

    def test_manifest_never_hashes_itself(self, base_dir: Path, pt_atoms: Atoms) -> None:
        rendered = plan(base_dir, pt_atoms)

        assert rendered.manifest_sha256 not in rendered.files[MANIFEST_NAME]

    def test_manifest_sha256_is_reported_externally(self, base_dir: Path, pt_atoms: Atoms) -> None:
        import hashlib

        rendered = plan(base_dir, pt_atoms)
        expected = hashlib.sha256(rendered.files[MANIFEST_NAME].encode("utf-8")).hexdigest()

        assert rendered.manifest_sha256 == expected

    def test_manifest_records_source_structure_hash(self, base_dir: Path, pt_atoms: Atoms) -> None:
        import hashlib

        manifest = json.loads(plan(base_dir, pt_atoms).files[MANIFEST_NAME])

        assert manifest["source_structure_sha256"] == hashlib.sha256(SOURCE_BYTES).hexdigest()

    def test_manifest_declares_potcar_not_written(self, base_dir: Path, pt_atoms: Atoms) -> None:
        manifest = json.loads(plan(base_dir, pt_atoms).files[MANIFEST_NAME])

        assert manifest["potcar"]["potcar_written"] is False
        assert manifest["potcar"]["declarations"] == [{"species": "Pt", "label": "Pt"}]

    def test_manifest_carries_warnings_unchanged(self, base_dir: Path, pt_atoms: Atoms) -> None:
        supplied = [warning("encut_unchecked", "method.encut_ev", "verify against your datasets")]

        rendered = render(build(base_dir), pt_atoms, source_bytes=SOURCE_BYTES, warnings=supplied)
        manifest = json.loads(rendered.files[MANIFEST_NAME])

        assert manifest["warnings"] == [supplied[0].to_dict()]

    def test_manifest_records_relative_source_path(self, base_dir: Path, pt_atoms: Atoms) -> None:
        manifest = json.loads(plan(base_dir, pt_atoms).files[MANIFEST_NAME])

        assert manifest["normalized_request"]["structure"]["path"] == "POSCAR.source"
        assert str(base_dir) not in json.dumps(manifest)

    def test_manifest_states_user_responsibility(self, base_dir: Path, pt_atoms: Atoms) -> None:
        manifest = json.loads(plan(base_dir, pt_atoms).files[MANIFEST_NAME])

        assert "convergence" in manifest["user_responsibilities"]


class TestPreview:
    def test_preview_lists_every_file_with_its_hash(self, base_dir: Path, pt_atoms: Atoms) -> None:
        rendered = plan(base_dir, pt_atoms)

        preview = rendered.preview()

        for name in FILE_ORDER:
            assert f"--- {name}" in preview
        assert rendered.manifest_sha256 in preview
        assert rendered.sha256("POSCAR") in preview
