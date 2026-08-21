"""Tests for the versioned request schema.

Covers structural parsing only. Scientific and cross-field validation belongs
to the validator and is tested there.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from atomix.core.request import (
    SCHEMA_VERSION,
    Request,
    RequestError,
    load_request,
)


def minimal_static() -> dict[str, Any]:
    """A well-formed static request, as a fresh mapping each call."""
    return {
        "schema_version": SCHEMA_VERSION,
        "calculation": {"type": "static", "system": "bulk-Pt"},
        "structure": {"path": "POSCAR.source"},
        "method": {
            "functional": "PBE",
            "encut_ev": 520,
            "dispersion": "none",
            "spin": "unpolarized",
        },
        "electronic": {"ediff_ev": 1.0e-6, "occupation": "gaussian", "sigma_ev": 0.05},
        "kpoints": {"mesh": [15, 15, 15], "centering": "gamma", "shift": [0, 0, 0]},
        "potcar": {"family": "PBE_54", "labels": {"Pt": "Pt"}},
        "type_parameters": {},
    }


@pytest.fixture
def base_dir(tmp_path: Path) -> Path:
    (tmp_path / "POSCAR.source").write_text("placeholder\n", encoding="utf-8")
    return tmp_path


class TestParsing:
    def test_minimal_static_request_parses(self, base_dir: Path) -> None:
        request = Request.from_dict(minimal_static(), base_dir=base_dir)

        assert request.schema_version == SCHEMA_VERSION
        assert request.calculation.type == "static"
        assert request.calculation.system == "bulk-Pt"
        assert request.method.encut_ev == 520.0
        assert request.kpoints.mesh == (15, 15, 15)
        assert request.potcar.labels == (("Pt", "Pt"),)
        assert request.type_parameters is None

    def test_relax_request_applies_documented_defaults(self, base_dir: Path) -> None:
        data = minimal_static()
        data["calculation"]["type"] = "relax"
        data["type_parameters"] = {}

        request = Request.from_dict(data, base_dir=base_dir)

        assert request.type_parameters is not None
        assert request.type_parameters.max_steps == 100
        assert request.type_parameters.force_tolerance_ev_per_a == 0.02
        assert request.type_parameters.optimizer == "conjugate-gradient"
        assert request.type_parameters.cell == "fixed"

    def test_source_mapping_is_not_mutated(self, base_dir: Path) -> None:
        data = minimal_static()
        before = json.dumps(data, sort_keys=True)

        Request.from_dict(data, base_dir=base_dir)

        assert json.dumps(data, sort_keys=True) == before

    def test_request_is_frozen(self, base_dir: Path) -> None:
        request = Request.from_dict(minimal_static(), base_dir=base_dir)

        with pytest.raises((AttributeError, TypeError)):
            request.schema_version = "other"  # type: ignore[misc]

    def test_equality_compares_normalized_content(self, base_dir: Path) -> None:
        first = Request.from_dict(minimal_static(), base_dir=base_dir)

        equivalent = minimal_static()
        equivalent["method"]["encut_ev"] = 520.0  # int and float normalize alike
        equivalent["structure"]["path"] = "./POSCAR.source"

        assert Request.from_dict(equivalent, base_dir=base_dir) == first


class TestRejection:
    def test_unknown_top_level_field_is_an_error(self, base_dir: Path) -> None:
        data = minimal_static()
        data["scheduler"] = {"queue": "debug"}

        with pytest.raises(RequestError, match="unknown field"):
            Request.from_dict(data, base_dir=base_dir)

    def test_incar_overrides_is_an_error(self, base_dir: Path) -> None:
        data = minimal_static()
        data["incar_overrides"] = {"NCORE": 4}

        with pytest.raises(RequestError, match="incar_overrides"):
            Request.from_dict(data, base_dir=base_dir)

    def test_unknown_nested_field_is_an_error(self, base_dir: Path) -> None:
        data = minimal_static()
        data["method"]["ldau"] = True

        with pytest.raises(RequestError, match="method: unknown field"):
            Request.from_dict(data, base_dir=base_dir)

    def test_missing_required_field_is_an_error(self, base_dir: Path) -> None:
        data = minimal_static()
        del data["method"]["encut_ev"]

        with pytest.raises(RequestError, match="missing required field 'encut_ev'"):
            Request.from_dict(data, base_dir=base_dir)

    def test_wrong_schema_version_is_an_error(self, base_dir: Path) -> None:
        data = minimal_static()
        data["schema_version"] = "atomix.vasp-input/0.2"

        with pytest.raises(RequestError, match="schema_version"):
            Request.from_dict(data, base_dir=base_dir)

    def test_invalid_enum_value_is_an_error(self, base_dir: Path) -> None:
        data = minimal_static()
        data["method"]["functional"] = "SCAN"

        with pytest.raises(RequestError, match="not one of"):
            Request.from_dict(data, base_dir=base_dir)

    def test_static_rejects_non_empty_type_parameters(self, base_dir: Path) -> None:
        data = minimal_static()
        data["type_parameters"] = {"max_steps": 50}

        with pytest.raises(RequestError, match="must be empty for a static"):
            Request.from_dict(data, base_dir=base_dir)

    def test_non_zero_kpoint_shift_is_rejected(self, base_dir: Path) -> None:
        data = minimal_static()
        data["kpoints"]["shift"] = [0.5, 0.5, 0.5]

        with pytest.raises(RequestError, match=r"only \[0, 0, 0\]"):
            Request.from_dict(data, base_dir=base_dir)

    def test_boolean_is_not_accepted_as_a_number(self, base_dir: Path) -> None:
        data = minimal_static()
        data["method"]["encut_ev"] = True

        with pytest.raises(RequestError, match="expected a number"):
            Request.from_dict(data, base_dir=base_dir)

    def test_system_label_rejects_newline(self, base_dir: Path) -> None:
        data = minimal_static()
        data["calculation"]["system"] = "bulk\nPt"

        with pytest.raises(RequestError, match="newline"):
            Request.from_dict(data, base_dir=base_dir)


class TestAimdBlocked:
    def test_aimd_returns_unsupported_choice(self, base_dir: Path) -> None:
        """The code and field carry the verdict, not the message text.

        A caller renders this through `diagnostic_from_request_error`, which
        reads `code` and `field`; matching prose would let those drift.
        """
        data = minimal_static()
        data["calculation"]["type"] = "aimd"

        with pytest.raises(RequestError) as excinfo:
            Request.from_dict(data, base_dir=base_dir)

        assert excinfo.value.code == "unsupported_choice"
        assert excinfo.value.field == "calculation.type"

    def test_aimd_is_a_known_type_not_an_enum_error(self, base_dir: Path) -> None:
        """AIMD stays in 0.3 scope, so it must not fail as an unknown enum."""
        data = minimal_static()
        data["calculation"]["type"] = "aimd"

        with pytest.raises(RequestError) as excinfo:
            Request.from_dict(data, base_dir=base_dir)

        assert "not one of" not in str(excinfo.value)


class TestStructurePath:
    def test_path_normalizes_relative_to_base_dir(self, base_dir: Path) -> None:
        data = minimal_static()
        data["structure"]["path"] = "./POSCAR.source"

        request = Request.from_dict(data, base_dir=base_dir)

        assert request.structure.path == "POSCAR.source"

    def test_absolute_path_is_rejected(self, base_dir: Path) -> None:
        data = minimal_static()
        data["structure"]["path"] = str(base_dir / "POSCAR.source")

        with pytest.raises(RequestError, match="must be relative"):
            Request.from_dict(data, base_dir=base_dir)

    def test_parent_traversal_is_rejected(self, base_dir: Path) -> None:
        data = minimal_static()
        data["structure"]["path"] = "../escaped/POSCAR"

        with pytest.raises(RequestError, match="outside base_dir"):
            Request.from_dict(data, base_dir=base_dir)

    def test_symlink_escaping_base_dir_is_rejected(self, tmp_path: Path) -> None:
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "POSCAR").write_text("placeholder\n", encoding="utf-8")

        inside = tmp_path / "inside"
        inside.mkdir()
        (inside / "link").symlink_to(outside / "POSCAR")

        data = minimal_static()
        data["structure"]["path"] = "link"

        with pytest.raises(RequestError, match="outside base_dir"):
            Request.from_dict(data, base_dir=inside)


class TestRoundTrip:
    def test_to_dict_round_trips_to_an_equal_request(self, base_dir: Path) -> None:
        request = Request.from_dict(minimal_static(), base_dir=base_dir)

        assert Request.from_dict(request.to_dict(), base_dir=base_dir) == request

    def test_to_dict_is_json_serializable(self, base_dir: Path) -> None:
        request = Request.from_dict(minimal_static(), base_dir=base_dir)

        recovered = json.loads(json.dumps(request.to_dict(), sort_keys=True))

        assert recovered["schema_version"] == SCHEMA_VERSION
        assert recovered["kpoints"]["mesh"] == [15, 15, 15]


class TestLoading:
    def test_load_json_request(self, base_dir: Path) -> None:
        path = base_dir / "request.json"
        path.write_text(json.dumps(minimal_static()), encoding="utf-8")

        assert load_request(path).calculation.type == "static"

    def test_load_yaml_request(self, base_dir: Path) -> None:
        yaml = pytest.importorskip("yaml")
        path = base_dir / "request.yaml"
        path.write_text(yaml.safe_dump(minimal_static()), encoding="utf-8")

        assert load_request(path).calculation.type == "static"

    def test_yaml_and_json_normalize_identically(self, base_dir: Path) -> None:
        yaml = pytest.importorskip("yaml")
        (base_dir / "r.json").write_text(json.dumps(minimal_static()), encoding="utf-8")
        (base_dir / "r.yaml").write_text(yaml.safe_dump(minimal_static()), encoding="utf-8")

        assert load_request(base_dir / "r.json") == load_request(base_dir / "r.yaml")

    def test_base_dir_defaults_to_the_request_parent(self, base_dir: Path) -> None:
        nested = base_dir / "nested"
        nested.mkdir()
        (nested / "POSCAR.source").write_text("placeholder\n", encoding="utf-8")
        path = nested / "request.json"
        path.write_text(json.dumps(minimal_static()), encoding="utf-8")

        assert load_request(path).structure.path == "POSCAR.source"

    def test_unsupported_extension_is_rejected(self, base_dir: Path) -> None:
        path = base_dir / "request.toml"
        path.write_text("", encoding="utf-8")

        with pytest.raises(RequestError, match="unsupported request format"):
            load_request(path)

    def test_empty_document_is_rejected(self, base_dir: Path) -> None:
        path = base_dir / "request.json"
        path.write_text("null", encoding="utf-8")

        with pytest.raises(RequestError, match="empty"):
            load_request(path)
