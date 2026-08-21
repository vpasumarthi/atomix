"""CLI-level tests for `atomix generate`.

These cover the contract's acceptance cases at the command boundary: that
dry-run predicts write mode exactly, that the two input forms normalize to one
request, that nothing is written when anything blocks, and that no POTCAR ever
appears. Content-level golden expectations live in `tests/test_render.py`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from ase.build import bulk
from ase.io import write as ase_write
from click.testing import CliRunner

from atomix.cli.generate import POTCAR_NOTICE
from atomix.cli.main import cli
from atomix.core.render import FILE_ORDER, MANIFEST_NAME
from atomix.core.request import SCHEMA_VERSION

STRUCTURE_NAME = "POSCAR.source"


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """A directory holding one readable four-atom Pt structure."""
    ase_write(str(tmp_path / STRUCTURE_NAME), bulk("Pt", cubic=True), format="vasp")
    return tmp_path


def static_request() -> dict[str, Any]:
    """The same static request the flag form below builds."""
    return {
        "schema_version": SCHEMA_VERSION,
        "calculation": {"type": "static", "system": "bulk-Pt"},
        "structure": {"path": STRUCTURE_NAME},
        "method": {
            "functional": "PBE",
            "encut_ev": 520,
            "dispersion": "none",
            "spin": "unpolarized",
        },
        "electronic": {"ediff_ev": 1.0e-6, "occupation": "gaussian", "sigma_ev": 0.05},
        "kpoints": {"mesh": [15, 15, 15], "centering": "gamma"},
        "potcar": {"family": "PBE_54", "labels": {"Pt": "Pt"}},
        "type_parameters": {},
    }


def write_request(workspace: Path, data: dict[str, Any], name: str = "request.json") -> Path:
    path = workspace / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def static_flags(workspace: Path) -> list[str]:
    """The flag form equivalent to `static_request()`."""
    return [
        "--structure",
        str(workspace / STRUCTURE_NAME),
        "--type",
        "static",
        "--system",
        "bulk-Pt",
        "--functional",
        "PBE",
        "--encut",
        "520",
        "--dispersion",
        "none",
        "--spin",
        "unpolarized",
        "--ediff",
        "1e-6",
        "--occupation",
        "gaussian",
        "--sigma",
        "0.05",
        "--kpoints",
        "15,15,15",
        "--centering",
        "gamma",
        "--potcar-family",
        "PBE_54",
        "--potcar-label",
        "Pt=Pt",
    ]


def tree(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


def previewed_hashes(output: str) -> dict[str, str]:
    """Pull the `--- NAME  sha256=...` markers out of a dry-run preview."""
    found = {}
    for line in output.splitlines():
        if line.startswith("--- "):
            name, _, digest = line[4:].partition("  sha256=")
            found[name.strip()] = digest.strip()
    return found


class TestDryRun:
    def test_previews_every_file_and_changes_nothing(
        self, runner: CliRunner, workspace: Path
    ) -> None:
        """D1: full preview and hashes, with an identical filesystem tree."""
        request = write_request(workspace, static_request())
        before = tree(workspace)

        result = runner.invoke(
            cli,
            [
                "generate",
                "--request",
                str(request),
                "--output",
                str(workspace / "calc"),
                "--dry-run",
            ],
        )

        assert result.exit_code == 0, result.output
        assert tree(workspace) == before
        assert not (workspace / "calc").exists()
        for name in FILE_ORDER:
            assert name in previewed_hashes(result.output)

    def test_reports_the_potcar_boundary(self, runner: CliRunner, workspace: Path) -> None:
        request = write_request(workspace, static_request())

        result = runner.invoke(
            cli,
            [
                "generate",
                "--request",
                str(request),
                "--output",
                str(workspace / "calc"),
                "--dry-run",
            ],
        )

        assert POTCAR_NOTICE in result.output

    def test_reports_standing_warnings_without_failing(
        self, runner: CliRunner, workspace: Path
    ) -> None:
        """A valid request still carries the contract's boundary warnings."""
        request = write_request(workspace, static_request())

        result = runner.invoke(
            cli,
            [
                "generate",
                "--request",
                str(request),
                "--output",
                str(workspace / "calc"),
                "--dry-run",
            ],
        )

        assert result.exit_code == 0, result.output
        assert "[warning] convergence_not_implied" in result.output
        assert "[warning] encut_unchecked (method.encut_ev)" in result.output

    def test_predicts_an_existing_destination(self, runner: CliRunner, workspace: Path) -> None:
        """Preflight runs in dry-run, so a certain write failure is not hidden."""
        request = write_request(workspace, static_request())
        (workspace / "calc").mkdir()

        result = runner.invoke(
            cli,
            [
                "generate",
                "--request",
                str(request),
                "--output",
                str(workspace / "calc"),
                "--dry-run",
            ],
        )

        assert result.exit_code == 1
        assert "[error] destination_exists (output)" in result.output
        assert tree(workspace / "calc") == []


class TestWriteMode:
    def test_written_bytes_match_the_preview(self, runner: CliRunner, workspace: Path) -> None:
        """S1: the dry-run hashes are the hashes of what actually lands."""
        request = write_request(workspace, static_request())
        output = workspace / "calc"

        preview = runner.invoke(
            cli, ["generate", "--request", str(request), "--output", str(output), "--dry-run"]
        )
        written = runner.invoke(
            cli, ["generate", "--request", str(request), "--output", str(output)]
        )

        assert preview.exit_code == 0, preview.output
        assert written.exit_code == 0, written.output
        expected = previewed_hashes(preview.output)
        for name, digest in expected.items():
            assert f"sha256={digest}" in written.output
            assert (output / name).exists()

    def test_writes_exactly_the_four_files_and_no_potcar(
        self, runner: CliRunner, workspace: Path
    ) -> None:
        """P1: POTCAR declarations reach the manifest, never the filesystem."""
        request = write_request(workspace, static_request())
        output = workspace / "calc"

        result = runner.invoke(
            cli, ["generate", "--request", str(request), "--output", str(output)]
        )

        assert result.exit_code == 0, result.output
        assert tree(output) == sorted(FILE_ORDER)
        assert POTCAR_NOTICE in result.output
        manifest = json.loads((output / MANIFEST_NAME).read_text())
        assert manifest["potcar"]["potcar_written"] is False
        assert manifest["potcar"]["declarations"] == [{"species": "Pt", "label": "Pt"}]

    def test_repeating_the_run_is_byte_identical(self, runner: CliRunner, workspace: Path) -> None:
        """S2: same request, same bytes, in a second destination."""
        request = write_request(workspace, static_request())

        first = runner.invoke(
            cli, ["generate", "--request", str(request), "--output", str(workspace / "one")]
        )
        second = runner.invoke(
            cli, ["generate", "--request", str(request), "--output", str(workspace / "two")]
        )

        assert first.exit_code == 0, first.output
        assert second.exit_code == 0, second.output
        for name in FILE_ORDER:
            assert (workspace / "one" / name).read_bytes() == (
                workspace / "two" / name
            ).read_bytes()

    def test_refuses_an_existing_empty_directory(self, runner: CliRunner, workspace: Path) -> None:
        """W1: refuse without changing a byte, with no force option."""
        request = write_request(workspace, static_request())
        output = workspace / "calc"
        output.mkdir()

        result = runner.invoke(
            cli, ["generate", "--request", str(request), "--output", str(output)]
        )

        assert result.exit_code == 1
        assert "[error] destination_exists (output)" in result.output
        assert tree(output) == []

    def test_relaxation_defaults_reach_incar(self, runner: CliRunner, workspace: Path) -> None:
        """R1: fixed-cell relaxation defaults, unspecified on the command line."""
        data = static_request()
        data["calculation"]["type"] = "relax"
        request = write_request(workspace, data)
        output = workspace / "calc"

        result = runner.invoke(
            cli, ["generate", "--request", str(request), "--output", str(output)]
        )

        assert result.exit_code == 0, result.output
        incar = (output / "INCAR").read_text()
        assert "IBRION = 2" in incar
        assert "NSW = 100" in incar
        assert "EDIFFG = -0.02" in incar
        assert "ISIF = 2" in incar


class TestInputFormsAgree:
    def test_flags_and_request_render_identical_bytes(
        self, runner: CliRunner, workspace: Path
    ) -> None:
        """Both forms normalize to one request, so neither can drift."""
        request = write_request(workspace, static_request())

        from_request = runner.invoke(
            cli, ["generate", "--request", str(request), "--output", str(workspace / "one")]
        )
        from_flags = runner.invoke(
            cli, ["generate", *static_flags(workspace), "--output", str(workspace / "two")]
        )

        assert from_request.exit_code == 0, from_request.output
        assert from_flags.exit_code == 0, from_flags.output
        for name in FILE_ORDER:
            assert (workspace / "one" / name).read_bytes() == (
                workspace / "two" / name
            ).read_bytes()

    def test_flag_form_records_a_relative_structure_path(
        self, runner: CliRunner, workspace: Path
    ) -> None:
        """An absolute --structure still yields a portable manifest path."""
        output = workspace / "calc"

        result = runner.invoke(cli, ["generate", *static_flags(workspace), "--output", str(output)])

        assert result.exit_code == 0, result.output
        manifest = json.loads((output / MANIFEST_NAME).read_text())
        assert manifest["normalized_request"]["structure"]["path"] == STRUCTURE_NAME

    def test_supplying_both_forms_fails_before_reading_anything(
        self, runner: CliRunner, workspace: Path
    ) -> None:
        """The request path does not even exist, so nothing was read."""
        result = runner.invoke(
            cli,
            [
                "generate",
                "--request",
                str(workspace / "absent.yaml"),
                *static_flags(workspace),
                "--output",
                str(workspace / "calc"),
                "--dry-run",
            ],
        )

        assert result.exit_code == 1
        assert "[error] conflicting_options" in result.output
        assert not (workspace / "calc").exists()

    def test_supplying_neither_form_is_an_error(self, runner: CliRunner, workspace: Path) -> None:
        result = runner.invoke(cli, ["generate", "--output", str(workspace / "calc")])

        assert result.exit_code == 1
        assert "[error] missing_option" in result.output

    def test_output_is_required(self, runner: CliRunner, workspace: Path) -> None:
        """A default of '.' would always exist, so it would always fail."""
        request = write_request(workspace, static_request())

        result = runner.invoke(cli, ["generate", "--request", str(request), "--dry-run"])

        assert result.exit_code == 2
        assert "--output" in result.output


class TestBlockedRequests:
    @pytest.mark.parametrize("mode", [["--dry-run"], []])
    def test_same_diagnostic_in_both_modes(
        self, runner: CliRunner, workspace: Path, mode: list[str]
    ) -> None:
        """D2: one invalid request, one diagnostic, no partial files."""
        data = static_request()
        data["method"]["functional"] = "LDA"
        request = write_request(workspace, data)

        result = runner.invoke(
            cli,
            ["generate", "--request", str(request), "--output", str(workspace / "calc"), *mode],
        )

        assert result.exit_code == 1
        assert "[error] unknown_enum (method.functional)" in result.output
        assert not (workspace / "calc").exists()

    def test_aimd_is_unsupported_not_malformed(self, runner: CliRunner, workspace: Path) -> None:
        """V2: AIMD stays in 0.3 scope, blocked on its parameter mapping."""
        data = static_request()
        data["calculation"]["type"] = "aimd"
        request = write_request(workspace, data)

        result = runner.invoke(
            cli,
            [
                "generate",
                "--request",
                str(request),
                "--output",
                str(workspace / "calc"),
                "--dry-run",
            ],
        )

        assert result.exit_code == 1
        assert "[error] unsupported_choice (calculation.type)" in result.output
        assert not (workspace / "calc").exists()

    def test_incar_overrides_is_rejected(self, runner: CliRunner, workspace: Path) -> None:
        """V1: there is no escape hatch, and no silent ignore."""
        data = static_request()
        data["incar_overrides"] = {"NEDOS": 3000}
        request = write_request(workspace, data)

        result = runner.invoke(
            cli,
            [
                "generate",
                "--request",
                str(request),
                "--output",
                str(workspace / "calc"),
                "--dry-run",
            ],
        )

        assert result.exit_code == 1
        assert "[error] unknown_field" in result.output

    def test_tetrahedron_is_rejected_for_relaxation(
        self, runner: CliRunner, workspace: Path
    ) -> None:
        """V2: tetrahedron is static-only."""
        data = static_request()
        data["calculation"]["type"] = "relax"
        data["electronic"]["occupation"] = "tetrahedron"
        data["electronic"]["sigma_ev"] = None
        request = write_request(workspace, data)

        result = runner.invoke(
            cli,
            [
                "generate",
                "--request",
                str(request),
                "--output",
                str(workspace / "calc"),
                "--dry-run",
            ],
        )

        assert result.exit_code == 1
        assert "[error]" in result.output
        assert not (workspace / "calc").exists()

    def test_missing_structure_is_reported_as_a_diagnostic(
        self, runner: CliRunner, workspace: Path
    ) -> None:
        data = static_request()
        data["structure"]["path"] = "absent.vasp"
        request = write_request(workspace, data)

        result = runner.invoke(
            cli,
            [
                "generate",
                "--request",
                str(request),
                "--output",
                str(workspace / "calc"),
                "--dry-run",
            ],
        )

        assert result.exit_code == 1
        assert "[error] unreadable_structure (structure.path)" in result.output

    def test_missing_request_file_is_reported_as_a_diagnostic(
        self, runner: CliRunner, workspace: Path
    ) -> None:
        result = runner.invoke(
            cli,
            [
                "generate",
                "--request",
                str(workspace / "absent.json"),
                "--output",
                str(workspace / "calc"),
                "--dry-run",
            ],
        )

        assert result.exit_code == 1
        assert "[error] unreadable_request" in result.output


class TestFlagsDeferToTheSchema:
    def test_unknown_enum_comes_from_the_schema_not_click(
        self, runner: CliRunner, workspace: Path
    ) -> None:
        """Click must not enum-check, or the canonical code and field are lost."""
        flags = static_flags(workspace)
        flags[flags.index("gaussian")] = "gauss"

        result = runner.invoke(cli, ["generate", *flags, "--output", str(workspace / "calc")])

        assert result.exit_code == 1
        assert "[error] unknown_enum (electronic.occupation)" in result.output

    def test_aimd_reaches_the_schema_from_the_flag_form(
        self, runner: CliRunner, workspace: Path
    ) -> None:
        flags = static_flags(workspace)
        flags[flags.index("static")] = "aimd"

        result = runner.invoke(cli, ["generate", *flags, "--output", str(workspace / "calc")])

        assert result.exit_code == 1
        assert "[error] unsupported_choice (calculation.type)" in result.output

    def test_a_missing_science_flag_is_reported_by_the_schema(
        self, runner: CliRunner, workspace: Path
    ) -> None:
        """No silent default: an omitted ENCUT is a missing field, not 400 eV."""
        flags = static_flags(workspace)
        index = flags.index("--encut")
        del flags[index : index + 2]

        result = runner.invoke(cli, ["generate", *flags, "--output", str(workspace / "calc")])

        assert result.exit_code == 1
        assert "[error] missing_field (method.encut_ev)" in result.output

    def test_a_non_integer_mesh_entry_is_reported_by_the_schema(
        self, runner: CliRunner, workspace: Path
    ) -> None:
        flags = static_flags(workspace)
        flags[flags.index("15,15,15")] = "15,15,x"

        result = runner.invoke(cli, ["generate", *flags, "--output", str(workspace / "calc")])

        assert result.exit_code == 1
        assert "kpoints.mesh[2]" in result.output

    def test_relax_flags_on_a_static_request_are_rejected(
        self, runner: CliRunner, workspace: Path
    ) -> None:
        result = runner.invoke(
            cli,
            [
                "generate",
                *static_flags(workspace),
                "--max-steps",
                "5",
                "--output",
                str(workspace / "calc"),
            ],
        )

        assert result.exit_code == 1
        assert "type_parameters" in result.output

    def test_structure_flag_is_required_for_the_flag_form(
        self, runner: CliRunner, workspace: Path
    ) -> None:
        flags = static_flags(workspace)
        del flags[0:2]

        result = runner.invoke(cli, ["generate", *flags, "--output", str(workspace / "calc")])

        assert result.exit_code == 1
        assert "[error] missing_option (structure.path)" in result.output

    def test_malformed_potcar_label_is_a_flag_error(
        self, runner: CliRunner, workspace: Path
    ) -> None:
        """The SPECIES=LABEL form is CLI syntax the schema cannot know about."""
        flags = static_flags(workspace)
        flags[flags.index("Pt=Pt")] = "Pt"

        result = runner.invoke(cli, ["generate", *flags, "--output", str(workspace / "calc")])

        assert result.exit_code == 1
        assert "[error] malformed_option (potcar.labels)" in result.output

    def test_duplicate_potcar_label_is_rejected(self, runner: CliRunner, workspace: Path) -> None:
        result = runner.invoke(
            cli,
            [
                "generate",
                *static_flags(workspace),
                "--potcar-label",
                "Pt=Pt_pv",
                "--output",
                str(workspace / "calc"),
            ],
        )

        assert result.exit_code == 1
        assert "[error] malformed_option (potcar.labels.Pt)" in result.output


class TestSingleWriter:
    """0.3 writes calculation inputs only through the renderer."""

    def test_restart_refuses_without_touching_the_directory(
        self, runner: CliRunner, tmp_path: Path
    ) -> None:
        """It used to overwrite POSCAR from CONTCAR and rewrite INCAR in place."""
        calc = tmp_path / "calc"
        calc.mkdir()
        (calc / "CONTCAR").write_text("contcar contents\n", encoding="utf-8")
        (calc / "INCAR").write_text("ENCUT = 400\n", encoding="utf-8")
        (calc / "WAVECAR").write_text("wavecar\n", encoding="utf-8")
        before = {p.name: p.read_bytes() for p in calc.iterdir()}

        result = runner.invoke(cli, ["restart", str(calc)])

        assert result.exit_code == 1
        assert "0.4.0" in result.output
        assert {p.name: p.read_bytes() for p in calc.iterdir()} == before
        assert not (calc / "POSCAR").exists()

    def test_restart_refuses_before_any_filesystem_access(
        self, runner: CliRunner, tmp_path: Path
    ) -> None:
        """A missing directory gets the deferral message, not a path error."""
        result = runner.invoke(cli, ["restart", str(tmp_path / "absent")])

        assert result.exit_code == 1
        assert "deferred to 0.4.0" in result.output

    def test_setup_restart_raises_and_writes_nothing(self, tmp_path: Path) -> None:
        """The method itself is retired, not only its CLI caller."""
        from atomix.calculators.vasp import VASPCalculator

        (tmp_path / "CONTCAR").write_text("contcar contents\n", encoding="utf-8")

        with pytest.raises(NotImplementedError, match="0.4.0"):
            VASPCalculator(tmp_path).setup_restart()

        assert sorted(p.name for p in tmp_path.iterdir()) == ["CONTCAR"]


class TestSupportSurface:
    """`atomix info` is the advertised support surface, so it must stay true."""

    def test_info_lists_generate_as_supported(self, runner: CliRunner) -> None:
        result = runner.invoke(cli, ["info"])

        assert result.exit_code == 0
        assert "generate" in result.output
        assert "inspect-vasp" in result.output

    def test_info_states_the_potcar_boundary(self, runner: CliRunner) -> None:
        result = runner.invoke(cli, ["info"])

        assert "POTCAR" in result.output


class TestShippedExample:
    """The end-to-end example must keep working as its README documents it."""

    def test_example_request_renders_the_documented_hashes(
        self, runner: CliRunner, tmp_path: Path
    ) -> None:
        """Guards the hashes published in the example README.

        POSCAR, INCAR, and KPOINTS are pure content, so they do not move
        between versions. The manifest hash is deliberately not asserted: it
        records Atomix, Python, and ASE versions as provenance.
        """
        example = Path(__file__).resolve().parents[1] / "examples" / "vasp_input_generation"
        result = runner.invoke(
            cli,
            [
                "generate",
                "--request",
                str(example / "pt-static.yaml"),
                "--output",
                str(tmp_path / "calc"),
                "--dry-run",
            ],
        )

        assert result.exit_code == 0, result.output
        hashes = previewed_hashes(result.output)
        assert hashes["POSCAR"] == (
            "0290e004eda241f29f3eaeb6afa167e7bbf5928bcd5e3b1c4962b5ba13e12b4c"
        )
        assert hashes["INCAR"] == (
            "4e3982f91b1c4fd203b4f359c1f053d1081666203399524e6a47237de60fb9e4"
        )
        assert hashes["KPOINTS"] == (
            "508e44986168666469f977d114f7e8e31cc23eb0f69d558ad66d41e465b498e6"
        )

    def test_example_relax_request_renders_the_documented_incar_tail(
        self, runner: CliRunner, tmp_path: Path
    ) -> None:
        example = Path(__file__).resolve().parents[1] / "examples" / "vasp_input_generation"
        output = tmp_path / "calc"

        result = runner.invoke(
            cli,
            ["generate", "--request", str(example / "pt-relax.yaml"), "--output", str(output)],
        )

        assert result.exit_code == 0, result.output
        incar = (output / "INCAR").read_text()
        assert incar.endswith("IBRION = 2\nNSW = 100\nEDIFFG = -0.02\nISIF = 2\n")


class TestNoModelInvolved:
    def test_generate_never_imports_the_llm_generator(
        self, runner: CliRunner, workspace: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """0.3 exposes no natural-language path; it returns at 0.8."""
        import atomix.ai.generator

        def explode(*args: Any, **kwargs: Any) -> None:
            raise AssertionError("generate must not construct an NLGenerator")

        monkeypatch.setattr(atomix.ai.generator.NLGenerator, "__init__", explode)
        request = write_request(workspace, static_request())

        result = runner.invoke(
            cli, ["generate", "--request", str(request), "--output", str(workspace / "calc")]
        )

        assert result.exit_code == 0, result.output

    def test_no_product_module_reaches_the_ai_package(self) -> None:
        """A docstring cannot keep the path unwired; this can.

        0.3 exposes no natural-language path, so nothing shipping as product
        code may reach `atomix.ai`. Re-exposing it has to be a deliberate edit
        to this test rather than an import nobody noticed.
        """
        import atomix

        package = Path(atomix.__file__).parent
        ai = package / "ai"
        offenders = [
            str(path.relative_to(package))
            for path in sorted(package.rglob("*.py"))
            if not path.is_relative_to(ai) and "atomix.ai" in path.read_text(encoding="utf-8")
        ]

        assert offenders == []
