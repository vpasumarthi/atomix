"""Tests for write preflight and atomic writing."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest
from ase import Atoms

from atomix.core.diagnostics import has_errors
from atomix.core.render import FILE_ORDER, MANIFEST_NAME, RenderedPlan, render
from atomix.core.request import Request
from atomix.core.write import WriteError, preflight, write_plan
from tests.test_request import minimal_static

SOURCE_BYTES = b"placeholder structure bytes\n"


@pytest.fixture
def base_dir(tmp_path: Path) -> Path:
    (tmp_path / "POSCAR.source").write_text("placeholder\n", encoding="utf-8")
    return tmp_path


@pytest.fixture
def pt_atoms() -> Atoms:
    return Atoms("Pt2", positions=[(0, 0, 0), (1.4, 1.4, 1.4)], cell=[2.8, 2.8, 2.8], pbc=True)


@pytest.fixture
def plan(base_dir: Path, pt_atoms: Atoms) -> RenderedPlan:
    request = Request.from_dict(minimal_static(), base_dir=base_dir)
    return render(request, pt_atoms, source_bytes=SOURCE_BYTES)


def codes(diagnostics: list[Any]) -> set[str]:
    return {d.code for d in diagnostics}


class TestPreflight:
    def test_absent_destination_is_clean(self, tmp_path: Path) -> None:
        assert preflight(tmp_path / "calc") == []

    def test_existing_directory_is_refused(self, tmp_path: Path) -> None:
        target = tmp_path / "calc"
        target.mkdir()

        assert "destination_exists" in codes(preflight(target))

    def test_existing_empty_directory_is_refused(self, tmp_path: Path) -> None:
        """The contract refuses an existing destination even when it is empty."""
        target = tmp_path / "calc"
        target.mkdir()

        assert not any(target.iterdir())
        assert "destination_exists" in codes(preflight(target))

    def test_existing_file_is_refused(self, tmp_path: Path) -> None:
        target = tmp_path / "calc"
        target.write_text("occupied\n", encoding="utf-8")

        assert "destination_exists" in codes(preflight(target))

    def test_broken_symlink_is_refused(self, tmp_path: Path) -> None:
        target = tmp_path / "calc"
        target.symlink_to(tmp_path / "nowhere")

        assert "destination_exists" in codes(preflight(target))

    def test_missing_parent_is_refused(self, tmp_path: Path) -> None:
        assert "missing_parent_directory" in codes(preflight(tmp_path / "absent" / "calc"))

    def test_parent_that_is_a_file_is_refused(self, tmp_path: Path) -> None:
        parent = tmp_path / "afile"
        parent.write_text("x\n", encoding="utf-8")

        assert "parent_not_a_directory" in codes(preflight(parent / "calc"))

    def test_preflight_creates_nothing(self, tmp_path: Path) -> None:
        before = sorted(p.name for p in tmp_path.iterdir())

        preflight(tmp_path / "calc")

        assert sorted(p.name for p in tmp_path.iterdir()) == before


class TestWrite:
    def test_writes_every_file(self, tmp_path: Path, plan: RenderedPlan) -> None:
        target = write_plan(plan, tmp_path / "calc")

        assert sorted(p.name for p in target.iterdir()) == sorted(FILE_ORDER)

    def test_written_bytes_match_the_preview(self, tmp_path: Path, plan: RenderedPlan) -> None:
        target = write_plan(plan, tmp_path / "calc")

        for name in FILE_ORDER:
            assert (target / name).read_text(encoding="utf-8") == plan.files[name]

    def test_written_hashes_match_the_manifest(self, tmp_path: Path, plan: RenderedPlan) -> None:
        target = write_plan(plan, tmp_path / "calc")

        for name in ("POSCAR", "INCAR", "KPOINTS"):
            digest = hashlib.sha256((target / name).read_bytes()).hexdigest()
            assert digest == plan.sha256(name)

        manifest_digest = hashlib.sha256((target / MANIFEST_NAME).read_bytes()).hexdigest()
        assert manifest_digest == plan.manifest_sha256

    def test_files_use_unix_newlines(self, tmp_path: Path, plan: RenderedPlan) -> None:
        target = write_plan(plan, tmp_path / "calc")

        for name in FILE_ORDER:
            assert b"\r\n" not in (target / name).read_bytes()

    def test_no_staging_directory_is_left_behind(self, tmp_path: Path, plan: RenderedPlan) -> None:
        write_plan(plan, tmp_path / "calc")

        assert sorted(p.name for p in tmp_path.iterdir()) == ["POSCAR.source", "calc"]

    def test_destination_is_not_group_or_world_private(
        self, tmp_path: Path, plan: RenderedPlan
    ) -> None:
        """mkdtemp is 0700; the renamed directory must not inherit that."""
        target = write_plan(plan, tmp_path / "calc")

        assert target.stat().st_mode & 0o070


class TestRefusal:
    def test_existing_destination_raises(self, tmp_path: Path, plan: RenderedPlan) -> None:
        target = tmp_path / "calc"
        target.mkdir()

        with pytest.raises(WriteError) as excinfo:
            write_plan(plan, target)

        assert excinfo.value.code == "destination_exists"

    def test_existing_destination_is_left_untouched(
        self, tmp_path: Path, plan: RenderedPlan
    ) -> None:
        target = tmp_path / "calc"
        target.mkdir()
        (target / "prior.txt").write_text("keep me\n", encoding="utf-8")

        with pytest.raises(WriteError):
            write_plan(plan, target)

        assert [p.name for p in target.iterdir()] == ["prior.txt"]
        assert (target / "prior.txt").read_text(encoding="utf-8") == "keep me\n"

    def test_missing_parent_raises(self, tmp_path: Path, plan: RenderedPlan) -> None:
        with pytest.raises(WriteError) as excinfo:
            write_plan(plan, tmp_path / "absent" / "calc")

        assert excinfo.value.code == "missing_parent_directory"

    def test_there_is_no_force_option(self) -> None:
        """0.3 has no overwrite path; assert the signature offers none."""
        import inspect

        parameters = set(inspect.signature(write_plan).parameters)

        assert parameters == {"plan", "destination"}


class TestFailureLeavesNothing:
    def test_verification_failure_leaves_destination_absent(
        self, tmp_path: Path, plan: RenderedPlan
    ) -> None:
        corrupted = RenderedPlan(files=dict(plan.files), manifest_sha256="0" * 64)
        target = tmp_path / "calc"

        with pytest.raises(WriteError) as excinfo:
            write_plan(corrupted, target)

        assert excinfo.value.code == "write_verification_failed"
        assert not target.exists()

    def test_verification_failure_removes_staging(self, tmp_path: Path, plan: RenderedPlan) -> None:
        corrupted = RenderedPlan(files=dict(plan.files), manifest_sha256="0" * 64)

        with pytest.raises(WriteError):
            write_plan(corrupted, tmp_path / "calc")

        assert sorted(p.name for p in tmp_path.iterdir()) == ["POSCAR.source"]

    def test_failure_mid_write_leaves_nothing(
        self, tmp_path: Path, plan: RenderedPlan, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import atomix.core.write as write_module

        def explode(*args: Any, **kwargs: Any) -> None:
            raise OSError("disk full")

        monkeypatch.setattr(write_module, "_verify", explode)
        target = tmp_path / "calc"

        with pytest.raises(OSError, match="disk full"):
            write_plan(plan, target)

        assert not target.exists()
        assert sorted(p.name for p in tmp_path.iterdir()) == ["POSCAR.source"]


class TestDryRunParity:
    def test_write_does_not_rerender(self, tmp_path: Path, plan: RenderedPlan) -> None:
        """Write mode consumes the plan dry-run previewed, byte for byte."""
        previewed = dict(plan.files)

        target = write_plan(plan, tmp_path / "calc")

        for name in FILE_ORDER:
            assert (target / name).read_text(encoding="utf-8") == previewed[name]

    def test_preflight_agrees_with_write(self, tmp_path: Path, plan: RenderedPlan) -> None:
        target = tmp_path / "calc"

        assert not has_errors(preflight(target))
        write_plan(plan, target)
        assert has_errors(preflight(target))
