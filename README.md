<h1 align="center">
  <a href="docs/assets/atomix-logo-note.md"><img src="docs/assets/atomix-logo-on-white.png" alt="atomix" width="420"></a>
</h1>

[![CI](https://github.com/vpasumarthi/atomix/actions/workflows/ci.yml/badge.svg)](https://github.com/vpasumarthi/atomix/actions/workflows/ci.yml)

Atomistic Modeling Interface for eXploration — a toolkit for ab initio / DFT / atomistic modeling workflows. A natural-language interface is planned for `0.8.0`, on top of the validated request schema rather than in place of it.

## Installation

Atomix is currently installed from a source checkout. The segmented VASP
reader requires the scientific dependencies:

```bash
conda activate atomix
pip install -e ".[science]"
```

## Status

Early development. The supported surface is deliberately narrow: generating
validated VASP inputs, and read-only inspection of VASP calculations stored as
`seg01`, `seg02`, ... directories. Other commands and modules remain
experimental scaffolding.

### Generating VASP inputs

`atomix generate` turns a structured request into `POSCAR`, `INCAR`, `KPOINTS`,
and an `atomix-input.json` manifest, validating before it writes anything.

```bash
atomix generate --request pt-static.yaml --output calc --dry-run
atomix generate --request pt-static.yaml --output calc
```

`--dry-run` validates, renders every file in memory, and prints them with their
SHA-256 hashes without touching the filesystem. Writing runs the identical
pipeline, so the preview is exactly what lands on disk. An existing destination
is refused, including an empty directory, and there is no force option.

Every scientific choice is required. Atomix does not pick `ENCUT`, dispersion,
spin state, occupation, k-point mesh, or POTCAR label for you, because no single
value is safe across systems; only mechanical settings such as `PREC` and `ALGO`
carry defaults. Each field also has a CLI flag, and both forms render identical
bytes.

**Atomix never locates, reads, or writes a POTCAR.** It records the family and
species-to-label mapping you declared as provenance in the manifest. Supply the
POTCAR yourself, in the species order the manifest records, and confirm `ENCUT`
against its `ENMAX`.

Nothing about a valid request implies convergence. Cutoff, k-points, smearing,
and cell size remain yours to verify, and every run says so.

Worked example: [`examples/vasp_input_generation/`](examples/vasp_input_generation/).
Field reference, defaults, and what 0.3 rejects:
[`docs/generate_vasp_inputs.md`](docs/generate_vasp_inputs.md).

### Inspecting VASP calculations

```bash
atomix inspect-vasp path/to/calculation
atomix inspect-vasp path/to/calculation --json
atomix inspect-vasp path/to/calculation --diagnostics
```

The command exits nonzero when the reader finds an error-level ambiguity, such
as both `seg1` and `seg01` representing the same segment number.

### Python

```python
from atomix.calculators import VASPSegmentReader

result = VASPSegmentReader("path/to/calculation").read()

for frame in result.frames:
    print(frame.segment_number, frame.time_fs, frame.source_file)

for warning in result.warnings:
    print(warning.level, warning.code, warning.path)
```

The reader sorts segments numerically, prefers `XDATCAR` trajectories with an
`OUTCAR` fallback, removes repeated boundary frames, and retains raw `OUTCAR`
and `REPORT` records with source metadata. It never modifies calculation files.

## Development

```bash
pip install -e ".[science,dev]"
pytest tests/
ruff check .
```
