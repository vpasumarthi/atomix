---
summary: "Review contract for Atomix 0.3 deterministic, validated VASP input generation without execution or POTCAR automation"
read_when:
  - "implementing or reviewing Atomix 0.3 VASP input generation"
  - "changing VASP defaults, validation, dry-run, or file-writing behavior"
  - "adding static, relaxation, or AIMD generation tests"
---

# VASP input contract for Atomix 0.3

**Status:** routing approved 2026-08-20; static and relaxation generation implemented and wired to `atomix generate` 2026-08-21; AIMD mapping still blocked  
**Release outcome:** generate inspectable VASP inputs for a bounded set of calculation types, without finding POTCARs or running/submitting VASP.

This document uses **must** for an acceptance requirement and **proposed** for a choice Vish has not approved. It separates the repository's measured behavior from the intended 0.3 behavior so documentation does not present scaffolding as a working contract.

## Approved routing (2026-08-20)

These were previously open. They are now decided and are **must** requirements.

1. **`atomix generate` is the canonical deterministic structured-generation entry point.** It replaces the experimental LLM-first behavior of the same name. **No `generate-vasp` command is added.** `ROADMAP.md` already named `atomix generate --dry-run` as the 0.3 acceptance criterion, so this confirms an existing roadmap decision rather than making a new one. A code-suffixed verb is rejected because the target code belongs in the request schema, not in the command name.
2. **The versioned request schema is the single source of truth for calculation parameters.** Every generation path must normalize to it before validation, and no component may carry a parallel parameter model.
3. **The renderer is the only component that writes input files.** No other code path may write `POSCAR`, `INCAR`, `KPOINTS`, or `atomix-input.json`.
4. **`setup()` is retired as an independent writing path.** The calculation class hierarchy is kept, because 0.4 needs calculation objects for execution, status, and restart state. What is removed is `setup()`'s authority to render and write. Classes move toward request-producing methods such as `to_request()`.
5. **The LLM path stays unexposed in 0.3.** `atomix/ai/` remains in-tree but is wired to no CLI command. Natural language returns at 0.8.0 only as a producer of a validated request that a human can inspect, never as a writer of input files.

One decision still blocks its affected surface:

**AIMD mapping.** Vish must choose the supported VASP version range, the first supported ensemble, the thermostat convention, and the exact `MDALGO`/`SMASS` mapping. **AIMD input generation remains in 0.3 scope**; only its schema, parameter mapping, and acceptance fixture are blocked until those choices are approved and written into this contract. AIMD execution and restart behavior belong to 0.4.

Static and relaxation schema design may be reviewed and implemented independently of the AIMD blocker.

## What exists now

**Superseded 2026-08-21.** The audit below was measured before implementation.
These bullets no longer hold: `atomix generate` is now the deterministic
structured command described by this contract, not an LLM-first prompt command;
nothing in `atomix/cli/` imports `atomix/ai/`; and input-generation coverage now
includes golden content fixtures, schema rejection tests, dry-run/write
equivalence, collision, and partial-write tests. The bullets about
`VASPCalculator.write_inputs()`, unchecked `calc_type`, the minimal type
defaults, automatic k-points, and `setup()`'s impure `pop` still hold: they
describe the file-mode calculation classes, which Stage 7 retires as a writing
path. AIMD fixtures remain absent because the mapping is still blocked.

Measured from `atomix/calculators/vasp.py`, `atomix/core/calculation.py`, `atomix/cli/main.py`, `atomix/ai/generator.py`, and their tests:

- The only documented supported command is read-only `inspect-vasp`. `generate` and the file-mode calculation classes are experimental scaffolding.
- `atomix generate PROMPT --dry-run` optionally reads the supplied structure, then prints the provider and output path. It does not call the LLM, resolve a request, render inputs, validate them, or preview intended file contents.
- A non-dry run calls an LLM. The response parser requires only `incar`; it supplies defaults for omitted sections and performs no scientific or cross-field validation before writing.
- `VASPCalculator.write_inputs()` creates the destination and writes `POSCAR`, `INCAR`, and `KPOINTS` sequentially. It can leave partial output and replace same-named files. It does not produce a manifest or scheduler script.
- `calc_type` is an unchecked string. An unknown value produces no calculation-type defaults rather than an error.
- Existing type defaults are minimal: static (`NSW=0`, `IBRION=-1`, `EDIFF=1e-5`), relax (`IBRION=2`, `NSW=100`, `EDIFF=1e-5`, `EDIFFG=-0.02`, `ISIF=2`), and `aimd_nvt` (`IBRION=0`, `NSW=1000`, `POTIM=1.0`, `SMASS=0`, `EDIFF=1e-5`).
- Automatic k-points use the current reciprocal-length estimator with density `40.0` and choose Gamma centering when any grid dimension is odd or one.
- LLM output contains a `potcar` section, but the CLI ignores it. Atomix does not locate, read, assemble, copy, hash, or write a `POTCAR`.
- Static and relaxation `setup()` remove `kpoints` from the calculation's parameter dictionary with `pop`, so repeated setup is not currently pure.
- Input-generation coverage checks that a static setup creates files. There are no static/relax/AIMD golden-content fixtures, schema rejection tests, dry-run/write equivalence tests, collision tests, or partial-write tests.

These points are current behavior, not promises to preserve. API churn is explicitly allowed in the `0.x` series.

## Scope of the 0.3 contract

Supported:

- one structure already present in a local ASE-readable file;
- `static` and fixed-cell ionic `relax`;
- PBE input generation;
- deterministic `POSCAR`, `INCAR`, `KPOINTS`, and `atomix-input.json` rendering;
- validation and preview before any write.

In 0.3 scope but blocked pending Vish's decision: AIMD input generation (see the AIMD section; AIMD execution and restart belong to 0.4). Unsupported requests must fail before writing. For 0.3 this includes structure generation, NEB, frequencies, hybrids, DFT+U, spin-orbit coupling, noncollinear magnetism, charged-cell setup, variable-cell relaxation, NPT, scheduler-script generation, VASP execution, submission, monitoring, restart, and automatic error repair. Scheduler rendering is deferred to 0.4 with job management. Existing experimental commands outside this contract remain experimental.

**Resolved 2026-08-21.** That last sentence and approved routing #3 pulled
against each other for one command. `atomix restart` overwrote `POSCAR` from
`CONTCAR` and rewrote `INCAR` in place through `VASPCalculator.setup_restart()`,
with no dry run, no preview, and no overwrite guard: an existing experimental
command that was also a second writer of the files #3 reserves to the renderer.
Routing #3 wins. Both the command and `setup_restart()` now raise without
reading or writing anything, and restart moves to the 0.4 execution and
continuation scope. The grandfather clause therefore covers only experimental
commands that do **not** write `POSCAR`, `INCAR`, `KPOINTS`, or
`atomix-input.json`. `atomix submit` still qualifies: it writes a scheduler
script and never touches a calculation input file. `FrequencyCalculation.setup()`
remains the one sanctioned exception, explicitly left untouched and unexposed by
the Python API section below.

## Request schema

The canonical boundary is structured data, not natural language. Natural-language mapping belongs to 0.8 and must later produce this same schema before it can reach a writer.

Proposed serialized form:

```yaml
schema_version: atomix.vasp-input/0.3
calculation:
  type: static                 # static | relax; aimd is decision-blocked
  system: bulk-Pt              # optional label, no newline
structure:
  path: ./POSCAR.source
method:
  functional: PBE              # the only 0.3 value
  encut_ev: 520                # required; never inferred from POTCAR
  dispersion: none             # required: none | d3-zero | d3-bj
  spin: unpolarized            # required: unpolarized | collinear
  initial_magmoms: null        # required per atom when spin=collinear
electronic:
  ediff_ev: 1.0e-6             # default
  occupation: gaussian         # required: gaussian | fermi | methfessel-paxton | tetrahedron
                               # tetrahedron is static-only
  sigma_ev: 0.05               # required for the smearing schemes; must be null for tetrahedron
kpoints:
  mesh: [15, 15, 15]           # required; explicit meshes only in 0.3
  centering: gamma             # gamma | monkhorst-pack
  shift: [0, 0, 0]             # only [0,0,0] in 0.3
potcar:
  family: PBE_54               # PBE_52 | PBE_54; provenance only
  labels: {Pt: Pt}             # exact coverage of structure species
type_parameters: {}            # discriminated by calculation.type; see below
```

`structure.path` must be relative and must resolve within a defined `base_dir`; `..` or a symlink must not escape that directory. For a YAML request, `base_dir` is the resolved parent of the request file. A future in-memory Python entry point must require an explicit resolved `base_dir` argument even when the supplied path does not contain `..`. The normalized manifest path is the POSIX path relative to `base_dir`, never an absolute host path. The in-memory/Python request must otherwise normalize to the same fields and values as YAML. Extra fields, including `incar_overrides` and `scheduler`, are errors; silent ignore is forbidden.

`potcar.family` permits exactly `PBE_52` or `PBE_54`. Each label is metadata, not a path, and must match `^[A-Z][a-z]?(?:_[A-Za-z0-9]+)?$`: an element symbol followed by at most one alphanumeric variant suffix such as `Pt`, `Ti_pv`, or `W_sv`. The label's leading element symbol must equal its species key. Whitespace, `/`, `\\`, `.`, `:` and multiple suffix separators are invalid. Label keys must exactly cover the structure's unique species. The manifest stores POTCAR declarations as a list in POSCAR species order rather than relying on mapping-key order.

### Static

`type_parameters` must be empty. Atomix renders:

```yaml
IBRION: -1
NSW: 0
```

### Fixed-cell ionic relaxation

```yaml
type_parameters:
  max_steps: 100               # default, positive integer
  force_tolerance_ev_per_a: 0.02 # default, positive; renders EDIFFG=-0.02
  optimizer: conjugate-gradient  # only 0.3 value; renders IBRION=2
  cell: fixed                  # only 0.3 value; renders ISIF=2
```

`FixAtoms` is the only supported ASE constraint in 0.3. It must be preserved exactly as selective-dynamics flags in the rendered POSCAR and recorded in the manifest. Every other constraint type is a validation error. Atomix must never drop constraints silently. Creation of layer constraints from prose is outside 0.3.

### AIMD — in 0.3 scope, parameter mapping blocked

AIMD input generation is a 0.3 deliverable and is not deferred to a later release. What is blocked is the schema detail below: the ensemble set, thermostat convention, supported VASP version range, and exact parameter mapping. The following is only the candidate shape discussed so far. It must not be accepted by the validator or implemented until Vish approves the AIMD blocker above:

```yaml
type_parameters:
  ensemble: nvt
  thermostat: nose-hoover
  steps: 1000                  # required, positive integer
  timestep_fs: 1.0             # required, positive
  temperature_start_k: 300.0   # required, >0
  temperature_end_k: 300.0     # default = start, >0
  thermostat_period_steps: 40  # proposed; requires VASP-version review
```

After approval, this contract must be revised with the exact `IBRION`, `NSW`, `POTIM`, `TEBEG`, `TEEND`, `ISYM`, `MDALGO`, and `SMASS` mapping plus a reviewed golden fixture. Until then, `calculation.type: aimd` returns `unsupported_choice`; current scaffolding defaults are not a substitute.

## Defaults and required scientific choices

Defaults are limited to mechanics that do not infer the material's physics:

| Field | Proposed default | Reason/boundary |
|---|---:|---|
| `PREC` | `Accurate` | Reproducible conservative precision setting. |
| `EDIFF` | `1e-6 eV` | Tighter than current scaffolding; still requires study-specific convergence. |
| `ALGO` | `Normal` | Conservative general starting algorithm. |
| `LREAL` | `.FALSE.` | Avoids an automatic real-space approximation in generated baselines. |
| `LWAVE`, `LCHARG` | `.FALSE.` | Avoids large restart files in a generation-only baseline. |
| relax max steps / force tolerance | `100` / `0.02 eV/A` | Starting limits, reported as unconverged assumptions. |

Atomix must not silently choose `ENCUT`, dispersion, spin state, occupation method, k-point mesh, or POTCAR label. They are required because no single value is scientifically safe for all systems. If AIMD is later approved, timestep, temperature, and steps must also be required. A generated manifest must state that cutoff, k-points, smearing, cell size, and any later AIMD timestep remain the user's convergence/stability responsibility.

There is no arbitrary `incar_overrides` escape hatch in 0.3. Every emitted tag must come from a typed field or a fixed default in this contract. Unknown tags and an `incar_overrides` field are errors. Additional tags require a schema revision with an explicit type, calculation-type rules, and tests.

Typed values map deterministically: PBE to `GGA=PE`; `none`/`d3-zero`/`d3-bj` dispersion to no `IVDW`/`IVDW=11`/`IVDW=12`; unpolarized/collinear spin to `ISPIN=1`/`ISPIN=2` plus `MAGMOM`; and gaussian/fermi/methfessel-paxton/tetrahedron occupation to `ISMEAR=0/-1/1/-5`. `SIGMA` is rendered for the three smearing schemes and omitted for tetrahedron. `methfessel-paxton` renders `ISMEAR=1`, that is Methfessel-Paxton order 1. If a higher MP order is ever needed it must be added as an explicit scientific field, never by adding order-suffixed enum values such as `mp2`. Tetrahedron is permitted only for `static`; it is an error for `relax` and for any later AIMD schema. These mappings are serialization rules, not claims that the selected method is converged or appropriate.

When spin is `unpolarized`, `initial_magmoms` must be null. When spin is `collinear`, it must contain one finite number per atom.

The **smearing schemes** are `gaussian`, `fermi`, and `methfessel-paxton`. For all three, `sigma_ev` must be present, finite, and positive. For `tetrahedron`, `sigma_ev` must be null; it is an error to supply it, never silently ignored. This is the single definition of the smearing set, and the validation section below uses exactly these names.

## Validation and diagnostics

Schema validation is pure: it receives a normalized request and structure, returns a rendered plan plus diagnostics, and does not inspect the output destination, create directories, write files, call a model, inspect POTCARs, or invoke a scheduler. A separate read-only write preflight receives the rendered plan and destination and reports collisions or path errors using the same diagnostic structure.

Each diagnostic has deterministic fields:

```json
{"level":"error","code":"unknown_calculation_type","field":"calculation.type","message":"..."}
```

Errors block preview-as-valid and all writes. Warnings are displayed in dry-run and copied unchanged to the manifest. Diagnostic ordering is `(level: error before warning, field, code)`.

Required errors:

- malformed/unknown schema version, missing/extra field, wrong scalar type, non-finite number, or unknown enum;
- missing/unreadable structure; zero atoms; non-finite cell/coordinates; singular or non-positive-volume cell; any nonperiodic axis, because VASP treats the cell as periodic;
- unsupported calculation/method/ensemble, `incar_overrides`, `scheduler`, or any other extra field;
- `encut_ev <= 0`, nonpositive relaxation max steps, or nonpositive force tolerance;
- k-point mesh not exactly three positive integers; unsupported shift; tetrahedron with a `1x1x1` mesh; or tetrahedron used for any calculation other than `static`;
- POTCAR label keys that do not exactly match the structure's unique species, a label whose leading element differs from its key, labels that fail the declared grammar, or a family other than `PBE_52` or `PBE_54`;
- collinear spin without exactly one finite initial moment per atom;
- a structure constraint Atomix cannot losslessly serialize;
- a structure path that is absolute or resolves outside `base_dir`;
- a `calculation.system` label containing a newline, control character, or more than 80 Unicode code points;
- non-null initial moments with unpolarized spin, or missing/wrong-length/non-finite moments with collinear spin;
- missing, non-finite, or nonpositive `sigma_ev` for any smearing scheme (`gaussian`, `fermi`, `methfessel-paxton`), or non-null `sigma_ev` for `tetrahedron`;
- in write preflight, any already-existing destination.

Required warnings:

- Atomix cannot check `ENCUT` against POTCAR `ENMAX` under this contract;
- no cutoff, k-point, occupation, magnetic-state, force, or finite-size convergence is implied;
- a nonzero net initial magnetic moment or a one-point periodic mesh direction is flagged for review but does not automatically encode domain intent.

Validation must not claim a calculation will converge or is scientifically correct. It proves only schema validity, internal consistency, serializability, and the declared safety boundaries.

## POTCAR boundary

Atomix 0.3 must never locate, download, open, parse, concatenate, copy, upload, display, hash, or write POTCAR contents. It must not read `VASP_PP_PATH` or similar environment variables. It records only the user-declared family and ordered element-to-label mapping in `atomix-input.json`.

The output contains no `POTCAR`. Both dry-run and write mode must report `POTCAR: required; user must supply and verify manually`. The user is responsible for licensing, element order, dataset authenticity, and confirming `ENCUT` against the selected datasets. Execution is outside 0.3, so the absence of POTCAR is not a generation failure.

## Dry-run and write behavior

Approved CLI boundary (routing decided 2026-08-20):

```text
atomix generate --request REQUEST.yaml --output CALC_DIR --dry-run
atomix generate --request REQUEST.yaml --output CALC_DIR
atomix generate --structure POSCAR --type static --functional PBE --encut 520 \
  --dispersion none --spin unpolarized --occupation gaussian --sigma 0.05 \
  --kpoints 15,15,15 --centering gamma --potcar-family PBE_54 --potcar-label Pt=Pt \
  --output CALC_DIR --dry-run
```

The flag form is long because this contract requires every scientific choice.
A shorter example would be a command that cannot run: an omitted `--dispersion`,
`--spin`, `--occupation`, `--kpoints`, `--centering`, `--potcar-family`, or
`--potcar-label` is a missing required field, not a defaulted one. The flags
only assemble schema-shaped data; `Request.from_dict` decides what any of it
means, so a flag can never validate differently from the same field in a
document.

`--request` accepts a request document as an alternative to explicit CLI
parameters. Both forms must normalize to the identical request before
validation, and must produce byte-identical output for equivalent input.

- **Proposed:** the document may be YAML or JSON, selected by file extension.
  YAML matches the configuration choice in `AGENTS.md`; JSON allows a request to
  be recovered from the `normalized_request` field of a previous
  `atomix-input.json` and re-rendered without hand editing.
- `--request` and explicit parameter flags are mutually exclusive. Supplying
  both must fail before any read or write, rather than merging them.
- A request document carries no output path. `--output` is always supplied on
  the command line, so a request stays portable across directories. It is
  required in both modes and has no default: `.` always exists, and 0.3 refuses
  an existing destination, so defaulting it would guarantee failure.

`--dry-run` must:

1. parse and normalize the request;
2. read the structure once;
3. validate all fields and cross-field rules;
4. run the read-only write preflight against `--output`;
5. render every intended file in memory;
6. print canonical diagnostics, file list, full text preview, and SHA-256 of each rendered file after rendering; the manifest does not embed its own hash;
7. return `0` only with no errors;
8. make no filesystem changes and never call an LLM, VASP, or scheduler.

Step 4 was added on 2026-08-21. Preflight is read-only, so it breaks no dry-run
guarantee, and without it a dry run reports a request as valid while its write
is certain to fail on an existing destination. A dry run must predict write
mode, not merely the request. Validation and preflight diagnostics are merged
into one canonically ordered report.

Only validation warnings reach the manifest. Preflight findings describe the
destination, which must never enter a deterministic file.

Write mode runs the identical parse/validate/render pipeline followed by write preflight. It must refuse any existing destination, including an empty directory. The parent directory must already exist. Atomix writes the complete set to a uniquely named temporary sibling directory on the same filesystem, verifies the preview hashes, and atomically renames it to the absent destination. Any failure before the rename removes only that tool-created temporary directory and leaves the destination absent. There is no overwrite/force option in 0.3.

Files are written in this order in the manifest, independent of filesystem order:

1. `POSCAR`
2. `INCAR`
3. `KPOINTS`
4. `atomix-input.json`

Scheduler fields and scheduler-script output are unsupported in 0.3. They belong to the 0.4 job-management contract, where rendering can be designed together with resource validation and submission boundaries.

## Python API during 0.3

Retiring `setup()` must not leave callers silently broken. This section defines
what each `Workflow` entry point does in 0.3.

**Unaffected. These must keep working exactly as they do today.** The direct
ASE/MLIP path never calls `setup()`: `Workflow.run`, `Workflow.run_direct`,
`RelaxationWorkflow.run`, and `ScreeningWorkflowSimple.run_screening` all route
through `run_direct`, as do `add_step`, `results`, `steps`, and `clear`. The
`ROADMAP.md` workflow epic requires direct and file modes not to mix
assumptions, and this boundary already holds structurally.

**Deferred to 0.4, and must fail loudly.** `Workflow.run_sequential` and
`Workflow.run_step` are the only file-mode callers of `setup()`. For a
**file-mode** step, one with no ASE calculator attached, they must:

1. raise `NotImplementedError` **before any filesystem access**, and before any
   earlier step in the workflow has run;
2. carry a message naming both replacements: `atomix generate` for input
   generation now, and `0.4.0` for execution and restart;
3. not be caught by their own generic exception handler; the error must
   propagate to the caller rather than becoming a result dictionary;
4. state in their docstrings that they are experimental and deferred.

For file mode this is a strict improvement on measured current behavior.
Before 0.3, `run_sequential` called `step.setup()`, which wrote `POSCAR`,
`INCAR`, and `KPOINTS`; then called `step.run()`, which already raises
`NotImplementedError` for file-mode calculations (asserted in
`tests/test_workflow.py`); then caught that exception, appended
`{"converged": False, ...}`, and broke. A caller received a failure dictionary
having already had input files written by a path that is not the renderer.
Failing before the write removes both the stray write and the silent failure.

**Correction, 2026-08-21: the paragraph above analyzed only file mode.**
Measured before implementation, `run_sequential` in **direct** mode worked and
returned converged results, while `setup()` wrote stray `POSCAR`, `INCAR`, and
`KPOINTS` into the working directory first. It is also the only multi-step
chaining path, because `run_direct` takes a single structure and ignores
`_steps`. Raising unconditionally would therefore have removed working
capability, not only broken capability. So the requirement is scoped to
file-mode steps: `run_sequential` and `run_step` drop the `setup()` call
entirely, keep running direct-mode steps, and raise only when a step has no
calculator. A direct-mode run now leaves no stray VASP inputs.

**Replacing `setup()`. `to_request()` moves to 0.4.0.** `StaticCalculation` and
`RelaxCalculation` were to gain `to_request()` in 0.3. That is deferred, for a
reason measured in the code rather than as an unexplained deviation.
`BaseCalculation.__init__` stores `**kwargs` verbatim as `self.parameters`, and
those kwargs are raw VASP tags: the pre-0.3 test constructed
`StaticCalculation(cu_atoms, directory=tmp_path, ENCUT=400)`. This contract
forbids raw tags outright and requires typed `dispersion`, `spin`, `occupation`,
`sigma_ev`, `kpoints.mesh`, `centering`, `potcar.family`, and `potcar.labels`,
none of which have defaults. So `to_request()` could only either infer those
fields from raw tags, which is Atomix choosing physics and is exactly what this
contract forbids, or require a second schema-shaped constructor, which means
designing the 0.4 calculation API before the execution, status, and restart
requirements that should constrain it exist. It would also have no caller and no
CLI exposure. It returns in 0.4.0 alongside that constructor.

What 0.3 requires of `setup()` is met without it: `setup()` is retired as a
writing path by raising `NotImplementedError` and naming `atomix generate`, so
the renderer is the only writer. This applies to `StaticCalculation`,
`RelaxCalculation`, `AIMDCalculation` (inherited by `NVTCalculation` and
`NVECalculation`), and `NPTCalculation`. AIMD is included because its ensemble,
thermostat, VASP version range, and `MDALGO`/`SMASS` mapping are unapproved, and
this contract already states that the scaffolding defaults it wrote are not a
substitute for the reviewed mapping. `NEBCalculation` and `FrequencyCalculation`
are outside 0.3 scope: their `setup()` methods are left untouched and stay
unexposed, and they must not be routed through the renderer.

The four retired methods are annotated `-> NoReturn`, which is compatible with
the base annotation and clears four of the five `override` errors in
`docs/sessions/mypy_baseline.md:122`. Annotating `BaseCalculation.setup()` as
`-> dict[str, Path]` instead was measured and rejected: it clears the same
errors but introduces a new one on `NEBCalculation.setup()`, which returns
`None` and is meant to stay untouched.

**Test impact.** `test_static_setup_creates_files` is replaced by a test that
`setup()` raises and creates no files, parameterized across all five retired
classes. Added alongside it: `run_sequential` and `run_step` raise for a
file-mode step without writing; one file-mode step blocks a mixed workflow
before any direct step runs; and direct-mode chaining still works and now leaves
no stray VASP inputs.

## Determinism and manifest

The same normalized request, same input-structure bytes, and same Atomix/dependency versions must produce byte-identical previews and files across repeated runs on a supported Python version.

- UTF-8; Unix newlines; exactly one final newline for text files.
- Stable INCAR tag order: `SYSTEM`, `GGA`, optional `IVDW`, `ENCUT`, `PREC`, `EDIFF`, `ALGO`, `LREAL`, `ISPIN`, optional `MAGMOM`, `ISMEAR`, optional `SIGMA`, `LWAVE`, `LCHARG`, then `IBRION`, `NSW`, and, for relaxation, `EDIFFG`, `ISIF`.
- Stable species order: first appearance in the input structure; POTCAR labels follow this order.
- Floats use one documented locale-independent formatter: an integral value keeps one decimal place (`520.0`), and scientific notation uses conventional INCAR style, an uppercase `E` with an explicit sign and an exponent zero-padded to at least two digits (`1E-06`). Every formatted value must round-trip through `float()`. No timestamps, absolute paths, usernames, hostnames, or random IDs in rendered scientific files.
- `atomix-input.json` uses sorted keys and two-space indentation. It contains schema version, Atomix version, Python version, ASE/pymatgen/PyYAML versions, normalized request, source-structure SHA-256, ordered species/POTCAR declarations, warnings, `potcar_written=false`, and SHA-256 values for `POSCAR`, `INCAR`, and `KPOINTS` only. The manifest never contains a hash of itself. After rendering the complete manifest, dry-run and write mode must compute and report its SHA-256 externally for preview/write verification.
- The manifest records relative source and output paths. Runtime timestamps may be emitted to the terminal, but not to deterministic fixtures.

Golden fixtures are reviewed text, not snapshots regenerated automatically during tests. Fixtures must not contain a POTCAR or licensed material.

## Acceptance cases

The currently implementable static/relax portion of the contract is accepted only when all cases below pass in both Python-level and CLI-level tests where applicable. The 0.3 release itself additionally requires the post-decision AIMD case described below.

| ID | Case | Expected result |
|---|---|---|
| S1 | Minimal public bulk structure, explicit static science fields | Deterministic four-file preview; write bytes/hashes exactly match preview; manifest excludes its own hash; no POTCAR. |
| S2 | Repeat S1 twice | Byte-identical output and stable diagnostic order. |
| R1 | Fixed-cell relaxation with defaults | `IBRION=2`, `NSW=100`, `EDIFFG=-0.02`, `ISIF=2`; `FixAtoms` preserved; every other constraint rejected before write. |
| P1 | POTCAR declarations cover species | Ordered declarations appear only in manifest; filesystem contains no POTCAR. |
| P2 | Missing/extra/wrong POTCAR label | Stable error; no directory created. |
| D1 | Valid dry-run in absent destination | Full preview and hashes; before/after filesystem tree identical. |
| D2 | Invalid request in dry-run and write mode | Same diagnostics and nonzero exit; no partial files. |
| W1 | Any existing destination, including an empty directory | Refuse without changing any byte. |
| W2 | Injected failure during the second/third file write | Destination absent/unchanged; only the owned temporary directory is cleaned. |
| V1 | Unknown calc type, extra field/`incar_overrides`, bad mesh, NaN, or singular cell | Field-specific stable error for each; no write. |
| V2 | Tetrahedron with `relax`, blocked AIMD, or a `1x1x1` mesh | Block as unsupported/internally unsafe; no write. |
| C1 | Call the pure renderer twice on the same request object | Same result; input request and calculation parameters remain unchanged. |
| A1 | `NPT`, NEB, hybrid, DFT+U, structure-generation request | Explicit `unsupported_choice`; no fallback to static and no write. |

The end-to-end example should use a small public structure and state that it demonstrates reproducible generation, not converged physics or a runnable bundle until the user supplies POTCAR.

There is no actionable AIMD success case in this draft. After Vish approves the AIMD decision, the contract must add one with the exact thermostat tags and golden output before AIMD implementation begins or the 0.3 release is accepted. Until then, tests assert only that AIMD returns `unsupported_choice` without writing.

## Review choices for Vish

1. **Resolved 2026-08-20 — CLI and Python routing.** `atomix generate` is the canonical deterministic entry point, no `generate-vasp`, `--request` supported, request schema is the single source of truth, renderer is the sole writer, `setup()` retired as a writing path with the class hierarchy kept, LLM path unexposed until 0.8. See the Approved routing section above.
2. **Blocking — AIMD:** choose the supported VASP version range, NVT-only versus NVE plus NVT, the thermostat convention, and the exact `MDALGO`/`SMASS` mapping. The candidate shape above is not approved behavior. This blocks the AIMD schema only, not static and relaxation implementation.

The remaining review positions are now explicit in this draft: science-sensitive fields are required; POTCAR family/labels are metadata-only and required; writes never overwrite; scheduler output is deferred to 0.4; `FixAtoms` is the only constraint proposed for lossless 0.3 support and all others must be rejected; and `atomix-input.json` is the required fourth file. Vish may change any of these during review, but they are no longer internally open implementation branches.

Static and relaxation input generation may now be implemented against this contract. AIMD implementation waits for the AIMD decision and a revised acceptance fixture; until then `calculation.type: aimd` must return `unsupported_choice` rather than fall through to the scaffolding defaults recorded under "What exists now".
