---
summary: "User guide to `atomix generate`: request fields, which values Atomix defaults and which it refuses to choose, the POTCAR responsibility boundary, and what 0.3 rejects"
read_when:
  - "generating VASP inputs with atomix generate"
  - "writing or debugging a request document"
  - "deciding whether a calculation type or setting is supported in 0.3"
  - "answering what Atomix does and does not guarantee about generated inputs"
---

# Generating VASP inputs

`atomix generate` turns a structured request into `POSCAR`, `INCAR`, `KPOINTS`,
and an `atomix-input.json` manifest. It validates first, previews on request,
and writes only when nothing blocks.

Worked example: [`examples/vasp_input_generation/`](../examples/vasp_input_generation/).
The review contract behind every rule here is
[`vasp_input_contract_0.3.md`](vasp_input_contract_0.3.md).

## What Atomix guarantees, and what it does not

It guarantees the request is schema-valid and internally consistent, that
constraints serialize losslessly, that the same request and structure produce
byte-identical files, and that nothing is written unless all of that holds.

**It never claims a calculation will converge or is scientifically appropriate.**
Cutoff, k-points, smearing, cell size, and magnetic state remain yours to
converge. Every run prints two warnings saying so, unconditionally, so a clean
dry run cannot be mistaken for endorsement.

## Two ways in

```bash
atomix generate --request pt-static.yaml --output calc --dry-run
atomix generate --request pt-static.yaml --output calc
```

`--request` takes YAML or JSON, chosen by extension. The JSON form matters
because the `normalized_request` field of any `atomix-input.json` is itself a
valid request body: a past calculation can be re-rendered without hand editing.

Every field also has a flag. The two forms normalize to the identical request
and render identical bytes, so they are mutually exclusive rather than merged;
supplying both fails before anything is read.

`--output` is required and takes no default. A request document carries no
output path, so it stays portable across directories.

## Fields Atomix will not choose for you

No default exists for any of these. Omitting one is an error, never a silent
substitution, because no single value is safe across systems.

| Field | Flag | Values |
|---|---|---|
| `method.functional` | `--functional` | `PBE` |
| `method.encut_ev` | `--encut` | positive eV |
| `method.dispersion` | `--dispersion` | `none`, `d3-zero`, `d3-bj` |
| `method.spin` | `--spin` | `unpolarized`, `collinear` |
| `electronic.occupation` | `--occupation` | `gaussian`, `fermi`, `methfessel-paxton`, `tetrahedron` |
| `electronic.sigma_ev` | `--sigma` | positive eV for the three smearing schemes; must be null for `tetrahedron` |
| `kpoints.mesh` | `--kpoints` | three positive integers |
| `kpoints.centering` | `--centering` | `gamma`, `monkhorst-pack` |
| `potcar.family` | `--potcar-family` | `PBE_52`, `PBE_54` |
| `potcar.labels` | `--potcar-label` | one per species, exact coverage |

`method.initial_magmoms` (`--magmom`, repeated) must hold one finite number per
atom when spin is `collinear`, and must be absent when it is `unpolarized`.

## Values Atomix does default

Only mechanics that do not infer the material's physics.

| Tag | Default | Why it is safe to default |
|---|---|---|
| `PREC` | `Accurate` | Reproducible conservative precision |
| `EDIFF` | `1e-6 eV` | Tight starting point; still needs a convergence study |
| `ALGO` | `Normal` | Conservative general algorithm |
| `LREAL` | `.FALSE.` | Avoids an automatic real-space approximation |
| `LWAVE`, `LCHARG` | `.FALSE.` | Avoids large restart files in a generation-only baseline |
| relax `max_steps` | `100` | Starting limit, reported as an unconverged assumption |
| relax `force_tolerance_ev_per_a` | `0.02` | Same; renders `EDIFFG=-0.02` |
| `kpoints.shift` | `[0, 0, 0]` | The only supported value in 0.3 |

There is no `incar_overrides` escape hatch. Every emitted tag comes from a typed
field or a default in this table, and an unknown tag is an error. Adding one
requires a schema revision with its own type, rules, and tests.

## How typed values map to INCAR

| Request | INCAR |
|---|---|
| `functional: PBE` | `GGA = PE` |
| `dispersion: none / d3-zero / d3-bj` | no `IVDW` / `IVDW = 11` / `IVDW = 12` |
| `spin: unpolarized / collinear` | `ISPIN = 1` / `ISPIN = 2` plus `MAGMOM` |
| `occupation: gaussian / fermi / methfessel-paxton / tetrahedron` | `ISMEAR = 0 / -1 / 1 / -5` |
| `sigma_ev` | `SIGMA`, omitted for `tetrahedron` |
| `type: static` | `IBRION = -1`, `NSW = 0` |
| `type: relax` | `IBRION = 2`, `NSW`, `EDIFFG` (negative), `ISIF = 2` |

`methfessel-paxton` is Methfessel-Paxton order 1. A higher order would need an
explicit scientific field, never an order-suffixed enum value. `tetrahedron` is
permitted only for `static`, and never with a `1x1x1` mesh.

Tag order in INCAR is fixed, species order follows first appearance in the input
structure, and floats use one locale-independent formatter. That is what makes
repeated runs byte-identical.

## POTCAR: yours, entirely

**Atomix never locates, downloads, opens, parses, concatenates, copies, uploads,
displays, hashes, or writes POTCAR content, and never reads `VASP_PP_PATH` or
any similar variable.** The output directory contains no `POTCAR`, and both
modes print:

```
POTCAR: required; user must supply and verify manually
```

What Atomix records is the family and the ordered species-to-label mapping you
declared, stored in `atomix-input.json` as provenance. A label is metadata, not
a path: it matches an element symbol plus at most one variant suffix (`Pt`,
`Ti_pv`, `W_sv`), its leading element must equal its species key, and the keys
must cover the structure's species exactly.

You are responsible for licensing, dataset authenticity, the concatenation order
matching the manifest's species order, and confirming your `ENCUT` against the
selected datasets' `ENMAX`. Atomix cannot check that last one and says so in a
warning on every run. Because execution is outside 0.3, a missing POTCAR is not
a generation failure.

## Dry run and writing

`--dry-run` parses, reads the structure once, validates, runs the read-only
write preflight, renders every file in memory, then prints diagnostics, the file
list, the full text preview, and each file's SHA-256. It changes nothing and
exits 0 only with no errors. Preflight runs here too, so a dry run predicts a
destination collision rather than reporting "valid" for a write that is certain
to fail.

Write mode runs the identical pipeline, then writes. Files go to a temporary
sibling directory, each is read back and hash-verified against the preview, and
only then is the directory renamed into place. Any earlier failure removes the
temporary directory and leaves the destination absent, so a partial calculation
directory is never left behind.

An existing destination is refused, including an empty directory. There is no
force or overwrite option in 0.3. The parent directory must already exist.

## Diagnostics

Every finding, whether structural, scientific, or about the destination, prints
in one shape:

```
[error] unknown_enum (method.functional): method.functional: 'LDA' is not one of PBE
```

`code` is stable and safe to branch on; the message is not. Errors block all
writes; warnings are shown and copied unchanged into the manifest. Ordering is
`(errors before warnings, field, code)`, so identical input always produces an
identical report.

## What 0.3 rejects

Each of these fails before anything is written, with an explicit reason rather
than a silent fallback to a static calculation.

- **AIMD.** In 0.3 scope but blocked: `calculation.type: aimd` returns
  `unsupported_choice` until the ensemble, thermostat, supported VASP version
  range, and `MDALGO`/`SMASS` mapping are approved. The old scaffolding defaults
  are not a substitute.
- **Structure generation.** Supply a structure ASE can read; Atomix builds none.
- **Methods:** NEB, frequencies, hybrids, DFT+U, spin-orbit coupling,
  noncollinear magnetism, charged cells, variable-cell relaxation, NPT.
- **Constraints:** `FixAtoms` is the only one supported, preserved exactly as
  selective-dynamics flags and recorded in the manifest. Every other constraint
  type is an error. Constraints are never dropped silently.
- **K-points:** automatic density selection and nonzero shifts. Meshes are
  explicit in 0.3.
- **Everything after generation:** scheduler scripts, execution, submission,
  monitoring, restart, and automatic error repair. Job management arrives in
  0.4.0, where script rendering can be designed together with resource
  validation and submission boundaries. `atomix restart` refuses in 0.3 rather
  than editing a calculation directory in place; generate a fresh directory
  instead.

## The manifest

`atomix-input.json` records the schema version, Atomix/Python/ASE versions, the
normalized request, the source structure's SHA-256, ordered species and POTCAR
declarations, the warnings, `potcar_written: false`, and hashes for `POSCAR`,
`INCAR`, and `KPOINTS`.

It never contains a hash of itself; that is reported alongside the preview
instead. It records relative paths only, and no timestamps, usernames, or
hostnames, which is why repeated runs match byte for byte.

## Python during 0.3

Input generation is CLI-only. `setup()` on the calculation classes no longer
writes and raises instead, as does `VASPCalculator.setup_restart()`, so the
renderer is the single writer of `POSCAR`, `INCAR`, `KPOINTS`, and
`atomix-input.json`. Workflow
execution for file-mode steps is deferred to 0.4.0 and raises before touching
the filesystem; direct ASE/MLIP execution is unaffected. A `to_request()` method
on the calculation classes arrives in 0.4.0 with the constructor that can feed
it.
