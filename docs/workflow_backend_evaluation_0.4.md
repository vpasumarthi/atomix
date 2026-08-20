---
summary: "P1 evaluation of atomate2, jobflow-remote, and Custodian against Atomix's job management; decides the 0.4 job-management boundary and the state format 0.5 will index."
read_when:
  - "implementing Atomix 0.4 calculation execution, restart, or error recovery"
  - "reconsidering atomate2, jobflow-remote, FireWorks, or AiiDA as a backend"
  - "designing the 0.5 catalog schema or changing the 0.4 campaign state file"
---

# Workflow backend evaluation for Atomix 0.4

**Status:** decided 2026-08-20; closes the `ROADMAP.md` P1 task "atomate2/jobflow-remote Evaluation". Implementation not started.
**Release outcome it unblocks:** 0.4.0, "Choose the job-management boundary after evaluating atomate2/jobflow-remote."

This document uses **must** for an acceptance requirement and **proposed** for a choice Vish has not approved. Measured facts carry their source and the date they were checked, so later readers can tell verified behavior from design intent.

## Decision

| Tool | Decision | Basis |
|---|---|---|
| **Custodian** | **Depend**, behind a new `workflow` extra | No required dependencies of its own; pymatgen already ships in the `science` extra. Already named in the intended stack at `AGENTS.md:106`. |
| **atomate2** | **Do not depend.** Port patterns only | Useful recipes, but it pulls jobflow and the store layer with it. |
| **jobflow-remote** | **Defer past 0.4.0** | Requires MongoDB and a persistent RUNNER daemon. That reverses the completed P0 minimal-install work. |

Deferring jobflow-remote satisfies the P1 task rather than dodging it: the task asks whether an existing backend can be used *instead of expanding custom job management* (`ROADMAP.md:177`). Custodian answers that for error recovery, which is the part Atomix would otherwise have to write from scratch. Scheduling remains a thin layer over `JobSubmitter`, which already exists.

## What Atomix has today

Measured from the working tree at commit `0708da2`, 2026-08-20.

| Module | Lines | State |
|---|---|---|
| `atomix/calculators/vasp_segments.py` | 745 | Mature. Read-only segmented output reader; shipped in 0.2.0 as `inspect-vasp`. |
| `atomix/core/calculation.py` | 663 | Per-calculation setup and parse. |
| `atomix/core/jobs.py` | 553 | `JobSubmitter` ABC plus `SLURMSubmitter`, `PBSSubmitter`, `LocalRunner`. Methods: `submit`, `status`, `cancel`, `generate_script`. |
| `atomix/core/workflow.py` | 341 | In-process sequential runner. |

Two findings drive the rest of this document.

**There is no restart engine.** The only restart code is `VASPCalculation.setup_restart` (`atomix/calculators/vasp.py:322`), which sets `ISTART`/`ICHARG` and copies CONTCAR to POSCAR. No resubmission, no dependency chaining, no walltime awareness. Atomix *reads* segments; it has never *created* them.

**`Workflow.run_sequential` (`workflow.py:176`) is blocking and in-process.** It calls `step.run()` synchronously and accumulates results in a Python list. On a batch system the driver process is gone long before the job runs. Searching the package for `sqlite`, `pickle`, or `persist` returns only ASE-db export in `active_learning.py`. So `jobs.py` (fire-and-forget submit) and `workflow.py` (in-process loop) are not connected into anything durable.

**That disconnect, not tool choice, is the real 0.4.0 blocker.**

## The three tools

They are layers, not competitors. The existing `submit_scripts/` bash framework in `~/Gits/postdoc_scripts/` is all three fused into one file with no store.

| Layer | Tool | Bash-framework equivalent |
|---|---|---|
| In-job error recovery and graceful stop | Custodian | Partial; no VASP error taxonomy |
| Scheduler interaction, state, resubmission | jobflow-remote | `sbatch --dependency=afterany` self-chaining |
| Science recipes | atomate2 | Hand-built per campaign |

### Custodian

Checked 2026-08-20 against `custodian/vasp/handlers.py` (1,962 lines) on `master`.

- 18 `ErrorHandler` classes covering roughly 40 named VASP error signatures (`zpotrf`, `brmix`, `eddrmm`, `zbrent`, `subspacematrix`, `nicht_konv`, and others).
- `WalltimeHandler` (`handlers.py:1702`) reads per-ionic-step timings from OUTCAR and writes a `STOPCAR` with `LSTOP=.TRUE.` when remaining time drops below `max(3 x step_time, buffer_time)`. VASP then terminates cleanly at the end of the current ionic step with a valid CONTCAR, instead of being killed mid-step. It reads `SBATCH_TIMELIMIT` when `wall_time` is not passed.
- `CheckpointHandler` (`handlers.py:1811`) writes periodic STOPCAR/CHKPT pairs.
- Documented requirements: Python 3.8+, "no other required dependencies"; pymatgen optional and only for the VASP plugin.

**Custodian has no scheduler awareness and never resubmits.** It handles "stop cleanly inside this allocation." Obtaining the next allocation is out of its scope.

### atomate2

`MultiMDMaker` source fetched 2026-08-20 from `materialsproject/atomate2@main`, `src/atomate2/vasp/flows/md.py` (164 lines).

It chains a fixed, pre-declared number of MD jobs (`n_runs`, passed to `from_parameters`), each seeded from the previous job's `output.structure` and `output.dir_name`, and exposes `restart_from_uuid` to extend a prior run. The chunk count is arithmetic the user does up front. **Nothing measures remaining walltime at runtime.**

### jobflow-remote

Version 1.0.1, install docs checked 2026-08-20.

Requires a MongoDB database holding job and flow state, plus a long-running RUNNER daemon, across three roles (USER, RUNNER, WORKER). Three collections are used for queue state; the jobstore is separately configured as a `MongoStore`, optionally with `GridFSStore` for large objects.

## Correction to `NOTES.md`

The Computation Backend note previously said atomate2's makers "auto-split long runs into walltime-safe chunks." Per the source above, the splitting is **static** (a chunk count chosen in advance), not **runtime-adaptive**. The note has been corrected; the distinction matters because it was the stated reason to believe atomate2 already solved segmented restart.

The bash framework's segmented scripts do the adaptive version: they compare elapsed against remaining walltime during the run, refuse to start a segment they cannot finish, and resubmit via `sbatch --dependency=afterany`. Custodian does the clean-stop half well and the resubmit half not at all.

## Acceptance criteria

**Overlap with current Atomix code: effectively none.** Atomix has no error taxonomy, no persistence, and no resubmission. Adopting Custodian fills empty space rather than replacing working code, so there is no migration of existing behavior.

**Gaps Custodian closes immediately:** the VASP error taxonomy, graceful walltime stop, and non-convergence handling. Accumulating that catalogue first-hand takes years of encountering the errors in production.

**Gaps nothing upstream closes.** Custodian is stateless across runs; grepping its handler module for cross-job node tracking returns nothing. The bash framework's `log_bad_nodes` (persisting `slow_progress` and `stalled` classifications to `bad_nodes.log`) and `analyze_bad_nodes.sh` (frequency analysis over an N-day window feeding `--exclude` lists) have no equivalent in Custodian, atomate2, or jobflow-remote. If Atomix wants node-health awareness, it must port that.

**Migration risk is concentrated in dependency weight.** Atomix declares exactly one required dependency:

```toml
dependencies = ["click>=8.0.0"]
```

Commit `b2d0ddb` (2026-06-02, "Make minimal install work: click-only core, lazy subpackage imports") established this deliberately, and "Move heavy dependencies behind optional extras" remains a **P0** backlog item. Custodian fits the extras model cleanly. jobflow-remote does not: MongoDB plus a daemon is a larger operational surface than all of Atomix, and adopting it would reverse completed P0 work.

## Scope for 0.4.0

Proposed, and none of it requires jobflow-remote:

1. Add a `workflow` extra with `custodian`; wire `VaspErrorHandler` and `WalltimeHandler` into the VASP run path.
2. Add a **durable per-campaign state file** so execution survives the driver process exiting. This is the item that closes the real blocker.
3. Port `--dependency=afterany` self-chaining into `SLURMSubmitter` as an opt-in resubmit-on-timeout behavior.
4. Port `log_bad_nodes` classification, since nothing upstream provides it.
5. Classify not-started, running, incomplete, completed, and failed calculations, per the existing 0.4.0 acceptance list.

## State format: what 0.4 must write so 0.5 can index it

0.5.0's outcome is "answer questions across calculation directories from a local, queryable record," indexing existing runs **without changing source calculation directories** (`ROADMAP.md:93-99`). The 0.4 state file must not become an obstacle to that. The following are **must** requirements on the 0.4 design.

**The filesystem stays the system of record.** The state file is a derived cache and must be reconstructible from the calculation directories alone. Deleting it must lose no scientific information. This is the inverse of atomate2/jobflow, where MongoDB holds the record, and it is what makes the 0.5 index rebuildable and low-risk.

**Every record carries `schema_version`** from the first release. 0.5.0 must "define a versioned calculation and result schema" with "a documented migration path"; a state file without a version stamp cannot be migrated, only discarded.

**Calculation identity must be path-independent.** A stable id derived from calculation content (proposed: a hash over the normalized INCAR, KPOINTS, and POSCAR) rather than from directory path, so moving or renaming a campaign directory does not orphan its index entry.

**Queryable fields must be flat and typed, one record per calculation.** 0.5.0 must "export portable tabular or columnar records," so the state format must map to a parquet or SQLite row without flattening work. Free-form nested blobs are acceptable only for non-queryable payloads, never for the fields listed below.

**Minimum fields 0.5 will index**, and therefore the minimum 0.4 must record:

| Field | Why 0.5 needs it |
|---|---|
| `schema_version` | Migration |
| `calculation_id` | Stable join key |
| `directory` | Provenance; stored relative to a campaign root |
| `calc_type` | Query axis (static, relax, aimd) |
| `status` | Query axis; the 0.4 five-state classification |
| `parameters` | Query axis; the INCAR/KPOINTS fields 0.5 exposes |
| `structure_formula`, `n_atoms` | Query axis |
| `energy`, `max_force`, `converged` | Result fields 0.5 exposes |
| `segments` | Segment lineage, aligned with `VASPSegmentReader` output |
| `scheduler_job_ids` | Ordered list; a resubmission chain is several ids for one calculation |
| `handler_corrections` | Which Custodian handlers fired; needed to distinguish a clean result from a rescued one |
| `created_at`, `updated_at` | Provenance |

**The schema must live as its own versioned artifact**, not embedded in the state-writer code. This follows the echemdb take already recorded in `NOTES.md`: "Schema as its own versioned artifact rather than something embedded in the store code."

**Storage choice stays deferred to 0.5.0.** 0.4 writes JSON per campaign, which is adequate for one campaign's job state and adds no dependency. The embedded query engine (DuckDB/parquet or SQLite, per the storage decision recorded in `NOTES.md`) is a 0.5.0 concern. 0.4 must not prejudge it beyond keeping records columnar-friendly.

## Deferred

**jobflow-remote** revisits at 0.6.0 or later, and only if multi-site orchestration becomes a real need. The clean seam already exists: a `JobflowRemoteSubmitter` implementing the `JobSubmitter` ABC (`jobs.py:9`), shipped in a `remote` extra, would leave the core untouched.

**PostgreSQL and MongoDB are out of scope for Atomix at every release.** The architecture is local-first with the filesystem as system of record; a server-backed store contradicts both the click-only core and the 0.5.0 "local, queryable record" outcome. Any work with server databases belongs in a separate prototype, not here.

## Sources

| Source | Checked | Used for |
|---|---|---|
| `custodian/vasp/handlers.py` @ `master` | 2026-08-20 | Handler inventory, `WalltimeHandler` behavior |
| `materialsproject.github.io/custodian/` | 2026-08-20 | Dependency requirements |
| `atomate2/vasp/flows/md.py` @ `main` | 2026-08-20 | `MultiMDMaker` chunking semantics |
| `matgenix.github.io/jobflow-remote/user/install.html` | 2026-08-20 | MongoDB and daemon requirements, v1.0.1 |
| Atomix working tree @ `0708da2` | 2026-08-20 | Current module inventory and gaps |
| `~/Gits/postdoc_scripts/postdoc_scripts/submit_scripts/` | 2026-08-20 | Adaptive segmentation and node-health prior art |
