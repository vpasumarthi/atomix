# AGENTS.md - atomix

> **atomix**: Atomistic Modeling Interface for eXploration
> A natural-language-driven toolkit for ab initio / DFT / atomistic modeling workflows

## Project Vision

Reduce friction in computational materials research by enabling high-level ideation and execution through natural language interfaces, while maintaining rigorous scientific workflows underneath.

**Core philosophy**: The researcher should focus on *what* to simulate and *why*, not *how* to set up input files.

## Target User

- Computational catalysis researcher
- Primary tool: VASP (with extensibility to CP2K, QE)
- Uses ASE for structure manipulation
- Wants to integrate MLIPs (MACE, NequIP) for accelerated screening
- Values reproducibility and proper scientific workflow

## Core Features

> **Delivery order lives in `ROADMAP.md`, not here.** The phase numbering below
> describes capability areas. It is *not* the build order: the January 2026
> prototype built natural language first, and the release ladder reversed that.
> Natural language is now `0.8.0`, after the primitives it sits on top of.

### Phase 1: Deterministic Simulation Setup
```
Request (explicit CLI parameters, or --request REQUEST.yaml)
      ↓
validate against the versioned request schema
      ↓
atomix generate: POSCAR, INCAR, KPOINTS, atomix-input.json manifest
```

Structured generation is the canonical path and `atomix generate` is its
command. The renderer is the only component that writes input files. Natural
language returns at `0.8.0` as a producer of the same validated request, never
as a writer. Contract: `docs/vasp_input_contract_0.3.md`.

**Components needed:**
1. Versioned request schema as the single source of truth for parameters
2. Deterministic renderer with dry-run preview and hash-verified writes
3. Structure context parser (read existing POSCAR/CIF/traj)
4. Conservative documented defaults per calculation type

### Phase 2: Calculation Management
- OOP architecture for calculation types (Static, Relax, AIMD, NEB, etc.)
- Job submission abstraction (SLURM, PBS, local)
- Status tracking and restart handling
- Output parsing and validation

### Phase 3: Analysis Pipeline
```
User: "Calculate O adsorption energy on all unique sites"
      ↓
atomix: runs workflow, parses outputs, returns formatted results
```

### Phase 4: MLIP Integration
- Drop-in calculator replacement (same workflow, swap DFT↔MLIP)
- Screening workflows (MLIP fast scan → DFT validation)
- Active learning data generation

## Architecture Principles

### 1. Calculator Agnostic
```python
# Same workflow interface regardless of backend
calc = VASPCalculator(...)      # DFT
calc = MACECalculator(...)      # MLIP
calc = CP2KCalculator(...)      # Alternative DFT

workflow.run(atoms, calc)       # Identical interface
```

### 2. OOP Class Hierarchy
```
BaseCalculation
├── StaticCalculation
├── RelaxCalculation
├── AIMDCalculation
│   ├── NVTCalculation
│   ├── NPTCalculation
│   └── NVECalculation
├── NEBCalculation
└── FrequencyCalculation

BaseAnalyzer
├── EnergyAnalyzer
├── TrajectoryAnalyzer
├── AdsorptionAnalyzer
└── DiffusionAnalyzer

BaseSite (for catalysis)
├── SurfaceSite
├── BulkSite
└── DefectSite
```

### 3. Natural Language Layer

Sits *on top of* the deterministic primitives, never beside them. It maps a
prompt to the versioned request schema for inspection; the renderer still does
every write. Scheduled for `0.8.0`, and unexposed until then.

- NOT fine-tuned models (too expensive, hard to maintain)
- System prompt + local docs (RAG without vector store)
- Structure-aware context injection
- Validation of generated scripts before execution

### 4. Delegate Low-Level I/O
atomix focuses on NL interface + workflow orchestration. Delegate to established libraries:
- **pymatgen**: VASP I/O (Incar, Poscar, Kpoints, Vasprun, Outcar)
- **ASE**: Structure manipulation, format conversion
- Don't reimplement what these libraries do well

## Technology Stack

| Component | Choice | Rationale |
|-----------|--------|-----------|
| Structure handling | ASE | Industry standard, broad format support |
| DFT I/O | pymatgen | Robust VASP input/output parsing |
| Error recovery | custodian (optional) | Automatic job fixing/restarting |
| MLIP | MACE (mace-torch) | Pretrained foundation models available |
| LLM API | OpenAI / Anthropic / local (ollama) | Flexible provider |
| CLI | Click or Typer | Modern Python CLI |
| Config | YAML | Human-readable, ASE-compatible |

## File Structure

```
atomix/
├── atomix/
│   ├── __init__.py
│   ├── core/
│   │   ├── calculation.py      # Base calculation classes
│   │   ├── workflow.py         # Workflow orchestration
│   │   ├── config.py           # Configuration handling
│   │   ├── jobs.py             # Job submission (SLURM, PBS, local)
│   │   ├── screening.py        # MLIP screening workflows
│   │   └── active_learning.py  # Training data generation helpers
│   ├── calculators/
│   │   ├── vasp.py             # VASP-specific logic
│   │   ├── mlip.py             # MLIP wrappers (MACE, NequIP)
│   │   └── cp2k.py             # CP2K support (planned)
│   ├── analysis/
│   │   ├── energy.py           # Energy analysis
│   │   ├── trajectory.py       # MD trajectory analysis
│   │   └── adsorption.py       # Adsorption energy workflows
│   ├── sites/
│   │   ├── surface.py          # Surface site identification
│   │   └── bulk.py             # Bulk defect sites
│   ├── ai/
│   │   ├── generator.py        # NL → code generation
│   │   ├── prompts.py          # System prompts
│   │   └── docs/               # Local documentation for RAG
│   │       ├── vasp.md
│   │       ├── workflows.md
│   │       └── analysis.md
│   └── cli/
│       └── main.py             # Command-line interface
├── examples/
│   ├── cu111_relaxation/
│   └── o_adsorption/
├── tests/
│   ├── test_core.py            # Config tests
│   ├── test_analysis.py        # Trajectory/energy analysis tests
│   ├── test_adsorption.py      # Adsorption workflow tests
│   ├── test_mlip.py            # MLIP calculator/screening tests
│   └── test_cli.py             # CLI command tests
├── docs/
├── AGENTS.md                   # Agent context (CLAUDE.md is a symlink to this)
├── pyproject.toml
└── README.md
```

## VASP Conventions (Domain Knowledge)

### Standard INCAR Settings by Calculation Type

**Relaxation:**
- IBRION = 2 (CG) or 1 (quasi-Newton)
- NSW = 100-500
- EDIFF = 1E-5, EDIFFG = -0.02
- ISIF = 2 (ions only) or 3 (cell + ions)

**AIMD (NVT):**
- IBRION = 0, SMASS = 0-3 (Nose-Hoover)
- NSW = steps, POTIM = 1-2 fs
- TEBEG = T_start, TEEND = T_end

**Static:**
- NSW = 0, IBRION = -1

**Common for catalysis:**
- IVDW = 11 (D3) or 12 (D3BJ) for dispersion
- LREAL = Auto for large cells
- NCORE = sqrt(total_cores) typically

### KPOINTS Conventions
- Relaxation: Gamma-centered, density ~30-50 per Å⁻¹
- AIMD: Gamma-only often sufficient for large supercells
- Band structure: Automatic with proper path

### POTCAR Selection
- Use PBE_54 or PBE_52 POTCARs
- Standard vs _pv vs _sv based on system
- Document POTCAR versions for reproducibility

## Catalysis-Specific Features

### Adsorption Energy Workflow
```
E_ads = E(slab+adsorbate) - E(slab) - E(adsorbate_gas)
```
- Automatic reference calculations
- Site enumeration (top, bridge, hollow)
- Coverage handling

### Surface Slab Generation
- Miller index specification
- Layer control with selective dynamics
- Vacuum and dipole corrections (LDIPOL, IDIPOL)

### Reaction Pathway
- NEB/CI-NEB setup
- Dimer method for transition states
- Frequency calculations for verification

## Development Guidelines

### Code Style
- Type hints throughout
- Docstrings (NumPy style)
- No unnecessary complexity
- Prefer composition over deep inheritance

### Testing
- Unit tests for core functions
- Integration tests with mock calculators
- Example workflows as tests

### Documentation
- Inline docs sufficient for AI context
- Examples over extensive prose
- Keep docs in sync with code

## What NOT to Build

- Custom DFT engine (use existing codes)
- Custom VASP I/O parsing (use pymatgen)
- Custom structure file writers (use ASE/pymatgen)
- Complex GUI (CLI + NL interface is enough)
- Custom storage engine. `0.5.0` *does* build a local catalog over calculation
  directories, using an embedded query layer (DuckDB/parquet or SQLite, decided
  in `NOTES.md`). The filesystem stays the system of record and the catalog is a
  rebuildable index. What is out of scope is writing a storage engine, and any
  server-backed store: no PostgreSQL, no MongoDB, at any release.
- Custom scheduler. `0.4.0` keeps a thin layer over the existing `JobSubmitter`
  ABC and depends on Custodian for VASP error recovery. jobflow-remote is
  deferred past `0.4.0` because its MongoDB and daemon requirements would
  reverse the click-only-core work; if it is ever wanted, it enters as an
  optional `JobSubmitter` backend behind an extra. See
  `docs/workflow_backend_evaluation_0.4.md`.

## Status

Early scaffolding. `0.2.0` is released; read-only segmented VASP inspection is the only supported capability. Expect API churn through the `0.x` series. This file carries durable design intent, so check `ROADMAP.md` and `NOTES.md` first for current state, decisions, and cleanup items.

## Environment Notes

- User shell: bash (use `~/.bashrc`, not `~/.zshrc`)
- Conda environment: `atomix`

## Getting Started Commands

```bash
# Project is set up - activate environment
conda activate atomix

# Run tests
pytest tests/

# Try CLI
atomix --help
atomix inspect-vasp path/to/calculation      # the only supported command
# atomix generate ...                        # 0.3.0, structured; not yet implemented
```

## References & Inspiration

- **gg (graph-gcbh)**: OOP modifier/sites pattern, NL→code architecture (conceptual inspiration, no code copying)
- **ASE**: Atoms/Calculator interface
- **pymatgen**: VASP input/output handling
- **custodian**: Job management patterns

---

*This document is read automatically by AI coding agents (Claude Code, etc.) to understand the project context.*
