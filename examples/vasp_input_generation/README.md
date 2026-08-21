# End-to-end VASP input generation

Generates a complete, inspectable VASP input set for bulk Pt from a request
document, with nothing written until the request validates.

**What this demonstrates is reproducible generation, not converged physics.**
The settings below are a starting point. Nothing here proves the cutoff,
k-point mesh, or smearing is converged for platinum, and the output is not a
runnable bundle until you supply a POTCAR yourself.

## Files

| File | What it is |
|---|---|
| `POSCAR.source` | Conventional-cell fcc Pt, 4 atoms, from `ase.build.bulk("Pt", cubic=True)` |
| `pt-static.yaml` | Static single-point request, every field commented |
| `pt-relax.yaml` | The same system as a fixed-cell ionic relaxation |

## Preview before writing

```bash
cd examples/vasp_input_generation
atomix generate --request pt-static.yaml --output calc --dry-run
```

This validates the request, renders all four files in memory, and prints them
with their hashes. It changes nothing on disk and exits 0 only when there are no
errors. The two warnings it prints are unconditional: they state the boundary of
what validation proves, so a clean dry run cannot be read as scientific
endorsement.

## Write

```bash
atomix generate --request pt-static.yaml --output calc
```

`calc/` now holds `POSCAR`, `INCAR`, `KPOINTS`, and `atomix-input.json`. There is
no `POTCAR`: Atomix never locates, reads, or writes one. Copy yours in, in the
species order the manifest records, and confirm `ENCUT` against its `ENMAX`.

Writing refuses any destination that already exists, including an empty
directory, and there is no force option. To regenerate, remove `calc/` or choose
another path.

## Checking determinism yourself

The same request and structure render the same bytes every time. On any machine:

```
POSCAR   sha256=0290e004eda241f29f3eaeb6afa167e7bbf5928bcd5e3b1c4962b5ba13e12b4c
INCAR    sha256=4e3982f91b1c4fd203b4f359c1f053d1081666203399524e6a47237de60fb9e4
KPOINTS  sha256=508e44986168666469f977d114f7e8e31cc23eb0f69d558ad66d41e465b498e6
```

Those three are pure content, so they do not move between versions. The
`atomix-input.json` hash **does** change with your Atomix, Python, and ASE
versions, because the manifest records them as provenance. Compare it only
against a run in the same environment.

`pt-relax.yaml` renders the identical `POSCAR` and `KPOINTS` — same structure,
same mesh — and differs only in the INCAR tail:

```
IBRION = 2
NSW = 100
EDIFFG = -0.02
ISIF = 2
```

## The same request without a file

Every field can be passed as a flag instead. Both forms normalize to one request
and render byte-identical files:

```bash
atomix generate --structure POSCAR.source --type static --system bulk-Pt \
  --functional PBE --encut 520 --dispersion none --spin unpolarized \
  --ediff 1e-6 --occupation gaussian --sigma 0.05 \
  --kpoints 15,15,15 --centering gamma \
  --potcar-family PBE_54 --potcar-label Pt=Pt \
  --output calc-flags
```

It is long because every scientific choice is required. Omitting one is a
missing-field error, never a silent default.

## Next

Field reference, the full defaults table, and what is out of scope:
[`docs/generate_vasp_inputs.md`](../../docs/generate_vasp_inputs.md).
