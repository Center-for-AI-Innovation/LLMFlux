# NCSA Delta / DeltaAI deployment kit

Installs LLMFlux as a **site module** on NCSA's Delta and DeltaAI clusters:
a per-version conda environment, an Apptainer container, and an Lmod modulefile
under `/sw/llmhub/llmflux`, owned by the service account `svcdeltallmhub`.

This is site-specific infrastructure, not part of the Python package. It lives
in the repo so the deployed recipe and the released code move together — in
particular so the container build can fall back to *this checkout's*
`src/llmflux/container/container.def` rather than a frozen copy that drifts.

## Layout

```
infra/delta/
├── bin/install-llmflux.sh          the installer
├── config/
│   ├── llmflux-deploy.common.conf  shared values + the host->system resolver
│   ├── llmflux-deploy.delta.conf   Delta   (x86_64, A100/H200)
│   └── llmflux-deploy.deltaai.conf DeltaAI (aarch64, GH200)
└── templates/
    ├── modulefile.lua.in           rendered to <VERSION>.lua
    ├── setup_kernel.py             Jupyter-kernel registration helper
    └── env-template.env
```

The target system is resolved from the **host architecture**, not a flag.
`--system` exists only to preview the other system under `--dry-run`; on a real
run a `--system` that disagrees with the host is an error, not an override.

## Deploy a version

```bash
# 1. Preview as yourself — safe, changes nothing:
./infra/delta/bin/install-llmflux.sh --version 2.1.0 --dry-run

# 2. Install as the service user. `impersonate` is INTERACTIVE — it takes no
#    -c and cannot be driven from a script or an agent.
/sw/admin/scripts/impersonate svcdeltallmhub
cd <this checkout>
bash infra/delta/bin/install-llmflux.sh --version 2.1.0 --no-default
exit

# 3. Validate the new version BEFORE it becomes the default, then promote:
bash infra/delta/bin/install-llmflux.sh --version 2.1.0 --module-only
```

**Prefer that two-step promote.** The one-shot form flips the default before
anything has exercised the new environment; a broken install then becomes what
a bare `module load llmflux` resolves to.

### Flags worth knowing

| Flag | Effect |
|---|---|
| `--no-default` | install without changing what `module load llmflux` resolves to |
| `--module-only` | re-render the modulefile for an existing env — this is the promote step |
| `--from-ref REF` | install from a git ref instead of PyPI, for testing an unpublished candidate. Implies `--no-default`, unconditionally |
| `--container link:PREV` | reuse a previous version's `.sif` instead of building |
| `--force` | reinstall over an existing env. Destructive — see below |
| `--dry-run` | print every step, execute none |

### `--force` is destructive and now guarded

It deletes the environment and the container image before rebuilding, with no
rollback. Because `--container link:PREV` makes one version's
`llm_processor.sif` a **symlink into another version's directory**, forcing the
*older* version would delete the image the *newer* one — possibly the live
default — runs on. The installer now refuses that, naming the dependent
versions, and reports the refusal under `--dry-run` too.

## Module publication

`<VERSION>.lua` lands in `${LFD_MODULES}` and is visible **immediately** — the
tree is already on the global MODULEPATH via a directory symlink
(`/sw/rh9.4/user/modules/llmflux` on Delta, `/sw/user/modules/llmflux` on
DeltaAI). Users need no `module use`, and no `svcdeltaswmgt` step is required.

The default version is selected by **`.modulerc.lua`** (`module_version(...)`).
A bare `.version` file does not work: Lmod ignores it and picks the highest
version string, which is wrong as soon as a release candidate is installed.

## Container

`--container build` fetches the recipe for the release tag from
`src/llmflux/container/container.def` and falls back to the copy in this
checkout, printing a diff either way. `--container link:PREV` skips the build.
Rebuilding produces a *different* image even from the same recipe, because the
`ollama/ollama:latest` base tag moves — the two clusters currently ship
different Ollama builds for exactly that reason. Prefer `link:` unless the
recipe changed.

On Delta, a one-shot `apptainer build` from a `docker://` source or a `.def`
dies in `mksquashfs` with exit 139. The cause is **proot**, not memory. Export
`APPTAINER_IGNORE_PROOT=1`, or build in two steps (`--sandbox`, then a SIF from
the local directory).
