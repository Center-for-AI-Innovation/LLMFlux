#!/usr/bin/bash
# install-llmflux.sh — LLMFlux install into the /sw/llmhub LLMHub root.
#
# Run ONCE per version, from an LLMFlux checkout, as the service user under
# impersonation; validate, then move the default with --module-only (README):
#
#     /sw/admin/scripts/impersonate svcdeltallmhub
#     cd <an LLMFlux checkout>
#     bash infra/delta/bin/install-llmflux.sh --version <V> --no-default
#     exit
#
# End-to-end (LLMFlux#97/#101): fresh per-version conda env (envs/<V>) + the
# standard niceties (Jupyter/data-science) + setup-kernel + the llmflux pip
# package, then build/symlink the container, deploy the Lmod module (as the new
# default unless --no-default), and set permissions. Old versions are left
# untouched.
#
# The target system (Delta/DeltaAI) is auto-detected from the host arch; pass
# --system only to preview the OTHER system under --dry-run.
#
# Usage:
#   install-llmflux.sh --version V [--system delta|deltaai] [--container build|link:PREV]
#                      [--no-default] [--force] [--dry-run]
#     --version V            llmflux version to install (required). With
#                            --from-ref this is only the LOCAL name of the env
#                            and module, so use an rc suffix (e.g. 2.0.0-rc1).
#     --from-ref REF         install from a git ref (tag/branch/sha) instead of
#                            PyPI. For validating a release candidate BEFORE the
#                            irreversible PyPI publish. Implies --no-default: a
#                            ref build must never become what users get by
#                            default.
#     --system S             override the auto-detected system (dry-run preview only)
#     --container build      build a fresh .sif from the release container.def (default)
#     --container link:PREV  reuse PREV's image via symlink (container unchanged)
#     --no-default           keep the current default module (don't repoint the default)
#     --force                reinstall over an existing envs/<V>
#     --module-only          re-render only the module file + default pointer; skip
#                            the env/container build (env must already exist). Use
#                            after a module-template change to avoid a full rebuild.
#     --dry-run              print the plan only (runnable as yourself)

set -eo pipefail

# This kit lives at infra/delta/ inside the LLMFlux repo, so ROOT is infra/delta
# and REPO_ROOT is the checkout. Living in the repo is what lets the container
# recipe below fall back to the tree's OWN src/llmflux/container/container.def
# instead of a frozen copy that silently drifts from the release.
ROOT="$(cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.." && pwd)"
REPO_ROOT="$(cd "${ROOT}/../.." && pwd)"
CONF_DIR="${ROOT}/config"
COMMON_CONF="${CONF_DIR}/llmflux-deploy.common.conf"
TEMPLATE_DIR="${ROOT}/templates"
REPO_CONTAINER_DEF="${REPO_ROOT}/src/llmflux/container/container.def"

VERSION="" SYSTEM="" CONTAINER_MODE="build" SET_DEFAULT=1 FORCE=0 DRY=0 MODULE_ONLY=0
FROM_REF=""
LFD_REPO_URL="${LFD_REPO_URL:-https://github.com/Center-for-AI-Innovation/LLMFlux}"

err() { echo "ERROR: $*" >&2; exit 1; }
usage() { sed -n '2,/^$/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --version)    VERSION="${2:-}"; shift 2;;
        --from-ref)   FROM_REF="${2:-}"; shift 2;;
        --system)     SYSTEM="${2:-}"; shift 2;;
        --container)  CONTAINER_MODE="${2:-}"; shift 2;;
        --no-default) SET_DEFAULT=0; shift;;
        --force)      FORCE=1; shift;;
        --module-only) MODULE_ONLY=1; shift;;
        --dry-run)    DRY=1; shift;;
        --help|-h)    usage;;
        *) err "Unknown argument: $1 (see --help)";;
    esac
done

[[ -n "$VERSION" ]] || err "--version is required"
[[ "$VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+([a-z0-9.-]*)?$ ]] || err "version looks malformed: $VERSION"
# A ref install is by definition not a published release, so it must never be
# what a bare `module load llmflux` resolves to. Forced rather than merely
# required, so the safe thing does not depend on the operator remembering a flag.
if [[ -n "$FROM_REF" ]]; then
    [[ "$FROM_REF" =~ ^[A-Za-z0-9._/-]+$ ]] || err "--from-ref looks malformed: $FROM_REF"
    if (( SET_DEFAULT == 1 )); then
        echo "NOTE: --from-ref implies --no-default (a ref build must not become the default)." >&2
        SET_DEFAULT=0
    fi
fi

[[ -f "$COMMON_CONF" ]] || err "missing deploy config: $COMMON_CONF"
[[ -f "${TEMPLATE_DIR}/modulefile.lua.in" ]] || err "missing module template: ${TEMPLATE_DIR}/modulefile.lua.in"
[[ -f "${TEMPLATE_DIR}/setup_kernel.py" ]] || err "missing setup_kernel.py in template dir"

# shellcheck source=/dev/null
source "$COMMON_CONF"

# Resolve the target system from the HOST (ground truth), not a hand-typed flag.
# A real install builds host-native artifacts, so the host fixes the only correct
# target; --system survives only to preview the OTHER system under --dry-run.
HOST_ARCH="$(uname -m)"
SYSTEM_FLAG="$SYSTEM"            # what (if anything) the operator typed
detected="$(llmflux_deploy_detect_system 2>/dev/null || true)"
if (( DRY == 1 )); then
    # Dry-run may preview any system: prefer an explicit --system, else the host.
    SYSTEM="${SYSTEM:-$detected}"
    [[ -n "$SYSTEM" ]] || err "could not detect host system (uname -m=${HOST_ARCH}); pass --system delta|deltaai for the dry-run"
else
    # Real run: the host decides. A --system that disagrees is a mistake, not an override.
    [[ -n "$detected" ]] || err "unrecognized host arch ${HOST_ARCH}; cannot install LLMFlux here"
    if [[ -n "$SYSTEM_FLAG" && "$SYSTEM_FLAG" != "$detected" ]]; then
        err "--system ${SYSTEM_FLAG} contradicts host arch ${HOST_ARCH} (=${detected}). Omit --system on a real run."
    fi
    SYSTEM="$detected"
fi

SYS_CONF="${CONF_DIR}/llmflux-deploy.${SYSTEM}.conf"
[[ -f "$SYS_CONF" ]] || err "unknown system '${SYSTEM}': no such config ${SYS_CONF}"
echo "Resolved system: ${SYSTEM}  (host arch ${HOST_ARCH}; $([[ -n "$SYSTEM_FLAG" ]] && echo "from --system ${SYSTEM_FLAG}" || echo auto-detected))"
# shellcheck source=/dev/null
source "$SYS_CONF"

unconfigured="$(llmflux_deploy_unconfigured)"
if [[ -n "$unconfigured" ]]; then
    echo "ERROR: system '$SYSTEM' is not fully configured — fill these in $SYS_CONF:" >&2
    echo "$unconfigured" | sed 's/^/  /' >&2
    exit 1
fi

# Belt-and-suspenders: on a real run the loaded config's arch must equal the host.
if (( DRY == 0 )) && [[ "$LFD_ARCH" != "$HOST_ARCH" ]]; then
    err "config arch mismatch: ${SYS_CONF} sets LFD_ARCH=${LFD_ARCH} but host is ${HOST_ARCH}"
fi

ENV_DIR="${LFD_ENVS}/${VERSION}"
CONT_DIR="${LFD_CONTAINERS}/${VERSION}"
CONT_IMG="${CONT_DIR}/${LFD_CONTAINER_IMAGE}"

# `--container build` fetches the release's container.def and falls back to the
# recipe in this checkout. That fallback only exists when this script runs from
# inside an LLMFlux checkout: copied anywhere else (a mirror, a tarball),
# REPO_ROOT resolves to some unrelated directory and the fallback `cp` fails
# mid-install. Refuse up front instead, under --dry-run too.
if (( MODULE_ONLY == 0 )) && [[ "$CONTAINER_MODE" == build ]] && [[ ! -f "$REPO_CONTAINER_DEF" ]]; then
    err "--container build needs this kit to run from an LLMFlux checkout, but ${REPO_CONTAINER_DEF} does not exist (resolved REPO_ROOT=${REPO_ROOT}). Run infra/delta/bin/install-llmflux.sh from a checkout, or use --container link:<version> to reuse an existing image."
fi

# A --force reinstall deletes the container image before rebuilding. Another
# version may SYMLINK its llm_processor.sif at this one — that is exactly what
# `--container link:PREV` creates, and it is the normal case (e.g.
# containers/2.0.0/llm_processor.sif -> ../1.0.0/). Deleting the target would
# leave that other version, possibly the LIVE DEFAULT, pointing at nothing, and
# there is no rollback. Checked here rather than inside the execute path so a
# --dry-run tells you it would be refused.
if (( FORCE == 1 )) && (( MODULE_ONLY == 0 )) && [[ -e "$CONT_IMG" && ! -L "$CONT_IMG" ]]; then
    _tgt="$(realpath "$CONT_IMG")"
    _dependents=()
    for _other in "${LFD_CONTAINERS}"/*/llm_processor.sif; do
        [[ -L "$_other" ]] || continue
        [[ "$_other" == "$CONT_IMG" ]] && continue
        [[ "$(realpath "$_other" 2>/dev/null)" == "$_tgt" ]] \
            && _dependents+=("$(basename "$(dirname "$_other")")")
    done
    if (( ${#_dependents[@]} > 0 )); then
        err "refusing --force: ${CONT_IMG} is the image that version(s) $(IFS=', '; echo "${_dependents[*]}") symlink to. Deleting it would break them, possibly including the live default. Reinstall or re-point those versions first, or build this one elsewhere and use --container link:."
    fi
fi
MODULE_DST="${LFD_MODULES}/${VERSION}.lua"
MODULERC_DST="${LFD_MODULES}/.modulerc.lua"
KERNEL_DST="${LFD_KERNEL_DIR}/setup_kernel.py"

echo "==================================================================="
echo " install-llmflux: version=${VERSION} system=${SYSTEM} arch=${LFD_ARCH}"
echo " mode: $([[ $DRY -eq 1 ]] && echo DRY-RUN || echo EXECUTE)   $([[ $MODULE_ONLY -eq 1 ]] && echo '(module-only refresh)' || echo "container: ${CONTAINER_MODE}")"
echo " env : ${ENV_DIR}"
echo " as  : ${LFD_SVC_USER}   (run under: impersonate ${LFD_SVC_USER})"
echo "==================================================================="

# run CMD... — echo the step; execute unless dry-run.
run() { echo "  + $*"; (( DRY == 1 )) || "$@"; }
# runsh 'shell string' — for steps needing shell features (source, redirects).
runsh() { echo "  + $1"; (( DRY == 1 )) || bash -c "$1"; }

# Safety: a real run must be the service user (impersonation).
if (( DRY == 0 )); then
    me="$(id -un)"
    [[ "$me" == "$LFD_SVC_USER" ]] || err "must run as ${LFD_SVC_USER} (currently ${me}). Use: /sw/admin/scripts/impersonate ${LFD_SVC_USER}"
    if (( MODULE_ONLY == 1 )); then
        [[ -d "$ENV_DIR" ]] || err "--module-only needs an existing env at ${ENV_DIR} (run a full install first)"
    elif [[ -e "$ENV_DIR" ]]; then
        (( FORCE == 1 )) || err "env already exists: ${ENV_DIR} (refusing to clobber; pass --force to override)"
        # --force means genuinely reinstall. Step 3 runs the Miniforge installer as
        # `bash <installer> -b -p "$ENV_DIR"`, which aborts on a non-empty existing
        # prefix — so skipping the guard is not enough. Remove the old env and any
        # half-built container artifacts first, so the rebuild starts clean.
        echo "--force: removing existing env ${ENV_DIR} + stale container artifacts in ${CONT_DIR}"
        rm -rf "$ENV_DIR"
        rm -f "$CONT_IMG" "${CONT_DIR}/container.def"
    fi
fi

echo "--- 1. directory tree ---"
run mkdir -p "$LFD_ENVS" "$CONT_DIR" "$LFD_MODULES" "$LFD_KERNEL_DIR"

if (( MODULE_ONLY == 0 )); then
echo "--- 2. setup-kernel script (shared, installed once) ---"
if (( DRY == 1 )) || [[ ! -f "$KERNEL_DST" ]]; then
    run cp -p "${TEMPLATE_DIR}/setup_kernel.py" "$KERNEL_DST"
    run chmod 0755 "$KERNEL_DST"
else
    echo "  (present: $KERNEL_DST)"
fi

if [[ -n "$FROM_REF" ]]; then
    LFD_PIP_SPEC="llmflux @ git+${LFD_REPO_URL}@${FROM_REF}"
    LFD_PIP_SOURCE="git-ref:${FROM_REF}"
    echo "--- 3. fresh conda env + niceties + llmflux from ref ${FROM_REF} ---"
    echo "    (NOT from PyPI; env/module named ${VERSION}, not set as default)"
else
    LFD_PIP_SPEC="llmflux==${VERSION}"
    LFD_PIP_SOURCE="pypi"
    echo "--- 3. fresh conda env + niceties + llmflux ${VERSION} ---"
fi
run bash "$LFD_MINIFORGE" -b -p "$ENV_DIR"
# One activation: conda-forge niceties, then llmflux via pip. Miniforge already
# ships a current conda with the libmamba solver, so no update/config step.
# PYTHONNOUSERSITE=1 here is load-bearing, not hygiene. A conda env honours the
# invoking user's ~/.local site-packages (ENABLE_USER_SITE is True, unlike in a
# venv), so pip treats anything already present in the SERVICE ACCOUNT's user
# site as "already satisfied" and silently omits it from the env. The module
# then sets PYTHONNOUSERSITE=1 for users, hiding exactly those packages, so
# every import of them fails at runtime while the install reported success.
# Observed on Delta 2.0.0: pydantic, pydantic-core, python-dotenv, click,
# annotated-types and typing-inspection were all skipped this way, leaving
# `llmflux --version` producing nothing.
runsh "source '${ENV_DIR}/bin/activate' && export PYTHONNOUSERSITE=1 && conda install -y ${LFD_NICETIES} && pip install '${LFD_PIP_SPEC}'"
# Gate the install on a consistent dependency graph. pip exits 0 having skipped
# user-site-satisfied packages, so pip's own success is not evidence the env
# works; `pip check` is what turns that silent failure into a loud one. runsh
# uses bash -c under `set -e`, so a non-empty pip check aborts the install
# before a broken env can be made the default.
runsh "source '${ENV_DIR}/bin/activate' && export PYTHONNOUSERSITE=1 && pip check"
# Provenance: without this there is no way to tell later whether an env came
# from PyPI or from a git ref, which is exactly the question worth asking of an
# env that behaves oddly.
runsh "printf 'installed_at=%s\nsource=%s\nspec=%s\nrequested_version=%s\nby=%s\n' \
    \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\" \"${LFD_PIP_SOURCE}\" \
    \"${LFD_PIP_SPEC}\" \"${VERSION}\" \"$(id -un)\" > '${ENV_DIR}/.llmflux-provenance'"
# setup-kernel: register the env as a Jupyter kernel (users run it post-load).
run ln -sf "$KERNEL_DST" "${ENV_DIR}/bin/setup-kernel"

echo "--- 4. container (${CONTAINER_MODE}) ---"
case "$CONTAINER_MODE" in
    build)
        # Isolate the build from login-node /tmp and the service account's home.
        # `apptainer build` stages a multi-GB sandbox + squashfs and caches the OCI
        # layers; with no APPTAINER_TMPDIR/CACHEDIR it falls back to /tmp and
        # ~/.apptainer, which vary per login node and can fill mid-build. When the
        # system config names a build-scratch dir, pin both there (large, stable,
        # service-user-owned) so the build never depends on transient node state.
        if [[ -n "${LFD_BUILD_TMPDIR:-}" ]]; then
            export APPTAINER_TMPDIR="${LFD_BUILD_TMPDIR}/tmp"
            export APPTAINER_CACHEDIR="${LFD_BUILD_TMPDIR}/cache"
            echo "  build staging: APPTAINER_TMPDIR=${APPTAINER_TMPDIR}  APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR}"
            run mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"
        else
            echo "  build staging: LFD_BUILD_TMPDIR unset — using apptainer defaults (/tmp + ~/.apptainer)"
        fi
        # Prefer the release tag's container.def; fall back to the recipe in THIS
        # checkout (infra/delta ships inside the repo, so it is right here).
        #
        # The recipe lives at src/llmflux/container/container.def upstream, NOT at
        # the repo root. This URL was wrong until 2026-08-31 and 404'd on every
        # ref (v0.1.5, v1.0.0, main all verified), so the `||` fallback fired
        # every time and every deployed image was built from the frozen local
        # template rather than the release's own recipe. Both deployed
        # container.def files are cmp-identical to the template with mtime
        # preserved, which is the fingerprint of `cp -p`, not of a fetch.
        #
        # The divergence was benign for 0.1.5/1.0.0: the only upstream-only line
        # is a sed patch for prometheus-fastapi-instrumentator's route
        # introspection, and the version the image actually installs (8.0.2) has
        # no `route_name = route.path` line for it to match — verified inside the
        # deployed .sif. It would not stay benign, so the fallback is now loud.
        #
        # The fallback is the repo's own recipe at the ref you have checked out,
        # NOT a frozen copy in the kit. If that ref is the release being
        # deployed the two are identical; if it is not, the diff below says so.
        runsh "curl -fsSL -o '${CONT_DIR}/container.def' 'https://raw.githubusercontent.com/Center-for-AI-Innovation/LLMFlux/v${VERSION}/src/llmflux/container/container.def' \
                || { echo \"WARNING: could not fetch container.def for v${VERSION} from upstream; falling back to this checkout's own recipe ${REPO_CONTAINER_DEF}. The built image will NOT reflect the release's own recipe — diff the two before trusting the build.\" >&2; cp -p '${REPO_CONTAINER_DEF}' '${CONT_DIR}/container.def'; }"
        runsh "diff -u '${REPO_CONTAINER_DEF}' '${CONT_DIR}/container.def' || echo 'NOTE: fetched recipe differs from the recipe in this checkout (above). Expected when the checked-out ref is not the release being deployed; review any functional difference.'"
        run apptainer build "$CONT_IMG" "${CONT_DIR}/container.def"
        ;;
    link:*)
        PREV="${CONTAINER_MODE#link:}"
        [[ -n "$PREV" ]] || err "--container link:PREV requires a previous version"
        run ln -s "../${PREV}/${LFD_CONTAINER_IMAGE}" "$CONT_IMG"
        ;;
    *) err "--container must be build or link:PREV (got: ${CONTAINER_MODE})";;
esac
else
    echo "--- 2-4. setup-kernel / env / container — skipped (--module-only) ---"
fi

echo "--- 5. module file (default=$([[ $SET_DEFAULT -eq 1 ]] && echo yes || echo no)) ---"
if (( DRY == 1 )); then
    echo "  + render ${TEMPLATE_DIR}/modulefile.lua.in -> ${MODULE_DST}"
else
    sed -e "s|@VERSION@|${VERSION}|g" \
        -e "s|@HOST_ENV@|${ENV_DIR}|g" \
        -e "s|@CONTAINERS_DIR@|${CONT_DIR}|g" \
        "${TEMPLATE_DIR}/modulefile.lua.in" > "$MODULE_DST"
    echo "  + rendered ${MODULE_DST}"
fi
run chmod 644 "$MODULE_DST"

# Default version is set via .modulerc.lua (module_version). Lmod ignores a bare
# .version/ModuleVersion file and just picks the highest version, so an explicit
# module_version is required for the default to be controllable — and for
# --no-default to mean anything (leave the existing pointer untouched).
if (( SET_DEFAULT == 1 )); then
    if (( DRY == 1 )); then
        echo "  + write ${MODULERC_DST} (module_version llmflux/${VERSION} default)"
    else
        printf -- 'module_version("llmflux/%s","default")\n' "$VERSION" > "$MODULERC_DST"
        echo "  + wrote ${MODULERC_DST}"
    fi
    run chmod 644 "$MODULERC_DST"
else
    echo "  (--no-default: leaving existing default pointer ${MODULERC_DST} unchanged)"
fi

echo "--- 6. permissions (readable by all) ---"
if (( MODULE_ONLY == 0 )); then
    run chmod -R a+rX "$ENV_DIR" "$CONT_DIR"
fi
# The module tree must be world-traversable/readable: users — and Lmod resolving
# a default-MODULEPATH symlink into this tree — reach it as arbitrary uids. chmod
# the structural dirs a+rX (non-recursive, so other versions' envs aren't
# re-touched); the version .lua + .modulerc.lua are already 0644.
run chmod a+rX "$LFD_BASE" "$LFD_ENVS" "$LFD_CONTAINERS" "$LFD_MODULEPATH" "$LFD_MODULES" "$LFD_KERNEL_DIR"

echo
echo "==================================================================="
if (( DRY == 1 )); then
    echo " DRY-RUN only — nothing changed. Re-run as ${LFD_SVC_USER} without --dry-run."
else
    echo " Install complete: llmflux/${VERSION}"
fi
cat <<EOF
 Validate on a compute node:
   module load llmflux/${VERSION}        # on the global MODULEPATH already; no 'module use' needed
   llmflux --version && llmflux show-models
   # register this env as a Jupyter kernel (optional):
   conda activate ${ENV_DIR} && setup-kernel
   CONTAINER=${CONT_IMG}
   apptainer exec --nv \$CONTAINER python3 -c 'import torch,vllm;print(torch.__version__, vllm.__version__)'
===================================================================
EOF
