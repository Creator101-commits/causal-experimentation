#!/usr/bin/env bash
# Archive the source tree, version the private Kaggle source dataset, push the
# kernel, poll until it finishes, and download outputs to artifacts/kaggle/<ts>/.
# Kernel and dataset ids come from kaggle/kernel-metadata.json so this script
# is portable across repos. Works with or without a .git directory: when git is
# absent the tree is hashed into a deterministic source digest instead of a SHA.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

KAGGLE_BIN="${KAGGLE_BIN:-$HOME/.local/bin/kaggle}"
SMOKE=0
if [ "${1:-}" = "--smoke" ]; then
  SMOKE=1
fi
META="${KAGGLE_META:-}"
if [ -z "$META" ]; then
  if [ "$SMOKE" -eq 1 ]; then
    META="kaggle_smoke/kernel-metadata.json"
  else
    META="kaggle/kernel-metadata.json"
  fi
fi
KERNEL_ID="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["id"])' "$META")"
SRC_DATASET="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["dataset_sources"][0])' "$META")"
SRC_TITLE="$(basename "$SRC_DATASET")"
TS="$(date +%Y%m%d-%H%M%S)"
OUT_DIR="artifacts/kaggle/${TS}"
PROPAGATION_WAIT="${KAGGLE_PROPAGATION_WAIT:-300}"

# Resolve the source identity: git SHA when a repo is present, otherwise a
# deterministic digest over the packaged files so stale mounts are still caught.
SHA=""
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  SHA="$(git rev-parse HEAD)"
  if [ -n "$(git status --porcelain)" ]; then
    echo "warning: working tree is dirty; the dataset reflects HEAD ($SHA) only" >&2
  fi
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

mkdir -p "$TMP/ds"

# Stage the source tree. Prefer git archive (tracked files only); otherwise copy
# the repo excluding heavy/generated directories.
if [ -n "$SHA" ]; then
  git archive HEAD | tar -x -C "$TMP/ds"
else
  echo "no .git; staging working tree directly" >&2
  tar --exclude='./.git' --exclude='./.venv' --exclude='./artifacts' \
      --exclude='./__pycache__' --exclude='./.pytest_cache' \
      --exclude='./.mypy_cache' --exclude='./.ruff_cache' \
      --exclude='.DS_Store' --exclude='*.pyc' -cf - . | tar -xf - -C "$TMP/ds"
  # Deterministic digest over staged source + packaging files (macOS & Linux).
  if command -v shasum >/dev/null 2>&1; then
    HASH_CMD="shasum -a 256"
  else
    HASH_CMD="sha256sum"
  fi
  SHA="$(cd "$TMP/ds" && find . -type f \
      ! -path './artifacts/*' ! -path './.venv/*' ! -name '.DS_Store' \
      -print0 | sort -z | xargs -0 $HASH_CMD \
      | $HASH_CMD | awk '{print $1}')"
fi

# Always ship README.md and LICENSE alongside the source (they may be untracked
# or absent from a shallow archive).
for f in README.md LICENSE LICENSE.md; do
  if [ -f "$REPO_ROOT/$f" ] && [ ! -f "$TMP/ds/$f" ]; then
    cp "$REPO_ROOT/$f" "$TMP/ds/$f"
  fi
done

cat > "$TMP/ds/dataset-metadata.json" <<EOF
{"title": "${SRC_TITLE}", "id": "${SRC_DATASET}", "licenses": [{"name": "other"}]}
EOF
cat > "$TMP/ds/run_info.json" <<EOF
{"git_sha": "${SHA}", "source_digest": "${SHA}", "created_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"}
EOF

if "$KAGGLE_BIN" datasets status "$SRC_DATASET" >/dev/null 2>&1; then
  echo "versioning existing dataset $SRC_DATASET"
  "$KAGGLE_BIN" datasets version -p "$TMP/ds" -m "src ${SHA}" -r tar -q
else
  echo "creating dataset $SRC_DATASET"
  "$KAGGLE_BIN" datasets create -p "$TMP/ds" -r tar -q
fi

# Wait for the dataset version to finish processing.
DATASET_READY=0
for _ in $(seq 1 60); do
  STATUS="$("$KAGGLE_BIN" datasets status "$SRC_DATASET" 2>/dev/null || echo unknown)"
  echo "dataset status: $STATUS"
  case "$STATUS" in
    *ready*|*complete*) DATASET_READY=1; break ;;
  esac
  sleep 10
done
if [ "$DATASET_READY" -ne 1 ]; then
  echo "error: source dataset $SRC_DATASET did not become ready" >&2
  exit 1
fi

# "ready" precedes mount propagation by minutes; kernels pushed too early mount
# the previous dataset version and fail the git_sha/source-digest guard.
echo "waiting ${PROPAGATION_WAIT}s for dataset mount propagation"
sleep "$PROPAGATION_WAIT"

PUSH_DIR="$(dirname "$META")"
echo "pushing kernel $KERNEL_ID from $PUSH_DIR"
"$KAGGLE_BIN" kernels push -p "$PUSH_DIR"

# Poll kernel status until a terminal state; bounded by the loop count.
TERMINAL=""
for _ in $(seq 1 240); do
  STATUS="$("$KAGGLE_BIN" kernels status "$KERNEL_ID" 2>&1 || echo "status-poll-error")"
  echo "kernel status: $STATUS"
  case "$STATUS" in
    *COMPLETE*|*ERROR*|*CANCEL*) TERMINAL="$STATUS"; break ;;
  esac
  sleep 30
done

mkdir -p "$OUT_DIR"
echo "downloading kernel output to $OUT_DIR"
"$KAGGLE_BIN" kernels output "$KERNEL_ID" -p "$OUT_DIR"

# Guard against the dataset-version race: the run must reflect the staged SHA.
MANIFEST="$(find "$OUT_DIR" -path '*/benchmark*/manifest.json' | sort | head -1)"
if [ -n "$MANIFEST" ] && [ -f "$MANIFEST" ]; then
  RUN_SHA="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("git_sha",""))' "$MANIFEST")"
  if [ "$RUN_SHA" != "$SHA" ]; then
    echo "error: run manifest git_sha=$RUN_SHA does not match staged $SHA" >&2
    exit 1
  fi
fi

case "$TERMINAL" in
  *COMPLETE*) ;;
  *)
    echo "error: kernel did not complete (status: ${TERMINAL:-poll-timeout})" >&2
    exit 1
    ;;
esac

echo "done: kernel=$KERNEL_ID sha=$SHA out=$OUT_DIR"
