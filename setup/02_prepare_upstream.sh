#!/bin/bash
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$HERE/setup/env.sh"
COMMIT=$(python -c "import sys; sys.path.insert(0,'$HERE'); from jrepro.upstream import UPSTREAM_COMMIT as c; print(c)")
URL=$(python -c "import sys; sys.path.insert(0,'$HERE'); from jrepro.upstream import UPSTREAM_URL as u; print(u)")
if [ ! -d "$JENGA_AE_DIR/.git" ]; then
  git clone "$URL" "$JENGA_AE_DIR"
fi
cd "$JENGA_AE_DIR"
git fetch -q origin || true
HEAD=$(git rev-parse HEAD)
if [ "$HEAD" != "$COMMIT" ]; then
  if [ -n "$(git status --porcelain -- src)" ]; then echo "!! $JENGA_AE_DIR has local changes; use a fresh directory"; exit 1; fi
  git checkout -q "$COMMIT"
fi
PATCH="$HERE/upstream/patches/core/0001-selection-policy-hook.patch"
if git apply --check -R "$PATCH" 2>/dev/null; then
  echo "core patch already applied"
else
  git apply --check "$PATCH" && git apply "$PATCH" && echo "core patch applied"
fi
pip install -e . >/dev/null
cd "$HERE" && python -c "from jrepro.upstream import verify_upstream; i = verify_upstream(); print('verified:', i['commit'], sorted(i['modified_files']))"
mkdir -p "$CKPT_DIR" "$AUTHORS_DATASET_DIR" 2>/dev/null || true
echo "authors' code ready at $JENGA_AE_DIR (commit $(git rev-parse --short HEAD), core patch applied)"
echo "Next: place/download the authors' checkpoints and dataset (CLUSTER_RUN_GUIDE.md section 3)."
