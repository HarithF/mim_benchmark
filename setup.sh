#!/usr/bin/env bash
# Fetch mimir-frontend next to this repo and build it (MimIR, its plugins and
# the Python environment), so that FRONTEND's default (../mimir-frontend) works.
#
#   ./setup.sh                                  clone (if missing) + bootstrap
#   FRONTEND_REF=main ./setup.sh                another commit, branch or tag
#   FRONTEND=/path/to/checkout ./setup.sh       use / create a checkout elsewhere
#
# Needs git, uv, cmake and GCC 15 or newer (see mimir-frontend's README).
set -euo pipefail

BENCH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FRONTEND="${FRONTEND:-$(cd "$BENCH_ROOT/.." && pwd)/mimir-frontend}"
FRONTEND_URL="${FRONTEND_URL:-https://github.com/HarithF/mimir-frontend.git}"
# Commit 69643198abf04cf806face8bd55ac78d340c78cb of branch art-eval.
FRONTEND_REF="${FRONTEND_REF:-69643198abf04cf806face8bd55ac78d340c78cb}"
# The MimIR plugins its bootstrap_mimir.sh fetches, at the commits of the same build.
export MIMIR_TORCH_PLUGIN_REF="${MIMIR_TORCH_PLUGIN_REF:-660f049839030a38798997ffbbdbb95c2cabef5d}"   # branch art-eval
export MIMIR_RUNTIME_PLUGIN_REF="${MIMIR_RUNTIME_PLUGIN_REF:-abd38e34e17bd1fed8af4a0abfa4d585e25edd9d}" # branch feat/ll-emit
export MIM_MLIR_REF="${MIM_MLIR_REF:-3bfa86f312769a5389547978a383e297180e4311}"                     # branch mimir-frontend-dev

if [[ -d "$FRONTEND/.git" ]]; then
  echo "==> using existing checkout $FRONTEND ($(git -C "$FRONTEND" rev-parse --abbrev-ref HEAD))"
else
  echo "==> cloning $FRONTEND_URL ($FRONTEND_REF) -> $FRONTEND"
  git clone -q "$FRONTEND_URL" "$FRONTEND"
  git -C "$FRONTEND" fetch -q origin "$FRONTEND_REF"
  git -C "$FRONTEND" checkout -q --detach FETCH_HEAD
fi

echo "==> bootstrapping mimir-frontend"
cd "$FRONTEND"
./scripts/bootstrap_mimir.sh
# bootstrap builds the `mim` Python binding; build the rest of MimIR too, so the
# MLIR emitter plugin is present.
cmake --build MimIR/build -j "${MIMIR_BUILD_JOBS:-8}"
uv run --no-sync python -c "import mim, mimir_frontend.backend; print('mimir-frontend ready')"

if [[ "$FRONTEND" != "$(cd "$BENCH_ROOT/.." && pwd)/mimir-frontend" ]]; then
  echo "note: export FRONTEND=$FRONTEND before running ./run.sh"
fi
