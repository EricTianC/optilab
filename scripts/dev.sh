#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OPTILAB_API_PORT="${OPTILAB_API_PORT:-8000}"
ui_port="${OPTILAB_UI_PORT:-5173}"

if [[ ! -x .venv/bin/uvicorn || ! -f frontend/node_modules/vite/bin/vite.js ]] || ! command -v node >/dev/null; then
  printf 'Missing local dependencies. See the setup steps in README.md.\n' >&2
  exit 1
fi

# Launch the server processes directly so cleanup does not leave npm children behind.
pids=()
cleanup() {
  if ((${#pids[@]})); then
    kill "${pids[@]}" 2>/dev/null || true
    wait "${pids[@]}" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

.venv/bin/uvicorn optilab.api.server:app --host 127.0.0.1 --port "$OPTILAB_API_PORT" &
pids+=("$!")
(
  cd frontend
  exec node node_modules/vite/bin/vite.js --host 127.0.0.1 --port "$ui_port" --strictPort
) &
pids+=("$!")

# If either server exits, stop the other and preserve the exit status.
wait -n
