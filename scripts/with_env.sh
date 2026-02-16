#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [ -f "/opt/conda/etc/profile.d/conda.sh" ]; then
  # shellcheck source=/dev/null
  source "/opt/conda/etc/profile.d/conda.sh"
elif command -v conda >/dev/null 2>&1; then
  CONDA_BASE="$(conda info --base)"
  # shellcheck source=/dev/null
  source "${CONDA_BASE}/etc/profile.d/conda.sh"
else
  echo "ERROR: conda not found" >&2
  exit 1
fi

conda activate base

VENV_PATH="${REPO_ROOT}/.venv"
if [ ! -d "${VENV_PATH}" ]; then
  python -m venv "${VENV_PATH}"
fi
# shellcheck source=/dev/null
source "${VENV_PATH}/bin/activate"

if [ "$#" -eq 0 ]; then
  exec "$SHELL"
else
  exec "$@"
fi
