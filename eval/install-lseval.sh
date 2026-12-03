#!/usr/bin/env bash
set -euo pipefail

EVAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${EVAL_DIR}/.venv"
PYTHON="${VENV_DIR}/bin/python"
# Pinned commit (immutable) on lightspeed-evaluation main.
REF=7e03b98f7cfddea2c87d276fee56944ceaa59903

# Remove the incomplete environment on failure so the installing tests retry
cleanup() { rm -rf "${VENV_DIR}"; }
trap cleanup ERR

uv venv --python 3.12 "${VENV_DIR}"
uv pip install --python "${PYTHON}" --no-deps \
  "git+https://github.com/lightspeed-core/lightspeed-evaluation.git@${REF}"
uv pip install --python "${PYTHON}" \
  -r "https://raw.githubusercontent.com/lightspeed-core/lightspeed-evaluation/${REF}/requirements.txt"

trap - ERR
