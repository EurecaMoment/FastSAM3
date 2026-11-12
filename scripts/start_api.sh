#!/usr/bin/env bash
set -euo pipefail

api_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
api_env="${SAM3_CONDA_ENV:-fastsam3}"
source "$api_root/scripts/api_conda.sh"
init_api_conda
if ! conda activate "$api_env"; then
    printf '%s\n' "Create the API environment first: bash scripts/setup_api.sh $api_env" >&2
    exit 1
fi
cd -- "$api_root"

# Configuration and GPU selection happen before Python imports torch.
# exec preserves the process PID and forwards Ctrl+C/SIGTERM to the API server.
exec python -u -m sam3.api "$@"
