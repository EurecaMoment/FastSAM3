#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == -h || "${1:-}" == --help ]]; then
    printf '%s\n' 'Usage: bash scripts/setup_api.sh [conda-environment-name]' \
        'Default environment: fastsam3 (override with SAM3_CONDA_ENV).' \
        'Creates/updates a Conda environment, installs CUDA PyTorch and the API, and creates .env.'
    exit 0
fi
if (( $# > 1 )); then
    printf '%s\n' 'Expected at most one Conda environment name.' >&2
    exit 2
fi

api_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
api_env="${1:-${SAM3_CONDA_ENV:-fastsam3}}"
source "$api_root/scripts/api_conda.sh"
init_api_conda
if conda activate "$api_env" 2>/dev/null; then
    conda env update --name "$api_env" --file "$api_root/environment.yml"
else
    conda env create --name "$api_env" --file "$api_root/environment.yml"
fi
conda activate "$api_env"
cd -- "$api_root"

# CUDA wheels include user-space CUDA libraries. The NVIDIA driver is supplied
# by the host; no Slurm, system service, or root-level package install is needed.
python -m pip install torch==2.10.0 torchvision==0.25.0 \
    --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e "$api_root[api]"
python -m pip check

umask 077
python - <<'PY'
import secrets
from pathlib import Path

try:
    with Path('.env').open('x') as output:
        template = Path('.env.example').read_text()
        output.write(template.replace('replace-with-a-long-random-secret', secrets.token_urlsafe(32)))
    print('Created .env with a random API key. Existing configurations are never overwritten.')
except FileExistsError:
    print('Kept the existing .env configuration.')
PY

printf '\n%s\n' 'API environment installed. Download the gated SAM 3 checkpoint after accepting its model terms:' \
    "  conda activate $api_env" \
    '  hf auth login' \
    '  hf download facebook/sam3 sam3.pt --local-dir checkpoints' \
    'Then start the service:' \
    "  SAM3_CONDA_ENV=$api_env bash scripts/start_api.sh"
