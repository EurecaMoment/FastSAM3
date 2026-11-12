#!/usr/bin/env bash
# Shared by the standalone Bash setup and startup scripts.

init_api_conda() {
    local conda_program="${CONDA_EXE:-conda}"
    local conda_base
    if ! command -v "$conda_program" >/dev/null 2>&1; then
        printf '%s\n' 'Conda was not found. Put conda on PATH or set CONDA_EXE to its executable.' >&2
        return 1
    fi
    conda_base=$("$conda_program" info --base) || return
    # Initialize Conda within this script, including non-interactive SSH shells.
    source "$conda_base/etc/profile.d/conda.sh"
}
