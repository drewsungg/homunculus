#!/bin/bash
# Lets a homunculus service in WSL start its simulator worker under a Windows Python, for an Isaac Sim that is
# installed on Windows. Pass this file as the backend's `python`:
#
#   export ISAACSIM_WINDOWS_PYTHON=/mnt/d/isaacsim/env/Scripts/python.exe
#   export OMNI_KIT_ACCEPT_EULA=YES    # only if you accept NVIDIA's licence; without it Isaac Sim asks and waits
#   homunculus service start --backend isaacsim --backend-arg python=$PWD/scripts/wsl-windows-python.sh
#
# The backend runs `<python> <worker.py> --sim isaac --connect 127.0.0.1:PORT`. Windows cannot open a WSL path,
# so the worker's path is translated, and WSLENV carries the two variables the worker needs across. The worker
# reaches the backend's socket through WSL's localhost forwarding, which is on by default.
set -e
if [ -z "$ISAACSIM_WINDOWS_PYTHON" ]; then
    echo "set ISAACSIM_WINDOWS_PYTHON to the python.exe of the Windows Isaac Sim environment" >&2
    exit 2
fi
script=$(wslpath -w "$1")
shift
export WSLENV="HOMUNCULUS_ISAACSIM_TOKEN:OMNI_KIT_ACCEPT_EULA:${WSLENV}"
exec "$ISAACSIM_WINDOWS_PYTHON" "$script" "$@"
