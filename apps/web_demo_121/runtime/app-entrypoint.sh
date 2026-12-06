#!/usr/bin/env bash
set -euo pipefail
python /opt/genrecon-release/link_weights.py
exec /opt/nvidia/nvidia_entrypoint.sh "$@"
