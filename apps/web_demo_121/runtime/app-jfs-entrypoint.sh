#!/usr/bin/env bash
set -euo pipefail
runtime=/opt/genrecon-release
environment=/mnt/afs/yangjiarui/envs/miniconda3/envs/genrecon
if [[ ! -f "$runtime/runtime-ready" ]]; then
    test -r /g3r/runtime/rootfs.tar
    printf 'Restoring frozen 121 runtime from JFS-HDD.\n'
    tar -xf /g3r/runtime/rootfs.tar -C /
    site_packages="$environment/lib/python3.10/site-packages"
    for extension in flex_gemm cumesh o_voxel; do
        if [[ -d "$site_packages/$extension" ]]; then rm -r "$site_packages/$extension"; fi
        cp -a "$runtime/ampere/$extension" "$site_packages/$extension"
    done
    cp -a "$runtime/research/." /
    touch "$runtime/runtime-ready"
fi
"$environment/bin/python" "$runtime/link_weights.py"
exec /opt/nvidia/nvidia_entrypoint.sh "$@"
