#!/usr/bin/env bash
set -euo pipefail

runtime_root=$(cd "$(dirname "$0")" && pwd)
image=${G3R_VIDEO_IMAGE:-glob3r-boxfusion:video-20261119}
name=${G3R_VIDEO_CONTAINER:-g3r-video-runner}
gpu=${G3R_VIDEO_GPU:-1}
weights=${G3R_VIDEO_WEIGHTS:-/mnt/jfs-hdd/datasets/work/model-weights}
volume=${G3R_DATA_VOLUME:-genrecon-demo-data}
options_file=${G3R_VIDEO_OPTIONS_FILE:-$runtime_root/video_options.py}
da3_runtime=${G3R_DA3_RUNTIME:-/home/lightions/g3r-da3-runtime}
mkdir -p "$runtime_root/socket"

docker image inspect "$image" >/dev/null
docker volume inspect "$volume" >/dev/null
test -f "$options_file"
for weight in glob3r/{pytorch_model.bin,dino_salad.ckpt,dinov2_vitb14_pretrain.pth,dinov2_vitb14_reg4_pretrain.pth} \
    boxfusion/{cutr_rgbd.pth,open_clip_pytorch_model.bin}; do
    if [[ ! -r "$weights/$weight" || ! -s "$weights/$weight" ]]; then
        printf 'Missing model weight: %s\n' "$weights/$weight" >&2
        exit 1
    fi
done

overlays=()
for file in "$runtime_root"/pipeline/*.py; do
    overlays+=(--mount "type=bind,src=$file,dst=/opt/pipeline/${file##*/},readonly")
done
if [[ -d "$da3_runtime" ]]; then
    overlays+=(--mount "type=bind,src=$da3_runtime,dst=/opt/g3r-da3,readonly")
fi
docker run -d --name "$name" --restart unless-stopped \
    --network none --gpus "device=$gpu" --cpus 8 --memory 64g --shm-size 6g \
    --ulimit nofile=65536:65536 --log-opt max-size=10m --log-opt max-file=3 \
    --mount "type=volume,src=$volume,dst=/data" \
    --mount "type=bind,src=$runtime_root/socket,dst=/run/g3r-video" \
    --mount "type=bind,src=$runtime_root/runner.py,dst=/opt/video-runner.py,readonly" \
    --mount "type=bind,src=$options_file,dst=/opt/video_options.py,readonly" \
    --mount "type=bind,src=$weights,dst=/mnt/jfs-hdd/datasets/work/model-weights,readonly" \
    "${overlays[@]}" \
    --health-cmd 'python -c "import socket; s=socket.socket(socket.AF_UNIX); s.connect(\"/run/g3r-video/runner.sock\"); s.sendall(b\"GET /health HTTP/1.0\r\n\r\n\"); assert s.recv(128).startswith(b\"HTTP/1.0 200\")"' \
    --health-interval 20s --health-timeout 5s \
    --entrypoint /opt/conda/envs/glob3r/bin/python \
    "$image" -u /opt/video-runner.py
