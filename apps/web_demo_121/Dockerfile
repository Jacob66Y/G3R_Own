FROM harbor.lightions.ai/g3r/genrecon-system@sha256:ca7835c706569e72d13463c1ab6422c8832c9880f4a27182506f4e2c5a3ff7d4 AS app
LABEL org.opencontainers.image.title="GenRecon 121 web and reconstruction with shared runtime" \
      org.opencontainers.image.version="2026-12-03-121"
COPY code/app/ /opt/genrecon-demo/
COPY code/research/ /opt/genrecon-release/research/
COPY runtime/ampere/flex_gemm/ /opt/genrecon-release/ampere/flex_gemm/
COPY runtime/ampere/cumesh/ /opt/genrecon-release/ampere/cumesh/
COPY runtime/ampere/o_voxel/ /opt/genrecon-release/ampere/o_voxel/
COPY runtime/helpers/20682edecc19563a11bc41c2898fcc86ee99815b1a2cd52df67d9a484bacf763/ss_coordinate_encoding.py /opt/genrecon-release/research/mnt/afs/yangjiarui/projects/reverse_genrecon_v2_cluster/scripts/
COPY runtime/link_weights.py /opt/genrecon-release/link_weights.py
COPY runtime/app-jfs-entrypoint.sh /usr/local/bin/genrecon-entrypoint
ENV PATH=/mnt/afs/yangjiarui/envs/miniconda3/envs/genrecon/bin:$PATH \
    LD_LIBRARY_PATH=/mnt/afs/yangjiarui/envs/miniconda3/envs/genrecon/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64 \
    PYTHONPATH=/opt/genrecon-demo:/mnt/afs/yangjiarui/projects/GenRecon \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    DEMO_DATA=/data CUDA_HOME=/usr/local/cuda
EXPOSE 7860
VOLUME ["/data"]
WORKDIR /opt/genrecon-demo
HEALTHCHECK --interval=15s --start-period=10m --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/api/health', timeout=3)"
ENTRYPOINT ["/usr/local/bin/genrecon-entrypoint"]
CMD ["python", "-m", "uvicorn", "demo.server:app", "--host", "0.0.0.0", "--port", "7860"]

FROM harbor.lightions.ai/g3r/genrecon-video-base@sha256:15097d0aa351affa0d73c436a19b7736f0e5d6d3aff5d620eb861b028f1133b8 AS video
LABEL org.opencontainers.image.title="GenRecon 121 video runner multiview-v3" \
      org.opencontainers.image.version="2026-12-03-121"
COPY code/video-runner-v3/pipeline/ /opt/pipeline/
COPY code/video-runner-v3/runner.py /opt/video-runner.py
COPY code/video-runner-v3/video_options.py /opt/video_options.py
COPY code/da3/ /opt/g3r-da3/source/
COPY runtime/da3/deps/ /opt/g3r-da3/deps/
COPY runtime/da3/colmap/ /opt/g3r-da3/colmap/
ENV PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
WORKDIR /opt/pipeline
HEALTHCHECK --interval=20s --timeout=5s CMD python -c "import socket; s=socket.socket(socket.AF_UNIX); s.connect('/run/g3r-video/runner.sock'); s.sendall(b'GET /health HTTP/1.0\r\n\r\n'); assert s.recv(128).startswith(b'HTTP/1.0 200')"
ENTRYPOINT ["/opt/conda/envs/glob3r/bin/python", "-u", "/opt/video-runner.py"]
CMD []
