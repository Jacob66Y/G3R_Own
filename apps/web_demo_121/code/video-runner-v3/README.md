# G3R 视频预处理服务

`start.sh` 使用 `glob3r-boxfusion:video-20261119` 镜像。部署时将本目录和 `demo/video_options.py` 同步到同一个运行目录，再运行 `./start.sh`。目标宿主机需要 NVIDIA Docker 和模型目录 `/mnt/jfs-hdd/datasets/work/model-weights`。部署镜像的配置摘要为 `sha256:8ffbcab12532ac116cadee1719ae4e61683f6cf81e848290cd08d6a44e662cdc`，已逐层比较本地与远端的 36 层文件系统摘要。DA3 和 COLMAP 使用 `/home/lightions/g3r-da3-runtime`，可用 `G3R_DA3_RUNTIME` 指定其他位置。

容器默认使用物理 GPU 1 和 `genrecon-demo-data` 数据卷。主服务需要将宿主机运行目录下的 `socket` 只读挂载到 `/run/g3r-video`。`runner.sock` 支持 `GET /health` 和 `POST /run`。`POST /run` 接收同一任务下的 `input` 路径 `/data/jobs/<id>/input.mp4`、新的 `output` 路径 `/data/jobs/<id>/video-pipeline-<attempt>` 及 `options`。`options.route` 可选择 `glob3r_refine`、`glob3r_da3` 或 `colmap_da3`，其余选项见 `demo/video_options.py`。

`mode=detect` 使用 `source_job` 和 `source_attempt` 定位同一视频已完成的 RGB-D。服务验证源任务和新任务的视频是同一个文件，再执行 BoxFusion 和查看器导出。每次输出都有 `status.json`，其中 `boxfusion_input_manifest` 始终指向本次检测实际使用的规范化 RGB-D 清单。点云和检测框分别保存在 `predicted_cloud.ply` 和 `boxes.json`，推理日志为 `worker.log`。

默认跨整个视频均匀抽取 3 帧/秒，最多 125 帧。Glob3R 至少需要 6 帧，且抽帧数要超过所选窗口大小。Glob3R 的原始深度路线可启用基于重投影的每帧深度比例修正。两个 DA3 路线都使用选定的相机轨迹约束深度，再进入共享的尺度对齐和 BoxFusion。
