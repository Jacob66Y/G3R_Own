# GenRecon 121 · 2026-12-03

这里保存 121 线上 GenRecon 的网页和推理代码快照、构建配方及共享模型。发布镜像使用 121 的 Docker 底座，构建时纳入网页、推理代码、Ampere 扩展及视频服务 multiview-v3。两项服务共享新建的数据卷和 Unix socket 卷。

| 镜像 | 用途 |
| --- | --- |
| `harbor.lightions.ai/g3r/genrecon:121-20261203` | 网页、Box 编辑、Shape 与 Texture 生成 |
| `harbor.lightions.ai/g3r/genrecon-video:121-20261203` | Glob3R、DA3、COLMAP、BoxFusion |
| `harbor.lightions.ai/g3r/genrecon-system:121-20261203` | 网页镜像的 Ubuntu 与 CUDA 系统底座 |
| `harbor.lightions.ai/g3r/genrecon-video-base:121-20261203` | 121 视频服务原始底座 |

## 启动

需要 Linux x86-64、Docker Compose 和可用的 NVIDIA Container Toolkit。主服务 CUDA 扩展使用 121 的 SM 8.6 版本。默认两项服务使用物理 GPU 0。另一块空闲 GPU 可通过 `G3R_VIDEO_GPU` 指定。

```bash
cd /mnt/jfs-hdd/datasets/G3R-ENV/2026-12-03-121
docker compose pull
docker compose up -d --wait --wait-timeout 900
curl -fsS http://127.0.0.1:7860/api/health
```

首次启动网页容器会从 JFS-HDD 读取约 43 GiB 的冻结运行环境并解包到该容器的可写层。准备满足这部分写入的 Docker 本地空间。
125 等机器从 `/mnt/jfs_tikv/datasets/G3R-ENV/2026-12-03-121` 进入同一目录。端口和监听地址可用 `G3R_PORT` 和 `G3R_LISTEN` 调整，应用 GPU 可用 `G3R_APP_GPU` 调整。镜像使用日期标签，部署时也可通过 `G3R_APP_IMAGE` 和 `G3R_VIDEO_IMAGE` 指向 `images.lock` 中的摘要。

## 构建

```bash
docker build --target app -t harbor.lightions.ai/g3r/genrecon:121-20261203 .
docker build --target video -t harbor.lightions.ai/g3r/genrecon-video:121-20261203 .
```

`code/app` 是线上网页与 API，`code/research` 是运行时推理代码，`code/video-runner-v3` 是主服务实际连接的运行器。`code/video-runner-v2` 保留同机旧运行器快照。`code/video-base` 和 `code/da3` 包含视频底座与 DA3 源码。

`runtime/original-build` 含主底座的原构建配方、镜像内的网页代码和已校验的 43 GiB rootfs。原底座的重建步骤需要 BuildKit。`runtime/video-base.docker.tar.zst` 链接到同一视频底座的共享归档。

## 权重

`weights/g3r`、`weights/da3` 和 `weights/video` 使用 JFS-HDD 内的相对链接。G3R 与 DA3 的模型对应 121 运行时，TRELLIS 编码器原始覆盖件另外保存在 `weights/trellis`。应用启动时把共享权重映射到冻结运行时所用路径。默认使用本地 TRELLIS 生成纹理，与 121 默认模式一致。

```bash
cd weights
sha256sum -c ../SHA256SUMS
```

线上任务及上传文件保存在各实例的数据卷中。
