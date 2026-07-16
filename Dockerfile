FROM nvidia/cuda:12.9.2-cudnn-devel-ubuntu24.04 AS builder

# ARG CUDA_ARCHITECTURES="90;89;86;80;75;70;61"
ARG NERFSTUDIO_VERSION=""
ENV DEBIAN_FRONTEND=noninteractive
ENV QT_XCB_GL_INTEGRATION=xcb_egl

ARG CUDA_ARCHITECTURES=all-major
ENV QT_XCB_GL_INTEGRATION=xcb_egl
ARG FETCHCONTENT_FULLY_DISCONNECTED=OFF
ENV CCACHE_DIR=/colmap/build/.ccache
ENV CCACHE_BASEDIR=/colmap

RUN apt-get update && \
    apt-get install -y --no-install-recommends --no-install-suggests \
        git \
        wget \
        ninja-build \
        build-essential \
        libboost-program-options-dev \
        libboost-filesystem-dev \
        libboost-graph-dev \
        libboost-system-dev \
        libeigen3-dev \
        libflann-dev \
        libfreeimage-dev \
        libmetis-dev \
        libgoogle-glog-dev \
        libgtest-dev \
        libsqlite3-dev \
        libglew-dev \
        qtbase5-dev \
        libqt5opengl5-dev \
        libcgal-dev \
        libceres-dev \
        python3.12-dev \
        python3-pip \
        ccache \
        cmake \
        libopenimageio-dev \ 
        openimageio-tools \
        libgmock-dev \
        qt6-base-dev \
        libqt6opengl6-dev \
        libqt6openglwidgets6 \
        libqt6svg6-dev \
        libcurl4-openssl-dev \
        libssl-dev \
        libmkl-full-dev \
        libsuitesparse-dev \
        libceres-dev \
        libblas-dev liblapack-dev


RUN mkdir -p /usr/include/opencv4
RUN mkdir /build_dir
WORKDIR /build_dir

RUN git clone --recurse-submodules https://github.com/colmap/colmap.git --branch 4.0.4
RUN mkdir -p /usr/include/opencv4
# Build and install CMake
RUN wget https://github.com/Kitware/CMake/releases/download/v3.31.3/cmake-3.31.3-linux-x86_64.sh \
    -q -O /tmp/cmake-install.sh \
    && chmod u+x /tmp/cmake-install.sh \
    && mkdir /opt/cmake-3.31.3 \
    && /tmp/cmake-install.sh --skip-license --prefix=/opt/cmake-3.31.3 \
    && rm /tmp/cmake-install.sh \
    && ln -s /opt/cmake-3.31.3/bin/* /usr/local/bin
RUN apt-get update && apt-get install -y 
# Build and install COLMAP.
RUN cd colmap && \
    mkdir -p build/.ccache && \
    cd build && \
    cmake .. \
        -GNinja \
        -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHITECTURES} \
        -DCMAKE_INSTALL_PREFIX=/colmap-install \
        -DFETCHCONTENT_FULLY_DISCONNECTED=${FETCHCONTENT_FULLY_DISCONNECTED} \
        -DBLA_VENDOR=Intel10_64lp \
        -DBLAS_LIBRARIES=/usr/lib/x86_64-linux-gnu/blas/libblas.so \
        -DLAPACK_LIBRARIES=/usr/lib/x86_64-linux-gnu/lapack/liblapack.so  && \
    ninja install 

FROM scratch AS cache-export
COPY --from=builder /colmap/build/.ccache/ /.ccache/
COPY --from=builder /colmap/build/_deps/ /_deps/


#
# Docker runtime stage.
#
FROM nvidia/cuda:12.9.2-cudnn-devel-ubuntu24.04 AS runtime

RUN apt-get update && \
    apt-get install -y --no-install-recommends --no-install-suggests \
        git \
        wget \
        ninja-build \
        build-essential \
        libboost-filesystem-dev \
        libboost-graph-dev \
        libboost-system-dev \
        libeigen3-dev \
        libflann-dev \
        libfreeimage-dev \
        libmetis-dev \
        libgoogle-glog-dev \
        libgtest-dev \
        libsqlite3-dev \
        libglew-dev \
        qtbase5-dev \
        libqt5opengl5-dev \
        libcgal-dev \
        libceres-dev \
        python3.12-dev \
        python3-pip \
        ccache \
        cmake \
        libopenimageio-dev \ 
        openimageio-tools \
        libgmock-dev \
        qt6-base-dev \
        libqt6opengl6-dev \
        libqt6openglwidgets6 \
        libqt6svg6-dev \
        libcurl4-openssl-dev \
        libssl-dev \
        libmkl-full-dev \
        libsuitesparse-dev \
        libceres-dev \
        libblas-dev liblapack-dev \
        libboost-program-options1.83.0 \
        libc6 \
        libomp5 \
        libopengl0 \
        libmetis5 \
        libceres4t64 \
        libopenimageio2.4t64 \
        libgcc-s1 \
        libgl1 \
        libglew2.2 \
        libgoogle-glog0v6t64 \
        libqt6core6 \
        libqt6gui6 \
        libqt6widgets6 \
        libqt6openglwidgets6 \
        libqt6svg6 \
        libcurl4 \
        libssl3t64 \
        libmkl-locale \
        libmkl-intel-lp64 \
        libmkl-intel-thread \
        libmkl-core libjpeg-dev && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

COPY --from=builder /colmap-install/ /usr/local/
#         \
     #   && \
#

RUN mkdir /app
WORKDIR /app

RUN pip install torch==2.8.0 torchvision --index-url https://download.pytorch.org/whl/cu129 --break-system-packages
RUN pip install imageio imageio-ffmpeg tqdm easydict opencv-python-headless ninja trimesh transformers==4.57.3 gradio==6.0.1 tensorboard pandas lpips zstandard git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8 pillow-simd kornia timm --break-system-packages
RUN pip install flash-attn>=2.7.3 --break-system-packages
ENV TORCH_CUDA_ARCH_LIST=7.5;8.0;8.6;8.9;9.0
RUN mkdir -p /tmp/extensions && git clone -b v0.4.0 https://github.com/NVlabs/nvdiffrast.git /tmp/extensions/nvdiffrast &&  pip install /tmp/extensions/nvdiffrast --no-build-isolation --break-system-packages 
RUN mkdir -p /tmp/extensions && git clone -b renderutils https://github.com/JeffreyXiang/nvdiffrec.git /tmp/extensions/nvdiffrec && pip install /tmp/extensions/nvdiffrec --no-build-isolation --break-system-packages 
RUN mkdir -p /tmp/extensions && git clone https://github.com/JeffreyXiang/CuMesh.git /tmp/extensions/CuMesh --recursive && pip install /tmp/extensions/CuMesh --no-build-isolation --break-system-packages
RUN     mkdir -p /tmp/extensions && git clone https://github.com/JeffreyXiang/FlexGEMM.git /tmp/extensions/FlexGEMM --recursive && pip install /tmp/extensions/FlexGEMM --no-build-isolation --break-system-packages
COPY o-voxel /app/o-voxel
RUN     mkdir -p /tmp/extensions && cp -r /app/o-voxel /tmp/extensions/o-voxel && pip install /tmp/extensions/o-voxel --no-build-isolation --break-system-packages
RUN rm -rf /tmp
COPY . /app/g3r
RUN cd /app/g3r/ && pip install -e . --break-system-packages
WORKDIR /app/g3r