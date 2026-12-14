FROM nvidia/cuda:11.8.0-devel-ubuntu22.04

# PyTorch 1.12.1 supports architectures through 8.6. Override this for a
# specific supported GPU or use a newer PyTorch environment for newer GPUs.
ARG TORCH_CUDA_ARCH_LIST="7.0;7.5;8.0;8.6"
ARG MAX_JOBS=4
ENV TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} \
    MAX_JOBS=${MAX_JOBS} \
    CUDA_HOME=/usr/local/cuda \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# COLMAP and ImageMagick support the repository's data-preparation tools.
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    ca-certificates wget git build-essential ninja-build colmap imagemagick \
    xvfb xauth libgl1-mesa-dri libglx-mesa0 mesa-utils \
    && rm -rf /var/lib/apt/lists/*

RUN wget -q \
    https://repo.anaconda.com/miniconda/Miniconda3-py39_24.1.2-0-Linux-x86_64.sh \
    -O /tmp/miniconda.sh \
    && bash /tmp/miniconda.sh -b -p /opt/conda \
    && rm /tmp/miniconda.sh

# Match environment.yml. CUDA 11.8 provides the compiler used to build the
# extensions, while PyTorch keeps the repository's CUDA 11.6 runtime.
RUN /opt/conda/bin/conda create -n fastgs \
        -c pytorch -c conda-forge -c defaults \
        python=3.7.13 pip=22.3.1 \
        cudatoolkit=11.6 \
        "mkl<2024" \
        pytorch=1.12.1 torchaudio=0.12.1 torchvision=0.13.1 \
        plyfile tqdm websockets \
        -y \
    && /opt/conda/bin/conda clean -afy

# Direct environment PATH works for Compose commands and interactive shells.
ENV PATH=/opt/conda/envs/fastgs/bin:/opt/conda/bin:/usr/local/cuda/bin:${PATH}
ENV LD_LIBRARY_PATH=/opt/conda/envs/fastgs/lib/python3.7/site-packages/torch/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH}

WORKDIR /workspace/fastgs

# Build the local CUDA extensions against the exact PyTorch environment above.
COPY submodules/simple-knn /tmp/simple-knn
COPY submodules/diff-gaussian-rasterization_fastgs /tmp/diff-gaussian-rasterization_fastgs
COPY submodules/fused-ssim /tmp/fused-ssim
RUN python -m pip install --no-build-isolation \
        /tmp/simple-knn /tmp/diff-gaussian-rasterization_fastgs /tmp/fused-ssim \
    && python -c "import torch; from simple_knn._C import distCUDA2; import diff_gaussian_rasterization_fastgs; import fused_ssim" \
    && rm -rf /tmp/simple-knn /tmp/diff-gaussian-rasterization_fastgs /tmp/fused-ssim

# Plotting (im_mask histograms etc.). Separate layer so adding it doesn't rebuild the extensions above.
# matplotlib 3.5.x is the last series that supports Python 3.7.
RUN python -m pip install "matplotlib==3.5.3" \
    && python -c "import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot"

ENV DISPLAY=:99 \
    QT_QPA_PLATFORM=xcb \
    LIBGL_ALWAYS_SOFTWARE=1

COPY . .

ENTRYPOINT ["xvfb-run", "--server-num=99", "--server-args=-screen 0 1280x1024x24 -nolisten tcp"]
CMD ["/bin/bash"]
