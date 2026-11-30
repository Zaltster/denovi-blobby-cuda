ARG CUDA_ARCH=sm_120
ARG CUDA_COMPUTE=compute_120

FROM nvidia/cuda:12.8.1-devel-ubuntu24.04 AS builder
ARG CUDA_ARCH
ARG CUDA_COMPUTE
WORKDIR /app
COPY cuda /app/cuda
RUN nvcc -O3 -std=c++20 --use_fast_math --cudart static \
      -Xcompiler -Wall,-Wextra,-Werror \
      -gencode arch=${CUDA_COMPUTE},code=${CUDA_ARCH} \
      -gencode arch=${CUDA_COMPUTE},code=${CUDA_COMPUTE} \
      -I/app/cuda /app/cuda/main_denovi_demo.cu -o /app/denovi_blobby_cuda

FROM nvidia/cuda:12.8.1-base-ubuntu24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN mkdir -p /app/out
COPY --from=builder /app/denovi_blobby_cuda /app/denovi_blobby_cuda

ENTRYPOINT ["/app/denovi_blobby_cuda"]
CMD ["/app/out/denovi_blobby_surgery.mp4", "/app/out/benchmark.json"]
