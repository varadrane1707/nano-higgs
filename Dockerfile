# nano-higgs TTS server -- single-GPU serving image.
#
# Built and validated during development on an H100 (sm_90). Targets Blackwell
# workstation cards (RTX PRO 6000, sm_120) via a CUDA 13.0 base + the same
# torch/flashinfer versions verified here -- both projects ship Blackwell
# support in these releases, but this exact combination has NOT been run on
# sm_120 hardware in this session. First deploy: run bench/smoke_zero_shot.py
# and bench/test_gqa_sdpa.py inside the container before trusting it in
# production (see README "Docker" section for the exact commands + what a
# Blackwell-specific failure would look like).
#
# Model weights are NOT baked in -- they load from the mounted HF cache
# (or HIGGS_MODEL_PATH, if you mount a local snapshot) on first start,
# matching the sglang-omni Dockerfile.higgs convention.
#
# Build (context = nano-higgs/):
#   docker build -t nano-higgs:latest .
# Run (dense, non-continuous-batching server, single GPU -- the default):
#   docker run --gpus all -p 8000:8000 \
#     -v $HOME/.cache/huggingface:/root/.cache/huggingface \
#     nano-higgs:latest
# Run (true continuous batching + CUDA-graph decode, single GPU):
#   docker run --gpus all -p 8000:8000 \
#     -v $HOME/.cache/huggingface:/root/.cache/huggingface \
#     -e HIGGS_CONTINUOUS_BATCHING=1 \
#     nano-higgs:latest
# Run (as above but with PERSISTENT VOICES) -- without the voices volume,
# every profile registered via POST /v1/audio/voices is lost when the
# container exits:
#   docker run --gpus all -p 8000:8000 \
#     -v $HOME/.cache/huggingface:/root/.cache/huggingface \
#     -v /host/higgs-voices:/models/higgs-voices \
#     -e HIGGS_CONTINUOUS_BATCHING=1 \
#     nano-higgs:latest
#
# This image is single-GPU only: one full model replica per container,
# pinned via CUDA_VISIBLE_DEVICES (defaults to GPU 0). For multi-GPU/
# multi-replica serving, run one container per GPU (e.g. a k8s Deployment
# with N replicas, one nvidia.com/gpu each -- or N `docker run`s each with a
# distinct CUDA_VISIBLE_DEVICES) and load-balance across them at the cluster
# level (a k8s Service/ingress, or your existing LB). If you're running
# persistent voices across replicas, point SPEAKER_SAMPLES_DIR at the SAME
# shared volume/mount on every replica -- registration on one replica is
# picked up lazily by the others (see README "Voices"). If there is NO shared
# volume across replicas (e.g. plain per-pod ephemeral disk), set
# HIGGS_VOICES_S3_BUCKET instead -- voices then sync through S3 rather than
# a shared filesystem; see nano_higgs/voices.py's module docstring.
#
# Under sustained overload, requests beyond HIGGS_MAX_QUEUE_DEPTH (default:
# max_batch_size for the dense server, max_num_seqs for --continuous-batching)
# are shed with a 429 rather than queued indefinitely.

FROM nvidia/cuda:13.0.0-devel-ubuntu24.04 AS base

ENV DEBIAN_FRONTEND=noninteractive

# python3.12-dev supplies /usr/include/python3.12/Python.h.
# build-essential supplies gcc, g++, make, and related build tools needed
# by Triton/PyTorch Inductor runtime compilation.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 \
        python3.12-dev \
        python3.12-venv \
        python3-pip \
        build-essential \
        ninja-build \
        pkg-config \
        libsndfile1 \
        ffmpeg \
        curl \
    && rm -rf /var/lib/apt/lists/*

RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.12 1 \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.12 1

WORKDIR /app

COPY requirements.txt .

RUN python3 -m pip install \
        --no-cache-dir \
        --break-system-packages \
        --index-url https://download.pytorch.org/whl/cu130 \
        --extra-index-url https://pypi.org/simple \
        -r requirements.txt

COPY nano_higgs ./nano_higgs
COPY bench ./bench

ENV PYTHONPATH=/app \
    HF_HOME=/root/.cache/huggingface \
    HF_HUB_OFFLINE=0 \
    TRANSFORMERS_OFFLINE=0 \
    PYTORCH_ALLOC_CONF=expandable_segments:True \
    TORCHINDUCTOR_CACHE_DIR=/root/.cache/torch/inductor \
    CUDA_VISIBLE_DEVICES=0 \
    HIGGS_MODEL_PATH=bosonai/higgs-audio-v3-tts-4b \
    HIGGS_CONTINUOUS_BATCHING=1 \
    HIGGS_MAX_NUM_SEQS=64 \
    HIGGS_USE_FP8=1 \
    SPEAKER_SAMPLES_DIR=/models/higgs-voices \
    SPEAKER_MAX_UPLOADED=1000 \
    HIGGS_VOICES_LRU_RAM=4 \
    HIGGS_VOICES_LRU_DISK=10

# HIGGS_USE_FP8=1: W8A8 (e4m3) on the 7 per-layer projections. config.py keeps
# this opt-in pending an accuracy check; it is enabled here because that check
# passed on bosonai/higgs-audio-v3-tts-4b (bench/test_fp8_backbone_cosine.py:
# min cosine 0.999987, 0/32 argmax mismatches over 50-200 char inputs) and it is
# what makes the TTFT SLA reachable -- measured on 4 x H100 data-parallel at
# ~48 req/s on a 100-char sentence, TTFT p95 was 267 ms in bf16 vs 203 ms with
# FP8. That cosine check is logit-level, NOT an end-to-end audio eval: run a
# listening/MOS pass before production, or set HIGGS_USE_FP8=0 for bf16.
#
# SPEAKER_SAMPLES_DIR: where registered voice profiles are persisted as
# .safetensors (nano_higgs/voices.py). MOUNT A VOLUME HERE -- otherwise voices
# registered via POST /v1/audio/voices die with the container.
#
# HIGGS_VOICES_LRU_RAM / HIGGS_VOICES_LRU_DISK: in-process and shared-PVC LRU
# caps (defaults 4 / 10). Mount the same PVC at SPEAKER_SAMPLES_DIR on every
# pod so .voice_lru.json coordinates eviction across replicas.
RUN mkdir -p \
        /root/.cache/huggingface \
        /root/.cache/torch/inductor \
        /models/higgs-voices

# Fail the Docker build immediately if Python.h is still unavailable.
RUN test -f /usr/include/python3.12/Python.h \
    && python3 -c "import sysconfig; print(sysconfig.get_paths()['include'])"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=300s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

ENTRYPOINT ["python3", "-m", "nano_higgs.server.app"]