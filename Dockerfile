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
# Run (dense, non-continuous-batching server):
#   docker run --gpus all -p 8000:8000 \
#     -v $HOME/.cache/huggingface:/root/.cache/huggingface \
#     nano-higgs:latest
# Run (true continuous batching + CUDA-graph decode):
#   docker run --gpus all -p 8000:8000 \
#     -v $HOME/.cache/huggingface:/root/.cache/huggingface \
#     -e HIGGS_CONTINUOUS_BATCHING=1 \
#     nano-higgs:latest

FROM nvidia/cuda:13.0.0-devel-ubuntu24.04 AS base

# devel (not runtime) base: flashinfer JIT-compiles any kernel not covered by
# its shipped AOT cubins for the GPU it actually finds at container start --
# on a new-to-flashinfer arch like sm_120 this JIT fallback is the difference
# between "just works" and "ImportError: no kernel for this arch". Needs nvcc.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-venv python3-pip \
        libsndfile1 ffmpeg curl \
    && rm -rf /var/lib/apt/lists/*

RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.12 1 \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.12 1

WORKDIR /app

COPY requirements.txt .
# torch/torchaudio/torchvision from the cu130 wheel index (matches the CUDA
# 13.0 base); everything else from PyPI. --index-url first so torch resolves
# from there, --extra-index-url lets pip still reach PyPI for the rest.
RUN pip install --no-cache-dir --break-system-packages \
        --index-url https://download.pytorch.org/whl/cu130 \
        --extra-index-url https://pypi.org/simple \
        -r requirements.txt

COPY nano_higgs ./nano_higgs
COPY bench ./bench

# host/port are NOT env-configurable (HiggsConfig hardcodes 0.0.0.0:8000,
# unlike model_path) -- 8000 is what's actually exposed/healthchecked below.
ENV PYTHONPATH=/app \
    HF_HOME=/root/.cache/huggingface \
    HF_HUB_OFFLINE=0 \
    TRANSFORMERS_OFFLINE=0 \
    PYTORCH_ALLOC_CONF=expandable_segments:True \
    CUDA_VISIBLE_DEVICES=0 \
    HIGGS_MODEL_PATH=bosonai/higgs-audio-v3-tts-4b \
    HIGGS_CONTINUOUS_BATCHING=0 \
    HIGGS_MAX_NUM_SEQS=64

EXPOSE 8000

# create_app()/create_app_continuous() block on warmup (CUDA-graph capture,
# or continuous-engine decode-graph capture) and only register /health
# afterwards -- a 200 here means the model is actually warm, not just that
# the process is alive.
HEALTHCHECK --interval=30s --timeout=10s --start-period=300s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

ENTRYPOINT ["python3", "-m", "nano_higgs.server.app"]
