#!/bin/bash
export PATH=/home/k8s-worker-node/anaconda3/envs/higgs/bin:$PATH
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0
export HIGGS_MODEL_PATH=/home/k8s-worker-node/.cache/huggingface/hub/models--bosonai--higgs-audio-v3-tts-4b/snapshots/32e13878dd71ef6768547f2a27839d1be6b54713
cd /home/ubuntu/Amartya/higgs/nano-higgs
export PYTHONPATH=/home/ubuntu/Amartya/higgs/nano-higgs
exec python -m nano_higgs.server.app > /home/ubuntu/Amartya/higgs/nano-higgs/bench/server.log 2>&1
