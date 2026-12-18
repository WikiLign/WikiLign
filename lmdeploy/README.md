# Serve Qwen3-14B with LMDeploy

Local HTTP judge for WikiLign Thresholding. Weights go in `models/Qwen3-14B/`. **Default: two GPUs**, one replica per GPU (TP=1, ~28 GB VRAM each). Do not use TP=2 for 14B.

From the WikiLign root, **after Matching/Scoring** (so both GPUs are free for Qwen):

```bash
export WIKILIGN_ROOT=$PWD

# 1) Snapshot weights into models/Qwen3-14B/ (see models/README.md)
# 2) Install LMDeploy
LMDEPLOY_CUDA=cu118 bash lmdeploy/setup_lmdeploy_env.sh

# 3) Serve on GPU 0 and GPU 1
bash lmdeploy/run_lmdeploy_dual.sh
```

Check:

```bash
curl -sf http://127.0.0.1:23333/v1/models
curl -sf http://127.0.0.1:23334/v1/models
```

Then annotate (`configs/config.yml` already lists both URLs):

```bash
export WIKILIGN_ROOT=$PWD
export LLM_BASE_URLS=http://127.0.0.1:23333/v1,http://127.0.0.1:23334/v1
export LLM_API_KEY=EMPTY
python -m pipeline.run thresholding -- \
  --data-type text --threshold 0.8 --cutoff-scope relation \
  --llm-model Qwen3-14B
```

One replica only (still pin a GPU): `CUDA_VISIBLE_DEVICES=1 bash lmdeploy/run_lmdeploy_server.sh`.
