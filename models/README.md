# models/

Encoder and (optional) LLM weights. 

## bge-small-en-v1.5 (required for Matching/Scoring)

Hugging Face: [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5)

Place a full snapshot in `models/bge-small-en-v1.5/` (or symlink a local cache there). `configs/config.yml` `run.model_name` is this folder name.

```bash
# example (huggingface_hub)
python -c "
from huggingface_hub import snapshot_download
snapshot_download('BAAI/bge-small-en-v1.5', local_dir='models/bge-small-en-v1.5')
"
```

## Qwen3-14B (optional for Thresholding judge)

Hugging Face: [Qwen/Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B)

Place weights in `models/Qwen3-14B/` and follow the local judge recipe in [lmdeploy/README.md](../lmdeploy/README.md). You can skip the download and call any chat-completions HTTP API:

```bash
export LLM_BASE_URL=http://127.0.0.1:23333/v1
export LLM_API_KEY=EMPTY
python -m pipeline.run thresholding -- --data-type text --threshold 0.8 --llm-model Qwen3-14B
```

