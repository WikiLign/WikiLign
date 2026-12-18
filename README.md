# WikiLign

Wikidata → Wikipedia alignments for Olympic sports (Matching / Scoring / Thresholding).

WikiLign aligns Wikidata facts and their qualifiers (time, location, quantity) with text and tables across full Wikipedia articles. Earlier work matched plain SPO triples to lead paragraphs and left qualifiers out. This method retrieves and ranks candidates without supervision, and scales. The Olympic resource contains ca. 600K qualified pairs and supports question answering; the same pipeline also runs on music and politics.

| | |
|--|--|
| License | Code [MIT](LICENSE-CODE) · Data [CC BY 4.0](LICENSE-DATA) |
| Format | JSONL |
| Download | [WikiLign2026 `data/`](https://github.com/WikiLign/WikiLign2026/tree/main/data) |
| HuggingFace | [WikiLign/data](https://huggingface.co/datasets/WikiLign/data) |

## Layout

```text
input/              WD/WK frames, predicate lists, entity alias
intermediate-data/  scoring, phrase-match cache, thresholding work, LLM pair cache
data/               published JSONL and reports
models/             empty; download bge-small-en-v1.5 and optionally Qwen3-14B
lmdeploy/           optional local Qwen3-14B HTTP server
pipeline/           runtime code
configs/config.yml
```

[input/frame/README.md](input/frame/README.md) · [input/relation/README.md](input/relation/README.md) · [input/alias/README.md](input/alias/README.md) · [intermediate-data/README.md](intermediate-data/README.md) · [data/README.md](data/README.md) · [models/README.md](models/README.md) · [lmdeploy/README.md](lmdeploy/README.md)

## Download (Hugging Face)

Code stays in git. Corpora, pipeline outputs, and the merged release are only on Hugging Face. Download `WikiLign/input` into `input/` and `WikiLign/data` into `data/`. Each dataset root is that directory: there is no extra folder of the same name inside the repo.

| Local path | Dataset | Comment | Paths inside the dataset |
|--|--|--|--|
| `input/` | [WikiLign/input](https://huggingface.co/datasets/WikiLign/input) | source corpora | `frame/`, `relation/`, `alias/` |
| `data/` | [WikiLign/data](https://huggingface.co/datasets/WikiLign/data) | alignment output | `preview/`, `deepest-copy/` |

`input/` is what Matching reads: Wikidata and Wikipedia frames, predicate lists, and the entity-alias pickle. `data/` is the published result after Thresholding (`preview/` and `deepest-copy/`, default cutoff per relation at \(T=0.8\)). [WikiLign/resource](https://huggingface.co/datasets/WikiLign/resource) is that result merged into one JSONL per Wikipedia modality (`wd2wk_text.jsonl`, `wd2wk_table.jsonl`, `wd2wk_infobox.jsonl` at the dataset root). It has no directory in this repo.

`intermediate-data/` is written by Matching, Scoring, and Thresholding. It is not a separate download.

## Hosted demo
[WikiLign/WikiLign](https://wikilign-wikilign.hf.space/).

## Two environments

Need **two NVIDIA GPUs**. Matching / Scoring use `cuda:0` and `cuda:1`. Serve Qwen only after Matching (two replicas, TP=1, one GPU each).

| | Env 1 `wikilign` (conda) | Env 2 `.venv-lmdeploy` (venv) |
|--|--|--|
| Use for | `python -m pipeline.run …` | Qwen HTTP server only |
| Activate | `conda activate wikilign` | `lmdeploy/run_lmdeploy_*.sh` activates it |

### Env 1 — pipeline

```bash
export WIKILIGN_ROOT=$PWD

conda create -n wikilign python=3.10 -y
conda activate wikilign
python -m pip install -U pip
pip install --isolated torch==2.6.0+cu118 \
  --index-url https://download.pytorch.org/whl/cu118 \
  --extra-index-url https://pypi.org/simple
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.device_count())"
```

### Env 2 — LLM server

Put [Qwen/Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B) in `models/Qwen3-14B/` ([models/README.md](models/README.md)). After Matching (GPUs free):

```bash
export WIKILIGN_ROOT=$PWD
LMDEPLOY_CUDA=cu118 bash lmdeploy/setup_lmdeploy_env.sh
bash lmdeploy/run_lmdeploy_dual.sh
curl -sf http://127.0.0.1:23333/v1/models
curl -sf http://127.0.0.1:23334/v1/models
```

- GPU 0 → `http://127.0.0.1:23333/v1`
- GPU 1 → `http://127.0.0.1:23334/v1`

One GPU: `CUDA_VISIBLE_DEVICES=1 bash lmdeploy/run_lmdeploy_server.sh`.

Or skip the local server and set `LLM_BASE_URL` / `LLM_API_KEY` to any chat-completions API.

## Run the pipeline

Always **Env 1**. Requires `input/` from Hugging Face (frames, predicate lists, and the alias pickle).

```bash
export WIKILIGN_ROOT=$PWD
conda activate wikilign

python -m pipeline.run match-and-score \
  --predicate "date of birth" \
  --subject_category player \
  --data_type text \
  --config configs/config.yml
```

Then start Qwen (`bash lmdeploy/run_lmdeploy_dual.sh`). Annotate still in Env 1:

```bash
conda activate wikilign
export LLM_BASE_URLS=http://127.0.0.1:23333/v1,http://127.0.0.1:23334/v1
export LLM_API_KEY=EMPTY

python -m pipeline.run match-and-score \
  --predicate "date of birth" \
  --subject_category player \
  --data_type text \
  --thresholding

python -m pipeline.run thresholding -- \
  --data-type text \
  --threshold 0.8 \
  --cutoff-scope relation
```

Cutoff on labeled JSONL in `data/` does not need models or the LLM server.

Citation: please cite the WikiLign paper when available.
