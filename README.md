# WikiLign

Wikidata → Wikipedia alignments for Olympic sports (Matching / Scoring / Thresholding).

WikiLign aligns Wikidata facts and their qualifiers (time, location, quantity) with text and tables across full Wikipedia articles. Earlier work matched plain SPO triples to lead paragraphs and left qualifiers out. This method retrieves and ranks candidates without supervision, and scales. The Olympic resource contains ca. 600K qualified pairs and supports question answering; the same pipeline also runs on music and politics.

| | |
|--|--|
| License | Code [MIT](LICENSE-CODE) · Data [CC BY 4.0](LICENSE-DATA) |
| Format | JSONL |
| Download | [`data/wd2wk.zip`](data/wd2wk.zip) |
| Also at | [Hugging Face](https://huggingface.co/datasets/WikiLign/resource) |

## Resource

[`data/wd2wk.zip`](data/wd2wk.zip) is the released resource: the raw pipeline output merged into one `wd2wk.jsonl` and zipped. The same zip is also stored on Hugging Face: [WikiLign/resource](https://huggingface.co/datasets/WikiLign/resource).

After decompressing, the file is `wd2wk.jsonl`: the complete alignments, one JSONL. It is the full text, table, and infobox files concatenated in that order.

| Part | Rows |
|--|--|
| text | 249,679 |
| table | 56,609 |
| infobox | 286,056 |
| `wd2wk.jsonl` | 592,344 |

`data_type` is `text`, `table`, or `infobox`, and is the only field added by the merge. Of the 592,344 rows, 34,981 have a non-empty `wikidata_frame_qualifier_included`. Rows are the per-relation deepest cutoff at \(T=0.8\) (player, team, and event), not a global `score ≥ 0.8` filter.

| Field | Meaning |
|--|--|
| `data_type` | Wikipedia modality: `text`, `table`, or `infobox` |
| `subject_category` | `player`, `team`, or `event` |
| `relation` | Wikidata predicate |
| `wikidata_frame_id` | Wikidata frame id |
| `wikipedia_frame_id` | Wikipedia frame id |
| `wikidata_frame_linearized` | Wikidata fact after qualifier removal |
| `wikidata_frame_linearized_original_spo` | Wikidata fact with every qualifier kept |
| `wikipedia_frame_linearized` | Matched Wikipedia frame |
| `wikidata_frame_qualifier_included` | Qualifiers kept on the aligned fact |
| `wikidata_frame_qualifier_excluded` | Qualifiers left out before alignment |
| `wikidata_frame_qualifier_removed` | Qualifiers removed while aligning |
| `score` | Alignment score |
| `slot_alignments` | Per-slot phrase match |
| `llm_label` | Judge label, `P` or `N` |
| `llm_include` | Slots the judge kept |
| `llm_exclude` | Slots the judge rejected |
| `llm_reason` | Judge note |

## Layout

```text
input/              WD/WK frames, predicate lists, entity alias
intermediate-data/  Scoring, phrase-match cache, thresholding work, LLM pair cache
data/               raw pipeline output
models/             Please download bge-small-en-v1.5 and Qwen3-14B from Hugging Face
lmdeploy/           Deploy local Qwen3-14B HTTP server
pipeline/           Matching, Scoring, Thresholding
configs/config.yml
```

[input/frame/README.md](input/frame/README.md) · [input/relation/README.md](input/relation/README.md) · [input/alias/README.md](input/alias/README.md) · [intermediate-data/README.md](intermediate-data/README.md) · [data/README.md](data/README.md) · [models/README.md](models/README.md) · [lmdeploy/README.md](lmdeploy/README.md)

## Reproducing the pipeline

`input/` and `intermediate-data/` are for reproducing the pipeline. 

| Local path | Role |
|--|--|
| `input/` | Frames, predicate lists, and the entity-alias pickle. [WikiLign/input](https://huggingface.co/datasets/WikiLign/input) |
| `intermediate-data/` | Scores, phrase-match cache, and thresholding work written by a run |
| `data/` | Raw pipeline output |

Place [WikiLign/input](https://huggingface.co/datasets/WikiLign/input) in `input/` before Matching. 

## We host the demo for WikiLign
[WikiLign/WikiLign](https://wikilign-wikilign.hf.space/).

## There are two virtual environments for reproducing WikiLign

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

Cutoff on labeled JSONL does not need models or the LLM server. The released file is [`data/wd2wk.zip`](data/wd2wk.zip).

Citation: please cite the WikiLign paper when available.
