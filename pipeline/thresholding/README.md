# Thresholding

LLM-as-judge on score-sorted pairs **while** certifying deepest
\(k^*=\max\{k:A_k\ge T\}\) (default \(T=0.8\)), **per relation × modality**.
Labeling stops when the look-ahead bound proves no deeper prefix can meet \(T\).

| File | Role |
|------|------|
| `annotate_until_deepest.py` | Driver: judge + certify \(k^*\) online |
| `avoid_early_stop.py` | Look-ahead bound (avoid uncertified stop) |
| `llm_prompt.py` / `llm_annotation.py` | Prompts, parse, pair-cache I/O (library) |
| `qwen3_14b_pair_cache.py` | Shared P/N pair cache under `intermediate-data/llm_annotation/cache/` |
| `prefix_rules.py` | Batch \(k^*=\max\{k:A_k\ge T\}\) on a labeled prefix |
| `from_alignment.py` | Merge `top_k_1` then run annotate from the orchestrator |
| `deepest_report.py` | Optional post-hoc T-sweep / CSV (not the Thresholding step) |
| `cutoff_scope.py` | Default grouping: `relation` |
| `common.py` | JSONL I/O + `WIKILIGN_ROOT` relative paths |

Opt-in from Matching+Scoring:

```bash
python -m pipeline.run match-and-score \
  --predicate "date of birth" \
  --subject_category player \
  --data_type text \
  --thresholding
```

`--predicate` writes a cell-local `wd2wk_*.jsonl` under `intermediate-data/alignment/` (Thresholding input). The released dataset is [`data/wd2wk.zip`](../../data/wd2wk.zip), not this cell file.

## Standalone Thresholding (needs LLM)

From the WikiLign repo root (`export WIKILIGN_ROOT=$PWD`):

```bash
python -m pipeline.run thresholding -- \
  --data-type text \
  --category player \
  --threshold 0.8 \
  --cutoff-scope relation \
  --input intermediate-data/alignment/text/player/bge-small-en-v1.5-bm25-100-seed-42-alias-on/po/wd2wk_text.jsonl \
  --output-dir intermediate-data/thresholding/text/player/bge-small-en-v1.5-bm25-100-seed-42-alias-on/lmdeploy
```

Same module: `python -m pipeline.thresholding.annotate_until_deepest …`

Local judge: [lmdeploy/README.md](../../lmdeploy/README.md) (`LLM_BASE_URL=http://127.0.0.1:23333/v1`).

Optional experiment tables (labeled JSONL only): `python -m pipeline.thresholding.deepest_report`.
