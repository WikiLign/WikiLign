# WikiLign path manifest

| Location | Role |
|----------|------|
| `input/frame/` | Full WD/WK corpora |
| `input/relation/` | Predicate lists |
| `input/alias/entity-alias-20250901.pkl` | Alias pickle (`*.pkl` gitignored) |
| `intermediate-data/alignment/` | Matching `top_k_1` + per-cell merged JSONL (Thresholding input) |
| `intermediate-data/alignment/phrase_match_cache/` | Phrase-match cache |
| `intermediate-data/thresholding/` | Annotate work (LLM JSONL, progress) |
| `intermediate-data/llm_annotation/cache/` | Shared P/N pair cache |
| `data/preview/` | Pipeline output: display merge of cutoff JSONL ([WikiLign/data](https://huggingface.co/datasets/WikiLign/data)) |
| `data/deepest-copy/` | Pipeline output: deepest reports + subsets (T=0.8 / 0.9, pre- and post-merge) |
| [WikiLign/resource](https://huggingface.co/datasets/WikiLign/resource) | Merged release at the dataset root: `wd2wk_{text,table,infobox}.jsonl` |
| `models/bge-small-en-v1.5/` | Encoder weights (user download) |
| `models/Qwen3-14B/` | Optional local judge weights (user download) |
