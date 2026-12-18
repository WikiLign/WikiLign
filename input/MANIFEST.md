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
| `data/` | Raw pipeline output, not yet merged |
| `data/wd2wk.zip` | Released resource: that output merged into `wd2wk.jsonl` and zipped. Also stored at [WikiLign/resource](https://huggingface.co/datasets/WikiLign/resource) |
| `models/bge-small-en-v1.5/` | Encoder weights (user download) |
| `models/Qwen3-14B/` | Optional local judge weights (user download) |
