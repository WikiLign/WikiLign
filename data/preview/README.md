# Preview alignments

Already **cut** (deepest \(k^*\), **per relation**, \(T=0.8\)). Concatenated from
`score_calibration/{data_type}/{category}/…/subsets/{mod}_per_relation_deepest_T0.80.jsonl`
(player + team + event). Not the uncut top-1 pool.

```text
bge-small-en-v1.5-bm25-100-seed-42-alias-on/
  wd2wk_text.jsonl
  wd2wk_table.jsonl
  wd2wk_infobox.jsonl
  wd2wk_merge_stats.json
```

Do not filter again with a global `score ≥ 0.8`. See [output/README.md](../README.md).
