# data/

Raw output of the pipeline, before it is merged.

The released resource is [`wd2wk.zip`](wd2wk.zip): that output merged into one `wd2wk.jsonl` (text, table, and infobox, marked by `data_type`) and compressed. The same zip is also stored on Hugging Face: [WikiLign/resource](https://huggingface.co/datasets/WikiLign/resource).

# wd2wk.jsonl

After decompressing [`wd2wk.zip`](wd2wk.zip), the file is `wd2wk.jsonl`: the complete alignments, one JSONL. It is the full text, table, and infobox files concatenated in that order. It is not inside `preview/`.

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
