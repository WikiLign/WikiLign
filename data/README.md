# data/

Pipeline output after Thresholding. Download [WikiLign/data](https://huggingface.co/datasets/WikiLign/data) into `data/`.

Default cutoff is per relation at \(T=0.8\).

```text
data/preview/{run_id}/wd2wk_{modality}.jsonl
data/deepest-copy/{data_type}/{category}/{run_id}/
data/deepest-copy/merged/{T0.80|T0.90}/
```

The merged release, one JSONL per modality, is a separate dataset: [WikiLign/resource](https://huggingface.co/datasets/WikiLign/resource) (`wd2wk_text.jsonl`, `wd2wk_table.jsonl`, `wd2wk_infobox.jsonl` at that dataset root). It is not the deepest-threshold subset.
