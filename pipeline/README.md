# pipeline/

Runtime Matching / Scoring / Thresholding. Entry: `python -m pipeline.run`.

```text
pipeline/
  matching/stages/     # stages 1–4
  scoring/             # score_alignments.py
  thresholding/        # online deepest (annotate until k* certified)
  run.py
  run_orchestrator.py
  orchestrator.py
```

See the repo [README.md](../README.md) (section *Download `input/` and `data/`*).

See also [thresholding/README.md](thresholding/README.md).
