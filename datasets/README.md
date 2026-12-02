# Dataset layout

Supply the original waveform MAT and scalogram PNG directories as inputs. Both follow the layout below and use matching sample stems.

```text
<root>/
  train/{surface,internal,corona,notpd}/
  val/{surface,internal,corona,notpd}/
  test/{surface,internal,corona,notpd}/
```

Use the supplied split assignments for reproduction. The training and evaluation paths are configured locally.

The Validation noise cache is the signed cache root containing
`CACHE_CONTRACT.json`, `CACHE_STATUS.json`, `INDEX.csv`, and `CHUNKS/` with receipts.
Pass that directory to `--noisy-root`.

The frozen Test runner reads `TEST_INVENTORY.csv` and
`TEST_VIEWS_FROZEN/` under `--shared-test-dir`. The latter contains
`VIEW_CONTRACT.json`, `TEST_VIEWS_COMPLETE.json`, and the 31 frozen view
archives and their per-view JSON receipts. Keep the original data and caches
outside the repository.

Use a fresh model-named output directory with this release of the runners.
