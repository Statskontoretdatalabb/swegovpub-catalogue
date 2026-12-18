# Refreshing the catalogue

Preview both formats under `catalogue/` with `uv run --locked python -m scripts.publish_catalogue`.

To publish locally, set `HF_TOKEN` with dataset write access and run

```sh
uv run --locked python -m scripts.publish_catalogue --repo Statskontoretdatalabb/SweGovPub-Catalogue --git-dir .
```

Review and push the changed files in `publications/`.

**Publish catalogues** runs daily at 04:37 UTC or manually. It updates the scraper
lock, tests the publisher, uploads changed Parquet files, then commits JSON and
`uv.lock` to `main`. Configure the Actions secret `HF_TOKEN`. Forks must set
`HF_DATASET_REPO_ID` to their own dataset.

Failed collections retain their previous records. Without a baseline, the agency
is skipped. Space-separated `source/collection` entries in `RETAIN_ON_TIMEOUT`
allow a warning on complete timeouts with a baseline. Check the Actions summary.
Rerun after a failed push to reconcile Git with Hugging Face.
