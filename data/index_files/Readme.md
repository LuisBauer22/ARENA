# Index files

Training reads one index per dataset, `data/index_files/<dataset>/total.csv`, with one row per image:

```
timestamp, filepath, label, lookahead_hours[, harp_id, ar_first_seen]
```

`filepath` is relative to the config's `data.aarp_base`; `label` is 1 iff an M/X-class flare starts within
`lookahead_hours` (24 h). The train/val/test split is made at load time from the date ranges in the config.

The index files are generated, not stored in the repository:

```bash
uv run python data/index_files/rebuild_index_files.py --workers 16   # full data below $BZ_DATA_ROOT
uv run python data/index_files/rebuild_index_files.py --tiny         # sample data -> data/index_files/tiny/
```

The datasets and labelling rules are documented at the top of
[`rebuild_index_files.py`](rebuild_index_files.py) and in [Tutorial 2](../../docs/tutorials/02_full_data.md#2-build-the-index-files).

`image_files_indices/` holds the scanned file lists (one row per image file found on disk) that the
script writes before labelling; `--skip-scan` reuses them.

The other `build_*.py` scripts in this folder are the earlier, per-dataset build scripts that
`rebuild_index_files.py` replaces.
