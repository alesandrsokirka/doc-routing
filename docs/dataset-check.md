# RVL-CDIP Dataset Check

Verified on `2026-12-07` via the Hugging Face Hub API and Datasets Server.

## Repositories Evaluated

1. **`aharley/rvl_cdip`** (original mirror)
   - Format: single `data/rvl-cdip.tar.gz` archive (`38.78 GB` download, `48.55 GB` extracted) plus a legacy `rvl_cdip.py` loading script.
   - Dataset Viewer / Parquet API: disabled (`HTTP 501`). Cannot stream individual classes or shards without downloading the full ~39 GB tarball.

2. **`chainyo/rvl-cdip`** (Parquet-native mirror, selected)
   - Format: 149 Parquet shards (`image: struct<bytes: binary, path: string>`, `label: int64`).
   - Splits:
     - `train`: `320,000` examples across `119` shards (`36.51 GB`)
     - `test`: `40,000` examples across `15` shards (`4.57 GB`)
     - `val`: `40,000` examples across `15` shards (`4.58 GB`)
   - Classes (`16`): `advertisement`, `budget`, `email`, `file_folder`, `form`, `handwritten`, `invoice`, `letter`, `memo`, `news_article`, `presentation`, `questionnaire`, `resume`, `scientific_publication`, `scientific_report`, `specification`.
   - Image format: grayscale TIFF (`II*` little-endian TIFF header), max dimension capped at `1000 px`.
   - Streaming behavior: Shards are ordered by label (`0..15`). Each shard's Parquet footer (~787 bytes) exposes `num_rows` and `(label_min, label_max)` via HTTP `Range` requests, so a stratified subset can be fetched by reading only the shards covering each class (`16` train shards + `15` test shards) without downloading the full dataset.

## License & Terms

- Hugging Face `license` tag: `other` (ungated, `gated: False`, `private: False`).
- Provenance: RVL-CDIP is a subset of IIT-CDIP, derived from the UCSF Legacy Tobacco Document Library (LTDL). Copyright and usage terms are published at https://www.industrydocuments.ucsf.edu/help/copyright/.
- Paper citation: A. W. Harley, A. Ufkes, K. G. Derpanis, *"Evaluation of Deep Convolutional Nets for Document Image Classification and Retrieval"*, ICDAR 2015.
