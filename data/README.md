# Olist source data

The raw Olist CSV files are not included in this repository. Download the
Brazilian E-Commerce dataset from
[Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), then
place the nine CSV files directly in `data/raw/`. The expected filenames are
listed in `src/ingest.py`.

## Download with the Kaggle CLI

Install and authenticate the Kaggle CLI using Kaggle's documented account
setup. Keep API credentials outside this repository. From the repository root,
run:

```powershell
python -m pip install kaggle
kaggle datasets download -d olistbr/brazilian-ecommerce -p data/raw --unzip
```

You can also download the dataset in a browser and extract the CSV files into
`data/raw/`. The ingestion module uses explicit schemas and expects the
original Kaggle filenames.

The raw and processed data folders are gitignored. To use another local folder
or a Databricks FileStore location, set `OLIST_RAW_DATA_DIR` and
`OLIST_PROCESSED_DATA_DIR` before starting the pipeline.
