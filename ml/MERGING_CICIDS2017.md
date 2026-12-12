# Merging the CIC-IDS-2017 Flow Files

The [CIC-IDS-2017 archive](https://www.unb.ca/cic/datasets/ids-2017.html) contains eight CSV files with the same columns. We append their rows in a fixed order so that every merge reproduces the same file. We keep all rows, including those with empty fields.

Each file has two columns named `Fwd Header Length`. We compare both fields on every row before keeping one copy. After trimming the spaces around the column names, we keep the original headings and copy the values as text. This keeps the original decimal values without rounding them during the merge.

The Web Attack labels contain an en dash encoded as the byte `0x96` in Windows-1252. We read the files using that encoding and write one UTF-8 CSV with CRLF line endings.

The merged CSV contains **3,119,345 rows and 84 columns**. Its reference SHA-256 digest is `1b3e2f4b914328e73304f706a1e5a97d5bd070eb69b032ebbe58d1d3aa169218`.

## Run the merge

Download `GeneratedLabelledFlows.zip` from UNB and leave it anywhere; there is no need to extract it. From the repository root in the [project environment](README.md#1-environment-setup), pass the path to the archive:

```powershell
python -m ids_ml.prepare_cicids2017 "C:\path\to\GeneratedLabelledFlows.zip"
```

By default, the command writes `ml/data/raw/cicids2017_merged.csv` and reports the row count. To save the result elsewhere, pass `--output` followed by your chosen path, including the filename. For example: `--output "ml/data/raw/cicids2017_candidate.csv"`. To replace an existing file, add `--overwrite`. The command verifies the checksum before saving or replacing the file.

If verification fails, check that the input is the original `GeneratedLabelledFlows.zip`. If the output drive does not support hard links, use `--overwrite` or choose a different output drive.

In [Notebook 1](notebooks/01_data_exploration.ipynb), we explore the merged dataset.
