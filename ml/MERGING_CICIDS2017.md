# Merging the CIC-IDS-2017 Flow Files

The [CIC-IDS-2017 archive](https://www.unb.ca/cic/datasets/ids-2017.html) contains eight CSV files, each with one row per flow record. We append the rows from all eight files to a single CSV, keeping every record and leaving its label unchanged. Each source file contains two columns named `Fwd Header Length`. We keep one copy only after checking that the two values match on every row.

The merged file uses UTF-8 text and Windows-style line endings (CRLF). The Monday data goes through one extra CSV read/write pass. For example, a mean packet length written as `27.437499999999996` on the first pass is written as `27.4375` on the second. That difference in the last decimal places matters for reproducing the file exactly; it is not a rounding rule applied to the measurements.

With pandas 2.3.3 the merged CSV contained **3,119,345 rows and 84 columns**. Its SHA-256 digest, `766d65f5513e10458ed8f36fea0b1dd1df3d7d3a0f3a0b7eeda828807b798a58`, is the reference checksum for verifying subsequent merges.

## Run the merge

Download `GeneratedLabelledFlows.zip` from UNB and leave it anywhere; there is no need to extract it. From the repository root in the [project environment](README.md#1-environment-setup), pass the path to the archive:

```powershell
python -m ids_ml.prepare_cicids2017 "C:\path\to\GeneratedLabelledFlows.zip"
```

By default, the command writes `ml/data/raw/cicids2017_merged.csv` and reports the row count. To save the result elsewhere, pass `--output` followed by your chosen path, including the filename. For example: `--output "ml/data/raw/cicids2017_candidate.csv"`. To replace an existing file, add `--overwrite`. The command verifies the checksum before saving or replacing the file.

If verification fails, first check that you have the original labeled-flow archive. CSV number formatting can vary between pandas versions; 2.3.3 is the version verified here. If your output drive does not support hard links, use `--overwrite` or choose another drive.

In [Notebook 1](notebooks/01_data_exploration.ipynb), we explore the merged dataset.
