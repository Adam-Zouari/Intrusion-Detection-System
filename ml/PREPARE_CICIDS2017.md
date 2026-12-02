# Prepare the CIC-IDS-2017 input

Notebook 1 reads a single CSV assembled from the eight original labeled flow exports. Download `GeneratedLabelledFlows.zip` from the [UNB dataset page](https://www.unb.ca/cic/datasets/ids-2017.html), not `MachineLearningCSV.zip`. You can leave the archive in Downloads or anywhere else; there is no need to extract it.

From the repository root, with the project installed in your active Python environment, pass the downloaded archive's path:

```powershell
python -m ids_ml.prepare_cicids2017 "C:\path\to\GeneratedLabelledFlows.zip"
```

The command checks the merged CSV against the reference SHA-256 before saving it. On success, it reports the number of rows written to `ml/data/raw/cicids2017_merged.csv`, the input for [Notebook 1](notebooks/01_data_exploration.ipynb). By default, it refuses to overwrite an existing file. To verify the merge while keeping your current CSV, give the new file a different name:

```powershell
python -m ids_ml.prepare_cicids2017 "C:\path\to\GeneratedLabelledFlows.zip" --output "ml/data/raw/cicids2017_candidate.csv"
```

To replace the existing CSV, pass `--overwrite`. The command verifies the new CSV before replacing the old one.

```powershell
python -m ids_ml.prepare_cicids2017 "C:\path\to\GeneratedLabelledFlows.zip" --overwrite
```

If the output drive doesn't support hard links, use `--overwrite` or choose a different output drive.

## Verified merge recipe

The archive order is not the reference order. The files contribute rows in this sequence, without reordering any rows within a file:

1. Friday afternoon DDoS
2. Friday afternoon PortScan
3. Friday morning
4. Monday
5. Thursday afternoon Infiltration
6. Thursday morning Web Attacks
7. Tuesday
8. Wednesday

The [preparation module](src/ids_ml/prepare_cicids2017.py) records the exact member names and header mappings. It decodes the original CSVs as ISO-8859-1, strips whitespace from the headers, and translates names such as `Source IP` to `Src IP`. The two `Fwd Header Length` columns agreed in every source row, so the merge keeps the first and rejects an archive with conflicting copies.

The output preserves the blank labels, timestamps, malformed Web Attack label text, and missing and infinite measurements that Notebook 1 investigates. The CSV is written with UTF-8 encoding and CRLF line endings. Monday requires one extra pandas CSV read/write round trip: a single pass leaves some serialized float values different in their last digits. This is part of reproducing the reference, not a data-cleaning rule.

Using pandas 2.3.3, the merge produced **3,119,345 rows and 84 columns** and matched the existing reference byte for byte. Both files had SHA-256 `766d65f5513e10458ed8f36fea0b1dd1df3d7d3a0f3a0b7eeda828807b798a58`.

If the checksum does not match, the command does not write or replace the output. Check that you downloaded the original labeled-flow archive. If you are using a different version of pandas, retry in an environment with pandas 2.3.3, the version used to verify the merge.
