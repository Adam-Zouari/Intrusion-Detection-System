"""Reproduce Notebook 1's raw CSV from the original labeled-flow ZIP."""

from __future__ import annotations

import argparse
import csv
import errno
import hashlib
import io
import os
import sys
import zlib
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile, ZipInfo

import pandas as pd

MEMBER_ORDER = tuple(
    f"{stem}.pcap_ISCX.csv"
    for stem in (
        "Friday-WorkingHours-Afternoon-DDos",
        "Friday-WorkingHours-Afternoon-PortScan",
        "Friday-WorkingHours-Morning",
        "Monday-WorkingHours",
        "Thursday-WorkingHours-Afternoon-Infilteration",
        "Thursday-WorkingHours-Morning-WebAttacks",
        "Tuesday-WorkingHours",
        "Wednesday-workingHours",
    )
)
MONDAY_MEMBER = "Monday-WorkingHours.pcap_ISCX.csv"
DEFAULT_OUTPUT = Path("ml/data/raw/cicids2017_merged.csv")
REFERENCE_SHA256 = "766d65f5513e10458ed8f36fea0b1dd1df3d7d3a0f3a0b7eeda828807b798a58"
ENCODING = "iso-8859-1"
MAX_HEADER_BYTES = 64 * 1024
BATCH_ROWS = 20_000

SOURCE_COLUMNS = (
    "Flow ID,Source IP,Source Port,Destination IP,Destination Port,Protocol,Timestamp,Flow Duration,"
    "Total Fwd Packets,Total Backward Packets,Total Length of Fwd Packets,Total Length of Bwd Packets,"
    "Fwd Packet Length Max,Fwd Packet Length Min,Fwd Packet Length Mean,Fwd Packet Length Std,"
    "Bwd Packet Length Max,Bwd Packet Length Min,Bwd Packet Length Mean,Bwd Packet Length Std,"
    "Flow Bytes/s,Flow Packets/s,Flow IAT Mean,Flow IAT Std,Flow IAT Max,Flow IAT Min,"
    "Fwd IAT Total,Fwd IAT Mean,Fwd IAT Std,Fwd IAT Max,Fwd IAT Min,"
    "Bwd IAT Total,Bwd IAT Mean,Bwd IAT Std,Bwd IAT Max,Bwd IAT Min,"
    "Fwd PSH Flags,Bwd PSH Flags,Fwd URG Flags,Bwd URG Flags,Fwd Header Length,Bwd Header Length,"
    "Fwd Packets/s,Bwd Packets/s,Min Packet Length,Max Packet Length,Packet Length Mean,"
    "Packet Length Std,Packet Length Variance,FIN Flag Count,SYN Flag Count,RST Flag Count,"
    "PSH Flag Count,ACK Flag Count,URG Flag Count,CWE Flag Count,ECE Flag Count,"
    "Down/Up Ratio,Average Packet Size,Avg Fwd Segment Size,Avg Bwd Segment Size,Fwd Header Length,"
    "Fwd Avg Bytes/Bulk,Fwd Avg Packets/Bulk,Fwd Avg Bulk Rate,Bwd Avg Bytes/Bulk,"
    "Bwd Avg Packets/Bulk,Bwd Avg Bulk Rate,Subflow Fwd Packets,Subflow Fwd Bytes,"
    "Subflow Bwd Packets,Subflow Bwd Bytes,Init_Win_bytes_forward,Init_Win_bytes_backward,"
    "act_data_pkt_fwd,min_seg_size_forward,Active Mean,Active Std,Active Max,Active Min,"
    "Idle Mean,Idle Std,Idle Max,Idle Min,Label"
).split(",")
RENAMES = {
    "Source IP": "Src IP",
    "Source Port": "Src Port",
    "Destination IP": "Dst IP",
    "Destination Port": "Dst Port",
    "Total Fwd Packets": "Total Fwd Packet",
    "Total Backward Packets": "Total Bwd packets",
    "Total Length of Fwd Packets": "Total Length of Fwd Packet",
    "Total Length of Bwd Packets": "Total Length of Bwd Packet",
    "Min Packet Length": "Packet Length Min",
    "Max Packet Length": "Packet Length Max",
    "CWE Flag Count": "CWR Flag Count",
    "Avg Fwd Segment Size": "Fwd Segment Size Avg",
    "Avg Bwd Segment Size": "Bwd Segment Size Avg",
    "Fwd Avg Bytes/Bulk": "Fwd Bytes/Bulk Avg",
    "Fwd Avg Packets/Bulk": "Fwd Packet/Bulk Avg",
    "Fwd Avg Bulk Rate": "Fwd Bulk Rate Avg",
    "Bwd Avg Bytes/Bulk": "Bwd Bytes/Bulk Avg",
    "Bwd Avg Packets/Bulk": "Bwd Packet/Bulk Avg",
    "Bwd Avg Bulk Rate": "Bwd Bulk Rate Avg",
    "Init_Win_bytes_forward": "FWD Init Win Bytes",
    "Init_Win_bytes_backward": "Bwd Init Win Bytes",
    "act_data_pkt_fwd": "Fwd Act Data Pkts",
    "min_seg_size_forward": "Fwd Seg Size Min",
}
DUPLICATE_COLUMN = "_second_fwd_header_length"
PARSE_COLUMNS = [RENAMES.get(name, name) for name in SOURCE_COLUMNS]
PARSE_COLUMNS[61] = DUPLICATE_COLUMN
OUTPUT_COLUMNS = [name for name in PARSE_COLUMNS if name != DUPLICATE_COLUMN]
TEXT_COLUMNS = {"Flow ID", "Src IP", "Dst IP", "Timestamp", "Label"}
DTYPES = {name: "object" if name in TEXT_COLUMNS else "float64" for name in PARSE_COLUMNS}


class _UnsupportedHardLinksError(OSError):
    """The destination filesystem cannot publish the CSV without replacement."""


def _index_members(source: ZipFile) -> dict[str, ZipInfo]:
    members = {}
    for info in source.infolist():
        basename = PurePosixPath(info.filename).name
        if info.is_dir() or not basename.lower().endswith(".csv"):
            continue
        if basename not in MEMBER_ORDER:
            raise ValueError(f"Unexpected CSV member: {info.filename}")
        if basename in members:
            raise ValueError(f"Duplicate CSV member: {basename}")
        members[basename] = info
    if missing := [name for name in MEMBER_ORDER if name not in members]:
        raise ValueError(f"Missing CSV members: {', '.join(missing)}")
    return members


def _check_output_file(archive: Path, output: Path) -> None:
    if output.is_dir():
        raise ValueError("--output points to a directory. Include the CSV filename.")
    try:
        same_file = output.samefile(archive)
    except FileNotFoundError:
        return
    if same_file:
        raise ValueError(f"Output must not replace the input ZIP: {output}")


def prepare_archive(archive: Path, output: Path, *, overwrite: bool = False) -> int:
    """Write the verified CSV, replacing an existing output only when requested."""
    if not archive.is_file():
        raise ValueError(f"Expected a ZIP file at: {archive}")
    if not output.parent.is_dir():
        raise ValueError(f"Output parent must be an existing directory: {output.parent}")
    _check_output_file(archive, output)
    output_exists = f"Output already exists: {output}. Rerun with --overwrite to replace it."
    if not overwrite and os.path.lexists(output):
        raise ValueError(output_exists)

    rows = 0
    with ZipFile(archive) as source:
        members = _index_members(source)
        with TemporaryDirectory(prefix=".cicids2017-", dir=output.parent) as temporary:
            staged = Path(temporary) / "merged.csv"
            with staged.open("w", encoding="utf-8", newline="") as stream:
                csv.writer(stream).writerow(OUTPUT_COLUMNS)
                for name in MEMBER_ORDER:
                    with source.open(members[name]) as member:
                        header_line = member.readline(MAX_HEADER_BYTES + 1)
                        if len(header_line) > MAX_HEADER_BYTES:
                            raise ValueError(
                                f"Could not read CSV header in {name}: exceeds {MAX_HEADER_BYTES:,} bytes"
                            )
                        try:
                            header = next(csv.reader([header_line.decode(ENCODING)]))
                        except csv.Error:
                            raise ValueError(f"Could not read CSV header in {name}") from None
                        if [column.strip() for column in header] != SOURCE_COLUMNS:
                            raise ValueError(f"Unexpected CSV header in {name}")
                        member.seek(0)
                        with pd.read_csv(
                            member, encoding=ENCODING, header=0, names=PARSE_COLUMNS,
                            dtype=DTYPES, low_memory=False, chunksize=BATCH_ROWS,
                        ) as chunks:
                            for chunk in chunks:
                                if not chunk["Fwd Header Length"].equals(chunk.pop(DUPLICATE_COLUMN)):
                                    raise ValueError(f"The two Fwd Header Length columns differ in {name}")
                                if name == MONDAY_MEMBER:
                                    # One extra CSV round trip reproduces Monday's reference float text.
                                    chunk = pd.read_csv(
                                        io.StringIO(chunk.to_csv(index=False, lineterminator="\n")),
                                        dtype=DTYPES, low_memory=False,
                                    )
                                chunk.to_csv(stream, index=False, header=False, lineterminator="\r\n")
                                rows += len(chunk)

            digest = hashlib.sha256()
            with staged.open("rb") as stream:
                for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                    digest.update(block)
            actual_sha256 = digest.hexdigest()
            if actual_sha256 != REFERENCE_SHA256:
                raise ValueError(
                    f"Merged CSV failed SHA-256 verification: expected {REFERENCE_SHA256}, got {actual_sha256}. "
                    "Check that you have the original GeneratedLabelledFlows.zip. "
                    "The verified merge used pandas 2.3.3."
                )

            if overwrite:
                # The destination may have changed while the merge was running.
                _check_output_file(archive, output)
                os.replace(staged, output)
            else:
                # Refuse to replace a destination created while the merge was running.
                try:
                    os.link(staged, output)
                except FileExistsError:
                    _check_output_file(archive, output)
                    raise ValueError(output_exists) from None
                except OSError as error:
                    # Windows: ERROR_INVALID_FUNCTION (1) or ERROR_NOT_SUPPORTED (50).
                    winerror = getattr(error, "winerror", None)
                    if error.errno in {errno.ENOTSUP, errno.EOPNOTSUPP} or winerror in {1, 50}:
                        raise _UnsupportedHardLinksError(
                            "The output drive doesn’t support hard links. "
                            "Rerun with --overwrite or choose a different output drive."
                        ) from None
                    raise
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ids_ml.prepare_cicids2017",
        description="Prepare Notebook 1's merged CSV from GeneratedLabelledFlows.zip.",
    )
    parser.add_argument("archive", type=Path, help="Path to the downloaded ZIP.")
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT,
        help=f"CSV to write; default from the repository root: {DEFAULT_OUTPUT.as_posix()}.",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Allow replacing the output file after the merged CSV passes verification.",
    )
    args = parser.parse_args(argv)
    try:
        rows = prepare_archive(args.archive, args.output, overwrite=args.overwrite)
    except _UnsupportedHardLinksError as error:
        print(error, file=sys.stderr)
        return 1
    except zlib.error:
        print(
            "Could not read the ZIP: compressed data is damaged. Download GeneratedLabelledFlows.zip again.",
            file=sys.stderr,
        )
        return 1
    except (OSError, ValueError, BadZipFile, RuntimeError) as error:
        print(f"Could not prepare CIC-IDS-2017: {error}", file=sys.stderr)
        return 1
    print(f"Wrote {rows:,} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
