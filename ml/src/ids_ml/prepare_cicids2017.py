"""Reproduce Notebook 1's raw CSV from the original labeled-flow ZIP."""

from __future__ import annotations

import argparse
import csv
import errno
import io
import os
import sys
import zlib
from collections.abc import Iterator
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile, ZipInfo

from .data import sha256_file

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
DEFAULT_OUTPUT = Path("ml/data/raw/cicids2017_merged.csv")
REFERENCE_SHA256 = "1b3e2f4b914328e73304f706a1e5a97d5bd070eb69b032ebbe58d1d3aa169218"
ENCODING = "cp1252"
MAX_HEADER_BYTES = 64 * 1024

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
FIRST_HEADER = SOURCE_COLUMNS.index("Fwd Header Length")
SECOND_HEADER = SOURCE_COLUMNS.index("Fwd Header Length", FIRST_HEADER + 1)
OUTPUT_COLUMNS = SOURCE_COLUMNS[:SECOND_HEADER] + SOURCE_COLUMNS[SECOND_HEADER + 1:]


def verify_merged_csv(path: Path) -> None:
    """Check the exact dataset before publishing it or loading it for analysis."""
    actual = sha256_file(path)
    if actual != REFERENCE_SHA256:
        raise ValueError(
            f"Merged CSV failed SHA-256 verification: expected {REFERENCE_SHA256}, got {actual}. "
            "Regenerate it from the original GeneratedLabelledFlows.zip with ids_ml.prepare_cicids2017."
        )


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


def _member_rows(source: ZipFile, info: ZipInfo) -> Iterator[list[str]]:
    name = PurePosixPath(info.filename).name
    with source.open(info) as member:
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
        # Keep the original decimal strings, including missing and infinite values.
        with io.TextIOWrapper(member, encoding=ENCODING, newline="") as text:
            try:
                for row in csv.reader(text, strict=True):
                    if len(row) != len(SOURCE_COLUMNS):
                        raise ValueError(f"Unexpected number of fields in {name}")
                    if row[FIRST_HEADER] != row[SECOND_HEADER]:
                        raise ValueError(f"The two Fwd Header Length columns differ in {name}")
                    del row[SECOND_HEADER]
                    yield row
            except csv.Error as error:
                raise ValueError(f"Could not read CSV data in {name}: {error}") from None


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
                writer = csv.writer(stream)
                writer.writerow(OUTPUT_COLUMNS)
                for name in MEMBER_ORDER:
                    for row in _member_rows(source, members[name]):
                        writer.writerow(row)
                        rows += 1

            verify_merged_csv(staged)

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
