import csv
import errno
import hashlib
import io
from struct import unpack_from
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from ids_ml import prepare_cicids2017 as prepare

EXPECTED_ORDER = tuple(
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
MONDAY = "Monday-WorkingHours.pcap_ISCX.csv"


def _write_archive(
    path, *, conflicting_header_values=False, header_only=False, lineterminator="\r\n", header_padding=0
):
    # Reverse ZIP order and include the upstream directory's trailing space.
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        for name in reversed(EXPECTED_ORDER):
            header = [" " + column for column in prepare.SOURCE_COLUMNS]
            if name == EXPECTED_ORDER[0]:
                header[0] = " " * header_padding + header[0]
            row = ["0"] * len(header)
            row[0] = name
            row[20] = "20992.366412213738"
            row[-1] = "Web Attack – XSS" if name == MONDAY else ""
            if conflicting_header_values and name == EXPECTED_ORDER[-1]:
                row[61] = "20"
            content = io.StringIO(newline="")
            writer = csv.writer(content, lineterminator=lineterminator)
            writer.writerow(header)
            if not (header_only and name == EXPECTED_ORDER[-1]):
                writer.writerow(row)
            archive.writestr(f"TrafficLabelling /{name}", content.getvalue().encode("cp1252"))


@pytest.fixture
def fixture_reference(monkeypatch):
    # Fix the expected bytes independently of the production schema and order.
    monkeypatch.setattr(
        prepare,
        "REFERENCE_SHA256",
        "2bf49444067f651c66f92d0230b97101e6bc8352494ff604fae6258eb4106895",
    )


def test_prepare_archive_uses_reference_order_and_schema(tmp_path, fixture_reference):
    archive = tmp_path / "source archive"
    output = tmp_path / "candidate.csv"
    _write_archive(archive)

    assert prepare.main([str(archive), "--output", str(output)]) == 0
    with output.open(encoding="utf-8", newline="") as stream:
        csv_rows = csv.DictReader(stream)
        assert len(csv_rows.fieldnames) == 84
        assert csv_rows.fieldnames.count("Fwd Header Length") == 1
        assert "Source IP" in csv_rows.fieldnames
        assert "Src IP" not in csv_rows.fieldnames
        rows = list(csv_rows)
    assert [row["Flow ID"] for row in rows] == list(EXPECTED_ORDER)
    assert rows[0]["Label"] == ""
    monday = rows[EXPECTED_ORDER.index(MONDAY)]
    assert monday["Label"] == "Web Attack – XSS"
    assert all(row["Flow Bytes/s"] == "20992.366412213738" for row in rows)


def test_prepare_archive_rejects_unequal_duplicate_values(tmp_path, capsys):
    archive = tmp_path / "source.zip"
    output = tmp_path / "candidate.csv"
    _write_archive(archive, conflicting_header_values=True)

    assert prepare.main([str(archive), "--output", str(output)]) == 1
    assert "Fwd Header Length columns differ" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("overwrite", [False, True])
def test_prepare_archive_rejects_header_only_member(tmp_path, capsys, fixture_reference, overwrite):
    archive = tmp_path / "source.zip"
    output = tmp_path / "candidate.csv"
    _write_archive(archive, header_only=True)
    args = [str(archive), "--output", str(output)]
    if overwrite:
        output.write_bytes(b"existing file")
        args.append("--overwrite")

    assert prepare.main(args) == 1
    assert "failed SHA-256 verification" in capsys.readouterr().err
    if overwrite:
        assert output.read_bytes() == b"existing file"
    else:
        assert not output.exists()


def test_prepare_archive_reports_damaged_zip(tmp_path, capsys):
    archive = tmp_path / "source.zip"
    output = tmp_path / "candidate.csv"
    _write_archive(archive)
    with archive.open("r+b") as stream:
        # Skip the first local ZIP header and set a reserved DEFLATE block type.
        name_size, extra_size = unpack_from("<HH", stream.read(30), 26)
        stream.seek(30 + name_size + extra_size)
        stream.write(b"\xff")

    assert prepare.main([str(archive), "--output", str(output)]) == 1
    assert "Download GeneratedLabelledFlows.zip again." in capsys.readouterr().err
    assert not output.exists()


def test_prepare_archive_names_member_with_unreadable_header(tmp_path, capsys):
    archive = tmp_path / "source.zip"
    output = tmp_path / "candidate.csv"
    _write_archive(archive, lineterminator="\r")

    assert prepare.main([str(archive), "--output", str(output)]) == 1
    assert capsys.readouterr().err == (
        f"Could not prepare CIC-IDS-2017: Could not read CSV header in {EXPECTED_ORDER[0]}\n"
    )
    assert not output.exists()


def test_prepare_archive_rejects_oversized_header(tmp_path, capsys, fixture_reference):
    archive = tmp_path / "source.zip"
    output = tmp_path / "candidate.csv"
    _write_archive(archive, header_padding=64 * 1024)

    assert prepare.main([str(archive), "--output", str(output)]) == 1
    assert f"Could not read CSV header in {EXPECTED_ORDER[0]}: exceeds 65,536 bytes" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("parent_is_file", [False, True], ids=["missing", "file"])
def test_prepare_archive_names_invalid_output_parent(tmp_path, capsys, parent_is_file):
    archive = tmp_path / "source.zip"
    parent = tmp_path / "not-a-directory"
    if parent_is_file:
        parent.touch()
    output = parent / "candidate.csv"
    _write_archive(archive)

    assert prepare.main([str(archive), "--output", str(output)]) == 1
    assert capsys.readouterr().err == (
        f"Could not prepare CIC-IDS-2017: Output parent must be an existing directory: {parent}\n"
    )
    assert not output.exists()


@pytest.mark.parametrize("created_during_merge", [False, True])
def test_prepare_archive_does_not_overwrite(
    tmp_path, capsys, monkeypatch, fixture_reference, created_during_merge
):
    archive = tmp_path / "source.zip"
    output = tmp_path / "candidate.csv"
    _write_archive(archive)
    if created_during_merge:
        real_link = prepare.os.link

        def link_after_output_created(source, destination):
            destination.write_bytes(b"existing file")
            real_link(source, destination)

        monkeypatch.setattr(prepare.os, "link", link_after_output_created)
    else:
        output.write_bytes(b"existing file")

    assert prepare.main([str(archive), "--output", str(output)]) == 1
    assert "Output already exists" in capsys.readouterr().err
    assert output.read_bytes() == b"existing file"


@pytest.mark.parametrize("is_directory", [False, True])
def test_prepare_archive_requires_an_input_file(tmp_path, capsys, is_directory):
    archive = tmp_path / "source.zip"
    output = tmp_path / "candidate.csv"
    if is_directory:
        archive.mkdir()

    assert prepare.main([str(archive), "--output", str(output)]) == 1
    assert f"Expected a ZIP file at: {archive}" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize(
    ("error_number", "winerror", "unsupported"),
    [
        (errno.ENOTSUP, None, True),
        (errno.EINVAL, 1, True),
        (errno.EINVAL, 50, True),
        (errno.EPERM, None, False),
        (errno.EACCES, None, False),
        (errno.ENOSPC, None, False),
    ],
)
def test_prepare_archive_explains_only_unsupported_hard_links(
    tmp_path, capsys, monkeypatch, fixture_reference, error_number, winerror, unsupported
):
    archive = tmp_path / "source.zip"
    output = tmp_path / "candidate.csv"
    _write_archive(archive)
    error = OSError(error_number, "Link failed")
    if winerror is not None:
        error.winerror = winerror

    def fail_link(*_):
        raise error

    monkeypatch.setattr(prepare.os, "link", fail_link)

    assert prepare.main([str(archive), "--output", str(output)]) == 1
    stderr = capsys.readouterr().err
    if unsupported:
        assert stderr == (
            "The output drive doesn’t support hard links. "
            "Rerun with --overwrite or choose a different output drive.\n"
        )
    else:
        assert "Link failed" in stderr
        assert "--overwrite" not in stderr
    assert not output.exists()


@pytest.mark.parametrize("destination_exists", [False, True])
def test_prepare_archive_overwrite_does_not_use_hard_links(
    tmp_path, monkeypatch, fixture_reference, destination_exists
):
    archive = tmp_path / "source.zip"
    output = tmp_path / "candidate.csv"
    _write_archive(archive)
    if destination_exists:
        output.write_bytes(b"old CSV")

    def unexpected_link(*_):
        pytest.fail("--overwrite must not create a hard link")

    monkeypatch.setattr(prepare.os, "link", unexpected_link)

    assert prepare.main([str(archive), "--output", str(output), "--overwrite"]) == 0
    assert hashlib.sha256(output.read_bytes()).hexdigest() == prepare.REFERENCE_SHA256


@pytest.mark.parametrize("overwrite", [False, True])
@pytest.mark.parametrize("destination", ["directory", "source", "alias"])
def test_prepare_archive_rejects_invalid_output_before_opening_zip(
    tmp_path, capsys, monkeypatch, overwrite, destination
):
    archive = tmp_path / "source.zip"
    _write_archive(archive)
    original = archive.read_bytes()
    if destination == "directory":
        output = tmp_path
        message = "--output points to a directory. Include the CSV filename."
    else:
        output = archive
        if destination == "alias":
            output = tmp_path / "alias.csv"
            output.hardlink_to(archive)
        message = f"Output must not replace the input ZIP: {output}"

    def unexpected_open(*_):
        pytest.fail("The archive must not be opened with an invalid output path")

    monkeypatch.setattr(prepare, "ZipFile", unexpected_open)
    args = [str(archive), "--output", str(output)]
    if overwrite:
        args.append("--overwrite")

    assert prepare.main(args) == 1
    assert capsys.readouterr().err == f"Could not prepare CIC-IDS-2017: {message}\n"
    assert archive.read_bytes() == original
    if destination == "alias":
        assert output.samefile(archive)
