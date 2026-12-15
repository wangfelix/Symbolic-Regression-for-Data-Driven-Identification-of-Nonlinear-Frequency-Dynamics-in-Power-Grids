"""Unpack the identified equations and scores from reference/ into the output directory."""

import argparse
import hashlib
import shutil
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.paths import OUTPUT, REFERENCE

METHODS = ("pysr", "sindy", "svise")
ARCHIVE_SHA256 = {
    "empirical": "dc261891682079f3a98394065ad58c47618f7b1960698ced7771e0745cd30e60",
    "synthetic": "39465157e96d3b4edaeaf73d46381987bc44c89a501b54aea1381a69e244886a",
}


def sha256(stream):
    return hashlib.file_digest(stream, "sha256").hexdigest()


def fit_tables(dataset, method):
    """Verify the archive before streaming the selected CSV and JSON files."""
    archive = REFERENCE / dataset / "fits.tar.xz"
    with archive.open("rb") as stream:
        if sha256(stream) != ARCHIVE_SHA256[dataset]:
            raise ValueError(
                f"Checksum mismatch for {archive}. Obtain a fresh copy of the archive."
            )
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode="r|xz") as tables:
            for member in tables:
                path = Path(member.name)
                if (
                    not member.isfile()
                    or len(path.parts) < 3
                    or path.parts[0] != dataset
                    or path.parts[1] not in METHODS
                    or ".." in path.parts
                    or path.suffix not in {".csv", ".json"}
                ):
                    raise ValueError(f"Unexpected results table: {member.name}")
                if method is None or path.parts[1] == method:
                    with tables.extractfile(member) as source:
                        yield path, source


def unpack_fits(dataset, output, method=None):
    """Check all destinations before writing any table to the output directory."""
    output = output.resolve()
    pending = []
    matched = 0
    with TemporaryDirectory() as work:
        for path, source in fit_tables(dataset, method):
            target = output / path
            if not target.resolve().is_relative_to(output):
                raise ValueError(f"Destination is outside the output directory: {target}")
            matched += 1
            if target.exists() or target.is_symlink():
                if target.is_file():
                    with target.open("rb") as current:
                        if sha256(current) == sha256(source):
                            continue
                raise FileExistsError(
                    f"Refusing to overwrite {target}. Use a fresh GRIDFREQ_OUTPUT_DIR."
                )
            staged = Path(work) / str(matched)
            with staged.open("xb") as temp:
                shutil.copyfileobj(source, temp)
            pending.append((staged, target))

        for staged, target in pending:
            target.parent.mkdir(parents=True, exist_ok=True)
            with staged.open("rb") as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)
    return matched, len(pending)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", choices=ARCHIVE_SHA256, default="empirical", help="Default: empirical"
    )
    parser.add_argument("--method", choices=METHODS, help="Unpack one method (default: all three)")
    args = parser.parse_args()
    try:
        matched, written = unpack_fits(args.dataset, OUTPUT, args.method)
    except (OSError, ValueError, tarfile.TarError) as error:
        parser.error(str(error))
    print(f"Verified {matched} {args.dataset} files. Wrote {written} to {OUTPUT / args.dataset}.")


if __name__ == "__main__":
    main()
