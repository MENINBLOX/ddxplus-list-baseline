"""Download version 14 of the DDXPlus release from figshare into data/ddxplus and check it.

    python3 scripts/download_data.py [--without-test]

Later versions code the evidences differently and do not match BED's statistics file.
Every file is checked against figshare's MD5, and every CSV against the SHA-256 of the files used in the paper.
Standard library only.
"""

import argparse
import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

TARGET = Path(__file__).resolve().parents[1] / "data/ddxplus"
FIGSHARE = "https://ndownloader.figshare.com/files/"
FILES = {
    "release_conditions.json": ("35829014", "2362f270f183de2a88a1b017131f2f35"),
    "release_evidences.json": ("35829017", "08e39105d88524018afa89bf5d85d5d7"),
    "release_train_patients.zip": ("35945966", "41b15a0c362f0c0230a432c6863dc27b"),
    "release_validate_patients.zip": ("35945972", "2f1a5609a267d68c0c501b6f1f717020"),
    "release_test_patients.zip": ("35945969", "8d56376b0312ae59c0a90f186f3db7ad"),
}
CSV_SHA256 = {
    "release_train_patients.csv": "1bb2376feefa2d703123c4b29ce80f9ebab12211d0422490d1015c85ae4388f9",
    "release_validate_patients.csv": "000e632bc5216b3cbd98d89d3976de1342906a887029f4049db4bbac8907b3bd",
    "release_test_patients.csv": "c44c346ed6af1e097c36957b1145aaae8ba3f8f7e94a221f511b76d676a111ef",
}


def digest(path: Path, algorithm: str) -> str:
    h = hashlib.new(algorithm)
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(name: str) -> Path:
    file_id, md5 = FILES[name]
    path = TARGET / name
    if not path.exists():
        print(f"downloading {name}")
        part = path.with_suffix(path.suffix + ".part")
        with urllib.request.urlopen(FIGSHARE + file_id) as response, part.open("wb") as f:
            shutil.copyfileobj(response, f)
        part.rename(path)
    if digest(path, "md5") != md5:
        sys.exit(f"{path} is not the file of version 14; remove it and run again")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description="Download DDXPlus version 14.")
    ap.add_argument("--without-test", action="store_true", help="leave the test split out")
    args = ap.parse_args()
    TARGET.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        if args.without_test and "test" in name:
            continue
        path = fetch(name)
        if path.suffix != ".zip":
            continue
        csv = path.with_suffix(".csv")
        if not csv.exists():
            with zipfile.ZipFile(path) as z:
                [member] = [m for m in z.namelist() if not m.endswith("/")]
                with z.open(member) as source, csv.open("wb") as f:
                    shutil.copyfileobj(source, f)
        if digest(csv, "sha256") != CSV_SHA256[csv.name]:
            sys.exit(f"{csv} is not the file used in the paper; remove it and run again")
    print(f"{TARGET} is complete")


if __name__ == "__main__":
    main()
