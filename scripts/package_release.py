"""Prepare the scientific release assets from a committed revision without publishing."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def package(revision, out):
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", revision + "^{commit}"], cwd=ROOT, text=True
    ).strip()
    version = subprocess.check_output(
        ["git", "show", commit + ":CITATION.cff"], cwd=ROOT, encoding="utf-8"
    )
    version = next(line.split('"')[1] for line in version.splitlines() if line.startswith("version:"))
    prefix = f"RL-Experiments-Lab-v{version}"
    out.mkdir(parents=True, exist_ok=True)
    source = out / f"{prefix}.zip"
    tables = out / f"{prefix}-tables.zip"
    report = out / f"{prefix}.pdf"
    subprocess.run(["git", "-c", "core.autocrlf=false", "archive", "--format=zip",
                    f"--prefix={prefix}/", "-o", str(source), commit], cwd=ROOT, check=True)
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(source) as archive:
            archive.extractall(tmp)
        snapshot = Path(tmp) / prefix
        subprocess.run([sys.executable, "-S", "-m", "reporting.reproduce"],
                       cwd=snapshot, check=True)
        report.write_bytes((snapshot / "paper/main.pdf").read_bytes())
        with zipfile.ZipFile(tables, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for csv in sorted((snapshot / "build/paper").glob("*.csv")):
                archive.writestr(zipfile.ZipInfo(csv.name), csv.read_bytes())
    with (out / "SHA256SUMS").open("w", encoding="ascii", newline="\n") as f:
        for asset in (report, source, tables):
            f.write(f"{hashlib.sha256(asset.read_bytes()).hexdigest()}  {asset.name}\n")
    print(f"Packaged {commit} into {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default="HEAD")
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    package(args.revision, args.out.resolve())
