"""Rebuild the five preprint tables as CSV from archived evidence, without ML dependencies."""
import argparse
import csv
from pathlib import Path
import re
import subprocess

from reporting.build_paper import BASE, OUT, build_tex


def tables(tex):
    """Export the same rounded rows as the manuscript, including uncertainty intervals."""
    for name, body in re.findall(
        r"\\label\{tab:(\w+)\}.*?\\toprule\s*(.*?)\\bottomrule", tex, re.S
    ):
        body = body.replace(r"\midrule", "").replace(r"\_", "_").replace(r"\%", "%")
        body = body.replace(r"$^{\dagger}$", "*").replace("$-$", "-").replace(r"\ ", " ")
        body = re.sub(r"\\texttt\{([^{}]*)\}", r"\1", body)
        rows = [[cell.strip() for cell in line.split("&")]
                for line in body.split(r"\\") if line.strip()]
        if not rows or any(len(row) != len(rows[0]) for row in rows):
            raise ValueError(f"Malformed table {name}")
        yield name, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", action="store_true", help="also compile with Tectonic")
    parser.add_argument("--out", type=Path, default=Path(BASE) / "build" / "paper")
    args = parser.parse_args()
    tex = build_tex()
    if tex != Path(OUT).read_text(encoding="utf-8"):
        parser.error("Manuscript differs from evidence. Regenerate with python -m reporting.build_paper")
    args.out.mkdir(parents=True, exist_ok=True)
    source = args.out / "main.tex"
    source.write_text(tex, encoding="utf-8")
    outputs = list(tables(tex))
    if [name for name, _ in outputs] != ["scorecard", "extrap", "memory", "offline", "independent"]:
        parser.error("Expected the five release tables in manuscript order")
    for name, rows in outputs:
        path = args.out / f"{name}.csv"
        with path.open("w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerows(rows)
        print(f"{path}: {len(rows)-1} rows")
    if args.pdf:
        subprocess.run(["tectonic", "--outdir", str(args.out), str(source)], check=True)


if __name__ == "__main__":
    main()
