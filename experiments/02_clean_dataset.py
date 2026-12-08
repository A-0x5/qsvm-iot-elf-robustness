"""
02_clean_dataset.py — Apply documented inclusion/exclusion criteria to the manifest.

Criteria (each logged with its count so the paper can report a PRISMA-style flow):
  C1  keep valid ELF files only                 (drops macOS AppleDouble '._*' artefacts)
  C2  keep e_machine == ARM, 32-bit
  C3  keep little-endian only                   (all BE files are malware -> shortcut risk)
  C4  keep e_type in {EXEC, DYN}                (all REL files are benign kernel modules -> shortcut risk)
  C5  drop exact duplicates by SHA-256          (keep first in sorted order)

Usage:
    python experiments/02_clean_dataset.py --manifest data/processed/manifest.csv \
        --out data/processed/manifest_clean.csv --report results/tables/dataset_flow.csv
"""
import argparse
from pathlib import Path
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    a = ap.parse_args()

    d = pd.read_csv(a.manifest).sort_values(["family", "file_name"]).reset_index(drop=True)
    flow = [("Initial (ARM.rar)", len(d), int((d.label == 0).sum()), int((d.label == 1).sum()))]

    def step(name, mask):
        nonlocal d
        d = d[mask].reset_index(drop=True)
        flow.append((name, len(d), int((d.label == 0).sum()), int((d.label == 1).sum())))

    step("C1 valid ELF", d.is_elf == True)
    step("C2 ARM 32-bit", (d.e_machine == "ARM") & (d.elf_class == 32))
    step("C3 little-endian", d.endian == "LE")
    step("C4 EXEC/DYN only", d.e_type.isin(["EXEC", "DYN"]))
    step("C5 unique SHA-256", ~d.duplicated("sha256", keep="first"))

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(a.out, index=False)
    rep = pd.DataFrame(flow, columns=["step", "total", "benign", "malware"])
    rep["removed"] = rep.total.shift(1) - rep.total
    rep.to_csv(a.report, index=False)
    print(rep.to_string(index=False))
    print("\nFinal family counts:\n" + d.family.value_counts().to_string())
    print("\ne_type x label:\n" + pd.crosstab(d.e_type, d.label).to_string())


if __name__ == "__main__":
    main()
