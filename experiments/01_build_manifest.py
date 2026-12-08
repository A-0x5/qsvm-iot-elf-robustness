"""
01_build_manifest.py — Inventory and validate the ARM subset of the Xia et al. IoT malware dataset.

For every file: SHA-256, MD5, family, binary label, size, and ELF header fields
(magic, class, endianness, e_machine, e_type). Flags non-ELF / non-ARM files and duplicates.

Usage:
    python experiments/01_build_manifest.py --raw <extracted_ARM_dir> --out data/processed/manifest.csv
"""
import argparse, hashlib, struct, sys
from pathlib import Path
import pandas as pd

EM = {40: "ARM", 183: "AArch64", 8: "MIPS", 3: "x86", 62: "x86-64"}
ET = {1: "REL", 2: "EXEC", 3: "DYN", 4: "CORE"}


def elf_header(b: bytes) -> dict:
    if len(b) < 20 or b[:4] != b"\x7fELF":
        return {"is_elf": False, "elf_class": None, "endian": None, "e_type": None, "e_machine": None}
    cls = {1: 32, 2: 64}.get(b[4])
    end = {1: "<", 2: ">"}.get(b[5])
    if end is None:
        return {"is_elf": True, "elf_class": cls, "endian": None, "e_type": None, "e_machine": None}
    e_type, e_machine = struct.unpack(end + "HH", b[16:20])
    return {"is_elf": True, "elf_class": cls, "endian": "LE" if end == "<" else "BE",
            "e_type": ET.get(e_type, str(e_type)), "e_machine": EM.get(e_machine, str(e_machine))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    root = Path(a.raw)
    rows = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        data = p.read_bytes()
        family = p.parent.name
        rows.append({
            "file_name": p.name,
            "family": family,
            "label": 0 if family.lower() == "benign" else 1,
            "size_bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "md5": hashlib.md5(data).hexdigest(),
            **elf_header(data),
        })
    df = pd.DataFrame(rows)
    df["name_is_md5"] = df["file_name"] == df["md5"]
    df["dup_count"] = df.groupby("sha256")["sha256"].transform("count")
    df["label_conflict"] = df.groupby("sha256")["label"].transform("nunique") > 1
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)

    print(f"files={len(df)}  unique_sha256={df.sha256.nunique()}")
    print(df.groupby("family").size().sort_values(ascending=False).to_string())
    print("\nis_elf:", df.is_elf.value_counts().to_dict())
    print("e_machine:", df.e_machine.value_counts(dropna=False).to_dict())
    print("elf_class:", df.elf_class.value_counts(dropna=False).to_dict())
    print("endian:", df.endian.value_counts(dropna=False).to_dict())
    print("e_type:", df.e_type.value_counts(dropna=False).to_dict())
    print("name_is_md5:", df.name_is_md5.value_counts().to_dict())
    print("files in duplicate groups:", int((df.dup_count > 1).sum()),
          " label conflicts (same hash, both labels):", int(df.label_conflict.sum()))


if __name__ == "__main__":
    sys.exit(main())
