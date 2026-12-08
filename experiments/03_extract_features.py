"""
03_extract_features.py — Static, linkage-invariant feature extraction for ARM ELF binaries.

Feature groups (prefix -> group):
  byte_hist_*   normalised byte histogram (256)
  bent_*        byte-entropy histogram, EMBER-style (16 entropy bins x 16 byte bins = 256)
  g_*           global statistics (entropy, log size)
  sec_*         section-level structure / entropy
  str_*         printable-string statistics and IoT-botnet indicators

Deliberately EXCLUDED (decision D-005): e_type, PT_INTERP / PT_DYNAMIC, .interp, .dynamic,
imports / dynamic symbols / needed libraries — they encode the linkage type (shortcut).

Usage:
    python experiments/03_extract_features.py --raw <extracted_ARM_dir> \
        --manifest data/processed/manifest_clean.csv --out data/processed/features.csv
"""
import argparse, math, re
from pathlib import Path
import numpy as np
import pandas as pd
import lief

lief.logging.disable()

WINDOW, STEP = 2048, 1024
STR_RE = re.compile(rb"[\x20-\x7e]{5,}")
IP_RE = re.compile(rb"\b(?:\d{1,3}\.){3}\d{1,3}\b")
URL_RE = re.compile(rb"(?:https?|ftp|tftp)://", re.I)
SHELL_KW = [b"busybox", b"wget", b"tftp", b"/bin/sh", b"chmod", b"/proc/", b"iptables",
            b"/dev/watchdog", b"/tmp/", b"curl"]
SECTIONS = [".text", ".data", ".rodata", ".bss"]


def entropy(counts: np.ndarray) -> float:
    n = counts.sum()
    if n == 0:
        return 0.0
    p = counts[counts > 0] / n
    return float(-(p * np.log2(p)).sum())


def byte_features(b: np.ndarray) -> dict:
    hist = np.bincount(b, minlength=256).astype(float)
    f = {f"byte_hist_{i}": v for i, v in enumerate(hist / max(len(b), 1))}
    bent = np.zeros((16, 16))
    if len(b) < WINDOW:
        windows = [b]
    else:
        windows = [b[i:i + WINDOW] for i in range(0, len(b) - WINDOW + 1, STEP)]
    for w in windows:
        c = np.bincount(w >> 4, minlength=16).astype(float)
        e = entropy(np.bincount(w, minlength=256)) / 8.0           # normalised 0..1
        bent[min(int(e * 16), 15)] += c
    bent = bent.ravel() / max(bent.sum(), 1)
    f.update({f"bent_{i}": v for i, v in enumerate(bent)})
    f["g_entropy"] = entropy(hist)
    f["g_log_size"] = math.log10(len(b) + 1)
    return f


def section_features(path: Path, data: bytes) -> dict:
    f = {"sec_parse_ok": 0, "sec_count": 0, "sec_has_headers": 0, "sec_exec_ratio": 0.0,
         "sec_max_entropy": 0.0, "sec_mean_entropy": 0.0, "seg_load_count": 0}
    for s in SECTIONS:
        k = s.strip(".")
        f[f"sec_{k}_present"] = 0
        f[f"sec_{k}_size_ratio"] = 0.0
        f[f"sec_{k}_entropy"] = 0.0
    try:
        elf = lief.ELF.parse(str(path))
    except Exception:
        elf = None
    if elf is None:
        return f
    f["sec_parse_ok"] = 1
    secs = [s for s in elf.sections if s.name]                       # skip NULL section
    f["sec_count"] = len(secs)
    f["sec_has_headers"] = int(len(secs) > 0)
    f["seg_load_count"] = sum(1 for sg in elf.segments if sg.type == lief.ELF.Segment.TYPE.LOAD)
    size = max(len(data), 1)
    ents, exec_bytes = [], 0
    for s in secs:
        content = np.frombuffer(bytes(s.content), dtype=np.uint8) if s.size and s.type != lief.ELF.Section.TYPE.NOBITS else np.empty(0, np.uint8)
        e = entropy(np.bincount(content, minlength=256)) if len(content) else 0.0
        ents.append(e)
        if s.has(lief.ELF.Section.FLAGS.EXECINSTR):
            exec_bytes += s.size
        name = s.name.decode("latin-1") if isinstance(s.name, bytes) else s.name   # malformed names
        k = name.strip(".")
        if name in SECTIONS:
            f[f"sec_{k}_present"] = 1
            f[f"sec_{k}_size_ratio"] = s.size / size
            f[f"sec_{k}_entropy"] = e
    if ents:
        f["sec_max_entropy"] = max(ents)
        f["sec_mean_entropy"] = float(np.mean(ents))
    f["sec_exec_ratio"] = exec_bytes / size
    return f


def string_features(data: bytes) -> dict:
    strs = STR_RE.findall(data)
    lens = [len(s) for s in strs]
    f = {
        "str_count_per_kb": len(strs) / (len(data) / 1024 + 1e-9),
        "str_mean_len": float(np.mean(lens)) if lens else 0.0,
        "str_bytes_ratio": sum(lens) / max(len(data), 1),
        "str_ip_count": len(IP_RE.findall(data)),
        "str_url_count": len(URL_RE.findall(data)),
    }
    low = data.lower()
    for kw in SHELL_KW:
        f["str_kw_" + kw.decode().strip("/").replace("/", "_")] = int(kw in low)
    f["str_kw_total"] = sum(f[k] for k in f if k.startswith("str_kw_"))
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    man = pd.read_csv(a.manifest)
    rows = []
    for i, r in man.iterrows():
        p = Path(a.raw) / r.family / r.file_name
        data = p.read_bytes()
        b = np.frombuffer(data, dtype=np.uint8)
        row = {"sha256": r.sha256, "family": r.family, "label": r.label, "e_type": r.e_type}
        row.update(byte_features(b))
        row.update(section_features(p, data))
        row.update(string_features(data))
        rows.append(row)
        if (i + 1) % 500 == 0:
            print(f"{i + 1}/{len(man)}", flush=True)
    df = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False, float_format="%.8g")
    feat = [c for c in df.columns if c not in ("sha256", "family", "label", "e_type")]
    print(f"samples={len(df)} features={len(feat)}")
    for g in ["byte_hist_", "bent_", "g_", "sec_", "seg_", "str_"]:
        print(f"  {g:<11}{sum(c.startswith(g) for c in feat)}")
    print("lief parse failures:", int((df.sec_parse_ok == 0).sum()))
    print("NaN cells:", int(df[feat].isna().sum().sum()))


if __name__ == "__main__":
    main()
