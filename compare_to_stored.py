"""compare_to_stored.py - compare predictions you regenerated with the ones stored in this repository.

Usage: python compare_to_stored.py <your_pred_dir> results/pred_vqc
Prints, for every file present in both folders: share of identical predictions, the largest absolute
score difference, and the balanced-accuracy difference (clean files). Exit code 1 if any file differs
in more than 1% of its predictions.
"""
import sys
from pathlib import Path
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

mine, ref = Path(sys.argv[1]), Path(sys.argv[2])
bad = False
for f in sorted(ref.glob("*.csv.gz")):
    g = mine / f.name
    if not g.exists():
        continue
    a, b = pd.read_csv(g), pd.read_csv(f)
    key = [c for c in ["seed", "model", "sha256", "attack", "budget"] if c in a.columns]
    m = a.merge(b, on=key, suffixes=("_mine", "_ref"))
    same = (m.pred_mine == m.pred_ref).mean()
    dmax = (m.score_mine - m.score_ref).abs().max()
    line = f"{f.name}: rows={len(m)} identical predictions={same:.4f} max |score diff|={dmax:.2e}"
    if "label_mine" in m:
        d = balanced_accuracy_score(m.label_mine, m.pred_mine) - balanced_accuracy_score(m.label_ref, m.pred_ref)
        line += f"  BA diff={d:+.4f}"
    print(line)
    bad |= same < 0.99
sys.exit(1 if bad else 0)
