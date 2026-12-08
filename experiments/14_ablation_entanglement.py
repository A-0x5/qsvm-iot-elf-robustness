"""
14_ablation_entanglement.py — the ablation announced in D-017: ZZFeatureMap with FULL entanglement (28 ZZ pairs) instead of
linear entanglement (7 pairs); everything else identical to step 07 (same splits, same inner-CV tuning protocol and grid,
exact statevector, 8 qubits, reps = 2).  It re-uses `run_setting` of 07_qsvm.py, so protocol and code are the same.
Clean test performance only (no attack evaluation was run with this circuit).

Outputs : results/tables/ablation_fullent/qsvm_raw_<setting>.csv, qsvm_cv_<setting>.csv
Usage   : OMP_NUM_THREADS=1 python experiments/14_ablation_entanglement.py --setting dyn
          OMP_NUM_THREADS=1 python experiments/14_ablation_entanglement.py --setting full
"""
import argparse
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.quantum_kernels import feature_map
from src.utils.seed import load_config

spec = importlib.util.spec_from_file_location("m07", ROOT / "experiments" / "07_qsvm.py")
m07 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m07)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", choices=["full", "dyn"], required=True)
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--outdir", default="results/tables/ablation_fullent")
    a = ap.parse_args()
    cfg = load_config(str(ROOT / "configs/config.yaml"))
    Path(a.outdir).mkdir(parents=True, exist_ok=True)
    fmap = feature_map(n_qubits=8, reps=2, entanglement="full")
    print("entanglement = full; circuit depth", fmap.decompose().depth(), flush=True)
    m07.run_setting(a.setting, cfg, fmap, a.seeds or cfg["seeds_repeats"], a.outdir)
