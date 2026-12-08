# Reproducing the results

There are three levels of reproduction. They differ in what you need and in how exactly the
numbers should match.

| Level | What you do | Needs | Expected match |
|---|---|---|---|
| 1. Recompute the tables | Run the summary scripts on the stored per-sample predictions (`results/pred/`, `results/pred_vqc/`) | This repository only | **Exact**, on any computer |
| 2. Retrain the models | Download the dataset, extract features (`01`-`05`), retrain (`06`, `07`, `32`, `36`) | Raw dataset from Xia et al. | **Identical** with the versions in `requirements.txt`; with other versions or CPUs, a few predictions near the decision boundary may change (differences of about 0.001-0.005 in balanced accuracy); the conclusions should not change |
| 3. Regenerate the attacks | Generate attacked files and run the adaptive attacker | Raw dataset + withheld attack code (on request) | Same as level 2 |

## Why the computer should not change the results

* Every random step uses a fixed seed from `configs/config.yaml` (splits, models, attacks, VQC initialisation and mini-batches).
* The quantum circuits are simulated exactly (statevector), not sampled, so there is no shot noise.
* Determinism was tested on the pilot machine: re-running from scratch gave bit-identical predictions
  (`results/logs/10_determinism_check.log`, and 930/930 identical attacked files in
  `results/logs/09_determinism_check.log`); a re-run of the VQC baseline for seed 42 also gave
  identical predictions and scores.

## What can differ

* **Run time** depends on the CPU; the times in the report are for a 2-vCPU, 8 GB machine.
* **Floating point**: a different NumPy/BLAS build, CPU type or library version can change the last
  digits of a score. Usually nothing changes; occasionally a file whose score is almost exactly on the
  decision boundary flips. This is why the study reports intervals over five splits and uses an
  equivalence margin of +/-0.05 rather than single numbers.

## Checking your re-run

```bash
python compare_to_stored.py <folder with your predictions> results/pred_vqc
```

It prints the share of identical predictions and the balanced-accuracy difference for every file and
fails if more than 1% of predictions differ.
