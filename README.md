# Quantum-kernel malware detectors under adaptive evasion: a matched comparison on ARM IoT ELF binaries

Code, configuration and result evidence for the manuscript of **Abrar Ali Alzahrani**
(Al-Baha University, 2026; ORCID [0009-0004-2718-5268](https://orcid.org/0009-0004-2718-5268)),
submitted to *Quantum Machine Intelligence*. The study began as an MSc Research Methods proposal.

The study compares two quantum-kernel SVMs (fidelity and projected, 8 qubits, exact statevector
simulation) with matched classical detectors on ARM-32 IoT ELF malware, on clean data and under
append-only attacks that leave the loaded program image unchanged.

> **Status.** The results in `results/` are those reported in the manuscript: the development dataset
> (Xia et al., 2026) with five stratified 80/20 splits (seeds 42, 123, 2025, 7, 999), and a replication
> of the clean comparison on the public CyberScienceLab IoT opcode dataset (`39_d4_replication.py`).

Repository: https://github.com/A-0x5/qsvm-iot-elf-robustness

## What is in this repository

| Path | Content |
|---|---|
| `configs/config.yaml` | Seeds, grids, budgets, donor rule; read by every script |
| `src/` | Data loading and metrics (`data.py`), quantum kernels (`quantum_kernels.py`, `fast_qkernel.py`, `product_qkernel.py`), variational quantum classifier baseline (`vqc.py`) |
| `experiments/` | Numbered pipeline scripts (see below) |
| `tests/` | Unit tests of the kernels and simulators |
| `data/manifests/` | SHA-256 manifest of the 5,395 cleaned files with label, family and ELF type; split assignment per seed; donor list |
| `results/tables/` | Every result table of the pilot (CSV) |
| `results/figures/`, `results/logs/` | Figures and execution logs |
| `results/pred_vqc/` | Per-sample predictions of the VQC baseline (clean and attacked) |

## What is *not* in this repository, and why

* **No malware binaries and no attacked files.** Obtain the dataset from the original authors
  (Xia et al., *Scientific Reports* 16, 10607, 2026) and verify it against
  `data/manifests/d1_manifest_sha256.csv`.
* **No code that writes modified binaries.** Attack generation, the adaptive attacker and the
  generation of adversarial-training data are withheld from the public release so that no
  ready-to-use evasion tool is published. Their numeric outputs are included in `results/tables/`.
  The scripts are available to editors and reviewers on request.
  The list of withheld files is in `WITHHELD.txt`.

## Reproducibility

See `REPRODUCE.md`: the tables are recomputed exactly from the stored predictions on any computer; retraining gives identical results with the pinned versions and is checked with `compare_to_stored.py`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Pipeline (scripts that are included)

| Step | Script | Needs binaries? |
|---|---|---|
| Manifest, cleaning | `01_build_manifest.py`, `02_clean_dataset.py` | yes |
| Features (549 static) | `03_extract_features.py` | yes |
| Leakage audit, splits | `04_leakage_audit.py`, `05_make_splits.py` | features |
| Classical baselines | `06_classical_baselines.py`, `32_gbdt_baseline.py` | features |
| Quantum kernels | `07_qsvm.py`, `07b_grid_edge_check.py`, `07c_audit_checks.py` | features |
| Kernel geometry | `08_kernel_analysis.py` | features |
| Robustness scoring | `10_robustness.py`, `10b_robustness_summary.py` | attacked features |
| Statistics | `11_statistics.py`, `11b_lofo.py`, `11c_paper_tables.py` | no (tables) |
| Provenance audit | `12_provenance_check.py` | no (tables) |
| Ablations | `14_ablation_entanglement.py`, `14b_ablation_shots.py`, `14c_ablation_summary.py` | features |
| Closest competitor (VQC) | `36_vqc_baseline.py` | features + attacked features |

Example:

```bash
OMP_NUM_THREADS=1 python experiments/36_vqc_baseline.py --seed 42
python experiments/36_vqc_baseline.py --summarize
```

Scripts that need raw binaries expect the extracted ARM archive under `work/raw/extracted/ARM`.

## Pilot results (development dataset, mean of 5 splits)

Clean balanced accuracy, 8-D matched input:

| Model | Balanced accuracy |
|---|---|
| QSVM, fidelity kernel | 0.967 |
| QSVM, projected kernel | 0.965 |
| SVM, RBF kernel (matched baseline) | 0.966 |
| Random Forest | 0.962 |
| Logistic regression | 0.929 |
| VQC (Q-MALDetect-style, closest competitor) | 0.934 |

Full tables: `results/tables/main_summary.csv`, `robustness_*.csv`, `vqc_*.csv`.

## Responsible use

Malware was handled only in an isolated environment and never executed. Only SHA-256 hashes were
sent to VirusTotal. Use this code for research on detector robustness and defences only.

## Citation

If you use this material, cite the proposal:

> A. Ali, *Robustness of Quantum-Kernel Classifiers Against Loader-Preserving Append-Only Attacks
> on ARM-32 IoT ELF Malware*, Research Proposal, MSc in Cybersecurity, Al-Baha University, 2026.

## Licence

Code: MIT (see `LICENSE`). Result tables: CC BY 4.0.

## How to cite

Alzahrani, A. A. (2026). *Quantum-kernel malware detectors under adaptive evasion: a matched comparison
on ARM IoT ELF binaries*. Manuscript submitted to Quantum Machine Intelligence.
