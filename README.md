# Retrain or react? A Bayes-risk decision layer for the retraining dilemma in data-driven process monitoring

This repository contains the code, intermediate results and LaTeX sources that support the article

> E. Tocto Cano, A. R. Condori-Coaquira, C. M. Coaquira Tuco, J. L. López-Gonzales.
> *Retrain or react? A Bayes-risk decision layer for the retraining dilemma in data-driven process monitoring.*
> Journal of Process Control (manuscript JPROCONT-D-26-01014, under revision).

After a monitoring model raises an alarm, the plant must decide whether to act on the process (a fault)
or on the model (a legitimate operating change). The layer computes the posterior probability of a fault
from the post-alarm trajectory of the monitoring statistic and from contribution-based evidence, and decides
to intervene, retrain or wait by minimising an expected cost with asymmetric losses.

## Repository structure

| Folder | Content |
|---|---|
| `02_scripts/` | All Python code, numbered in execution order (see below) |
| `03_resultados/` | Every CSV, text report and figure produced by the scripts; the numbers in the paper are read from here |
| `04_manuscrito_revision/` | LaTeX sources of the revised manuscript (marked and clean versions), supplementary material, tables (`tablas/`) and figures (`figuras/`), with compiled PDFs |
| `01_datos/` | Small data files; the processed episodes are attached to the release [`v1.0-rev1`](https://github.com/etocto/retrain-or-react/releases/tag/v1.0-rev1) |
| `docs/` | Original submission (for comparison with the revised version) |

## Data

| Dataset | Source | Licence | How to obtain |
|---|---|---|---|
| Extended Tennessee Eastman (Reinartz et al., 2021), mode 1 | DTU Data, figshare article 13385936 | CC0 | `02_scripts/02_tep.py` reads the required ranges (about 24 GB file) |
| 3W (Petrobras) | https://github.com/petrobras/3W | CC BY 4.0 | `02_scripts/00_descargar_3w.py` |
| Continuous stirred-tank reactor | simulated | — | `02_scripts/15_b1_cstr_simular.py` |
| Processed episodes (`episodios_tep.joblib`, `episodios_3w.joblib`, `episodios_cstr.joblib`) | this repository | CC BY 4.0 | download from release `v1.0-rev1` into `01_datos/processed/episodios/` |

With the processed episodes from the release, every result can be reproduced from step 04 onwards without
downloading the raw data.

## Reproducing the results

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# optional: keep heavy data outside the project folder
export RRR_DATOS=~/dataset/retrain_or_react
```

| Step | Script | Purpose |
|---|---|---|
| 00–01 | `00_descargar_3w.py`, `01_explorar_3w.py` | Download and explore the 3W dataset |
| 02–03 | `02_tep.py`, `03_preparar_episodios.py` | Extract the Tennessee Eastman runs and build alarm episodes and partitions |
| 04–06 | `04_politicas.py`, `05_evaluar.py`, `06_jpc.py` | Benchmark policies P0–P5, evidence inputs, evaluation over the cost map, tables of the original submission |
| 07 | `07_pt1_correcciones.py` | Corrections of the revision (tie rule, prior at the alarm, conditional Bayes factor; versions V0–V4) |
| 08–09 | `08_pt2_analisis.py`, `09_pt2_monitor.py` | Noise diagnostics, value of waiting, ablations, common monitor, post-decision monitoring, number of components |
| 10–11 | `10_pt3_estres.py`, `11_pt4_recal3w.py` | Stress tests; recalibration on held-out wells |
| 12–13 | `12_calibracion_bf.py`, `13_c2_umbrales_dp.py` | Calibration of the posterior; thresholds derived by backward induction |
| 14 | `14_a3_kpca.py` | Kernel PCA monitor |
| 15–16 | `15_b1_cstr_simular.py`, `16_b1_cstr_evaluar.py` | Reactor simulation and evaluation |
| 17 | `17_manuscrito_v4.py` | Final tables and figures of the revised manuscript |

Shared modules: `config.py` (paths), `monitoreo.py` (PCA monitor and limits), `brp.py`, `brp_v2.py`
(decision layer), `revision_comun.py` (common evaluation of the revision), `bibmon_nnv.py`
(nearest-normal-value contributions copied unmodified from the open-source BibMon library, Apache-2.0).
Comments and file names are in Spanish.

## Licence

Code: MIT (see `LICENSE`). Results, processed data and manuscript sources: CC BY 4.0.
`bibmon_nnv.py` keeps its original Apache-2.0 licence. The 3W data are CC BY 4.0 (Petrobras) and the
extended Tennessee Eastman data CC0 (Reinartz, Kulahci and Ravn, 2021).

## How to cite

See `CITATION.cff`. Contact: Esteban Tocto Cano (estocan@upeu.edu.pe), Universidad Peruana Unión.
