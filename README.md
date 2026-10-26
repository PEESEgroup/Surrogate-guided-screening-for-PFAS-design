# Reconciling C-F Bond Lability with Interfacial Activity in Per- and Polyfluoroalkyl Surfactants through Active-Learning Exploration 


[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23349216.svg)](https://doi.org/10.5281/zenodo.23349216)

Code and data for *Reconciling C-F Bond Lability with Interfacial Activity in Per- and Polyfluoroalkyl Surfactants through Active-Learning Exploration*.

This repository runs a closed-loop active-learning (AL) campaign that searches
PubChem's PFAS inventory for surfactants that keep strong air–water interfacial
activity while carrying a weak (more degradable) C–F bond. A fragment-pair
message-passing surrogate proposes candidates, a DFT oracle scores their weakest
C–F bond-dissociation energy (BDE), and the confirmed labels are folded back into
the surrogate over ten acquisition cycles.

```
   PubChem PFAS pool ──► MPNN surrogate (BDE) ──► acquisition
   (OECD-filtered)            ▲                   low-BDE decile
                              │                   → LCB (μ − κσ)
                              │                   → k-means diversity
                      DFT oracle (ORCA)  ◄──────── batch of 50
                   weakest C–F BDE + log Ki
                              │
                              └──► labels appended, surrogate refit ──► next cycle
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Core dependencies (PyTorch, RDKit, scikit-learn, statsmodels, UMAP) install with
the package. The DFT oracle calls **ORCA 6.1** as an external executable; it is
not a Python dependency and must be installed separately and on your `PATH` to
run new oracle evaluations. Reproducing the analysis and figures from the shipped
results does not require ORCA.

## How it works

**Surrogate.** An ensemble of five fragment-pair MPNNs (128-dimensional,
six message-passing layers, ~0.69 M parameters each) predicts a bond's BDE from
the two radical fragments it produces, BDE = E(f₁) + E(f₂) − E(parent). The
encoder is pretrained on the C–F subset of BDE-db2 and fine-tuned with the
encoder frozen; the ensemble spread supplies the uncertainty used in acquisition.

**Pool and interfacial activity.** Candidates come from the OECD-filtered PubChem
PFAS list. Air–water interfacial activity is scored with the Brusseau–Van Glubt
QSPR, log Ki = 0.0174·Vm − 7.05, using a fast molar-refractivity proxy for the
molar volume Vm during acquisition and an MMFF 3D volume for the reported values.

**Acquisition.** Each cycle takes the lowest-BDE decile of the surrogate's
predictions, ranks it by a lower confidence bound (μ − κσ, κ = 2), and picks a
diverse batch of 50 by k-means over 2048-bit Morgan (radius 2) fingerprints.
Cycles 1–3 select on BDE alone; cycles 4–10 add the interfacial-activity window
(−4.0 < log Ki < −1.5) and a minimum fluorinated-carbon count of 4.

**Oracle.** For each selected molecule, ETKDGv3 conformers are MMFF-optimised,
re-optimised with r²SCAN-3c, and scored at M06-2X/def2-TZVP (single point +
frequencies); the reported label is the ZPE-corrected weakest C–F BDE.

## Reproducing the study

The results shipped in `data/` let you rebuild the tables and figures without
rerunning DFT; rerunning the AL loop or the DFT stages also needs the
[Zenodo archives](#zenodo-archive). Each figure is its own module under `pfas_al/figures/` and each
stage of the campaign is a workflow module under `pfas_al/workflows/`; run them
with `python -m`:

```bash
# regenerate a paper figure (one module per figure)
python -m pfas_al.figures.environment
python -m pfas_al.figures.literature_similarity

# the active-learning loop and the random-selection control (DFT stages need ORCA)
python -m pfas_al.workflows.active_learning
python -m pfas_al.workflows.random_control
```

## Repository layout

```
pfas_al/              package: surrogate, acquisition, oracle wrappers, figures
  workflows/          campaign stages (active_learning.py, random_control.py, ...)
  figures/            one module per paper figure (e.g. literature_similarity.py)
  paths.py            ProjectPaths — resolves all data/output locations
  models.py graphs.py training.py inference.py    fragment-pair MPNN surrogate
  acquisition.py descriptors.py chemistry.py      acquisition + interfacial scoring
  geometry.py orca.py                             conformers + ORCA DFT oracle
data/                 shipped results and inputs (see Data, below)
  pubchem_pfas_pool.csv.gz  base_bde_dataset.csv.gz   gzipped input datasets
  ablation_studies/   ablation analyses, source collections, random-control summary
  literature/         literature PFAS set and DFT BDEs
  al_rounds/          per-cycle AL data            (from Zenodo, not in git)
  pretrained_checkpoints/  pretrained encoders     (from Zenodo, not in git)
notebooks/            AL-cycle notebooks
pyproject.toml
```

## Data

`data/` holds the derived tables behind the paper and the inputs needed to run
the campaign. `data/ablation_studies/` additionally contains the ablation
analyses and the summary of the random-selection control, which was evaluated
under the identical DFT protocol and feeds the random-vs-AL comparison.

The two large input datasets are stored gzip-compressed to stay under GitHub's
100 MB file limit:

| File | Contents |
|---|---|
| `data/pubchem_pfas_pool.csv.gz` | OECD-filtered PubChem PFAS candidate pool |
| `data/base_bde_dataset.csv.gz` | C–F BDE training set for the surrogate |

They are read in place (pandas decompresses `.csv.gz` transparently, and
`ProjectPaths` points at the compressed files), so there is no need to unzip them.

### Zenodo archive

The heavy campaign outputs are archived on Zenodo rather than in this repository:
<https://zenodo.org/records/23349216> (DOI:
[10.5281/zenodo.23349216](https://doi.org/10.5281/zenodo.23349216)).

| Archive | Extracts to | Contents |
|---|---|---|
| `al_round_01.zip` … `al_round_10.zip` | `data/al_rounds/round_NN/` | Per-cycle pool, selection, DFT labels, fine-tuned checkpoints, ORCA inputs/outputs |
| `al_rounds_99_random_control.zip` | `data/al_rounds/round_99/` | Random-selection control: selection, labels, ORCA inputs/outputs |
| `pretrained_checkpoints.zip` | `data/pretrained_checkpoints/` | Surrogate encoders pretrained on BDE-db2 (five seeds) |
| `literature_dft.zip` | `data/literature/` | DFT jobs and results for the literature PFAS set |
| `figures.zip` | `data/figures/`, `data/literature/` | Rendered paper and SI figures (PDF/PNG/SVG) |

Paths inside each archive start with `data/`, so extract them at the repository
root:

```bash
# from the repository root, with the downloaded archives in ~/Downloads/zenodo
(cd ~/Downloads/zenodo && shasum -a 256 -c SHA256SUMS.txt)   # verify downloads
for z in ~/Downloads/zenodo/*.zip; do unzip -q "$z" -d .; done
```

Only the archives for the stages you rerun are needed: the AL loop needs the
`al_round_NN.zip` archives and `pretrained_checkpoints.zip`; the random-vs-AL
comparison needs `al_rounds_99_random_control.zip`. ORCA wavefunction and
scratch files (`.gbw`, `.densities`, ...) are not archived, since no analysis
reads them and the included ORCA inputs regenerate them.

## External data sources

- **BDE-db2** (surrogate pretraining) and the **external PFAS reference set** both
  come from the Paton group: <https://github.com/patonlab/BDE-db2>.
- **PubChem OECD PFAS list** — the OECD-definition PFAS subset of PubChem,
  from Schymanski et al. (2023); archived on Zenodo at
  <https://doi.org/10.5281/zenodo.14740383>.

## Citation

> _Paper citation to be added on publication._

To cite the data:

> Sheshanarayana, R., & You, F. *Data and model checkpoints for "Reconciling C-F Bond Lability with Interfacial Activity in Per- and Polyfluoroalkyl Surfactants through Active-Learning Exploration"*. Zenodo. <https://doi.org/10.5281/zenodo.23349216>
