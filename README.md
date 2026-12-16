# Decoding food judgements from single-trial EEG

Rafaela Da Silva Pinho, Ali Bendaoud and Firyal El Alj · EPFL CS-433, Machine Learning

In the FOODEEG dataset, 112 participants saw food images and answered Yes or
No to *Healthy?*, *Tasty?* or *Would you eat it?* while their EEG was recorded.
Each image is shown for two seconds, then the question appears and the
participant presses a key. This project asks whether the Yes/No answer can be
predicted from the EEG of a single trial, at which moment of the trial it is
best decoded, and whether what is decoded is the judgement or the appearance
of the food.

## Main results (*Healthy?*, 112 participants)

All scores are ROC AUCs (0.5 = chance) for participants and images never used
for training.

| Model | Image | Question | Response | Where |
| --- | --- | --- | --- | --- |
| Participant's own LDA | 0.522 | 0.532 | 0.548 | [07](2_classification/07_within_participant_lda_and_hybrid.ipynb) |
| General pattern (mean Yes − No pattern of the other participants) | 0.531 | 0.535 | 0.545 | [01](2_classification/01_healthy_general_pattern.ipynb) |
| Hybrid model (own LDA + general pattern) | 0.535 | 0.545 | 0.558 | [07](2_classification/07_within_participant_lda_and_hybrid.ipynb) |
| Pooled LDA (γ = 0.5) | 0.538 | 0.562 | **0.568** | [04](2_classification/04_pooled_lda.ipynb) |
| General pattern after the visual control | 0.510 (n.s.) | 0.528 | 0.533 | [step 4](2_classification/01_healthy_general_pattern.ipynb) |
| Image features alone, no EEG | 0.593 | | | [step 4](2_classification/01_healthy_general_pattern.ipynb) |
| Answers of the other participants (consensus) | 0.895 | | | [consensus](2_classification/05_accuracy_and_consensus.ipynb) |

- The answer is decoded above chance, but weakly: within each participant,
  AUC 0.520 over 200–500 ms after the image. No classifier from the course
  does clearly better than a shrinkage LDA.
- Decoding is best close to the decision, and borrowing information from the
  other participants helps more than changing the classifier. The pooled LDA
  reaches a balanced accuracy of 56.1% (chance 50%).
- During the image, the decoded signal is mostly explained by the visual
  features of the food. Around the decision, it is not.
- Adding the EEG to the consensus does not improve the prediction: the EEG
  mainly carries the part of the judgement that people share.
- Aligning the EEG on the HMP event 3 improves decoding over question onset,
  but not over the key press (see `general_hmp/`).

*Tasty?* and *Would you eat it?* give the same picture with slightly higher
AUCs (best 0.587 and 0.583, pooled LDA, image period).

## Repository map

The folders are numbered in the order of the analysis.

| Folder / file | Content | Author |
| --- | --- | --- |
| **`0_preprocessing/`** | | |
| [`read_data.py`](0_preprocessing/read_data.py) | Optional: rebuilds the epochs from the raw BIDS release (filtering, GEDAI, epoching). The analyses start from the lab-provided epochs. | Rafaela, Ali |
| `info.fif` | Electrode positions (MNE), produced by `read_data.py` | |
| **`1_pilot_6_participants/`** | First tests on 6 participants | |
| [`01_data_exploration`](1_pilot_6_participants/01_data_exploration.ipynb) | Structure of the trials, single trials vs ERP, what a classifier receives | Firyal |
| [`02_erp_pilot`](1_pilot_6_participants/02_erp_pilot.ipynb) | Occipital ERP, Yes vs No | Rafaela |
| [`03_lda_time_resolved_pilot`](1_pilot_6_participants/03_lda_time_resolved_pilot.ipynb) | Time-resolved LDA per participant | Rafaela |
| [`04_classifier_benchmark`](1_pilot_6_participants/04_classifier_benchmark.ipynb) | 8 classifiers from the course and 3 tree ensembles, with and without PCA, nested cross-validation (AUC 0.49–0.52); shrinkage LDA kept | Rafaela |
| **`2_classification/`** | Yes/No decoding on all participants | |
| [`01_healthy_general_pattern`](2_classification/01_healthy_general_pattern.ipynb) | Main analysis: ERP, per-participant LDA, general pattern on three periods, learning curve, visual and consensus controls | Firyal |
| [`02_tasty_…`](2_classification/02_tasty_general_pattern.ipynb), [`03_willingness_…`](2_classification/03_willingness_general_pattern.ipynb) | Same analysis for the two other questions | Firyal |
| [`04_pooled_lda`](2_classification/04_pooled_lda.ipynb) | General pattern whitened by the noise covariance pooled over the other participants | Firyal |
| [`05_accuracy_and_consensus`](2_classification/05_accuracy_and_consensus.ipynb) | Yes/No predictions, balanced accuracy, comparison with the consensus | Firyal |
| [`06_normalisation_comparison`](2_classification/06_normalisation_comparison.ipynb) | z-score vs raw amplitudes, Euclidean alignment, electrode regions | Firyal |
| [`07_within_participant_lda_and_hybrid`](2_classification/07_within_participant_lda_and_hybrid.ipynb) | ERP for the three questions, per-participant LDA (64 vs 4 occipital electrodes), image- vs question-locked decoding, trial periods and their combination, hybrid model (own LDA + general pattern) for 3 questions × 3 periods. Written for Google Colab (see below). | Rafaela |
| [`08_classifier_benchmark`](2_classification/08_classifier_benchmark.ipynb) | Copy of `1_pilot_6_participants/04_classifier_benchmark` | Rafaela |
| **`3_regression/`** | Continuous ratings (0–100) | Firyal |
| [`01_regression_pilot`](3_regression/01_regression_pilot.ipynb) | 9 regression models on 6 participants | |
| [`02_ridge_accuracy`](3_regression/02_ridge_accuracy.ipynb) | Accuracy of Ali's ridge model (35 participants) once turned into Yes/No | |
| [`mvpa/`](mvpa/README.md), `analysis35/` | Regression benchmark on 35 participants (Ridge, SVR, CatBoost, XGBoost) | Ali |
| **HMP and temporal alignment** | | Ali |
| [`food_prof/`](food_prof/README.txt) | Replication of the lab's HMP model and export of the event-centred EEG | |
| [`alignment_comparison/`](alignment_comparison/README.md) | Question, response and HMP 3 alignments, per-participant decoder | |
| [`general_hmp/`](general_hmp/README.md) | Same comparison with the general pattern | |
| [`professor_checks/`](professor_checks/README.md) | Smoothing, high-pass filtering, trial rejection, response-hand control (35 participants) | |
| **Shared code** | | |
| [`outils.py`](outils.py) | Loading, grouped cross-validation, image features, visual control | all |
| [`decoding/`](decoding/) | Image matching, response locking, general pattern, cluster tests, figures | Ali, Firyal |
| [`project_paths.py`](project_paths.py) | Finds the EEG files | Ali |
| [`tests/`](tests/) | Unit tests (run without the EEG data) | Ali |
| **Outputs and inputs** | | |
| [`results/`](results/), [`figures/`](figures/) | All tables (CSV) and figures (PNG) produced by the notebooks | |
| [`stimuli/`](stimuli/), [`ratings/`](ratings/) | Food images, stimulus information and pilot ratings | |

Output files keep the names of the original notebooks: `healthy_final_*`,
`tasty_final_*` and `willingness_final_*` come from `2_classification/01–03`,
`prediction_test_*` from `05_accuracy_and_consensus`, and `regression_*` from
`3_regression/01_regression_pilot`.

Earlier iterations of the analyses are kept on the
[`further-iterations`](https://github.com/rafaeladsp/ML_EEG_FoodImages/tree/further-iterations) branch. They are
superseded by the notebooks above, and their numbers can differ.

## Reproducing the analyses

### Environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v     # runs without the EEG data
```

The regression benchmark uses `mvpa/requirements.txt`, and the HMP replication
on the cluster uses `food_prof/requirements.txt` (Python 3.11).

### Data

| Input | Where to obtain it | Used by |
| --- | --- | --- |
| `epoch_data.nc` (14.6 GB) | Lab FOODEEG share, `estimation_files/` | `2_classification/`, alignment analyses |
| `epoch_data_6sujets.nc` | Same share (6 participants) | `1_pilot_6_participants/`, `3_regression/01` |
| `epoch_data_3.nc` (4.1 GB) | Same share, `event_wise_activity/` | HMP event 3 |
| Ratings `FOODEEG_pXXX_ratings.csv` | [OSF](https://osf.io/y9pmf/), `ratings/in-person`, placed in `analysis35/ratings/` | Regression on 35 participants |
| Images, stimulus information, pilot ratings | [`stimuli/`](stimuli/), [`ratings/`](ratings/) | Image features |

The NetCDF files are too large for GitHub. The original recordings are on
[OpenNeuro](https://doi.org/10.18112/openneuro.ds007012.v1.1.0). Point the
code to your local copies before starting Jupyter:

```bash
export FOODEEG_NATIVE="/path/to/epoch_data.nc"
export FOODEEG_PILOT="/path/to/epoch_data_6sujets.nc"
export FOODEEG_HMP3="/path/to/epoch_data_3.nc"
export FOODEEG_JOBS=2          # 1 reduces memory use
python -m jupyterlab
```

Without these variables, [`project_paths.py`](project_paths.py) looks in
`estimation_files/`, `event_wise_activity/` and `food_prof/` at the root, then
in `~/Downloads/`.

### Order

1. **Notebooks.** Each notebook can be run on its own, from top to bottom. Its
   first cell moves to the repository root, so it can be opened from its
   folder. Results are written to `results/` and `figures/`; use a separate
   checkout to compare a rerun with the archived files. The main analysis is
   [`2_classification/01_healthy_general_pattern.ipynb`](2_classification/01_healthy_general_pattern.ipynb);
   its per-participant LDA curves are cached in `results_all_subjects/`.
   Unattended run:
   ```bash
   python -m jupyter nbconvert --execute --to notebook --ExecutePreprocessor.timeout=-1 \
       --output-dir=runs 2_classification/01_healthy_general_pattern.ipynb
   ```
   [`07_within_participant_lda_and_hybrid`](2_classification/07_within_participant_lda_and_hybrid.ipynb)
   was run on Google Colab: its first cell mounts Google Drive and reads
   `epoch_data.nc` from `ROOT`, and its per-participant results are cached in
   folders under `ROOT`. To run it elsewhere, remove the two `drive` lines and
   set `ROOT` and `FILE` to local paths.
2. **HMP and alignment analyses** (independent of the notebooks; `--out`
   keeps new files apart from the archived results):
   ```bash
   python food_prof/resume_hmp.py --workers 2 --out runs/event3
   python alignment_comparison/compare_alignments.py --workers 2 --out runs/own
   python general_hmp/run_general.py --workers 2 --repeats 10 --out runs/general
   ```
   For a quick check, use `--subjects 3` (own) or `--subjects 6 --repeats 1`
   (general) with another output folder.
3. **On the Jed cluster**, copy the checkout, set the data paths and
   `FOODEEG_VENV` (default `~/venvs/food`), then submit from the analysis
   folder, e.g. `cd general_hmp && mkdir -p logs && sbatch run_jed.sbatch --out results_rerun`.
   The same applies to `alignment_comparison/run_jed.sbatch` and
   `food_prof/resume_hmp.sbatch` (4 CPUs, 16 GB; adjust the Slurm account).
4. **Optional preprocessing** from the raw BIDS release (writes a new copy and
   never edits the input):
   ```bash
   python 0_preprocessing/read_data.py --bids /path/to/bids --work /path/to/new-copy --out /path/to/new-epochs
   ```

### Validation protocol

| Analysis | Validation |
| --- | --- |
| Per-participant LDA | Five stratified folds grouped by image (the three views of an image stay together), seed 42; standardisation and shrinkage LDA fitted on training trials at each time point. |
| General pattern | Leave one participant out × five folds over images, repeated ten times. One trial per image and participant (the trial with the question). Features: 64 electrodes × 100 ms windows, z-scored within each participant. |
| Hybrid model | Images split into five folds shared by all participants; own LDA and general pattern fitted on the training images only, scores z-scored and added with equal weights; features: 64 electrodes × 200 ms bins. |
| Pooled LDA | Same splits as the general pattern, three repetitions; 64 electrodes × 50 ms windows; the test participant is removed from the covariance (Woodbury). Ledoit–Wolf and γ ∈ {0.01, 0.1, 0.5} are reported. |
| Visual control | EEG regressed on ten image features within each fold, using training images only. |
| Chance level | Answers shuffled across images; time clusters tested with 10,000 sign flips. |
| HMP comparison | Healthiness only, identical trials and folds across alignments, 5,000 paired sign flips (see the folder READMEs). |

## Data and software credits

- Chae, Grootswagers, Bode and Feuerriegel,
  [FOODEEG](https://doi.org/10.1038/s41597-026-07920-x), *Scientific Data*
  (2026); [ratings and stimuli](https://osf.io/y9pmf/). The hosting lab
  supplied the preprocessed EEG, the event-3 export and the
  [original HMP notebooks](food_prof/originals/).
- NumPy, SciPy, pandas, xarray, netCDF4, scikit-learn, joblib, Matplotlib,
  Pillow and Jupyter; CatBoost and XGBoost for the regression benchmark; MNE,
  [HMP](https://hmp.readthedocs.io/en/latest/) and
  [GEDAI](https://neurotuning.github.io/gedai/dev/api/generated/gedai.gedai.Gedai.html)
  for upstream EEG processing.
