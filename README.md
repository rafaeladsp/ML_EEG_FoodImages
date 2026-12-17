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

Scores are ROC AUCs on held-out images. The general pattern and pooled LDA also hold out the test participant.

| Model | Image | Question | Response | Where |
| --- | --- | --- | --- | --- |
| Participant's own LDA | 0.522 | 0.532 | 0.548 | [07](2_classification/07_within_participant_lda_and_hybrid.ipynb) |
| General pattern (mean Yes − No pattern of the other participants) | 0.531 | 0.535 | 0.541 | [07](2_classification/07_within_participant_lda_and_hybrid.ipynb) |
| Hybrid model (own LDA + general pattern) | 0.535 | 0.545 | 0.558 | [07](2_classification/07_within_participant_lda_and_hybrid.ipynb) |
| Pooled LDA (γ = 0.5) | 0.538 | 0.562 | **0.568** | [04](2_classification/04_pooled_lda.ipynb) |
| General pattern after the visual control | 0.510 (n.s.) | 0.528 | 0.533 | [step 4](2_classification/01_healthy_general_pattern.ipynb) |
| Image features alone, no EEG | 0.593 | | | [step 4](2_classification/01_healthy_general_pattern.ipynb) |
| Answers of the other participants (consensus) | 0.895 | | | [consensus](2_classification/05_accuracy_and_consensus.ipynb) |

Own LDA, general pattern and hybrid model are computed in notebook 07 on the
same features and splits, as in Table I of the report. Notebook 01 measures
the general pattern alone, with 100 ms windows and 10 repetitions of the folds
(0.531 / 0.535 / 0.545), and notebook 04 recomputes it on the pooled LDA's
splits for that comparison.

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
  but not over the key press (see [HMP analyses](#hmp-analyses)).

*Tasty?* and *Would you eat it?* give the same picture with slightly higher
AUCs (best 0.587 and 0.583, pooled LDA, image period).

## Repository map

The folders are numbered in the order of the analysis.

| Folder / file | Content |
| --- | --- |
| **`0_preprocessing/`** |  |
| [`read_data.py`](0_preprocessing/read_data.py) | Optional: rebuilds the epochs from the raw BIDS release (filtering, GEDAI, epoching). The analyses start from the lab-provided epochs. |
| **`1_pilot_6_participants/`** | First tests on 6 participants |
| [`01_data_exploration`](1_pilot_6_participants/01_data_exploration.ipynb) | Structure of the trials, single trials vs ERP, what a classifier receives |
| [`02_erp_pilot`](1_pilot_6_participants/02_erp_pilot.ipynb) | Occipital ERP, Yes vs No |
| [`03_lda_time_resolved_pilot`](1_pilot_6_participants/03_lda_time_resolved_pilot.ipynb) | Time-resolved LDA per participant |
| [`04_classifier_benchmark`](1_pilot_6_participants/04_classifier_benchmark.ipynb) | 8 classifiers from the course and 3 tree ensembles, with and without PCA, nested cross-validation (AUC 0.49–0.52); shrinkage LDA kept |
| **`2_classification/`** | Yes/No decoding on all participants |
| [`01_healthy_general_pattern`](2_classification/01_healthy_general_pattern.ipynb) | Main analysis: ERP, per-participant LDA, general pattern on three periods, learning curve, visual and consensus controls |
| [`02_tasty_…`](2_classification/02_tasty_general_pattern.ipynb), [`03_willingness_…`](2_classification/03_willingness_general_pattern.ipynb) | Same analysis for the two other questions |
| [`04_pooled_lda`](2_classification/04_pooled_lda.ipynb) | General pattern whitened by the noise covariance pooled over the other participants |
| [`05_accuracy_and_consensus`](2_classification/05_accuracy_and_consensus.ipynb) | Yes/No predictions, balanced accuracy, comparison with the consensus |
| [`06_normalisation_comparison`](2_classification/06_normalisation_comparison.ipynb) | z-score vs raw amplitudes, Euclidean alignment, electrode regions |
| [`07_within_participant_lda_and_hybrid`](2_classification/07_within_participant_lda_and_hybrid.ipynb) | ERP for the three questions, per-participant LDA (64 vs 4 occipital electrodes), image- vs question-locked decoding, trial periods and their combination, hybrid model (own LDA + general pattern) for 3 questions × 3 periods. Written for Google Colab (see below). |
| **`3_regression/`** | Continuous ratings (0–100) |
| [`01_regression_pilot`](3_regression/01_regression_pilot.ipynb) | 9 regression models on 6 participants |
| [`02_ridge_accuracy`](3_regression/02_ridge_accuracy.ipynb) | Accuracy of the ridge model of `regression_benchmark/` (35 participants) once turned into Yes/No |
| [`regression_benchmark/`](#regression-benchmark), `ratings_35_participants/` | Regression benchmark on 35 participants (Ridge, SVR, CatBoost, XGBoost) |
| **[`hmp_analyses/`](#hmp-analyses)** | HMP and temporal alignment |
| [`hmp_analyses/lab_replication/`](#lab-replication) | Replication of the lab's HMP model and export of the event-centred EEG |
| [`hmp_analyses/alignment_comparison/`](#alignment-comparison-with-one-decoder-per-participant) | Question, response and HMP 3 alignments, per-participant decoder |
| [`hmp_analyses/general_hmp/`](#alignment-comparison-with-the-general-pattern) | Same comparison with the general pattern |
| [`preprocessing_checks/`](#preprocessing-checks) | Smoothing, high-pass filtering, trial rejection, response-hand control (35 participants) |
| **Shared code** |  |
| [`tools.py`](tools.py) | All shared code, in six sections: data paths; loading, time-resolved decoding, image features and visual control; features of the across-participant analyses; AUC and cluster tests; general pattern decoder; figures of the final notebooks |
| [`tests/`](tests/) | Unit tests (run without the EEG data) |
| **Outputs and inputs** |  |
| [`results/`](results/), [`figures/`](figures/) | Tables (CSV) and figures (PNG) behind the numbers and figures of the report |
| [`stimuli/`](stimuli/), [`ratings_6_participants/`](ratings_6_participants/) | Food images, stimulus information and pilot ratings |

`results/` and `figures/` keep only the files behind the report; rerunning a
notebook also writes its detailed outputs (per-participant scores, clusters,
other figures). Output files keep the names of the original notebooks:
`healthy_final_*`, `tasty_final_*` and `willingness_final_*` come from
`2_classification/01–03`, `prediction_test_*` from `05_accuracy_and_consensus`,
and the two `regression_benchmark_6subjects_*_detail.csv` files are earlier runs
that `3_regression/01_regression_pilot` reads for its comparison.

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

The regression benchmark uses `regression_benchmark/requirements.txt`, and the HMP replication
on the cluster uses `hmp_analyses/lab_replication/requirements.txt` (Python 3.11).

### Data

| Input | Where to obtain it | Used by |
| --- | --- | --- |
| `epoch_data.nc` (14.6 GB) | Lab FOODEEG share, `estimation_files/` | `2_classification/`, `hmp_analyses/`, `preprocessing_checks/`, `regression_benchmark/` |
| `epoch_data_6sujets.nc` | Same share (6 participants) | `1_pilot_6_participants/`, `3_regression/01` |
| `epoch_data_3.nc` (4.1 GB) | Same share, `event_wise_activity/` | `hmp_analyses/` (EEG centred on HMP event 3) |
| Ratings `FOODEEG_pXXX_ratings.csv` | [OSF](https://osf.io/y9pmf/), `ratings/in-person`, placed in `ratings_35_participants/ratings/` | Regression on 35 participants |
| Images, stimulus information, pilot ratings | [`stimuli/`](stimuli/), [`ratings_6_participants/`](ratings_6_participants/) | Image features |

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

Without these variables, [`tools.py`](tools.py) (section 1) looks in
`estimation_files/`, `event_wise_activity/` and `hmp_analyses/lab_replication/` at the root, then
in `~/Downloads/`.

### Order

1. **Notebooks.** Each notebook can be run on its own, from top to bottom. Its
   first cell moves to the repository root and imports the shared code from
   [`tools.py`](tools.py), so it can be opened from its folder. Results are written to `results/` and `figures/`; use a separate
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
   python hmp_analyses/lab_replication/resume_hmp.py --workers 2 --out runs/event3
   python hmp_analyses/alignment_comparison/compare_alignments.py --workers 2 --out runs/own
   python hmp_analyses/general_hmp/run_general.py --workers 2 --repeats 10 --out runs/general
   ```
   For a quick check, use `--subjects 3` (own) or `--subjects 6 --repeats 1`
   (general) with another output folder.
3. **On the Jed cluster**, copy the checkout, set the data paths and
   `FOODEEG_VENV` (default `~/venvs/food`), then submit from the analysis
   folder, e.g. `cd hmp_analyses/general_hmp && mkdir -p logs && sbatch run_jed.sbatch --out results_rerun`.
   The same applies to `hmp_analyses/alignment_comparison/run_jed.sbatch` and
   `hmp_analyses/lab_replication/resume_hmp.sbatch` (4 CPUs, 16 GB; adjust the Slurm account).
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
| HMP comparison | Healthiness only, identical trials and folds across alignments, 5,000 paired sign flips (see [HMP analyses](#hmp-analyses)). |

## Analysis details

### Preprocessing checks

`preprocessing_checks/`, 35 participants (`ratings_35_participants/subjects.csv`).
The question was whether changing the preprocessing improves decoding. Both
analyses keep a shrinkage LDA fixed, use no per-electrode z-score, and reuse
the same five image folds for every variant. Each question's answer is copied
to the three views of an image, which stay in the same fold; the response-hand
control uses one view per image.

- **Variants:** reference; centred moving average over 11 samples (42.97 ms at
  256 Hz); high-pass filters at 1, 2 and 3 Hz, tested separately; rejection of
  trials exceeding ±100 µV on any electrode.
- **Response-hand control:** left or right key, derived from the answer and
  the key mapping and checked against `resp_position`, on the *Healthy?* trials
  realigned on the reaction time (−400 to +100 ms around the key press).
- **Time-resolved analysis** ([`time_resolved_checks.ipynb`](preprocessing_checks/time_resolved_checks.ipynb),
  `temporal_checks.py`, outputs in `temporal_results/`): one model per 256 Hz
  sample, image epochs −100 to 1000 ms, question epochs −100 to 1500 ms, using
  the 64 electrodes at that sample only (smoothing uses 5 neighbours on each
  side). For rejection, each trial is checked over 500 ms centred on the
  decoded sample; time points without both classes in every fold are NaN.
- **Fixed-window analysis** ([`fixed_window_checks.ipynb`](preprocessing_checks/fixed_window_checks.ipynb),
  `run_checks.py`, outputs in `results/`): image 200–700 ms, question
  500–1000 ms, response hand −400 to +100 ms. AUC is the main score; accuracy
  is also given but depends on class imbalance.
- **Results:** smoothing and trial rejection leave the peaks unchanged (about
  0.527 for healthiness), high-pass filtering lowers them after question onset,
  and the response hand is decoded with AUC 0.764 against 0.52–0.53 for the
  judgements.
- **Limits:** descriptive comparisons, without shuffled-label control or
  significance test. Filters are applied to the available epochs (edge effects
  remain; filtering the continuous signal would be preferable), smoothing and
  zero-phase filters are non-causal, and rejection changes the trials compared.
  Signals are assumed to be in volts, as the file has no unit attribute.
- **Run:** both notebooks display the archived results; set `RECOMPUTE = True`
  to rerun the 35 participants in a separate folder. Per-participant caches
  stay local and are reused only if the protocol and data match.

### Regression benchmark

`regression_benchmark/`, 35 participants. Predicts the 0–100 healthiness,
tastiness and willingness ratings from the image-locked EEG (−100 to 1000 ms).

- **Run:** open [`regression_benchmark.ipynb`](regression_benchmark/regression_benchmark.ipynb)
  from the repository root or its folder, after
  `python -m pip install -r regression_benchmark/requirements.txt`. Place the
  ratings in `ratings_35_participants/ratings/` (see [Data](#data)).
- **Protocol:** the three views of each image are averaged (120 examples per
  participant) before splitting; each image is in one test fold per repetition,
  and the splits are shared across models. Benchmark: mean EEG over 200–500 ms;
  mean baseline, ridge, linear SVR, CatBoost and XGBoost; five folds, fixed
  parameters. Temporal analysis: linear SVR in 10 ms windows. `MODE="quick"`
  uses five folds and C = 1; `MODE="full"` uses ten folds repeated ten times
  with C chosen by inner three-fold validation (not completed, not reported).
- **Scaling and scores:** one RMS scale learned on the training folds for all
  electrodes (relative amplitudes preserved); ratings standardised inside the
  training folds. Pearson r is Fisher-averaged over folds; R² and RMSE use the
  held-out predictions. A positive r alone does not mean useful prediction:
  R² stays at or below 0 for every model.
- **Outputs:** `results_quick/` (35 participants).

### HMP analyses

Hidden multivariate pattern analysis (HMP) estimates, in each trial, when a
sequence of EEG events occurs. These analyses ask whether aligning the EEG on
the third HMP event (HMP 3) decodes the *Healthy?* answer better than aligning
it on the question onset or on the key press. No cognitive interpretation is
assigned to this event.

**Timing of HMP 3.** The lab's export is centred on HMP 3 but does not store
when the event occurs. [`hmp3_timing.py`](hmp_analyses/alignment_comparison/hmp3_timing.py)
recovers it in each analysed trial as the unique shift at which the exported
segment equals the native question epoch, and reports the timing quoted in the
report (HMP 3 recovered for 12,363 of 12,373 trials; on average 2.60 s after
image onset, 534 ms after question onset and 499 ms before the key press):

```bash
python hmp_analyses/alignment_comparison/hmp3_timing.py --workers 2 --out runs/hmp3_timing
```

It writes `hmp3_timing_trials.csv` (one row per trial) and
`hmp3_timing_summary.csv` to the output folder.

#### Lab replication

`hmp_analyses/lab_replication/`. [`hmp_event3_decoding.ipynb`](hmp_analyses/lab_replication/hmp_event3_decoding.ipynb)
shows the archived results without loading EEG (final figure:
`plots/decoding_hmp_event3.png`); the lab's original notebooks are in
`originals/`. `resume_hmp.py` keeps the valid *Healthy?* trials with complete
HMP epochs, averages blocks of five samples, and fits a standardised
shrinkage LDA in five stratified image folds (at least ten trials per answer).
The supplied `epoch_data_3.nc` is enough for all decoding. To regenerate it
with `plot_and_export_event_activity.ipynb`, place `epoch_data.nc`,
`models.pkl` and `info.fif` from the lab in `hmp_analyses/lab_replication/estimation_files/`
and use the lab's HMP and MNE environment; the notebook writes to
`exported_events/`. The fitted lab model is not distributed here.

#### Alignment comparison with one decoder per participant

`hmp_analyses/alignment_comparison/`. `matched.py` joins the native and HMP epochs by
recording and epoch ID and checks the image, question, trial number, answer,
electrode order and sample rate. The key press uses the recorded reaction time
on the 256 Hz grid. Windows span −64 to +125 samples around each landmark (the
first 190 samples of the lab export); only trials complete at all three
landmarks are kept. Features are the 64 channels averaged in 38 bins of five
samples (19.53 ms; centres −242 to +480 ms), without extra filtering or
baseline. `lda.py` fits a standardised shrinkage LDA per participant and bin,
with the same five image folds (seed 0) for every landmark. Results:
ΔAUC +0.012 against the question onset (Holm p = 0.007) and −0.008 against
the key press (p = 0.052) ([paired tests](hmp_analyses/alignment_comparison/results/paired_tests.csv)).

#### Alignment comparison with the general pattern

`hmp_analyses/general_hmp/`. 12,373 *Healthy?* trials of the 112
participants passed the matching (70 to 120 per participant).

1. Five image folds per repetition, ten repetitions (seeds 0–9); test images
   are held out for **all** participants, and every alignment uses the same
   trials and splits.
2. Leave one participant out: average the other participants' Yes − No
   patterns on the training images, with equal weights. Scaling uses only the
   other participants' training trials, which is stricter than the
   participant-wide z-score of the main notebooks.
3. Score the target participant's trials by dot product with this pattern;
   compute the AUC per fold and bin, then average over folds, bins and
   participants.
4. Repeat with one fixed within-participant shuffle of the answers (seed
   12345) as a descriptive control.

| Landmark | Mean AUC | Shuffled answers | HMP 3 minus landmark | Holm p |
| --- | ---: | ---: | ---: | ---: |
| Question onset | 0.5042 | 0.4982 | +0.0120 | 0.0008 |
| Key press | 0.5162 | 0.4951 | −0.0001 | 0.98 |
| HMP event 3 | 0.5162 | 0.4970 | — | — |

#### Paired inference

`hmp_analyses/alignment_comparison/reporting.py`, used by both comparisons. For HMP 3
minus each other landmark, all bins are averaged within each participant and
the mean differences are tested with 5,000 paired sign flips (seed 42,
two-sided, Holm correction over the two comparisons). Exploratory clusters
threshold paired t statistics at the two-sided 5% level and compare each
cluster mass with the largest mass over all times, directions and both
comparisons. Time zero differs between landmarks, so the intervals do not
refer to the same physical instants. Participants share training data and the
upstream HMP fit was done by the lab, so these group tests are exploratory.

## Data and software credits

- Chae, Grootswagers, Bode and Feuerriegel,
  [FOODEEG](https://doi.org/10.1038/s41597-026-07920-x), *Scientific Data*
  (2026); [ratings and stimuli](https://osf.io/y9pmf/). The hosting lab
  supplied the preprocessed EEG, the event-3 export and the
  [original HMP notebooks](hmp_analyses/lab_replication/originals/).
- NumPy, SciPy, pandas, xarray, netCDF4, scikit-learn, joblib, Matplotlib,
  Pillow and Jupyter; CatBoost and XGBoost for the regression benchmark; MNE,
  [HMP](https://hmp.readthedocs.io/en/latest/) and
  [GEDAI](https://neurotuning.github.io/gedai/dev/api/generated/gedai.gedai.Gedai.html)
  for upstream EEG processing.
