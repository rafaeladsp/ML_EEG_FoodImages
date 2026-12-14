# Decoding food judgements from single-trial EEG

Rafaela Da Silva Pinho, Ali Bendaoud and Firyal El Alj · EPFL CS-433

Can we predict whether a participant will judge a food as healthy, and when is that
information detectable? The main analyses use FOODEEG recordings from 112 participants.
Each image was first presented for two seconds. The question followed the image.
A **choice** epoch starts at the question. The **response** is the subsequent key press.

## Read the results

The following links open the archived outputs. Reading them requires no EEG data or cluster access.

| Research question | Analysis | Evidence |
| --- | --- | --- |
| Do occipital responses differ between Yes and No? | [Healthiness, step 1](healthy_final.ipynb) | [ERP](figures/healthy_final_1_erp.png) and [summary](results/healthy_final_summary.csv) |
| Can we decode a judgement within a participant? | [Six-subject model comparison](classifiers_benchmark_Rafaela.ipynb) and [step 2](healthy_final.ipynb) | [Pilot scores](benchmark_healthy_6subjects_summary.csv) and [time-resolved LDA](figures/healthy_final_2_lda.png) |
| Does a pattern learned from others transfer? | [Steps 3–4](healthy_final.ipynb) | [Own and general patterns](results/healthy_final_template.csv), [learning curve](results/healthy_final_learning_curve.csv), [visual and consensus controls](results/healthy_final_controls.csv) |
| Does accounting for covariance help? | [Pooled LDA](pooled_lda.ipynb) | [AUC by period](results/pooled_lda_periods.csv) and [balanced accuracy](results/pooled_lda_accuracy.csv) |
| Does EEG improve prediction beyond the other participants’ answers? | [Single-trial predictions](prediction_test.ipynb) | [Consensus comparison](results/prediction_test_consensus.csv) |
| Does the temporal landmark matter? | [General HMP comparison](general_hmp/README.md) | [Figure](general_hmp/results/real/alignment_comparison.png), [paired tests](general_hmp/results/real/paired_tests.csv), [clusters](general_hmp/results/real/paired_clusters.csv) |

### How to interpret the scores

Mean **within-participant LDA** AUC over 200–500 ms was 0.513. It exceeded 0.5 in
81 of 112 people. The **general template** had whole-period AUCs of 0.531 (image),
0.535 (question) and 0.545 (response). **Pooled LDA** reached 0.568 in the response
period at γ = 0.5, the best observed setting in the grid. Its balanced accuracy
was 56.1%. This is an exploratory model comparison on the same cohort.

The **HMP comparison** holds the decoder, trials and image folds fixed. The
question, response and HMP 3 alignments yielded mean AUCs of 0.5042, 0.5162 and
0.5162. These average individual time-bin AUCs. The earlier template instead
sums scores over a period before computing AUC. Scaling and trial selection also
differ. Compare landmarks within the matched experiment.

Visual features alone achieved AUC 0.593. After the visual control, image-period
decoding was weaker (0.510, p = 0.159 against shuffled labels). The consensus
baseline uses other participants’ answers **to the same image**, information
unavailable for a genuinely new image. Adding EEG yielded no detectable gain
over this baseline for healthiness. These results leave open whether EEG also
contains person-specific information.

## Reproduce the analyses

Run the following from the repository root with Python 3.12. The pinned versions
in [requirements.txt](requirements.txt) describe the local analysis environment.
For the optional regression models use `mvpa/requirements.txt` instead.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests run without the original EEG. They check image grouping, held-out
participant isolation, rank-based AUC, epoch matching, input preservation and
the consistency of the archived summaries.

### Inputs

| Input | Where to obtain it | Used by |
| --- | --- | --- |
| `epoch_data.nc` (14,623,581,964 bytes) | Lab FOODEEG share, `estimation_files/` | Main analyses, native alignment, controls |
| `epoch_data_3.nc` (4,069,731,647 bytes) | Same share, `event_wise_activity/` | HMP event 3 |
| Ratings `FOODEEG_pXXX_ratings.csv` | [OSF](https://osf.io/y9pmf/), `ratings/in-person`, placed in `analysis35/ratings/` for the [35 IDs](analysis35/subjects.csv) | Optional regression |
| Food images, stimulus info and pilot ratings | [stimuli](stimuli/) and [ratings](ratings/) in this checkout | Image features and pilot analyses |

The two NetCDF exports are too large for GitHub. Obtain the matching files from
the hosting lab via the project share. The public [OpenNeuro BIDS release](https://doi.org/10.18112/openneuro.ds007012.v1.1.0)
contains the original recordings. Recreating the event-centred export additionally
requires the lab's fitted HMP model. See [upstream processing](#upstream-processing).

```bash
export FOODEEG_NATIVE="/path/to/estimation_files/epoch_data.nc"
export FOODEEG_HMP3="/path/to/event_wise_activity/epoch_data_3.nc"
export FOODEEG_JOBS=2
python -m jupyterlab
```

Replace both example paths. Without overrides [project_paths.py](project_paths.py)
also searches the repository's `estimation_files/` and `event_wise_activity/`
directories, the corresponding `food_prof/` paths and the original native file in
`~/Downloads/`. The pilot loader selects six specific recordings from the native
file if `epoch_data_6sujets.nc` is unavailable. `FOODEEG_PILOT` overrides that subset.
Set `FOODEEG_JOBS=1` to reduce memory use in the main notebooks.

### Order and evaluation

1. Open [healthy_final.ipynb](healthy_final.ipynb) at the repository root and
   run the cells in order. [Shared functions](decoding/) match images, extract
   features, fit the template decoders, test time clusters and plot results.
   [outils.py](outils.py) contains the grouped LDA and visual features.
   Reruns write to `results/` and `figures/`. Use a separate checkout to compare
   against the archived files. LDA curves are cached in `results_all_subjects/`.
2. Run [pooled_lda.ipynb](pooled_lda.ipynb), [prediction_test.ipynb](prediction_test.ipynb)
   and [normalisation_comparison.ipynb](normalisation_comparison.ipynb) independently.
   Each starts from native epochs. The [taste](tasty_final.ipynb) and
   [willingness](willingness_final.ipynb) notebooks reuse the main analysis for
   the two secondary questions (111 eligible participants each).
3. Run the matched analyses below from the root. They are independent of the
   previous notebooks. `--out` keeps new files separate from archived results.

```bash
python food_prof/resume_hmp.py --workers 2 --out runs/event3
python alignment_comparison/compare_alignments.py --workers 2 --out runs/own
python general_hmp/run_general.py --workers 2 --repeats 10 --out runs/general
```

For a short check, use `--subjects 3` for own or `--subjects 6 --repeats 1`
for general with a different output directory. The [lab replication](food_prof/README.txt)
uses complete HMP epochs. The [own](alignment_comparison/README.md) and
[general](general_hmp/README.md) comparisons require matched windows at all three landmarks.

| Protocol | Features and validation |
| --- | --- |
| Within-participant LDA | All views of a given image share the same label and fold. Five stratified group folds, seed 42. Standardisation and shrinkage LDA are fitted on training trials at each sample. |
| Main templates | One valid question/image pair per participant, at least 10 Yes and 10 No answers. Mean amplitudes in 10 ms bins. Five image folds repeated ten times. General training excludes the tested participant. EEG features are standardised across each participant's valid trials before splitting, including unlabelled test EEG. |
| Whole-period scores | Sum window scores over 100–1000 ms from image onset, 100–1500 ms from question onset or −800–0 ms from response. The time courses extend beyond these scoring windows. |
| Visual control | Regress EEG on ten image features with an intercept per participant using training images. Apply the fitted coefficients to the held-out images. |
| Pooled LDA | Flatten 50 ms windows. Compare estimated shrinkage and γ in {0.01, 0.1, 0.5} over three repeats of five image folds. |
| Matched HMP | Health only, 38 bins of five samples (256 Hz). Both the scoring rule and normalisation are specific to this comparison. See the linked protocols. |

The main template analyses use a fixed shuffled-label control and 10,000 sign
flips for time clusters. The HMP comparisons use 5,000 paired sign flips and
their own multiple-comparison correction. The protocols saved alongside the
published outputs describe the original runs. New runs record their own code
fingerprints. Fold models are refitted on demand.

To execute the primary notebook unattended from the activated environment, use
the command below from the root. It also regenerates the standard CSV and PNG
outputs. The executed notebook is saved separately.

```bash
python -m jupyter nbconvert --execute --to notebook --ExecutePreprocessor.timeout=-1 --output-dir=runs healthy_final.ipynb
```

### Jed

Copy the checkout with its directory structure intact. Use Python 3.11 for the
[Jed HMP environment](food_prof/requirements.txt). Set the data paths on the
cluster as above and set `FOODEEG_VENV` to your virtual environment (default
`~/venvs/food`). Submit from the corresponding analysis folder, for example

```bash
cd general_hmp
mkdir -p logs
sbatch run_jed.sbatch --out results_rerun
```

The same procedure applies to `alignment_comparison/run_jed.sbatch` and
`food_prof/resume_hmp.sbatch`. The scripts request four CPUs and 16 GB on
the academic partition. Adjust the Slurm account for your allocation.

### Supporting work

- [Exploration](visualisation_donnees.ipynb), [pilot ERP](erp_healthy_rafi.ipynb)
  and [pilot decoding](decoding_healthy_Rafaela.ipynb) use six participants.
- [Preprocessing checks](professor_checks/README.md) compare smoothing, filtering,
  amplitude rejection and the response-hand control on 35 participants.
- [Regression benchmark](mvpa/README.md), [Ridge accuracy](ridge_accuracy.ipynb)
  and [pilot regression](regression.ipynb) address continuous ratings. Their
  metrics and sample sizes differ from the classification results.

### Upstream processing

The analysis starts from lab-provided epochs. The optional [BIDS script](0-read_data.py)
stages a **new copy** before editing event tables, excluding split recording
sub-105 and folders without events. It requires space for the copy and the
lab's compatible HMP, MNE, BIDS and GEDAI environment. It applies average
reference, 0.5–40 Hz filtering, 64 BioSemi channels, 256 Hz resampling and
GEDAI before extracting epochs from −0.25 to 2.5 s around image and question onset.

```bash
python 0-read_data.py --bids /path/to/bids --work /path/to/new-copy --out /path/to/new-epochs
```

For optional event extraction see [the lab export notes](food_prof/README.txt).
The fitted HMP model and its training protocol are external inputs.

## Data and software credits

- Chae, Grootswagers, Bode and Feuerriegel, [FOODEEG](https://doi.org/10.1038/s41597-026-07920-x),
  *Scientific Data* (2026). [Ratings and stimuli](https://osf.io/y9pmf/).
  The hosting lab supplied the preprocessed EEG, event-3 export and
  [original HMP notebooks](food_prof/originals/).
- [NumPy](https://numpy.org/), [SciPy](https://scipy.org/), [pandas](https://pandas.pydata.org/),
  [xarray](https://xarray.dev/) and [netCDF4](https://unidata.github.io/netcdf4-python/)
  for arrays, tabular data, statistics and EEG storage.
- [scikit-learn](https://jmlr.org/papers/v12/pedregosa11a.html), [joblib](https://joblib.readthedocs.io/)
  and [threadpoolctl](https://github.com/joblib/threadpoolctl) for estimation,
  cross-validation and parallel execution. [CatBoost](https://catboost.ai/)
  and [XGBoost](https://xgboost.readthedocs.io/) for optional regression.
- [Pillow](https://python-pillow.org/), [Matplotlib](https://matplotlib.org/) and
  [Jupyter](https://jupyter.org/) for image features, figures and notebooks.
  [MNE](https://mne.tools/), [HMP](https://hmp.readthedocs.io/en/latest/) and
  [GEDAI](https://neurotuning.github.io/gedai/dev/api/generated/gedai.gedai.Gedai.html) for upstream EEG processing.
