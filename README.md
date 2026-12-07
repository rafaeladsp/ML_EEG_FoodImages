# ML_EEG_FoodImages

Can we decode people's judgments about food from their EEG?

We use the FOODEEG dataset: 112 participants each saw 120 food images and answered **Yes or No** to three questions,
*Healthy?*, *Tasty?* and *Would you eat it?* (willingness). We try to predict these answers from the EEG recorded while
they looked at the image, read the question and gave their answer.

Team: Firyal Elalj, Rafaela, Ali (EPFL, Machine Learning, MA1).

## Where to start

Read the notebooks in this order. Each one is executed, so the results and figures are visible without running anything.

| # | Notebook | What it shows |
|---|---|---|
| 1 | `healthy_final.ipynb` | Full analysis for *Healthy?*: ERP (the article's method), decoding within each participant (Rafaela's shrinkage LDA), a general Yes − No pattern that transfers to new participants and new images, and controls for image appearance and for the answers of the other participants. Conclusion in the last cells. |
| 2 | `tasty_final.ipynb` | The same analysis for *Tasty?* |
| 3 | `willingness_final.ipynb` | The same analysis for *Would you eat it?* |
| 4 | `pooled_lda.ipynb` | Our best model: a regularised LDA trained on all the other participants. |
| 5 | `prediction_test.ipynb` | How well can we actually predict a single answer? Accuracy, confidence, and comparison with the answers of the other participants. |
| 6 | `normalisation_comparison.ipynb` | Does the normalisation matter? z-score vs raw, Euclidean alignment, averaging over brain regions. |
| 7 | `mvpa/` (Ali) and `ridge_accuracy.ipynb` | Regression of the 0–100 ratings (as in the article) with Ridge, SVR and boosting, on 35 participants, plus the accuracy of the Ridge model. |

Each notebook saves its figures (`.png`) in `figures/` and its tables (`.csv`) in `results/`, under the same name.

## Main results

AUC: 0.5 = chance, 1 = perfect.

| | Healthy | Tasty | Willingness |
|---|---|---|---|
| ERP difference Yes − No, occipital (participants with a negative difference) | −0.53 µV (82/112) | −0.76 µV (84/111) | −0.85 µV (89/111) |
| Decoding within each participant (LDA) | 0.513 | 0.523 | 0.523 |
| General pattern, new participant + new images (image / question / response period) | 0.531 / 0.535 / 0.545 | 0.555 / 0.545 / 0.535 | 0.552 / 0.544 / 0.542 |
| Pooled LDA, best period | 0.568 | 0.587 | 0.583 |
| Balanced accuracy, pooled LDA | 56.1% | 58.2% | 57.8% |
| Image features only, no EEG | 0.593 | 0.691 | 0.686 |
| Answers of the other participants (consensus) | 0.895 | 0.840 | 0.821 |
| Consensus + EEG | 0.895 | 0.841 | 0.821 |
| Ridge regression of the ratings (r, 35 participants) | 0.065 | 0.138 | 0.147 |

In short:

- **The information is in the EEG.** The answer can be decoded above chance, and the pattern transfers to new participants
  and new images.
- **It is weak for a single trial.** The best model reaches 56–58% accuracy.
- **Much of it reflects the image.** Simple visual features (colour, contrast, …) predict the answer better than the EEG.
  After removing them from the EEG, the *Healthy* signal disappears during image viewing; a weak signal remains for
  *Tasty* and *Willingness*.
- **The EEG adds nothing to prediction once we know what the other participants answered** for the same image. A small
  individual component is statistically detectable for *Tasty* and *Willingness* (p = 0.001–0.010), but not for *Healthy*.

## Methods in brief

- **Periods.** Image (−100 to 1000 ms after image onset), question (−100 to 1500 ms after the question screen) and response
  (−800 to 100 ms around the key press).
- **Cross-validation.** Images are never in both training and test sets; the three presentations of an image stay together.
  The general pattern and the pooled LDA also leave the tested participant out of training (leave-one-participant-out
  × 5-fold over images, repeated).
- **Chance level.** Each participant's answers are shuffled across images, and the full analysis is rerun. Time windows
  are tested with the cluster-based permutation test used in the article.
- **Visual control.** In each fold, the EEG is regressed on 10 image features (luminance, contrast, colour, greenness,
  food area, edge density, …) fitted on training images only, and the residual is decoded.

## Running the notebooks

1. Install Python 3.12 with `numpy pandas xarray netCDF4 scipy scikit-learn joblib matplotlib pillow`.
2. Get the EEG file `epoch_data.nc` (about 15 GB; not in the repository) and set `DATA_FILE` in the first code cell of each
   notebook to its path on your machine.
3. For the regression (`mvpa/`, `ridge_accuracy.ipynb`), download the per-participant ratings
   `FOODEEG_pXXX_ratings.csv` from the dataset's OSF project (<https://osf.io/y9pmf/>, folder `ratings/in-person`) into
   `analysis35/ratings/`.
4. Run the notebooks from the repository root. The final notebooks are slow (all participants are read from the 15 GB
   file); per-participant intermediate results are cached in `results_all_subjects/`.

## Other files

- `outils.py`: shared functions (loading one participant, time-resolved decoding, image features and visual control).
- `stimuli/`: the 120 food images and their luminance and contrast (`FOODEEG_stimuli_info.csv`), from the dataset.
- `ratings/`: ratings of the first participants, used in the early analyses.
- Early analyses on 6 participants, which the final notebooks extend to all participants:
  - Rafaela: `decoding_healthy_Rafaela.ipynb` (per-participant LDA decoding of *Healthy?*, used in step 2 of the final
    notebooks), `classifiers_benchmark_Rafaela.ipynb` (comparison of 8 classifiers, which led to the shrinkage LDA) and
    `erp_healthy_rafi.ipynb` (ERP), with their figures and tables (`*_6subjects*`, `chance_control_sub006.png`).
  - Firyal: `visualisation_donnees.ipynb` (first look at the data) and `regression.ipynb` (first regression of the
    ratings; outputs `regression_*` in `results/` and `figures/`).
- `s41597-026-07920-x_reference.pdf`: reference article.

## References

- FOODEEG dataset: Chae, Grootswagers, Bode & Feuerriegel, *FOODEEG: An open dataset of human electroencephalographic and
  behavioural responses to food images*, bioRxiv (2025), doi:10.1101/2025.11.07.687287. Data:
  [OSF](https://osf.io/y9pmf/) and [OpenNeuro ds007012](https://doi.org/10.18112/openneuro.ds007012.v1.1.0).
