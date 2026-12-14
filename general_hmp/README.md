# Does HMP alignment improve decoding across participants?

[View the figure](results/real/alignment_comparison.png) · [Read the notebook](general_hmp.ipynb) · [Project setup](../README.md)

For the 112 participants, 12,373 healthiness trials survived the
[matched-window checks](../alignment_comparison/README.md). Each participant
contributes equally to the mean. The saved [participant counts](results/participants.csv)
range from 70 to 120 trials.

| Landmark | Mean AUC | One label shuffle | HMP 3 minus landmark | Holm p |
| --- | ---: | ---: | ---: | ---: |
| Question onset | 0.5042 | 0.4982 | +0.011992 | 0.000800 |
| Button press | 0.5162 | 0.4951 | −0.000075 | 0.979804 |
| HMP event 3 | 0.5162 | 0.4970 | — | — |

HMP 3 improved mean AUC relative to question onset. We detected no mean
advantage relative to the key press. The [cluster table](results/real/paired_clusters.csv)
shows different temporal profiles. Each time axis is relative to its own landmark.
The boundaries are bin centres, with no claim about exact neural onsets.

## Run from the repository root

Set `FOODEEG_NATIVE` and `FOODEEG_HMP3` as described in the project setup.
The code imports `project_paths.py` and the adjacent `alignment_comparison` package.

```bash
python general_hmp/run_general.py --subjects 6 --repeats 1 --workers 2 --out runs/check
python general_hmp/run_general.py --repeats 10 --workers 4 --out runs/general
```

`--native` and `--hmp` override environment variables. A partial run without
`--out` defaults to `results_smoke/`. Full runs default to `results/`.
Use separate output directories for concurrent runs. An interrupted run
can reuse matched features. Complete scores and valid fold counts are cached
in `general_scores.npz`. Caches depend on the code and input sizes and modification times.

## What is fitted

1. Draw five global image folds for each of ten repetitions (seeds 0–9).
   Test images are held out across **all** participants. Every alignment uses
   exactly the same trials and splits.
2. Leave one participant out. Compute each remaining participant's Yes-minus-No
   mean difference on training images. Average those patterns with equal
   participant weights. Scaling uses the pooled source training trials per
   channel and bin. No target EEG or target label contributes to that fit.
3. Divide the difference pattern by the training SD and score the target's
   standardised EEG by dot product across channels. This is the template
   decoder. The pooled LDA experiment additionally models covariance.
4. Compute ROC AUC separately per fold and bin. Average over valid test folds
   for each participant, then across the 38 bins and participants for the main
   contrast. A single-class test fold has undefined AUC. In the archived run
   one participant had 49 valid folds and the remaining 111 had 50, in each
   condition. See [counts](results/valid_folds.csv).
5. Repeat with one fixed within-person permutation of labels (seed 12345)
   as a diagnostic. The [summary](results/real_vs_shuffled_summary.csv) and
   [individual scores](results/real_vs_shuffled_detail.csv) compare real and
   shuffled scores. The [paired tests](results/real/paired_tests.csv) compare
   real alignments. See [shared inference](../alignment_comparison/README.md#paired-inference).

The source-only scaling differs from the participant-wide scaling of the main
notebooks. The HMP export came from the lab. We cannot establish from the export
alone which trials informed the upstream HMP fit. Participants also share training
examples and images, so the group tests are exploratory. The single shuffle
does not supply a permutation distribution for above-chance inference.
