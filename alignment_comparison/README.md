# Matched within-participant decoding

[Figure](results/alignment_comparison.png) · [Notebook](comparer_alignements.ipynb) · [Project setup](../README.md)

The three landmarks are the onset of the health question (prompt), the actual
button press (response) and event 3 in the lab's HMP export. No specific
cognitive interpretation is assigned to event 3.

## Run from the repository root

Set `FOODEEG_NATIVE` and `FOODEEG_HMP3` or pass `--native` and `--hmp`.

```bash
python alignment_comparison/compare_alignments.py --subjects 3 --out runs/check-own
python alignment_comparison/compare_alignments.py --workers 4 --out runs/own
```

Use a separate output directory for each concurrent run. With no `--out`,
partial runs use `results_smoke/` and complete runs use `results/`.
Per-participant caches check the source code and file metadata before reuse.

## Trial matching and features

[matched.py](matched.py) joins by recording and original epoch ID. It checks
the food image, question type, trial number, Yes/No label, electrode order
and sample rate. In the native file `choice` marks the question onset.
The key press uses `response_time` on the 256 Hz grid, without interpolation.

Use offsets −64 through +125 samples, the first 190 samples of the lab export.
Retain complete finite windows at all three landmarks. Average the 64 channels
separately within each of 38 consecutive five-sample bins (19.53 ms).
The centres range from −242.19 to +480.47 ms. No extra filtering or baseline
subtraction is applied. Each participant must have at least 10 Yes and 10 No
images. The [counts](results/participants.csv) include both bounds and
nonfinite checks, which may overlap. All 112 recordings met the threshold.

[lda.py](lda.py) fits StandardScaler followed by shrinkage LDA
(`solver="lsqr"`, `shrinkage="auto"`) separately per participant and bin.
The five stratified image-group folds (seed 0) are reused across landmarks.
The [paired tests](results/paired_tests.csv) give ΔAUC +0.012107 vs prompt
(Holm p = 0.007199) and −0.008239 vs response (p = 0.052190).

## Paired inference

[reporting.py](reporting.py) computes the participant mean and its standard
error at each bin. For HMP minus each reference, average all bins within
each participant. Test the mean differences with 5,000 paired sign flips
(seed 42, two-sided, Holm adjustment over both comparisons). This assumes
symmetry of paired differences under the null. It tests alignment differences,
not decoding against chance.

For [exploratory clusters](results/paired_clusters.csv), threshold paired
t statistics at the two-sided 5% level. Group adjacent bins with the same sign.
Compare the sum of absolute t values to the largest cluster mass over all
times, directions and both comparisons for each shared sign flip.
Time zero differs by landmark, so the intervals do not refer to common
physical instants. The [general experiment](../general_hmp/README.md)
uses the same reporting functions with a different decoder and training set.
