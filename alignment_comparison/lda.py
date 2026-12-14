"""Within-participant classifier shared by the replication and alignment comparison."""

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .matched import N_FOLDS


def lda_curves(features, labels, images):
    """Score each electrode pattern using identical image splits at every time bin."""
    cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=0)
    folds = list(cv.split(images, labels, images))
    if any(np.unique(labels[idx]).size != 2 for fold in folds for idx in fold):
        raise ValueError("A single-class fold makes ROC AUC undefined.")
    classifier = make_pipeline(
        StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    )
    curves = {}
    with threadpool_limits(limits=1):
        for label, values in features.items():
            curves[label] = [
                float(
                    cross_val_score(
                        classifier,
                        values[:, :, index],
                        labels,
                        cv=folds,
                        scoring="roc_auc",
                        n_jobs=1,
                        error_score="raise",
                    ).mean()
                )
                for index in range(values.shape[-1])
            ]
    return curves
