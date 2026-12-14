"""Original participant-standardised template analysis and matched visual controls."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold

from .statistics import auc_columns


def pattern(X, y):
    return np.nanmean(X[y == 1], axis=0) - np.nanmean(X[y == 0], axis=0)


def scores(X, template, mask):
    per_window = np.einsum("icw,cw->iw", X, template)
    return np.concatenate([per_window, per_window[:, mask].sum(axis=1, keepdims=True)], axis=1)


class TemplateDecoder:
    """Work with a fixed set of participants, image indices and time windows."""

    def __init__(self, data, images, periods, starts, win):
        self.data = data
        self.subjects = sorted(data)
        self.images = images
        self.periods = periods
        self.starts = starts
        self.win = win
        self.answers = np.full((len(data), len(images)), np.nan)
        for k, s in enumerate(self.subjects):
            self.answers[k, data[s]["img"]] = data[s]["y"]

    def period_mask(self, period):
        w = self.periods[period][1]
        return (self.starts[period] >= w[0][0]) & (self.starts[period] + self.win <= w[-1][1])

    def general_template(self, period, labels, n_train=None, repeats=10, seed=0):
        """New participant + new images. {subject: AUC per window + whole period (last)}, averaged over the folds."""
        mask = self.period_mask(period)
        rng = np.random.default_rng(seed)
        result = {s: [] for s in self.subjects}
        for r in range(repeats):
            for train_img, test_img in KFold(5, shuffle=True, random_state=seed + r).split(
                self.images
            ):
                P = {}
                for s in self.subjects:
                    tr = np.isin(self.data[s]["img"], train_img) & self.data[s]["valid"][period]
                    P[s] = pattern(self.data[s]["X"][period][tr], labels[s][tr])
                total = np.sum(list(P.values()), axis=0)
                for t in self.subjects:
                    if n_train is None:
                        template = (total - P[t]) / (len(self.subjects) - 1)
                    else:
                        others = [s for s in self.subjects if s != t]
                        template = np.mean(
                            [P[s] for s in rng.choice(others, n_train, replace=False)], axis=0
                        )
                    te = np.isin(self.data[t]["img"], test_img) & self.data[t]["valid"][period]
                    result[t].append(
                        auc_columns(
                            labels[t][te], scores(self.data[t]["X"][period][te], template, mask)
                        )
                    )
        return {s: np.nanmean(v, axis=0) for s, v in result.items()}

    def own_template(self, period, labels, repeats=10, seed=0):
        """Learn and test a separate pattern within each participant."""
        mask = self.period_mask(period)
        result = {}
        for s in self.subjects:
            v = np.flatnonzero(self.data[s]["valid"][period])
            X, y = self.data[s]["X"][period][v], labels[s][v]
            aucs = []
            for r in range(repeats):
                for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed + r).split(X, y):
                    aucs.append(auc_columns(y[te], scores(X[te], pattern(X[tr], y[tr]), mask)))
            result[s] = np.nanmean(aucs, axis=0)
        return result

    def trial_scores(self, period, labels, image_features=None, repeats=10, seed=0):
        """Average held-out predictions across splits after optional fold-wise visual regression."""
        mask = self.period_mask(period)
        out = {
            s: np.zeros((len(self.data[s]["y"]), len(self.starts[period]) + 1))
            for s in self.subjects
        }
        for r in range(repeats):
            for train_img, test_img in KFold(5, shuffle=True, random_state=seed + r).split(
                self.images
            ):
                P, X_test, test_idx = {}, {}, {}
                for s in self.subjects:
                    X, v, img = (
                        self.data[s]["X"][period],
                        self.data[s]["valid"][period],
                        self.data[s]["img"],
                    )
                    tr, te = np.isin(img, train_img) & v, np.isin(img, test_img) & v
                    if image_features is not None:
                        Z = np.column_stack([np.ones(len(img)), image_features[img]])
                        flat = X.reshape(len(X), -1)
                        beta = np.linalg.lstsq(Z[tr], flat[tr], rcond=None)[0]
                        X = (flat - Z @ beta).reshape(X.shape)
                    P[s] = pattern(X[tr], labels[s][tr])
                    X_test[s], test_idx[s] = X[te], np.flatnonzero(te)
                total = np.sum(list(P.values()), axis=0)
                for t in self.subjects:
                    out[t][test_idx[t]] += (
                        scores(X_test[t], (total - P[t]) / (len(self.subjects) - 1), mask) / repeats
                    )
        for s in self.subjects:
            out[s][~self.data[s]["valid"][period]] = np.nan
        return out

    def consensus_of(self, k):
        return np.nanmean(np.delete(self.answers, k, axis=0), axis=0)[
            self.data[self.subjects[k]]["img"]
        ]

    def evaluate(self, sc, labels, period):
        """Return AUCs for all and disagreement trials, EEG coefficients and counts."""
        all_auc, dis_auc, coef, n_dis = [], [], [], []
        for k, s in enumerate(self.subjects):
            v = self.data[s]["valid"][period]
            y, x, c = labels[s][v], sc[s][v], self.consensus_of(k)[v]
            all_auc.append(auc_columns(y, x))
            dis = ((y == 1) != (c > 0.5)) & (c != 0.5)
            n_dis.append(dis.sum())
            dis_auc.append(
                auc_columns(y[dis], x[dis]) if dis.sum() >= 4 else np.full(x.shape[1], np.nan)
            )
            lc = np.log(np.clip(c, 0.02, 0.98) / (1 - np.clip(c, 0.02, 0.98)))
            e = x[:, -1]
            Z = np.column_stack([(lc - lc.mean()) / lc.std(), (e - e.mean()) / (e.std() + 1e-12)])
            coef.append(LogisticRegression(C=1e6, max_iter=1000).fit(Z, y).coef_[0, 1])
        return np.array(all_auc), np.array(dis_auc), np.array(coef), np.array(n_dis)
