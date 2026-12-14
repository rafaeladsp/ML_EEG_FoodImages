"""Figures shared by the health, taste and willingness notebooks."""

import matplotlib.pyplot as plt
import numpy as np

from .statistics import shade


def plot_erp(name, short_ms, erp_yes, erp_no, erp_diff, erp_clusters):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for data, label, colour in [(erp_yes, "Yes", "#2a78d6"), (erp_no, "No", "#d6852a")]:
        m, se = data.mean(0), data.std(0, ddof=1) / np.sqrt(len(data))
        axes[0].plot(short_ms, m, color=colour, label=label)
        axes[0].fill_between(short_ms, m - se, m + se, color=colour, alpha=0.2)
    m, se = erp_diff.mean(0), erp_diff.std(0, ddof=1) / np.sqrt(len(erp_diff))
    axes[1].plot(short_ms, m, color="black", label="Yes − No")
    axes[1].fill_between(short_ms, m - se, m + se, color="grey", alpha=0.3)
    shade(axes[1], erp_clusters)
    axes[0].set_title(
        f"Occipital ERP, group mean ± SE (n = {len(erp_yes)})", loc="left", fontsize=10
    )
    axes[1].set_title("Difference wave (pink: significant cluster)", loc="left", fontsize=10)
    for ax in axes:
        ax.axhline(0, color="#52514e", lw=0.8)
        ax.axvline(0, color="#52514e", lw=0.8, ls="--")
        ax.set_xlabel("time from image onset (ms)")
        ax.set_ylabel("µV")
        ax.legend(fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"figures/{name}_final_1_erp.png", dpi=130)
    plt.show()
    plt.close(fig)


def plot_lda(name, short_ms, lda_real, lda_shuf, lda_clusters):
    fig, ax = plt.subplots(figsize=(10, 4))
    for curves, label, colour in [
        (lda_real, "real answers", "#2a78d6"),
        (lda_shuf, "shuffled answers", "#8e5bd6"),
    ]:
        m, se = curves.mean(0), curves.std(0, ddof=1) / np.sqrt(len(curves))
        ax.plot(short_ms, m, color=colour, lw=1.3, label=label)
        ax.fill_between(short_ms, m - se, m + se, color=colour, alpha=0.2)
    shade(ax, lda_clusters)
    ax.axhline(0.5, color="#52514e", lw=0.8, ls="--")
    ax.axvline(0, color="#52514e", lw=0.8)
    ax.set_xlabel("time from image onset (ms)")
    ax.set_ylabel("AUC (mean ± SE)")
    ax.set_title(
        f"LDA per participant and time point, n = {len(lda_real)} (pink: significant cluster)",
        loc="left",
        fontsize=10,
    )
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"figures/{name}_final_2_lda.png", dpi=130)
    plt.show()
    plt.close(fig)


XLABEL = {
    "image": "time from image onset (ms)",
    "question": "time from question onset (ms)",
    "response": "time from key press (ms)",
}


def plot_templates(name, periods, methods, res, centres, template_clusters):
    fig, axes = plt.subplots(2, 3, figsize=(17, 7), sharey=True)
    for row, method in enumerate(methods):
        for col, period in enumerate(periods):
            ax = axes[row, col]
            for lab, colour in [("real", "#2a78d6"), ("shuffled", "#8e5bd6")]:
                z = res[(period, method, lab)][:, :-1]
                m, se = z.mean(0), z.std(0, ddof=1) / np.sqrt(len(z))
                ax.plot(centres[period], m, color=colour, lw=1.3, label=f"{lab} answers")
                ax.fill_between(centres[period], m - se, m + se, color=colour, alpha=0.2)
            shade(ax, template_clusters[(period, method)])
            ax.axhline(0.5, color="#52514e", lw=0.8, ls="--")
            ax.axvline(0, color="#52514e", lw=0.8)
            ax.set_title(f"{period} — {method} pattern", loc="left", fontsize=10)
            ax.spines[["top", "right"]].set_visible(False)
            if row == 1:
                ax.set_xlabel(XLABEL[period])
        axes[row, 0].set_ylabel("AUC (mean ± SE)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(
        f"{name}: general pattern (other participants) vs own pattern, n = {len(res[('image', 'general', 'real')])} (pink: significant cluster)",
        x=0.01,
        ha="left",
        fontsize=11,
    )
    plt.tight_layout()
    plt.savefig(f"figures/{name}_final_3_template.png", dpi=130)
    plt.show()
    plt.close(fig)


def plot_learning_curve(name, curve, k, periods):
    fig, ax = plt.subplots(figsize=(7, 4))
    for period, colour in zip(periods, ["#2a78d6", "#2a9d5c", "#d6852a"]):
        c = curve[curve.period == period]
        ax.errorbar(c.k, c.AUC, yerr=c.SE, marker="o", color=colour, label=period, capsize=3)
    ax.axhline(0.5, color="#52514e", lw=0.8, ls="--")
    ax.axvline(5, color="#c3c2b7", lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xticks(k, [str(k) for k in k])
    ax.set_xlabel("number of participants the general pattern is learnt from")
    ax.set_ylabel("AUC on a new participant")
    ax.set_title(
        f"{name}: learning curve (dotted: our first 6 participants)", loc="left", fontsize=10
    )
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"figures/{name}_final_3_learning_curve.png", dpi=130)
    plt.show()
    plt.close(fig)


def plot_controls(name, periods, evaluation, centres, control_clusters):
    fig, axes = plt.subplots(2, 3, figsize=(17, 7), sharey="row")
    for col, period in enumerate(periods):
        for row, (kind, idx) in enumerate([("all", 0), ("disagreement", 1)]):
            ax = axes[row, col]
            for control, colour, ls in [(False, "#2a78d6", "-"), (True, "#0b3d91", "--")]:
                z = evaluation[(period, control, "real")][idx][:, :-1]
                z = z[~np.isnan(z).any(axis=1)]
                m, se = z.mean(0), z.std(0, ddof=1) / np.sqrt(len(z))
                ax.plot(
                    centres[period],
                    m,
                    color=colour,
                    ls=ls,
                    lw=1.3,
                    label="visual control" if control else "no control",
                )
                ax.fill_between(centres[period], m - se, m + se, color=colour, alpha=0.12)
            shade(ax, control_clusters[(period, True, kind)])
            ax.axhline(0.5, color="#52514e", lw=0.8, ls=":")
            ax.axvline(0, color="#52514e", lw=0.8)
            ax.set_title(f"{period} — {kind} trials", loc="left", fontsize=10)
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(fontsize=7)
            if row == 1:
                ax.set_xlabel(XLABEL[period])
        axes[0, 0].set_ylabel("AUC, all trials")
        axes[1, 0].set_ylabel("AUC, disagreement trials")
    fig.suptitle(
        f"{name}: general pattern after the controls (pink: significant cluster with the visual control)",
        x=0.01,
        ha="left",
        fontsize=11,
    )
    plt.tight_layout()
    plt.savefig(f"figures/{name}_final_4_controls.png", dpi=130)
    plt.show()
    plt.close(fig)
