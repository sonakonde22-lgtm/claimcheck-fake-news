"""Report figures, generated only from saved results and the released model.

Run:  python -m src.visualization.plots
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import load_config, project_path  # noqa: E402
from src.data.clean import load_split  # noqa: E402
from src.evaluation.metrics import top_k_mask  # noqa: E402

FIG, RES = project_path("reports/figures"), project_path("reports/results")
COLORS = {"naive_prior": "#9c9c9c", "text_logreg": "#257de0", "full_logreg": "#6a4ce2",
          "full_hgb": "#00b894", "leak_raw_history": "#ec4647", "leak_corrected_history": "#f47230",
          "leak_justification": "#e7a33e", "fair_with_party": "#5c6f82"}
LABELS = {"naive_prior": "Naive (base rate)", "text_logreg": "Text only (LR)",
          "full_logreg": "Text + metadata (LR)", "full_hgb": "Text + metadata (GBM)",
          "leak_raw_history": "LEAK: raw history", "leak_corrected_history": "LEAK: 'corrected' history",
          "leak_justification": "LEAK: + ruling text", "fair_with_party": "Ablation: + party"}
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                     "axes.edgecolor": "#bbbbbb", "axes.titleweight": "bold", "axes.titlesize": 10,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "figure.dpi": 150})


def labels_overview(cfg):
    order = cfg["labels"]["order"]
    fig, ax = plt.subplots(figsize=(7, 2.8))
    x = np.arange(len(order))
    for i, (split, col) in enumerate([("train", "#257de0"), ("val", "#f47230"), ("test", "#00b894")]):
        d = load_split(cfg, split)["label"].value_counts(normalize=True).reindex(order)
        ax.bar(x + (i - 1) * 0.27, 100 * d.values, width=0.25, color=col, label=split)
    ax.set_xticks(x, order)
    ax.axvline(2.5, color=INK, ls="--", lw=1)
    ax.text(1, ax.get_ylim()[1] * 0.95, "→ 'likely false' (1)", ha="center", fontsize=8)
    ax.text(4, ax.get_ylim()[1] * 0.95, "→ 'likely true' (0)", ha="center", fontsize=8)
    ax.set_ylabel("% of claims")
    ax.set_title("PolitiFact verdicts by split, and the binary triage target", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    ax.set_ylim(0, 25)
    fig.tight_layout()
    fig.savefig(FIG / "fig_labels.png")
    plt.close(fig)


def model_comparison():
    v = pd.read_csv(RES / "validation_results.csv")
    order = ["naive_prior", "text_logreg", "full_logreg", "full_hgb", "fair_with_party",
             "leak_justification", "leak_raw_history", "leak_corrected_history"]
    v = v.set_index("model").loc[order].reset_index()
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    y = np.arange(len(v))
    bars = ax.barh(y, v.pr_auc, color=[COLORS[m] for m in v.model], height=0.62)
    for b, dep in zip(bars, v.deployable):
        if not dep:
            b.set_hatch("///")
            b.set_edgecolor("white")
    for i, r in v.iterrows():
        ax.text(r.pr_auc + 0.005, i, f"{r.pr_auc:.3f}", va="center", fontsize=8)
    ax.set_yticks(y, [LABELS[m] for m in v.model])
    ax.set_ylim(len(v) - 0.5, -0.5)
    ax.set_xlim(0.4, 0.88)
    ax.axvline(v.loc[v.model == "full_logreg", "pr_auc"].iloc[0], color=INK, ls=":", lw=1)
    ax.set_xlabel("Validation PR-AUC (higher is better)")
    ax.set_title("Model comparison on validation (hatched = not deployable)", loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_model_comparison.png")
    plt.close(fig)


def capacity_curve(cfg):
    s = pd.read_csv(RES / "test_scores.csv")
    shares = np.linspace(0.05, 1.0, 39)
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    for m in ["text_logreg", "full_logreg", "full_hgb"]:
        prec = [s.y[top_k_mask(s[f"p_{m}"].to_numpy(), c)].mean() for c in shares]
        ax.plot(100 * shares, 100 * np.array(prec), lw=2, color=COLORS[m], label=LABELS[m])
    ax.axhline(100 * s.y.mean(), color=INK2, ls="--", lw=1)
    ax.text(30, 100 * s.y.mean() - 2.5, "random selection (base rate)", fontsize=8, color=INK2)
    cap = 100 * cfg["business"]["capacity_share"]
    ax.axvline(cap, color=INK, ls=":", lw=1)
    ax.text(cap + 1, 82, f"desk capacity\n{cap:.0f}% of claims", fontsize=8)
    ax.set_xlabel("Share of incoming claims the desk checks (%)")
    ax.set_ylabel("Checked claims that are false (%)")
    ax.set_ylim(38, 90)
    ax.set_title("Test set: precision of the check queue at each capacity", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1, 0.9))
    fig.tight_layout()
    fig.savefig(FIG / "fig_capacity_curve.png")
    plt.close(fig)


def fairness():
    f = pd.read_csv(RES / "fairness_by_party.csv")
    f = f[f.model == "full_logreg"]
    fig, axes = plt.subplots(1, 3, figsize=(8, 2.6), sharey=True)
    for ax, (col, title) in zip(axes, [("share_likely_false", "Base rate: claims false"),
                                       ("recall_false", "False claims flagged (TPR)"),
                                       ("false_positive_rate", "True claims flagged (FPR)")]):
        ax.barh(f.group, 100 * f[col], color=["#5c6f82", "#5c6f82", "#9c9c9c"], height=0.55)
        for i, v in enumerate(f[col]):
            ax.text(100 * v + 1, i, f"{100 * v:.0f}%", va="center", fontsize=8)
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_xlim(0, 70)
        ax.grid(axis="y", visible=False)
    axes[0].invert_yaxis()
    fig.suptitle("Released model on test, by speaker's party (party is NOT a model input)",
                 x=0.01, ha="left", fontsize=9.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIG / "fig_fairness.png")
    plt.close(fig)


def subjects(cfg):
    t = load_split(cfg, "train").assign(subject=lambda d: d.subjects.str.split(",")).explode("subject")
    g = t.groupby("subject").y.agg(["size", "mean"])
    g = g[g["size"] >= 500].sort_values("mean")
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.barh(g.index, 100 * g["mean"], color="#257de0", height=0.6)
    ax.axvline(100 * t.drop_duplicates("id").y.mean(), color=INK, ls="--", lw=1)
    for i, (n, m) in enumerate(zip(g["size"], g["mean"])):
        ax.text(100 * m + 0.6, i, f"{100 * m:.0f}%  (n={n})", va="center", fontsize=7.5)
    ax.set_xlim(0, 75)
    ax.set_xlabel("Share of claims rated 'likely false' (training data, %)")
    ax.set_title("False-claim share by topic (dashed = average)", loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_subjects.png")
    plt.close(fig)


def top_words():
    import joblib
    pipe = joblib.load(project_path("models/claimcheck_model.joblib"))
    if not hasattr(pipe.named_steps["m"], "coef_"):
        return
    names = pipe.named_steps["f"].get_feature_names_out()
    coef = pipe.named_steps["m"].coef_[0]
    w = pd.Series(coef, index=names)
    w = w[w.index.str.startswith("text__word__")]
    w.index = w.index.str.replace("text__word__", "")
    top = pd.concat([w.nsmallest(10), w.nlargest(10).iloc[::-1]])
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.barh(top.index, top.values, color=["#00b894" if v < 0 else "#ec4647" for v in top.values], height=0.65)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("Coefficient (← towards 'likely true' | towards 'likely false' →)")
    ax.set_title("Words with the strongest pull in the released model", loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_top_words.png")
    plt.close(fig)


def main():
    cfg = load_config()
    FIG.mkdir(parents=True, exist_ok=True)
    labels_overview(cfg)
    model_comparison()
    capacity_curve(cfg)
    fairness()
    subjects(cfg)
    top_words()
    print(f"figures -> {FIG}")


if __name__ == "__main__":
    main()
