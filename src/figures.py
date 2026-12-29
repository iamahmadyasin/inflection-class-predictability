# Title: Figures
# Description: Draws the four figures from the result files: observed values against
#   chance, observed values as a share of chance, the robustness checks, and the sample.
# Inputs: Repository root
# Outputs: figures/chance_level.pdf, share_of_chance.pdf, robustness_checks.pdf,
#   sample.pdf and PNG copies
# Dependencies: Python 3, numpy, pandas, matplotlib
# Author: Ahmad Yasin
# License: MIT

import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

B = sys.argv[1]
R, F = (f"{B}/results", f"{B}/figures")
BLUE, ORANGE, INK, MUTED, GRID = ("#257de0", "#f47230", "#191919", "#666666", "#e5e5e5")
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    }
)
et = pd.read_csv(f"{R}/extended/extended_tables.csv")
ext = et[~et.unreliable].copy()
na = pd.read_csv(f"{R}/extended/null_analog_by_table.csv")[["table", "analog_null_mean"]]


def save(fig, name):
    fig.savefig(f"{F}/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{F}/{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def scatter(ax, d, x, y):
    for ie, col, lab in [(True, BLUE, "Indo-European"), (False, ORANGE, "Other families")]:
        for pos, mk, pl in [("N", "o", "nouns"), ("V", "^", "verbs")]:
            s = d[(d.IE == ie) & (d.pos == pos)]
            ax.scatter(
                s[x],
                s[y],
                s=22,
                marker=mk,
                color=col,
                edgecolor="white",
                linewidth=0.6,
                label=f"{lab}, {pl}",
                zorder=3,
            )


fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.1))
d = ext.dropna(subset=["null_mean_w"])
scatter(axes[0], d, "null_mean_w", "I_H")
m = max(d.null_mean_w.max(), d.I_H.max()) * 1.05
axes[0].plot([0, m], [0, m], color=MUTED, lw=1, ls="--", zorder=2)
axes[0].text(
    m * 0.97, m * 0.9, "observed = chance", ha="right", va="top", color=MUTED, fontsize=7.5
)
axes[0].set(
    xlim=(0, m),
    ylim=(0, m),
    xlabel="Entropy expected by chance (bits)",
    ylabel="Observed conditional entropy (bits)",
    title="(a) Known words: entropy",
)
d = ext.dropna(subset=["analog_null_mean"])
scatter(axes[1], d, "analog_null_mean", "I_analog")
axes[1].plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--", zorder=2)
axes[1].set(
    xlim=(0, 1),
    ylim=(0, 1),
    xlabel="Error expected by chance",
    ylabel="Observed error",
    title="(b) New words: analogical classifier",
)
for ax in axes:
    ax.title.set_fontsize(9)
    ax.title.set_color(INK)
    ax.set_aspect("equal")
h, lab = axes[0].get_legend_handles_labels()
fig.legend(h, lab, loc="lower center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, -0.06))
fig.tight_layout(rect=(0, 0.06, 1, 1))
save(fig, "chance_level")
fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0), sharex=True)
for ax, y, t in [
    (axes[0], "ratio_w", "(a) Entropy as a share of chance"),
    (axes[1], "analog_ratio", "(b) Analogical error as a share of chance"),
]:
    d = ext.dropna(subset=[y])
    d = d[d.E_classes > 1]
    scatter(ax, d, "E_classes", y)
    ax.set_xscale("log")
    ax.axhline(1, color=MUTED, lw=1, ls="--", zorder=2)
    ax.set(xlabel="Number of inflection classes (log scale)", ylabel="Observed / chance", title=t)
    ax.title.set_fontsize(9)
h, lab = axes[0].get_legend_handles_labels()
fig.legend(h, lab, loc="lower center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, -0.07))
fig.tight_layout(rect=(0, 0.07, 1, 1))
save(fig, "share_of_chance")
es = pd.read_csv(f"{R}/extended/extended_spearman.csv")
fm = pd.read_csv(f"{R}/extended/family_model.csv")
ph = pd.read_csv(f"{R}/phonemic/spelling_vs_phonemic_spearman.csv")
px = pd.read_csv(f"{R}/paralex/paralex_spearman.csv")
ww = pd.read_csv(f"{R}/whole_word_spearman.csv")
ns = pd.read_csv(f"{R}/extended/neural_spearman.csv")
pn = pd.read_csv(f"{R}/paralex/paralex_neural_spearman.csv")
HC, AC = (
    "classes vs Qumin entropy, chance held constant",
    "classes vs analogical error, chance held constant",
)


def es_row(sample, test):
    x = es[(es["sample"] == sample) & (es.subset == "all") & (es.test == test)].iloc[0]
    return (x.rho, x.ci_lang_lo, x.ci_lang_hi)


def one(df, **kw):
    x = df
    for k, v in kw.items():
        x = x[x[k] == v]
    x = x.iloc[0]
    return x


rows = []
for lab, s in [
    ("All 77 tables", "extended"),
    ("Core 55 tables", "main"),
    ("Indo-European (43)", "extended, Indo-European only"),
    ("Other families (34)", "extended, non-Indo-European only"),
]:
    rows.append((lab, "Entropy", *es_row(s, HC)))
    rows.append((lab, "Analogical", *es_row(s, AC)))
for test, meas in [(HC, "Entropy"), (AC, "Analogical")]:
    x = one(fm, subset="all", structure="G", model=test)
    rows.append(("Mixed model, 77 tables (slope)", meas, x.slope, x.ci_lo, x.ci_hi))
for test, meas in [(HC, "Entropy"), (AC, "Analogical")]:
    x = one(ph, forms="phonemic", subset="all", test=test)
    rows.append(("Epitran IPA (36)", meas, x.rho, x.ci_lo, x.ci_hi))
for test, meas in [(HC, "Entropy"), (AC, "Analogical")]:
    x = one(px, sample="Paralex versions swapped in", subset="all", test=test)
    rows.append(("Paralex swapped in (56)", meas, x.rho, x.ci_lo, x.ci_hi))
x = one(ww, subset="all", test="classes vs error, SVM on the whole word, chance held constant")
rows.append(("Whole-word classifier (55)", "Analogical", x.rho, x.ci_lo, x.ci_hi))
x = one(
    ns, sample="main", subset="all", test="classes vs neural, analogical chance level held constant"
)
rows.append(("Neural model, 77 tables", "Neural", x.rho, x.ci_lo, x.ci_hi))
x = one(
    pn,
    sample="Paralex versions swapped in",
    subset="all",
    test="classes vs neural, chance held constant",
)
rows.append(("Neural, Paralex swapped in (56)", "Neural", x.rho, x.ci_lo, x.ci_hi))
rf = pd.DataFrame(rows, columns=["label", "measure", "rho", "lo", "hi"])
order = list(dict.fromkeys(rf.label))
COL = {"Entropy": MUTED, "Analogical": BLUE, "Neural": ORANGE}
OFF = {"Entropy": 0.17, "Analogical": -0.17, "Neural": 0.0}
MK = {"Entropy": "s", "Analogical": "o", "Neural": "D"}
fig, ax = plt.subplots(figsize=(6.2, 4.6))
for _, x in rf.iterrows():
    yy = (
        len(order)
        - 1
        - order.index(x.label)
        + (OFF[x.measure] if x.label in set(rf[rf.measure == "Entropy"].label) else 0)
    )
    ax.plot([x.lo, x.hi], [yy, yy], color=COL[x.measure], lw=2, solid_capstyle="round", zorder=2)
    ax.scatter(
        [x.rho],
        [yy],
        color=COL[x.measure],
        marker=MK[x.measure],
        s=30,
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )
ax.axvline(0, color=INK, lw=0.8)
ax.set_yticks(range(len(order)))
ax.set_yticklabels(order[::-1])
ax.grid(axis="y", visible=False)
ax.set_xlim(-0.75, 1.0)
ax.set_xlabel(
    "Rank correlation (or standardised slope) with the chance level held constant, 95% CI"
)
for meas, lab in [
    ("Entropy", "Conditional entropy (known words)"),
    ("Analogical", "Analogical classifier error (new words)"),
    ("Neural", "Neural bits per form (new words)"),
]:
    ax.scatter([], [], color=COL[meas], marker=MK[meas], s=30, label=lab)
ax.legend(loc="upper center", bbox_to_anchor=(0.35, -0.14), ncol=2, fontsize=7.5)
fig.tight_layout()
save(fig, "robustness_checks")
c = ext.groupby(["family", "pos"]).size().unstack(fill_value=0)
c["tot"] = c.sum(axis=1)
c = c.sort_values("tot")
fig, ax = plt.subplots(figsize=(5.2, 3.0))
y = np.arange(len(c))
ax.barh(y, c["N"], color=BLUE, height=0.65, label="Noun tables", edgecolor="white", linewidth=1)
ax.barh(
    y,
    c["V"],
    left=c["N"],
    color=ORANGE,
    height=0.65,
    label="Verb tables",
    edgecolor="white",
    linewidth=1,
)
nl = ext.groupby("family").lang.nunique()
for i, fam in enumerate(c.index):
    ax.text(c.loc[fam, "tot"] + 0.4, i, f"{nl[fam]} lang.", va="center", fontsize=7.5, color=MUTED)
ax.set_yticks(y)
ax.set_yticklabels(c.index)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Number of tables")
ax.set_xlim(0, c.tot.max() + 6)
ax.legend(loc="lower right", fontsize=7.5)
fig.tight_layout()
save(fig, "sample")
print("figures written")
