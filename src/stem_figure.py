# Title: Stem figure
# Description: Draws the planned test of stem shape table by table: the cut in held-out error
#   that the rest of the word gives against the shuffle within the same exponent (mark A),
#   and the cut that the stem gives to the guesser that sees only the ending (mark B), each
#   with a 95% interval over word families (stem_test/results/table_intervals.csv).
# Inputs: Repository root
# Outputs: figures/stem_cut.pdf and a PNG copy
# Dependencies: Python 3, pandas, matplotlib
# Author: Ahmad Yasin
# License: MIT

import sys

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

B = sys.argv[1]
F = f"{B}/figures"
BLUE, ORANGE, INK, MUTED, GRID = ("#257de0", "#f47230", "#191919", "#666666", "#e5e5e5")
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    }
)
NAMES = {
    "ady": "Adyghe", "aym": "Aymara", "cat": "Catalan", "ces": "Czech", "crh": "Crimean Tatar",
    "dan": "Danish", "deu": "German", "eng": "English", "fao": "Faroese", "fin": "Finnish",
    "fra": "French", "gle": "Irish", "hbs": "Serbo-Croatian", "hun": "Hungarian", "hye": "Armenian",
    "isl": "Icelandic", "kat": "Georgian", "kmr": "Kurmanji", "lat": "Latin", "lav": "Latvian",
    "mkd": "Macedonian", "nld": "Dutch", "nob": "Norwegian", "olo": "Livvi", "pol": "Polish",
    "ron": "Romanian", "rus": "Russian", "sah": "Sakha", "shp": "Shipibo-Konibo", "slv": "Slovene",
    "spa": "Spanish", "swe": "Swedish", "tat": "Tatar", "tur": "Turkish", "tyv": "Tuvan",
    "ukr": "Ukrainian", "vep": "Veps",
}
d = pd.read_csv(f"{B}/stem_test/results/main_tables.csv").dropna(subset=["A_cut"])
ci = pd.read_csv(f"{B}/stem_test/results/table_intervals.csv")[["table", "A_lo", "A_hi", "B_lo", "B_hi"]]
d = d.merge(ci, on="table", how="left")
d["label"] = [
    f"{NAMES[l]} {'nouns' if p == 'N' else 'verbs'}" + (" *" if a else "")
    for l, p, a in zip(d.lang, d.pos, d.added)
]
d = d.sort_values(["added", "A_cut"], ascending=[False, True]).reset_index(drop=True)
y = range(len(d))
col = [BLUE if ie else ORANGE for ie in d.IE]
lo = -0.4
fig, ax = plt.subplots(figsize=(5.6, 7.6))
for v, ls in [(0, "-"), (0.10, ":")]:
    ax.axvline(v * 100, color=MUTED, lw=0.8, ls=ls, zorder=1)
med = d[~d.added].A_cut.median()
ax.axvline(med * 100, color=INK, lw=0.8, ls="--", zorder=1)
ax.text(med * 100 + 1, len(d) - 0.2, f"median, primary tables ({med * 100:.0f}%)", fontsize=7, color=INK, va="bottom")
for i, r in enumerate(d.itertuples()):
    c = BLUE if r.IE else ORANGE
    ax.plot([r.A_lo * 100, r.A_hi * 100], [i + 0.17] * 2, color=c, lw=1.1, zorder=2)
    ax.plot([max(r.B_lo, lo) * 100, r.B_hi * 100], [i - 0.17] * 2, color=c, lw=0.8, alpha=0.55, zorder=2)
    if r.B_lo < lo:
        ax.annotate("", xy=(lo * 100 - 1.5, i - 0.17), xytext=(lo * 100 + 2, i - 0.17), arrowprops=dict(arrowstyle="->", color=c, lw=0.8, alpha=0.7))
    ax.scatter(max(r.B_cut, lo) * 100, i - 0.17, s=16, marker="D", facecolor="white", edgecolor=c, linewidth=0.9, zorder=3)
    ax.scatter(r.A_cut * 100, i + 0.17, s=20, marker="o", color=c, edgecolor="white", linewidth=0.5, zorder=4)
ax.axhline(d.added.sum() - 0.5, color=MUTED, lw=0.6)
ax.set_yticks(list(y))
ax.set_yticklabels(d.label)
ax.set_ylim(-0.7, len(d) - 0.3 + 1.2)
ax.set_xlim(lo * 100 - 2, max(d.A_hi.max(), d.B_hi.max()) * 100 + 3)
ax.set_xlabel("Cut in held-out error (%)")
ax.grid(axis="x", color=GRID, lw=0.6)
h = [
    plt.Line2D([], [], marker="o", ls="", color=MUTED, label="Rest of the word, against the shuffle within the same exponent (mark A)"),
    plt.Line2D([], [], marker="D", ls="", markerfacecolor="white", markeredgecolor=MUTED, label="Stem added to the guesser that sees only the ending (mark B)"),
    plt.Line2D([], [], marker="s", ls="", color=BLUE, label="Indo-European"),
    plt.Line2D([], [], marker="s", ls="", color=ORANGE, label="Other families"),
]
ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.4, -0.06), ncol=1, fontsize=7)
fig.savefig(f"{F}/stem_cut.pdf", bbox_inches="tight")
fig.savefig(f"{F}/stem_cut.png", dpi=200, bbox_inches="tight")
print(len(d), "tables; intervals reaching zero: A", list(d.label[d.A_lo <= 0]), "B", list(d.label[d.B_lo <= 0]), "| B below the axis:", list(d.label[d.B_lo < lo]))
