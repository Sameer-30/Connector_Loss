"""Fig. S2 - Decay of the deck-force deficit beyond a lost zone (Section 2.3, Supplementary material).

G0, 25 % of the connectors lost at one end, uniform load, Newmark solution. Deficit of deck force
D = N_intact - N_damaged beyond the edge of the lost zone, divided by its value at the edge, against
the distance from the edge in units of the characteristic length lambda = 1/alpha.
Reads results/characteristic_length_decay_G0.csv (written by model/characteristic_length.py).
Run: python FigS2_characteristic_length.py   (output: figures/FigS2_characteristic_length.png and .pdf)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG = Path(__file__).resolve().parent.parent
RES = FIG.parent / "results"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 9.5, "axes.linewidth": 0.7,
                     "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
                     "savefig.dpi": 600, "savefig.bbox": "tight", "pdf.fonttype": 42})

d = pd.read_csv(RES / "characteristic_length_decay_G0.csv")
fig, ax = plt.subplots(figsize=(3.5, 2.6))
xi = np.linspace(0, 6, 200)
ax.plot(xi, np.exp(-xi), color="0.55", lw=0.9, zorder=1, label="$e^{-\\xi}$")
for eta, fc, m, x0 in ((1.0, "black", "o", 0.25), (0.5, "white", "s", 0.5)):
    s = d[d.eta == eta]
    xs = np.arange(x0, 5.9, 0.5)                                   # markers every 0.5 lambda, staggered
    ax.plot(xs, np.interp(xs, s.xi, s.D_over_De), ls="", marker=m, ms=4, mfc=fc, mec="black", mew=0.7,
            zorder=3, label=f"Newmark solution, $\\eta$ = {eta:.1f}")
for lev, txt in ((0.05, "5 %"), (0.01, "1 %")):
    ax.axhline(lev, color="0.5", lw=0.5, ls=":", zorder=0)
    ax.text(5.9, lev * 1.12, txt, ha="right", va="bottom", fontsize=8)
ax.set_yscale("log"); ax.set_xlim(0, 6); ax.set_ylim(2e-3, 1.2)
ax.set_yticks([1, 0.1, 0.01]); ax.set_yticklabels(["1", "0.1", "0.01"])
ax.set_xlabel("Distance from the edge of the lost zone, $\\xi = (x - x_e)/\\lambda$")
ax.set_ylabel("Deficit of deck force, $D/D_e$")
ax.legend(loc="lower left", fontsize=7.5, frameon=False, handlelength=2.2)
fig.savefig(FIG / "FigS2_characteristic_length.png"); fig.savefig(FIG / "FigS2_characteristic_length.pdf")
print("saved FigS2_characteristic_length")
