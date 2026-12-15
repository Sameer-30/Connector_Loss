"""Fig. S1 - Verification of the beam-level model (Section 2.2, Supplementary material).

(a) Stiffness retained R_loss from the beam-level model against the independent Newmark solution
    with lost zones: G0, midspan point load, eta = 1.0 and 0.5, four patterns at f = 0.15, 0.25, 0.40.
(b) Midspan deflection of the beam of Sheehan et al. (2018), eta = 0.33: test and model.
(c) Peak load (moment) from the model divided by the measured value: Kwon et al. (2007) girders
    and beam A6 of Chapman and Balakrishnan (1964).
Reads results/verify_newmark_loss_G0.csv, verify_sheehan.csv, verify_kwon.csv, verify_chapman_A6.csv.
Run: python FigS1_verification.py   (output: figures/FigS1_verification.png and .pdf)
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
MARK = {"intact": "o", "(a) near midspan": "s", "(b) spread": "D", "(c) near supports": "^", "(d) one end": "v"}
LAB = {"intact": "Intact", "(a) near midspan": "Near midspan", "(b) spread": "Spread",
       "(c) near supports": "Near both supports", "(d) one end": "At one end"}

fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw=dict(wspace=0.62))

# (a) Newmark with lost zones
a = axs[0]; d = pd.read_csv(RES / "verify_newmark_loss_G0.csv")
a.plot([0.6, 1.0], [0.6, 1.0], color="0.5", lw=0.6, zorder=1)
for p, m in MARK.items():
    for eta, fc in ((1.0, "black"), (0.5, "white")):
        s = d[(d.pattern == p) & (d.eta == eta)]
        a.scatter(s.R_newmark, s.R_beam, marker=m, s=18, facecolor=fc, edgecolor="black", lw=0.6, zorder=3)
a.set_xlim(0.6, 1.01); a.set_ylim(0.6, 1.01)
a.set_xlabel("$R_{\\mathrm{loss}}$, Newmark solution"); a.set_ylabel("$R_{\\mathrm{loss}}$, beam-level model")
h = [plt.Line2D([], [], ls="", marker=m, mfc="black", mec="black", ms=4, label=LAB[p]) for p, m in MARK.items()]
h += [plt.Line2D([], [], ls="", marker="o", mfc="black", mec="black", ms=4, label="$\\eta$ = 1.0"),
      plt.Line2D([], [], ls="", marker="o", mfc="white", mec="black", ms=4, label="$\\eta$ = 0.5")]
a.legend(handles=h, loc="lower right", fontsize=7, frameon=False, handletextpad=0.2, borderaxespad=0.2, labelspacing=0.25)
a.text(0.04, 0.96, f"max. difference\n{d.R_diff_points.abs().max():.2f} points", transform=a.transAxes, va="top", fontsize=8)

# (b) Sheehan
b = axs[1]; s = pd.read_csv(RES / "verify_sheehan.csv")
b.plot(s.deflection_model_mm, s.load_kN_m2, color="black", lw=1.0, marker="", label="Model")
b.scatter(s.deflection_measured_mm, s.load_kN_m2, marker="o", s=16, facecolor="white", edgecolor="black", lw=0.7,
          zorder=3, label="Test")
b.set_xlim(0, 80); b.set_ylim(0, 16)
b.set_xlabel("Midspan deflection (mm)"); b.set_ylabel("Applied load (kN/m$^2$)")
b.legend(loc="lower right", fontsize=8, frameon=False)

# (c) strength ratio
c = axs[2]; k = pd.read_csv(RES / "verify_kwon.csv"); ch = pd.read_csv(RES / "verify_chapman_A6.csv")
names = [s.split("-")[0] for s in k.specimen] + ["A6"]
vals = list(k.model_over_test) + [ch.model_over_test.mean()]
lo = list(k.model_over_test) + [ch.model_over_test.min()]; hi = list(k.model_over_test) + [ch.model_over_test.max()]
y = np.arange(len(names))[::-1]
c.axvline(1.0, color="0.5", lw=0.6)
c.errorbar(vals, y, xerr=[np.array(vals) - lo, np.array(hi) - vals], fmt="o", ms=4, mfc="black", mec="black",
           ecolor="black", elinewidth=0.7, capsize=2)
c.set_yticks(y); c.set_yticklabels(names); c.set_xlim(0.6, 1.1)
c.set_xlabel("Model / test, peak load"); c.tick_params(axis="y", length=0, pad=4)
for yy, v in zip(y, vals):
    c.text(v + 0.03 if v < 0.95 else v - 0.03, yy + 0.18, f"{v:.2f}", fontsize=7.5, ha="left" if v < 0.95 else "right")
c.set_ylim(-0.6, len(names) - 0.4)

for ax, lt in zip(axs, "abc"):
    ax.text(-0.27 if lt != "c" else -0.55, 1.04, f"({lt})", transform=ax.transAxes, fontweight="bold", fontsize=10,
            family="sans-serif")
fig.savefig(FIG / "FigS1_verification.png"); fig.savefig(FIG / "FigS1_verification.pdf")
print("saved")
