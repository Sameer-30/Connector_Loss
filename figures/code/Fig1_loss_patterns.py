"""Fig. 1 - Four connector-loss patterns that remove the same fraction (f = 0.25) of the connectors:
(a) near midspan, (b) spread along the span, (c) near both supports, (d) at one end. """
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, Circle, FancyBboxPatch
from pathlib import Path
import figstyle as FS

FIG = Path(__file__).resolve().parent.parent          # figures/  (outputs)
FS.apply(**{"font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"]})

BLUE, DECK, STEEL, STUD, LOSS, FLANGE, GREY = "#2F6FE4", "#E4ECFB", "#E1E1E1", "#F2541B", "#FBE3D6", "#333333", "#8C8C8C"
X0, W, N = 0.75, 10.0, 40              # drawing units (cm): girder start, length, number of stud rows
EXT = (-0.15, 11.05, -7.72, 0.08)      # x0, x1, y0, y1 of the drawing
WIDTH_IN = FS.FIG_W
S = WIDTH_IN * 2.54 / (EXT[1] - EXT[0])   # scale: cm of print per drawing unit
lw = lambda pt: pt * S                    # line widths and fonts scale with the drawing
FS_TXT, FS_LAB = 7.6 * S, 8.6 * S


def lost(pattern, i):
    u = (i + 0.5) / N
    return {1: abs(u - 0.5) < 0.125, 2: i % 4 == 1, 3: u < 0.125 or u > 0.875, 4: u < 0.25}[pattern]


def support(ax, x, y, roller):
    h = 0.18 if roller else 0.25
    ax.add_patch(Polygon([(x, y), (x - 0.17, y - h), (x + 0.17, y - h)], closed=True, fc="white", ec="black", lw=lw(0.55), zorder=4))
    yg = y - (0.27 if roller else 0.25)
    if roller:
        for dx in (-0.08, 0.08):
            ax.add_patch(Circle((x + dx, y - 0.22), 0.045, fc="white", ec="black", lw=lw(0.55), zorder=4))
    ax.plot([x - 0.28, x + 0.28], [yg, yg], color="black", lw=lw(0.55))
    for hx in np.arange(-0.24, 0.29, 0.10):
        ax.plot([x + hx, x + hx - 0.08], [yg, yg - 0.09], color="black", lw=lw(0.3))


def stud(ax, x, ytop, ybot):
    ax.plot([x, x], [ybot, ytop], color=STUD, lw=lw(1.0), solid_capstyle="butt", zorder=3)
    ax.plot([x - 0.055, x + 0.055], [ytop, ytop], color=STUD, lw=lw(1.6), solid_capstyle="round", zorder=3)


def cross(ax, x, y):
    ax.plot([x - 0.065, x + 0.065], [y + 0.06, y - 0.06], color=GREY, lw=lw(0.7), zorder=3)
    ax.plot([x - 0.065, x + 0.065], [y - 0.06, y + 0.06], color=GREY, lw=lw(0.7), zorder=3)


def girder(ax, y, pattern, label):
    ax.add_patch(Rectangle((X0, y - 0.7), W, 0.7, fc=DECK, ec="none", zorder=1))
    zones = {1: [(0.375, 0.625)], 2: [], 3: [(0, 0.125), (0.875, 1)], 4: [(0, 0.25)]}[pattern]
    for a, b in zones:
        ax.add_patch(Rectangle((X0 + a * W, y - 0.7), (b - a) * W, 0.52, fc=LOSS, ec="none", zorder=1.5))
    ax.add_patch(Rectangle((X0, y - 0.7), W, 0.7, fc="none", ec=BLUE, lw=lw(0.9), zorder=2))
    ax.add_patch(Rectangle((X0, y - 1.12), W, 0.42, fc=STEEL, ec="none", zorder=1))
    ax.add_patch(Rectangle((X0, y - 0.77), W, 0.07, fc=FLANGE, ec="none", zorder=2))
    ax.add_patch(Rectangle((X0, y - 1.12), W, 0.07, fc=FLANGE, ec="none", zorder=2))
    for i in range(N):
        x = X0 + (i + 0.5) / N * W
        cross(ax, x, y - 0.46) if lost(pattern, i) else stud(ax, x, y - 0.33, y - 0.7)
    support(ax, X0, y - 1.12, roller=False)
    support(ax, X0 + W, y - 1.12, roller=True)
    ax.text(0.0, y - 0.62, label, fontsize=FS_LAB, fontweight="bold", ha="left", va="center")


def legend(ax, y):
    ax.add_patch(FancyBboxPatch((X0, y - 0.58), W, 0.58, boxstyle="round,pad=0,rounding_size=0.07",
                                fc="white", ec="#A6A6A6", lw=lw(0.5)))
    yc = y - 0.29
    ax.add_patch(Rectangle((X0 + 0.2, yc - 0.09), 0.4, 0.18, fc=DECK, ec=BLUE, lw=lw(0.9)))
    ax.text(X0 + 0.67, yc, "deck", fontsize=FS_TXT, va="center")
    ax.add_patch(Rectangle((X0 + 1.6, yc - 0.09), 0.4, 0.18, fc=STEEL, ec="none"))
    ax.add_patch(Rectangle((X0 + 1.6, yc + 0.05), 0.4, 0.04, fc=FLANGE, ec="none"))
    ax.add_patch(Rectangle((X0 + 1.6, yc - 0.09), 0.4, 0.04, fc=FLANGE, ec="none"))
    ax.text(X0 + 2.07, yc, "steel girder", fontsize=FS_TXT, va="center")
    stud(ax, X0 + 3.75, yc + 0.11, yc - 0.11)
    ax.text(X0 + 3.88, yc, "stud in place", fontsize=FS_TXT, va="center")
    cross(ax, X0 + 5.815, yc)
    ax.text(X0 + 5.98, yc, "lost stud", fontsize=FS_TXT, va="center")
    ax.add_patch(Rectangle((X0 + 7.55, yc - 0.09), 0.4, 0.18, fc=LOSS, ec="none"))
    ax.text(X0 + 8.02, yc, "lost zone", fontsize=FS_TXT, va="center")


fig = plt.figure(figsize=(WIDTH_IN, WIDTH_IN * (EXT[3] - EXT[2]) / (EXT[1] - EXT[0])))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(EXT[0], EXT[1]); ax.set_ylim(EXT[2], EXT[3]); ax.set_aspect("equal"); ax.axis("off")
for k, (y, lab) in enumerate(zip((0, -1.75, -3.5, -5.25), ("(a)", "(b)", "(c)", "(d)"))):
    girder(ax, y, k + 1, lab)
legend(ax, -7.0)
FS.save(fig, FIG / "Fig1_loss_patterns.png")
print("Fig1_loss_patterns written")
