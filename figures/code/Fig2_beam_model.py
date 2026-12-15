"""Fig. 2 - Beam-level model of a composite girder with lost connectors (Section 2.1).

(a) Elevation of G0 (vertical scale exaggerated): simply supported girder under a midspan point load,
    studs along the interface, and a lost zone of length fL at one support.
(b) Cross-section of G0 to scale; both fiber sections are defined about the interface (y = 0).
(c) Idealisation near the support: deck and steel chains (drawn apart), a tie of vertical
    displacement and rotation at every node pair, and a connector spring only where
    connectors remain, scaled by the connector factor c_i.
(d) Kinematics of one node pair: common vertical displacement v and rotation theta,
    independent axial displacements u_d and u_s; slip s = u_d - u_s.

Run: python Fig2_beam_model.py   (output: figures/Fig2_beam_model.png and .pdf)
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, FancyArrowPatch, Arc

FIG = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(FIG.parent / "model"))
import beam_model as bm

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 9.5,
                     "savefig.dpi": 600, "savefig.bbox": "tight", "pdf.fonttype": 42})
K = "black"; GREY = "0.55"; LIGHT = "0.86"; LW = 0.75
rng = np.random.default_rng(3)


def arr(ax, p0, p1, lw=0.7, ms=6, style="-|>", color=K):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, lw=lw, color=color,
                                 shrinkA=0, shrinkB=0))


def dim(ax, p0, p1, text, off=(0, 0), ha="center", va="center", fs=9):
    arr(ax, p0, p1, lw=0.5, ms=5, style="<|-|>")
    ax.text((p0[0] + p1[0]) / 2 + off[0], (p0[1] + p1[1]) / 2 + off[1], text, ha=ha, va=va, fontsize=fs)


def concrete(ax, x0, y0, w, h, n):
    """Rectangle with a stipple of aggregate, as concrete is drawn in sections."""
    ax.add_patch(Rectangle((x0, y0), w, h, fc="white", ec=K, lw=LW, zorder=2))
    px = x0 + w * rng.random(n); py = y0 + h * (0.06 + 0.88 * rng.random(n))
    ax.scatter(px, py, s=rng.uniform(0.15, 1.2, n), color="0.45", lw=0, zorder=3)
    for _ in range(n // 6):
        cx, cy = x0 + w * rng.random(), y0 + h * (0.15 + 0.7 * rng.random())
        r = h * rng.uniform(0.04, 0.09)
        t = np.linspace(0, 2 * np.pi, 7)[:-1] + rng.random()
        ax.add_patch(Polygon(np.c_[cx + r * np.cos(t) * rng.uniform(0.7, 1.3, 6), cy + r * 0.8 * np.sin(t)],
                             fc="none", ec="0.55", lw=0.3, zorder=3))


def pin(ax, x, y, s, roller=False):
    ax.add_patch(Polygon([(x, y), (x - s, y - 1.6 * s), (x + s, y - 1.6 * s)], fc="white", ec=K, lw=LW, zorder=4))
    yb = y - 1.6 * s
    if roller:
        for dx in (-0.55 * s, 0.55 * s):
            ax.add_patch(plt.Circle((x + dx, yb - 0.35 * s), 0.3 * s, fc="white", ec=K, lw=LW, zorder=4))
        yb -= 0.7 * s
    ax.plot([x - 1.5 * s, x + 1.5 * s], [yb, yb], color=K, lw=LW)
    for k in range(6):
        xx = x - 1.4 * s + 0.55 * s * k
        ax.plot([xx, xx - 0.4 * s], [yb, yb - 0.5 * s], color=K, lw=0.4)


def spring(ax, x, y0, y1, amp, n=4, lw=LW, color=K, ls="-"):
    L = y1 - y0
    yy = np.r_[y0, y0 + 0.2 * L, np.linspace(y0 + 0.2 * L, y1 - 0.2 * L, 4 * n + 1)[1:], y1]
    xx = np.r_[x, x, x + amp * np.tile([1, 0, -1, 0], n), x]
    ax.plot(xx[:len(yy)], yy, color=color, lw=lw, ls=ls, zorder=3)


g = bm.G0
fig = plt.figure(figsize=(7.2, 5.7))
axA = fig.add_axes([0.02, 0.64, 0.96, 0.35])
axB = fig.add_axes([0.00, 0.00, 0.27, 0.62])
axC = fig.add_axes([0.29, 0.00, 0.44, 0.62])
axD = fig.add_axes([0.75, 0.00, 0.25, 0.62])
for a in (axA, axB, axC, axD):
    a.set_axis_off()

# ------------------------------------------------------------------ (a) elevation
ax = axA
Ld, hd, hs = 100.0, 3.0, 9.0                           # drawing units: span, deck and steel depth (exaggerated)
f = 0.25
concrete(ax, 0, 0, Ld, hd, 700)
ax.add_patch(Rectangle((0, -hs), Ld, hs, fc=LIGHT, ec=K, lw=LW, zorder=2))
for yy in (-0.5, -hs + 0.5):                           # flanges
    ax.plot([0, Ld], [yy, yy], color=K, lw=0.5, zorder=3)
xs_stud = np.linspace(1.0, Ld - 1.0, 49)
for x in xs_stud:
    lost = x < f * Ld
    c = GREY if lost else K
    ls = (0, (1.5, 1.2)) if lost else "-"
    ax.plot([x, x], [0, 1.3], color=c, lw=0.8, ls=ls, zorder=4)
    ax.plot([x - 0.45, x + 0.45], [1.3, 1.3], color=c, lw=0.8, ls=ls, zorder=4)
ax.add_patch(Rectangle((0, -0.25), f * Ld, 1.85, fc="none", ec=K, lw=0.5, ls=(0, (3, 2)), zorder=5))
pin(ax, 0, -hs, 1.1); pin(ax, Ld, -hs, 1.1, roller=True)
arr(ax, (Ld / 2, hd + 5.0), (Ld / 2, hd + 0.3), lw=0.9, ms=8)   # midspan point load
ax.text(Ld / 2 + 0.8, hd + 4.2, "$P$", ha="left", va="center")
dim(ax, (0, -hs - 7.0), (Ld, -hs - 7.0), "$L$", off=(0, -1.2))
dim(ax, (0, -hs - 3.2), (f * Ld, -hs - 3.2), "", off=(0, 0))
ax.text(f * Ld / 2, -hs - 3.6, "lost zone, $fL$", ha="center", va="top", fontsize=9)
ax.text(Ld + 1.5, hd / 2, "deck", va="center", fontsize=9)
ax.text(Ld + 1.5, -hs / 2, "steel girder", va="center", fontsize=9)
ax.annotate("stud rows", xy=(xs_stud[-3], 1.3), xytext=(Ld + 1.5, hd + 3.0), fontsize=9, va="center",
            arrowprops=dict(arrowstyle="-", lw=0.5))
ax.set_xlim(-4, Ld + 13); ax.set_ylim(-hs - 10, hd + 6)
ax.text(-4, hd + 6, "(a)", fontweight="bold", fontsize=10, va="top", family="sans-serif")

# ------------------------------------------------------------------ (b) cross-section to scale
ax = axB; ax.set_aspect("equal")
b, ts, ds, bf, tf, tw = g["beff"], g["ts"], g["ds"], g["bf"], g["tf"], g["tw"]
hb = 20.0
concrete(ax, -hb, 0, 2 * hb, ts, 260)
for xb in (-hb, hb):
    ax.add_patch(Rectangle((xb - 0.6, -0.5), 1.2, ts + 1, fc="white", ec="none", zorder=4))
    ax.plot([xb, xb + 0.9, xb - 0.9, xb], [ts + 0.8, ts * 0.6, ts * 0.4, -0.8], color=K, lw=0.6, zorder=5)
steel = [(-bf / 2, 0), (bf / 2, 0), (bf / 2, -tf), (tw / 2, -tf), (tw / 2, -ds + tf), (bf / 2, -ds + tf), (bf / 2, -ds),
         (-bf / 2, -ds), (-bf / 2, -ds + tf), (-tw / 2, -ds + tf), (-tw / 2, -tf), (-bf / 2, -tf)]
ax.add_patch(Polygon(steel, closed=True, fc=LIGHT, ec=K, lw=LW, zorder=2))
for xx in (-3, 3):                                    # two studs per row
    ax.plot([xx, xx], [0, 4.5], color=K, lw=1.0, zorder=5); ax.plot([xx - 0.9, xx + 0.9], [4.5, 4.5], color=K, lw=1.4, zorder=5)
ax.plot([-hb - 3, hb + 3], [0, 0], color=K, lw=0.7, ls=(0, (8, 2, 1.5, 2)), zorder=6)
ax.text(hb + 3.5, 0, "$y=0$", va="center", fontsize=9)
arr(ax, (-hb - 3, -1), (-hb - 3, 7), lw=0.5, ms=5); ax.text(-hb - 3, 7.5, "$y$", ha="center", va="bottom", fontsize=9)
dim(ax, (-hb, ts + 3), (hb, ts + 3), "$b_{\\mathrm{eff}}=96$ in", off=(0, 2.6), fs=8.5)
dim(ax, (hb + 2.5, 0.0), (hb + 2.5, ts), "", fs=8.5)
ax.text(hb + 3.5, ts / 2 + 1.5, "$t_s=8$ in", va="bottom", fontsize=8.5)
dim(ax, (bf / 2 + 3, 0), (bf / 2 + 3, -ds), "$d_s=36$ in", off=(1.2, 0), ha="left", fs=8.5)
dim(ax, (-bf / 2, -ds - 3), (bf / 2, -ds - 3), "$b_f=12$ in", off=(0, -2.3), fs=8.5)
ax.text(-tw / 2 - 1.5, -ds / 2, "$t_w=0.6$ in", ha="right", va="center", fontsize=8.5, rotation=90)
ax.set_xlim(-hb - 6, hb + 13); ax.set_ylim(-ds - 9, ts + 12)
ax.text(-hb - 6, ts + 12, "(b)", fontweight="bold", fontsize=10, va="top", family="sans-serif")

# ------------------------------------------------------------------ (c) idealisation near the support
ax = axC
yd, ys, dxn = 3.0, 0.0, 1.0
xn = np.arange(7) * dxn
cfac = [0, 0, 0, 0.45, 1, 1, 1]
ax.plot([xn[0], xn[-1] + 0.6], [yd, yd], color=K, lw=1.6, solid_capstyle="butt")
ax.plot([xn[0], xn[-1] + 0.6], [ys, ys], color=K, lw=1.6, solid_capstyle="butt")
for x, c in zip(xn, cfac):
    ax.plot([x, x], [ys, yd], color=GREY, lw=0.5, ls=(0, (4, 2)), zorder=2)       # tie (v, theta)
    if c > 0:
        spring(ax, x + 0.28, ys, yd, 0.12, lw=LW if c == 1 else 0.6, ls="-" if c == 1 else (0, (2, 1)))
        ax.plot([x, x + 0.28], [yd, yd], color=K, lw=0.6); ax.plot([x, x + 0.28], [ys, ys], color=K, lw=0.6)
    ax.add_patch(plt.Circle((x, yd), 0.09, fc="white", ec=K, lw=0.8, zorder=5))
    ax.add_patch(plt.Circle((x, ys), 0.09, fc=K, ec=K, lw=0.8, zorder=5))
pin(ax, xn[0], ys - 0.1, 0.22)
ax.plot([xn[0] - 0.12, xn[0] + 0.12], [yd + 0.18, yd + 0.18], color=K, lw=0.8)       # vertical restraint of deck node
ax.plot([xn[0], xn[0]], [yd + 0.09, yd + 0.18], color=K, lw=0.8)
ax.text(xn[0] - 0.25, yd, "deck", ha="right", va="center", fontsize=9)
ax.text(xn[0] - 0.25, ys, "steel", ha="right", va="center", fontsize=9)
ax.annotate("", xy=(xn[0], yd + 0.85), xytext=(xn[3], yd + 0.85), arrowprops=dict(arrowstyle="<->", lw=0.5))
ax.text(xn[1.5 if False else 1] + 0.5, yd + 0.95, "lost zone", ha="center", va="bottom", fontsize=9)
ax.text(xn[1], -1.0, "$c_i=0$", ha="center", va="top", fontsize=9)
ax.text(xn[3] + 0.28, -1.0, "$0<c_i<1$", ha="center", va="top", fontsize=9)
ax.text(xn[5] + 0.28, -1.0, "$c_i=1$", ha="center", va="top", fontsize=9)
ax.text(xn[0], -1.6, "support: half row", ha="left", va="top", fontsize=8.5, color="0.3")
# legend of the two links
ly = -2.55
ax.plot([0.0, 0.0], [ly - 0.35, ly + 0.35], color=GREY, lw=0.5, ls=(0, (4, 2)))
ax.text(0.25, ly, "tie: $v_d=v_s$, $\\theta_d=\\theta_s$", va="center", fontsize=8.5)
spring(ax, 3.55, ly - 0.35, ly + 0.35, 0.08, n=3)
ax.text(3.8, ly, "spring: $k_i=c_i m_i K$", va="center", fontsize=8.5)
ax.text(3.8, ly - 0.55, "$F_i\\leq c_i m_i Q_n$; $F_i=0$ for $|s|\\geq s_u$", va="center", fontsize=8.5)
ax.set_xlim(-1.2, xn[-1] + 1.0); ax.set_ylim(-3.6, yd + 1.9); ax.set_aspect("equal")
ax.text(-1.2, yd + 1.9, "(c)", fontweight="bold", fontsize=10, va="top", family="sans-serif")

# ------------------------------------------------------------------ (d) kinematics of a node pair
ax = axD; ax.set_aspect("equal")
hdk, hst = 1.0, 3.2                                    # deck and steel heights in the sketch
th = np.deg2rad(14); ud, us = 0.75, 0.25
def section(x0, y0, h_up, h_dn, theta, dxs, color, ls):
    # a plane section through (x0 + dxs, y0) rotated by theta
    p_top = (x0 + dxs - h_up * np.sin(theta), y0 + h_up * np.cos(theta))
    p_bot = (x0 + dxs + h_dn * np.sin(theta), y0 - h_dn * np.cos(theta))
    ax.plot([p_top[0], p_bot[0]], [p_top[1], p_bot[1]], color=color, lw=1.2, ls=ls)
    return p_top, p_bot
x0, y0 = 0.0, 0.0
ax.plot([x0, x0], [y0 - hst, y0 + hdk], color=GREY, lw=0.7, ls=(0, (3, 2)))           # undeformed
ax.plot([x0 - 0.9, x0 + 2.2], [y0, y0], color=K, lw=0.4, ls=(0, (8, 2, 1.5, 2)))       # interface
section(x0, y0 - 0.0, hdk, 0.0, th, ud, K, "-")                                         # deck section
section(x0, y0 - 0.0, 0.0, hst, th, us, K, "-")                                         # steel section
ax.plot([x0 + ud], [y0], marker="o", ms=3.5, mfc="white", mec=K, mew=0.8, zorder=5)
ax.plot([x0 + us], [y0], marker="o", ms=3.5, mfc=K, mec=K, zorder=5)
arr(ax, (x0, y0 + hdk + 0.45), (x0 + ud, y0 + hdk + 0.45), lw=0.5, ms=5)
ax.text(x0 + ud / 2, y0 + hdk + 0.6, "$u_d$", ha="center", va="bottom", fontsize=9)
arr(ax, (x0, y0 - hst - 0.45), (x0 + us, y0 - hst - 0.45), lw=0.5, ms=4)
ax.text(x0 + us / 2, y0 - hst - 0.6, "$u_s$", ha="center", va="top", fontsize=9)
ax.annotate("", xy=(x0 + ud, y0 + 0.25), xytext=(x0 + us, y0 + 0.25), arrowprops=dict(arrowstyle="<->", lw=0.5))
ax.text(x0 + ud + 0.15, y0 + 0.30, "$s=u_d-u_s$", ha="left", va="bottom", fontsize=9)
ax.add_patch(Arc((x0 + us, y0), 3.4, 3.4, theta1=-90, theta2=-90 + np.rad2deg(th), lw=0.5))
ax.text(x0 + us + 0.55, y0 - 1.55, "$\\theta$", fontsize=9.5)
ax.text(x0 + 1.25, y0 - 1.1, "both sections\nrotate by $\\theta$", fontsize=8.5, va="top")
ax.text(x0 - 0.15, y0 + 0.6, "deck", ha="right", fontsize=8.5)
ax.text(x0 - 0.15, y0 - 1.0, "steel", ha="right", fontsize=8.5)
ax.set_xlim(-1.6, 3.0); ax.set_ylim(-5.0, 3.4)
ax.text(-1.6, 3.4, "(d)", fontweight="bold", fontsize=10, va="top", family="sans-serif")

fig.savefig(FIG / "Fig2_beam_model.png"); fig.savefig(FIG / "Fig2_beam_model.pdf")
print("saved")
