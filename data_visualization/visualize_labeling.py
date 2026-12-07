"""
Visualization of the data labeling scheme:
  - Flare events mark positive windows (24 h before each flare)
  - All other timestamps are negative
  - Each timestamp has a sequence of AR cutouts
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.patheffects as pe
import numpy as np

FIG_W, FIG_H = 16, 10.5
C_BG      = "#F8F9FA"
C_POS     = "#E74C3C"   # positive window
C_NEG     = "#3498DB"   # negative
C_FLARE   = "#E67E22"   # flare event marker
C_AR      = "#8E44AD"   # AR cutout
C_TIMELINE= "#2C3E50"
C_AXIS    = "#555555"

fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
ax.set_xlim(0, FIG_W)
ax.set_ylim(0, FIG_H)
ax.axis("off")
fig.patch.set_facecolor(C_BG)
ax.set_facecolor(C_BG)

# ── Title ──────────────────────────────────────────────────────────────────────
ax.text(FIG_W / 2, FIG_H - 0.35,
        "Data Labeling: Binary 24 h Flare Forecasting",
        ha="center", va="top", fontsize=19, fontweight="bold", color="#2C3E50")

# ══════════════════════════════════════════════════════════════════════════════
# TIMELINE
# ══════════════════════════════════════════════════════════════════════════════
TL_Y   = 7.2       # y-position of the timeline axis
TL_X0  = 1.2       # left
TL_X1  = 14.8      # right
TL_H   = 0.38      # height of timestamp bars
TICK_H = 0.22

# Flare positions (in data x-coords)
flare_xs = [5.8, 10.5]

# 24-h window width in plot coords (proportion of timeline)
WINDOW_W = 2.3   # represents 24 h

# Draw timeline base
ax.annotate("", xy=(TL_X1 + 0.3, TL_Y), xytext=(TL_X0 - 0.1, TL_Y),
            arrowprops=dict(arrowstyle="-|>", color=C_TIMELINE, lw=2.0))
ax.text(TL_X1 + 0.5, TL_Y, "time", va="center", fontsize=13,
        color=C_TIMELINE, fontweight="bold")

# ── Shade positive windows (24 h BEFORE each flare) ──────────────────────────
for fx in flare_xs:
    win_x0 = fx - WINDOW_W
    win_w  = WINDOW_W
    rect = FancyBboxPatch(
        (win_x0, TL_Y - 0.9), win_w, 1.8,
        boxstyle="square,pad=0",
        facecolor=C_POS, alpha=0.18, edgecolor="none", zorder=1,
    )
    ax.add_patch(rect)
    # top brace label
    ax.annotate("", xy=(fx - 0.05, TL_Y + 1.15),
                xytext=(win_x0 + 0.05, TL_Y + 1.15),
                arrowprops=dict(arrowstyle="<->", color=C_POS, lw=1.5))
    ax.text((fx + win_x0) / 2, TL_Y + 1.38,
            "24 h  →  label = 1",
            ha="center", va="bottom", fontsize=11,
            color=C_POS, fontweight="bold")

# ── Timestamp ticks ───────────────────────────────────────────────────────────
# Sample timestamps spread across the timeline
ts_xs = np.linspace(TL_X0 + 0.3, TL_X1 - 0.3, 28)

def in_positive_window(x):
    return any((fx - WINDOW_W) <= x < fx for fx in flare_xs)

for tx in ts_xs:
    color = C_POS if in_positive_window(tx) else C_NEG
    ax.plot([tx, tx], [TL_Y - TICK_H, TL_Y + TICK_H],
            color=color, lw=2.0, zorder=3, solid_capstyle="round")

# ── Flare event markers ────────────────────────────────────────────────────────
for fx in flare_xs:
    # vertical dashed line
    ax.plot([fx, fx], [TL_Y - 1.6, TL_Y + 1.6],
            color=C_FLARE, lw=1.8, ls="--", zorder=2)
    # star symbol
    ax.plot(fx, TL_Y, marker="*", ms=18, color=C_FLARE,
            zorder=5, markeredgecolor="white", markeredgewidth=0.8)
    ax.text(fx, TL_Y - 1.85, "FLARE/CME/CME w/Bz\n",
            ha="center", va="top", fontsize=11,
            color=C_FLARE, fontweight="bold")

# ── Negative label annotation ──────────────────────────────────────────────────
# point to a negative stretch
neg_x = 8.0
ax.text(neg_x, TL_Y + 0.72, "label = 0",
        ha="center", va="bottom", fontsize=11,
        color=C_NEG, fontweight="bold")
ax.annotate("", xy=(neg_x, TL_Y + 0.22), xytext=(neg_x, TL_Y + 0.65),
            arrowprops=dict(arrowstyle="-|>", color=C_NEG, lw=1.3))

# ══════════════════════════════════════════════════════════════════════════════
# AR CUTOUT SEQUENCES  — show for one positive and one negative timestamp
# ══════════════════════════════════════════════════════════════════════════════
def draw_ar_sequence(ax, anchor_x, anchor_y, label, n_ars=4,
                     ts_color=C_NEG, is_positive=False):
    """Draw a timestamp box with N AR cutout thumbnails below it."""
    ts_w, ts_h = 3.4, 0.52
    rect = FancyBboxPatch(
        (anchor_x - ts_w / 2, anchor_y - ts_h / 2), ts_w, ts_h,
        boxstyle="round,pad=0.05,rounding_size=0.12",
        facecolor=ts_color, alpha=0.85, edgecolor="white", lw=1.2, zorder=4,
    )
    ax.add_patch(rect)
    ax.text(anchor_x, anchor_y, label,
            ha="center", va="center", fontsize=11,
            fontweight="bold", color="white", zorder=5)

    # AR cutout boxes
    ar_w, ar_h = 0.58, 0.58
    spacing    = 0.78
    total_w    = (n_ars - 1) * spacing
    for i in range(n_ars):
        cx = anchor_x - total_w / 2 + i * spacing
        cy = anchor_y - 1.05
        rect2 = FancyBboxPatch(
            (cx - ar_w / 2, cy - ar_h / 2), ar_w, ar_h,
            boxstyle="round,pad=0.04,rounding_size=0.08",
            facecolor=C_AR, alpha=0.80, edgecolor="white", lw=1.0, zorder=4,
        )
        ax.add_patch(rect2)
        ax.text(cx, cy, f"AR\n{i+1}",
                ha="center", va="center", fontsize=9,
                color="white", fontweight="bold", zorder=5)
        ax.plot([anchor_x, cx], [anchor_y - ts_h / 2, cy + ar_h / 2],
                color="#AAAAAA", lw=0.8, zorder=3)

    # label badge
    badge_color = C_POS if is_positive else C_NEG
    y_val = "1" if is_positive else "0"
    ax.text(anchor_x + ts_w / 2 + 0.28, anchor_y,
            f"y = {y_val}",
            ha="left", va="center", fontsize=12, fontweight="bold",
            color=badge_color,
            bbox=dict(boxstyle="round,pad=0.25", facecolor=badge_color,
                      edgecolor="none", alpha=0.15))


# Positive example: just before first flare
POS_X = 4.5
POS_Y = 4.2
draw_ar_sequence(ax, POS_X, POS_Y,
                 "t = 2012-03-07  06:00 UT",
                 n_ars=5, ts_color=C_POS, is_positive=True)

# Arrow from timeline tick to positive example
tick_x = flare_xs[0] - 0.9
ax.annotate("", xy=(POS_X + 0.2, POS_Y + 0.3),
            xytext=(tick_x, TL_Y - TICK_H - 0.05),
            arrowprops=dict(arrowstyle="-|>", color=C_POS, lw=1.3,
                            connectionstyle="arc3,rad=0.3"))

# Negative example — point to a tick clearly outside both positive windows
NEG_X = 11.8
NEG_Y = 4.2
draw_ar_sequence(ax, NEG_X, NEG_Y,
                 "t = 2012-03-10  08:00 UT",
                 n_ars=4, ts_color=C_NEG, is_positive=False)

tick_x2 = 12.6   # after second flare at 10.5, outside any positive window
ax.annotate("", xy=(NEG_X + 0.3, NEG_Y + 0.3),
            xytext=(tick_x2, TL_Y - TICK_H - 0.05),
            arrowprops=dict(arrowstyle="-|>", color=C_NEG, lw=1.3,
                            connectionstyle="arc3,rad=-0.25"))

# ── AR cutout label ────────────────────────────────────────────────────────────
for cx in [POS_X, NEG_X]:
    ax.text(cx, 2.65, "sequence of AR image cutouts  (SHARP / AARP HDF5)",
            ha="center", va="top", fontsize=10, color=C_AR, style="italic")

# ══════════════════════════════════════════════════════════════════════════════
# LEGEND
# ══════════════════════════════════════════════════════════════════════════════
legend_specs = [
    (C_POS,   "Positive timestamp  (within 24 h before flare)"),
    (C_NEG,   "Negative timestamp"),
    (C_FLARE, "Flare/CME event"),
    (C_AR,    "Active Region cutout"),
]
lx0, ly = 0.3, 1.0
for i, (c, t) in enumerate(legend_specs):
    px = lx0 + i * 3.9
    rect = FancyBboxPatch((px - 0.18, ly - 0.16), 0.36, 0.32,
                          boxstyle="round,pad=0.03,rounding_size=0.08",
                          facecolor=c, edgecolor="none", alpha=0.85, zorder=3)
    ax.add_patch(rect)
    ax.text(px + 0.28, ly, t, va="center", fontsize=11, color="#2C3E50")

plt.tight_layout(pad=0.2)
out = "data_visualization/labeling_scheme.png"
plt.savefig(out, dpi=200, bbox_inches="tight", facecolor=C_BG)
print(f"Saved → {out}")
plt.show()
