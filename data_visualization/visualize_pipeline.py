"""
Pipeline visualization for the solar flare binary forecasting system.
Creates a figure showing both Phase 1 (Per-AR) and Phase 2 (MIL) pipelines.
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.patheffects as pe
import numpy as np

# ── Color palette ──────────────────────────────────────────────────────────────
C_DATA   = "#4A90D9"   # blue  – data / dataset boxes
C_MODEL  = "#E67E22"   # orange – model / architecture boxes
C_LABEL  = "#27AE60"   # green  – label / output boxes
C_MIL    = "#8E44AD"   # purple – MIL-specific boxes
C_SHARED = "#C0392B"   # red    – shared components
C_BG     = "#F8F9FA"
C_ARROW  = "#555555"
C_ARROW2 = "#888888"

FIG_W, FIG_H = 18, 14

def box(ax, x, y, w, h, label, sublabel=None, color=C_DATA,
        fontsize=9, alpha=0.92, radius=0.3, text_color="white"):
    rect = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle=f"round,pad=0.05,rounding_size={radius}",
        linewidth=1.2, edgecolor="white",
        facecolor=color, alpha=alpha, zorder=3,
    )
    ax.add_patch(rect)
    if sublabel:
        ax.text(x, y + h * 0.12, label,
                ha="center", va="center", fontsize=fontsize,
                fontweight="bold", color=text_color, zorder=4)
        ax.text(x, y - h * 0.22, sublabel,
                ha="center", va="center", fontsize=fontsize - 1.5,
                color=text_color, alpha=0.88, zorder=4, style="italic")
    else:
        ax.text(x, y, label,
                ha="center", va="center", fontsize=fontsize,
                fontweight="bold", color=text_color, zorder=4)


def arrow(ax, x0, y0, x1, y1, color=C_ARROW, lw=1.5, style="->", curve=0.0):
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(
            arrowstyle=style,
            color=color, lw=lw,
            connectionstyle=f"arc3,rad={curve}",
        ),
        zorder=5,
    )


def label_tag(ax, x, y, text, color=C_LABEL):
    ax.text(x, y, text,
            ha="center", va="center", fontsize=7.5, color="white",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor=color,
                      edgecolor="none", alpha=0.9),
            zorder=6)


fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
ax.set_xlim(0, FIG_W)
ax.set_ylim(0, FIG_H)
ax.set_aspect("equal")
ax.axis("off")
fig.patch.set_facecolor(C_BG)
ax.set_facecolor(C_BG)

# ── Title ──────────────────────────────────────────────────────────────────────
ax.text(FIG_W / 2, FIG_H - 0.4,
        "Solar Flare Binary Forecasting Pipeline  (M/X flare within 24 h?)",
        ha="center", va="top", fontsize=14, fontweight="bold", color="#2C3E50")

# ══════════════════════════════════════════════════════════════════════════════
# Section headers
# ══════════════════════════════════════════════════════════════════════════════
def section_header(ax, x, y, w, text, color):
    rect = FancyBboxPatch((x - w/2, y - 0.18), w, 0.38,
                          boxstyle="round,pad=0.05,rounding_size=0.12",
                          linewidth=0, facecolor=color, alpha=0.18, zorder=1)
    ax.add_patch(rect)
    ax.text(x, y, text, ha="center", va="center", fontsize=10,
            fontweight="bold", color=color, zorder=2)

section_header(ax, 9, FIG_H - 1.1, 16.5, "▶  DATA PREPARATION  (shared)", "#555555")
section_header(ax, 4.2, 7.35, 7.2,
               "▶  PHASE 1 — Per-AR Pipeline", C_DATA)
section_header(ax, 13.8, 7.35, 7.2,
               "▶  PHASE 2 — MIL Disk-Level Pipeline", C_MIL)

# ══════════════════════════════════════════════════════════════════════════════
# DATA PREP ROW  (y ~ 12.3)
# ══════════════════════════════════════════════════════════════════════════════
Y_DATA = 12.3

# Sun / SDO
box(ax,  1.4, Y_DATA, 2.2, 0.85,
    "SDO / HMI + AIA",
    sublabel="7-channel FITS images",
    color="#2C3E50", fontsize=8.5)

arrow(ax, 2.5, Y_DATA, 3.35, Y_DATA)

# SHARP cutouts
box(ax,  4.0, Y_DATA, 2.4, 0.85,
    "AARP HDF5 cutouts",
    sublabel="per-HARP  (SHARP regions)",
    color=C_DATA, fontsize=8.5)

arrow(ax, 5.2, Y_DATA, 6.15, Y_DATA)

# Flare catalogs
box(ax,  7.15, Y_DATA, 2.3, 0.85,
    "Flare Catalogs",
    sublabel="SWAN · Flare_DB  (M/X only)",
    color="#16A085", fontsize=8.5)

arrow(ax, 8.3, Y_DATA, 9.25, Y_DATA)

# Label creation
box(ax, 10.35, Y_DATA, 2.4, 0.85,
    "Label Builder",
    sublabel="binary search  [t, t+24h]",
    color=C_LABEL, fontsize=8.5)
label_tag(ax, 10.35, Y_DATA - 0.64, "y = 1 if flare in next 24 h, else 0")

arrow(ax, 11.55, Y_DATA, 12.5, Y_DATA)

# Index CSVs
box(ax, 13.65, Y_DATA, 2.4, 0.85,
    "Index CSVs",
    sublabel="harp_id · timestamp · label · path",
    color=C_DATA, fontsize=8.5)

# ── arrows from index CSVs split downward ─────────────────────────────────────
# to Phase 1 dataset (left-down)
arrow(ax, 13.65, Y_DATA - 0.43, 4.2, 9.95 + 0.43, color=C_DATA, lw=1.3, curve=-0.25)
# to Phase 2 aggregation (right-down)
arrow(ax, 14.5, Y_DATA - 0.43, 15.3, 9.95 + 0.43, color=C_MIL, lw=1.3, curve=0.1)

# ══════════════════════════════════════════════════════════════════════════════
# ── DIVIDER ───────────────────────────────────────────────────────────────────
ax.axhline(8.65, color="#CCCCCC", lw=1.0, ls="--", zorder=1)
ax.axvline(9.0,  ymin=0.03, ymax=0.62, color="#CCCCCC", lw=1.0, ls="--", zorder=1)

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 1  (x-center ~ 4.2)
# ══════════════════════════════════════════════════════════════════════════════
X1 = 4.2
Y_START = 9.95

# Dataset
box(ax, X1, Y_START, 5.5, 0.85,
    "FlareARDataset",
    sublabel="index CSV  ·  augment positives  ·  undersample negatives",
    color=C_DATA)
arrow(ax, X1, Y_START - 0.43, X1, Y_START - 1.17)

# Augmentation note
label_tag(ax, X1 + 2.0, Y_START - 0.75,
          "rot 90°/180°/270° · flip · blur · noise", color="#2980B9")

Y_PREPROC = 8.45
box(ax, X1, Y_PREPROC, 5.5, 0.78,
    "Preprocessing",
    sublabel="bilinear resize → 224×224  ·  channel normalisation",
    color="#2980B9")
arrow(ax, X1, Y_PREPROC - 0.39, X1, Y_PREPROC - 1.02)

# Encoder
Y_ENC1 = 7.1
box(ax, X1, Y_ENC1, 5.5, 0.85,
    "ARResNetEncoder  (ResNet-18)",
    sublabel="adapt 1st conv → N channels  ·  remove FC  ·  avgpool → 512-d",
    color=C_MODEL)

# Aux branch
box(ax, X1 + 3.5, Y_ENC1 - 1.1, 2.4, 0.65,
    "Aux MLP",
    sublabel="position · patch size",
    color=C_MODEL, fontsize=8)
arrow(ax, X1 + 3.5, Y_ENC1 - 0.43, X1 + 3.5, Y_ENC1 - 0.77)
arrow(ax, X1 + 2.2, Y_ENC1 - 1.1, X1 + 0.5, Y_ENC1 - 1.58, color=C_ARROW2)

arrow(ax, X1, Y_ENC1 - 0.43, X1, Y_ENC1 - 1.02)

Y_CONCAT1 = 5.65
box(ax, X1, Y_CONCAT1, 5.5, 0.65,
    "Concat  [CNN 512-d  ‖  Aux 64-d]  →  576-d embedding",
    color="#7F8C8D", fontsize=8.5)
arrow(ax, X1, Y_CONCAT1 - 0.33, X1, Y_CONCAT1 - 0.97)

Y_HEAD1 = 4.35
box(ax, X1, Y_HEAD1, 5.5, 0.75,
    "FlareHead",
    sublabel="Linear(576 → 256) · ReLU · Dropout · Linear(256 → 1)",
    color=C_SHARED)
arrow(ax, X1, Y_HEAD1 - 0.38, X1, Y_HEAD1 - 1.02)

Y_LOSS1 = 3.0
box(ax, X1, Y_LOSS1, 5.5, 0.75,
    "BCEWithLogitsLoss  (weighted)",
    sublabel="pos_weight from class imbalance  ·  or Focal Loss",
    color=C_LABEL)
arrow(ax, X1, Y_LOSS1 - 0.38, X1, Y_LOSS1 - 0.92)

Y_OUT1 = 1.75
box(ax, X1, Y_OUT1, 3.2, 0.65,
    "Binary Logit  →  P(flare | t, t+24h)",
    color="#2ECC71", fontsize=8.5)

# Metrics row (Phase 1)
for i, (mx, mt) in enumerate([(-1.1, "TSS"), (0.0, "HSS"), (1.1, "AUC")]):
    box(ax, X1 + mx, 1.0, 0.9, 0.45, mt,
        color="#27AE60", fontsize=8, radius=0.15)
    arrow(ax, X1, Y_OUT1 - 0.33, X1 + mx, 1.23, color="#27AE60", lw=1.0)

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 2  (x-center ~ 13.8)
# ══════════════════════════════════════════════════════════════════════════════
X2 = 13.8

# Aggregate dataset
Y_AGG = Y_START
box(ax, X2, Y_AGG, 6.8, 0.85,
    "AggregateARDataset  (per timestamp)",
    sublabel="bag = all active regions at t  ·  label = OR across ARs",
    color=C_MIL)
arrow(ax, X2, Y_AGG - 0.43, X2, Y_AGG - 1.17)

# Collate
Y_COLL = 8.45
box(ax, X2, Y_COLL, 6.8, 0.78,
    "collate_disk_batch",
    sublabel="pad bags to N_max  →  (B, N, C, H, W)  ·  instance mask",
    color="#6C3483")
arrow(ax, X2, Y_COLL - 0.39, X2, Y_COLL - 1.02)

# Shared encoder (annotated)
Y_ENC2 = 7.1
box(ax, X2, Y_ENC2, 6.8, 0.85,
    "ARResNetEncoder  (shared weights, frozen optional)",
    sublabel="(B×N, C, H, W) → embeddings → reshape (B, N, 512)",
    color=C_MODEL)
label_tag(ax, X2 + 3.0, Y_ENC2 + 0.5,
          "Phase 1 ckpt warm-start", color=C_SHARED)

arrow(ax, X2, Y_ENC2 - 0.43, X2, Y_ENC2 - 1.02)

# Transformer
Y_TRANS = 5.65
box(ax, X2, Y_TRANS, 6.8, 0.78,
    "Transformer Blocks  (optional)",
    sublabel="multi-head self-attention  ·  cross-AR interactions",
    color="#1A5276")
arrow(ax, X2, Y_TRANS - 0.39, X2, Y_TRANS - 1.02)

# Aggregation
Y_AGG2 = 4.35
box(ax, X2, Y_AGG2, 6.8, 0.78,
    "MIL Aggregation",
    sublabel="ABMIL attention · CLS token · mean · max",
    color=C_MIL)

# ABMIL formula annotation
ax.text(X2 + 3.7, Y_AGG2 - 0.05,
        "ABMIL:  z = Σ  softmax(wᵀ tanh(Vh))·hₙ",
        ha="center", va="center", fontsize=7.5, color="#6C3483",
        style="italic",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                  edgecolor="#6C3483", alpha=0.7))

arrow(ax, X2, Y_AGG2 - 0.39, X2, Y_AGG2 - 1.02)

# Head
Y_HEAD2 = 3.0
box(ax, X2, Y_HEAD2, 6.8, 0.75,
    "FlareHead  (same architecture as Phase 1)",
    sublabel="Linear → ReLU → Dropout → Linear(1)",
    color=C_SHARED)
arrow(ax, X2, Y_HEAD2 - 0.38, X2, Y_HEAD2 - 0.92)

Y_OUT2 = 1.75
box(ax, X2, Y_OUT2, 3.8, 0.65,
    "Binary Logit  →  P(flare anywhere | t, t+24h)",
    color="#2ECC71", fontsize=8.5)

for i, (mx, mt) in enumerate([(-1.1, "TSS"), (0.0, "HSS"), (1.1, "AUC")]):
    box(ax, X2 + mx, 1.0, 0.9, 0.45, mt,
        color="#27AE60", fontsize=8, radius=0.15)
    arrow(ax, X2, Y_OUT2 - 0.33, X2 + mx, 1.23, color="#27AE60", lw=1.0)

# ── shared FlareHead annotation ───────────────────────────────────────────────
ax.annotate(
    "", xy=(X2 - 3.4, Y_HEAD2), xytext=(X1 + 2.75, Y_HEAD1),
    arrowprops=dict(arrowstyle="<->", color=C_SHARED, lw=1.3,
                    linestyle="dashed",
                    connectionstyle="arc3,rad=-0.35"),
    zorder=5,
)
ax.text(9.0, 4.1, "shared\narchitecture",
        ha="center", va="center", fontsize=7.5, color=C_SHARED,
        style="italic")

# ── Phase 1 → Phase 2 encoder transfer arrow ──────────────────────────────────
ax.annotate(
    "", xy=(X2 - 3.4, Y_ENC2 + 0.2), xytext=(X1 + 2.75, Y_ENC1 + 0.2),
    arrowprops=dict(arrowstyle="->", color=C_SHARED, lw=1.5,
                    linestyle=":",
                    connectionstyle="arc3,rad=-0.2"),
    zorder=5,
)
ax.text(9.0, 7.5, "optional\nwarm-start",
        ha="center", va="center", fontsize=7.5, color=C_SHARED,
        style="italic")

# ══════════════════════════════════════════════════════════════════════════════
# LEGEND
# ══════════════════════════════════════════════════════════════════════════════
legend_items = [
    (C_DATA,   "Data / Dataset"),
    (C_MODEL,  "Model / Architecture"),
    (C_MIL,    "MIL-specific"),
    (C_LABEL,  "Label / Loss / Output"),
    (C_SHARED, "Shared component"),
]
for i, (c, t) in enumerate(legend_items):
    px, py = 0.55 + i * 3.3, 0.35
    rect = FancyBboxPatch((px - 0.18, py - 0.14), 0.36, 0.28,
                          boxstyle="round,pad=0.03,rounding_size=0.08",
                          facecolor=c, edgecolor="none", alpha=0.85, zorder=3)
    ax.add_patch(rect)
    ax.text(px + 0.28, py, t, va="center", fontsize=8, color="#2C3E50")

plt.tight_layout(pad=0.3)
out = "data_visualization/pipeline_overview.png"
plt.savefig(out, dpi=160, bbox_inches="tight", facecolor=C_BG)
print(f"Saved → {out}")
plt.show()
