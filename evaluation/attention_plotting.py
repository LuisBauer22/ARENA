"""Shared helpers for drawing per-AR attention weights on full-disk SDO images.

Used by evaluation/plot_attention.py, evaluation/plot_attention_gif.py and
notebooks/flare_mil_inference.ipynb. The style follows the attention figure of the paper:

* full-disk images in their channel colormaps (HMI greyscale, AIA SunPy colormaps), with the
  flat off-disk background of the HMI channels made transparent (`remove_zero_clusters`);
* AR boxes shaded with a single-hue colormap whose opacity rises with the attention weight
  (`highlight_red` by default, see `resolve_attention_cmap`), so the image stays visible
  underneath every box.

This module does not select a Matplotlib backend, so it can be imported in notebooks.
"""

from __future__ import annotations

import colorsys
import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

try:
    from scipy import ndimage as _ndimage
except ImportError:  # pragma: no cover - scipy is a dependency, but keep the module importable
    _ndimage = None

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from surya.utils.visualization_utils import CHANNEL_COLORMAPS  # noqa: E402

# ── Colormaps for the AR boxes ──────────────────────────────────────────────


def alpha_ramp_cmap(
    base_cmap_name: str, gamma: float = 1.5, alpha_min: float = 0.12, alpha_max: float = 0.55, n: int = 256,
) -> mcolors.ListedColormap:
    """Wrap a sequential colormap with an opacity ramp from `alpha_min` (at 0, kept > 0 so weak
    boxes stay faintly visible) to `alpha_max` (at 1, kept < 1 so the image stays visible).
    gamma > 1 delays the climb towards alpha_max."""
    base = plt.get_cmap(base_cmap_name)
    colors = base(np.linspace(0, 1, n))
    colors[:, -1] = alpha_min + (alpha_max - alpha_min) * np.linspace(0, 1, n) ** gamma
    return mcolors.ListedColormap(colors)


def custom_highlight_cmap(alpha_min: float = 0.12, alpha_max: float = 0.55) -> mcolors.LinearSegmentedColormap:
    """Blue -> magenta -> white highlight ramp with rising opacity."""
    span = alpha_max - alpha_min
    stops = [
        (0.0, (0.0, 0.0, 1.0, alpha_min)),
        (0.4, (0.2, 0.2, 1.0, alpha_min + 0.4 * span)),
        (0.7, (1.0, 0.0, 1.0, alpha_min + 0.8 * span)),
        (1.0, (1.0, 1.0, 1.0, alpha_max)),
    ]
    return mcolors.LinearSegmentedColormap.from_list("custom_highlight", stops)


def highlight_hue_cmap(
    hue: float, alpha_min: float = 0.12, alpha_max: float = 0.55, n: int = 256,
) -> mcolors.ListedColormap:
    """Single fixed hue at full saturation: pastel (low weight) -> vivid (high weight), with
    opacity rising from alpha_min to alpha_max. No black or washed-out colours, so every box
    reads as clearly coloured on both dark and bright images."""
    lightness = np.linspace(0.72, 0.5, n)
    colors = np.array([colorsys.hls_to_rgb(hue, l, 1.0) for l in lightness])
    alpha = alpha_min + (alpha_max - alpha_min) * np.linspace(0, 1, n)
    return mcolors.ListedColormap(np.column_stack([colors, alpha]))


_HIGHLIGHT_HUES = {
    "highlight_red": 0.0,
    "highlight_blue": 2 / 3,
    "highlight_cyan": 0.5,
    "highlight_magenta": 5 / 6,
}

ALPHA_RAMP_COLORMAP_BUILDERS = {
    "alpha_cool": lambda alpha_min, alpha_max: alpha_ramp_cmap("cool", alpha_min=alpha_min, alpha_max=alpha_max),
    "alpha_plasma": lambda alpha_min, alpha_max: alpha_ramp_cmap("plasma", alpha_min=alpha_min, alpha_max=alpha_max),
    "alpha_viridis": lambda alpha_min, alpha_max: alpha_ramp_cmap("viridis", alpha_min=alpha_min, alpha_max=alpha_max),
    "custom_highlight": custom_highlight_cmap,
    **{
        name: (lambda alpha_min, alpha_max, hue=hue: highlight_hue_cmap(hue, alpha_min, alpha_max))
        for name, hue in _HIGHLIGHT_HUES.items()
    },
}

DEFAULT_ATTENTION_CMAP = "highlight_red"
FIXED_BOX_ALPHA = 0.35  # box opacity for ordinary Matplotlib colormaps (no built-in alpha ramp)


def resolve_attention_cmap(
    colormap: str = DEFAULT_ATTENTION_CMAP, alpha_min: float = 0.22, alpha_max: float = 0.55,
) -> tuple[mcolors.Colormap, bool]:
    """Return (cmap, has_native_alpha_ramp). Names in ALPHA_RAMP_COLORMAP_BUILDERS get an opacity
    ramp; any other name is looked up as a Matplotlib colormap ("white_red_black" is the
    historical black/red/white map)."""
    if colormap in ALPHA_RAMP_COLORMAP_BUILDERS:
        return ALPHA_RAMP_COLORMAP_BUILDERS[colormap](alpha_min, alpha_max), True
    if colormap == "white_red_black":
        return mcolors.LinearSegmentedColormap.from_list(
            "white_red_black", [(0.0, "black"), (0.4, "red"), (1.0, "white")]
        ), False
    return plt.get_cmap(colormap), False


# ── Full-disk image ─────────────────────────────────────────────────────────


def remove_zero_clusters(image: np.ndarray, min_cluster_px: int = 10) -> np.ndarray:
    """Set connected clusters of exactly 0.0 that are larger than `min_cluster_px` to NaN.

    The HMI channels use exactly 0.0 outside the solar disk. Since most on-disk magnetogram
    pixels are also close to 0, a greyscale plot otherwise does not separate the disk from the
    background. A solid 3x3 block is 9 px, so the default of 10 only removes larger blobs.
    Returns the image unchanged if scipy is unavailable."""
    if _ndimage is None:
        return image
    zero_mask = image == 0.0
    labeled, num_features = _ndimage.label(zero_mask, structure=np.ones((3, 3), dtype=int))
    out = image.astype(float).copy()
    if num_features == 0:
        return out
    sizes = _ndimage.sum(zero_mask, labeled, index=np.arange(1, num_features + 1))
    remove_labels = np.flatnonzero(sizes > min_cluster_px) + 1
    out[np.isin(labeled, remove_labels)] = np.nan
    return out


def channel_cmap(channel: str) -> mcolors.Colormap:
    cmap = CHANNEL_COLORMAPS.get(channel, plt.get_cmap("gray"))
    return plt.get_cmap(cmap) if isinstance(cmap, str) else cmap


def show_full_disk(
    ax, image: np.ndarray, channel: str, remove_zero_background: bool = True,
    zero_cluster_min_px: int = 10, percentiles: tuple[float, float] = (1.0, 99.0),
):
    """Draw a full-disk image in its channel colormap. For HMI channels the flat off-disk 0.0
    background is rendered transparent (ax facecolor white). Colour limits: (1, 99) percentiles of on-disk
    pixels; for HMI channels symmetric around 0."""
    image = image.astype(float)
    if remove_zero_background and channel.startswith("hmi"):
        # Only the HMI channels have a flat 0.0 background; in AIA images exact zeros are
        # scattered dark-corner pixels, and removing them would leave white specks.
        image = remove_zero_clusters(image, min_cluster_px=zero_cluster_min_px)
    cmap = channel_cmap(channel).copy()
    cmap.set_bad(color="white", alpha=0.0)
    low, high = np.nanpercentile(image, percentiles)
    if channel.startswith("hmi") and channel != "hmi_v":
        lim = max(abs(low), abs(high))
        low, high = -lim, lim
    ax.set_facecolor("white")
    ax.imshow(image, origin="lower", interpolation="nearest", cmap=cmap, norm=mcolors.Normalize(low, high))
    ax.set_xticks([])
    ax.set_yticks([])


# ── AR boxes ────────────────────────────────────────────────────────────────


def draw_attention_boxes(
    ax,
    boxes: list[dict],
    plot_values: np.ndarray,
    vmax: float | None = None,
    colormap: str = DEFAULT_ATTENTION_CMAP,
    alpha_min: float = 0.22,
    alpha_max: float = 0.55,
    scale: float = 1.0,
    labels: list[str] | None = None,
    label_color: str = "yellow",
    highlight: list[bool] | None = None,
    highlight_color: str = "cyan",
):
    """Shade one rectangle per AR by its value.

    `boxes`: dicts with x1_pad, y1_pad, x2_pad, y2_pad (full-resolution full-disk pixels);
    `scale` divides them, e.g. 4 for an image downsampled 4x. `vmax`: top of the colour scale
    (default: max of `plot_values`). `highlight`: draw a dashed outline around these boxes
    (e.g. ARs that flare in the next 24 h). Returns a ScalarMappable for a colorbar."""
    plot_values = np.asarray(plot_values, dtype=float)
    if vmax is None:
        vmax = float(plot_values.max()) if plot_values.size and plot_values.max() > 0 else 1.0
    cmap, has_native_alpha = resolve_attention_cmap(colormap, alpha_min=alpha_min, alpha_max=alpha_max)
    norm = mcolors.Normalize(vmin=0.0, vmax=vmax)
    for i, (box, val) in enumerate(zip(boxes, plot_values)):
        x1, y1, x2, y2 = (box[k] / scale for k in ("x1_pad", "y1_pad", "x2_pad", "y2_pad"))
        color = cmap(norm(val))
        face = color if has_native_alpha else (*color[:3], FIXED_BOX_ALPHA)
        ax.add_patch(mpatches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1, linewidth=1.0, edgecolor=(*color[:3], 1.0), facecolor=face,
        ))
        if highlight is not None and highlight[i]:
            ax.add_patch(mpatches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=highlight_color, linewidth=1.6,
                linestyle="--",
            ))
        if labels is not None and labels[i]:
            ax.annotate(labels[i], (x1, y2), xytext=(1, 2), textcoords="offset points",
                        color=label_color, fontsize=7, fontweight="bold")
    return plt.cm.ScalarMappable(norm=norm, cmap=cmap)
