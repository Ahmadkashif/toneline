"""Plot helpers: one consistent style for every figure the tour shows.

What it is: a matplotlib style (thin lines, quiet grid, fixed series colours),
plus helpers for the three plots this project draws again and again:
waveforms, magnitude spectra in dB, and spectrograms.

Why it exists in a voice agent: you debug audio by looking at it. A
spectrogram shows a missing band, an alias or a clipped burst in one glance,
long before a WER number moves.

Tour stops: used by every stop that saves a figure (outputs/*.png).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write PNG files, never open a window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
FIG_WIDTH_IN = 10.0
DPI = 130

# Fixed categorical order (series 1, 2, 3, ...), never cycled.
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"]
INK = "#111827"
INK_2 = "#52514e"
GRID = "#e5e7eb"
# Spectrograms: one hue, white (quiet) to deep blue (loud).
SPECTRO_CMAP = LinearSegmentedColormap.from_list(
    "p01_blues", ["#ffffff", "#bcd3f0", "#5b8fd6", "#1e4fa0", "#0b1f45"])
# Signed values (the Fourier matrix): orange for negative, gray-white at zero, blue for positive.
DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "p01_diverging", ["#c2481a", "#f4c6ad", "#f2f2f0", "#b7cdee", "#1e4fa0"])


def setup_style() -> None:
    plt.rcParams.update({
        "figure.dpi": DPI, "savefig.dpi": DPI, "font.size": 9.5,
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.labelsize": 9,
        "axes.edgecolor": INK_2, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "lines.linewidth": 1.4, "legend.frameon": False, "legend.fontsize": 8.5,
        "figure.facecolor": "white", "axes.facecolor": "white",
    })


def new_figure(rows: int = 1, cols: int = 1, row_height_in: float = 2.6, **kwargs):
    setup_style()
    fig, axes = plt.subplots(rows, cols, figsize=(FIG_WIDTH_IN, row_height_in * rows),
                             squeeze=False, **kwargs)
    return fig, axes


def save_figure(fig, name: str, out_path: str | Path | None = None) -> Path:
    """Save to outputs/<name>.png (or out_path) and close the figure."""
    path = Path(out_path) if out_path else OUTPUT_DIR / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    if fig.get_layout_engine() is None:   # constrained-layout figures arrange themselves
        fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_waveform(ax, x: np.ndarray, sample_rate_hz: float, title: str,
                  color: str = SERIES_COLORS[0], start_s: float = 0.0) -> None:
    t = start_s + np.arange(len(x)) / sample_rate_hz
    ax.plot(t, x, color=color, linewidth=0.8)
    ax.set_title(title, loc="left")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("amplitude")


def magnitude_db(spectrum: np.ndarray, reference: float | None = None) -> np.ndarray:
    """20 log10 |X| relative to the largest bin (or to `reference`)."""
    magnitude = np.abs(spectrum)
    reference = reference or float(np.max(magnitude)) or 1.0
    return 20.0 * np.log10(np.maximum(magnitude / reference, 1e-12))


def plot_spectrum(ax, freqs_hz: np.ndarray, level_db: np.ndarray, label: str,
                  color: str, floor_db: float = -120.0) -> None:
    ax.plot(freqs_hz, np.maximum(level_db, floor_db), color=color, label=label)
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("level (dB)")


def plot_spectrogram(ax, power_db: np.ndarray, sample_rate_hz: float, hop: int,
                     title: str, fmax_hz: float | None = None, top_db: float = 80.0):
    """Draw a (bins x frames) dB matrix with time on x and frequency on y."""
    n_bins, n_frames = power_db.shape
    nyquist_hz = sample_rate_hz / 2.0
    extent = (0.0, n_frames * hop / sample_rate_hz, 0.0, nyquist_hz)
    image = ax.imshow(power_db, origin="lower", aspect="auto", extent=extent,
                      cmap=SPECTRO_CMAP, vmin=-top_db, vmax=0.0, interpolation="nearest")
    ax.set_ylim(0, fmax_hz or nyquist_hz)
    ax.set_title(title, loc="left")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("frequency (Hz)")
    ax.grid(False)
    return image


def add_colorbar(fig, image, ax, label: str = "dB re loudest cell") -> None:
    bar = fig.colorbar(image, ax=ax, pad=0.01, fraction=0.04)
    bar.set_label(label)
