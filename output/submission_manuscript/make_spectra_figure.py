"""Plot saved RFNN spectra, with common bins and no eigenvalue clipping.

Run from any directory with Python, NumPy, and Matplotlib installed. This reads
existing saved eigenvalues only; it does not rerun an experiment. Index groups
are bookkeeping divisions and do not establish eigenvector alignment.
"""

from pathlib import Path
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIGURES = HERE / "figures"
FIGURES.mkdir(exist_ok=True)
D, N, K = 5, 500, 50
DIMENSIONS = (10, 40, 200)
COLORS = ("#9C3150", "#C47B12", "#2475A6", "#7F8A93")
LABELS = (
    r"Signal: $1{:}D$",
    r"Noise dimension: $D{+}1{:}d$",
    r"Sample: $d{+}1{:}n$",
    r"Tail: $n{+}1{:}p$",
)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 9,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

spectra = []
metadata = {
    "source": "saved eigenvalues_pre.npy; no experiments rerun",
    "D": D,
    "n": N,
    "K": K,
    "seed": 42,
    "normalization": "saved eigenvalues divided by p=64*d",
    "group_definition": "descending eigenvalue indices; does not prove alignment",
    "panels": [],
}
for d in DIMENSIONS:
    p = 64 * d
    source = ROOT / f"sigma_noise_0.5/exp2_rfnn/raw_data/di5_d{d}_n500_s42/eigenvalues_pre.npy"
    values = np.asarray(np.load(source), dtype=np.float64)
    if values.ndim != 1 or values.size != p:
        raise ValueError(f"Unexpected eigenvalue shape for d={d}: {values.shape}")
    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError(f"Nonpositive or nonfinite eigenvalues for d={d}; none have been clipped")
    values = np.sort(values)[::-1] / p
    groups = (values[:D], values[D:d], values[d:N], values[N:])
    spectra.append(groups)
    metadata["panels"].append(
        {
            "d": d,
            "p": p,
            "source": str(source.relative_to(ROOT)),
            "nonpositive_count": 0,
            "groups": {
                name: {"count": len(group), "minimum": float(group.min()), "maximum": float(group.max())}
                for name, group in zip(("signal_indices", "noise_dimension_indices", "sample_indices", "tail_indices"), groups)
            },
        }
    )

all_logs = np.concatenate([np.log10(group) for groups in spectra for group in groups])
bin_width = 0.16
lo = np.floor(all_logs.min() / bin_width) * bin_width
hi = np.ceil(all_logs.max() / bin_width) * bin_width
bins = np.arange(lo, hi + bin_width * 0.5, bin_width)
metadata["log10_bin_edges"] = bins.tolist()
metadata["log10_x_limits"] = [float(lo), float(hi)]
maximum_bin_count = max(np.histogram(np.log10(group), bins)[0].max() for groups in spectra for group in groups)

fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.05), sharex=True, sharey=True)
fig.subplots_adjust(left=0.077, right=0.994, top=0.85, bottom=0.32, wspace=0.15)
for ax, d, groups in zip(axes, DIMENSIONS, spectra):
    for index in (3, 2, 1, 0):
        counts, _ = np.histogram(np.log10(groups[index]), bins)
        # Starting at a positive plotting floor avoids logarithms of zero.
        # Zero-count bins stay empty; all positive eigenvalues enter the bins.
        ax.stairs(counts, bins, baseline=0.8, fill=True, color=COLORS[index], alpha=0.22, linewidth=0)
        ax.stairs(np.where(counts > 0, counts, np.nan), bins, baseline=None, color=COLORS[index], linewidth=1.0)
    ax.set_title(rf"$d={d}$", pad=4)
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(0.8, max(10000, maximum_bin_count * 1.4))
    ax.set_xticks((-8, -6, -4, -2))
    ax.set_yticks((1, 10, 100, 1000, 10000), labels=("1", "10", r"$10^2$", r"$10^3$", r"$10^4$"))
    ax.minorticks_off()
    ax.grid(axis="y", color="#D6DADF", linewidth=0.4, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2.5, pad=2)
axes[0].set_ylabel("Eigenvalue count", labelpad=3)
fig.text(0.535, 0.145, r"$\log_{10}$ eigenvalue (theory units)", ha="center", fontsize=8)
fig.legend(
    handles=[Patch(facecolor=color, edgecolor=color, alpha=0.75, label=label) for color, label in zip(COLORS, LABELS)],
    loc="lower center",
    bbox_to_anchor=(0.535, 0.002),
    ncol=4,
    frameon=False,
    fontsize=7,
    handlelength=1.05,
    handletextpad=0.4,
    columnspacing=1.4,
    borderaxespad=0,
)
fig.savefig(FIGURES / "rfnn_representative_spectra.pdf")
plt.close(fig)
(FIGURES / "rfnn_representative_spectra.json").write_text(json.dumps(metadata, indent=2) + "\n")
print(json.dumps({"pdf": str(FIGURES / "rfnn_representative_spectra.pdf"), "range": [float(all_logs.min()), float(all_logs.max())], "maximum_bin_count": int(maximum_bin_count)}))
