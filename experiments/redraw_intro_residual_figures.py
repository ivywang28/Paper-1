from __future__ import annotations

"""
Redraw the three Introduction motivation figures with varied Nature-style forms.

Example:
python experiments/redraw_intro_residual_figures.py \
  --stats_csv outputs/residual_state_analysis/residual_state_stats.csv \
  --output_dir outputs/residual_state_analysis
"""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.image import AxesImage
from matplotlib.patches import Rectangle


K_SHOTS = [1, 2, 4, 8, 16]
RESIDUAL_TYPES = ["rgb", "3d", "cross_modal"]
RESIDUAL_LABELS = {"rgb": "RGB", "3d": "3D", "cross_modal": "cross-modal"}
RESIDUAL_COLORS = {
    "rgb": "#3F4A78",
    "3d": "#217C91",
    "cross_modal": "#638F72",
}
RGB_BOX_FILLS = ["#F0F2F8", "#E2E7F2", "#D2DAEA", "#C0CBE0", "#A9B8D4"]
HEATMAP_COLORS = ["#FAFCFD", "#E1F1F3", "#B7DEE1", "#75B8C4", "#2A8096", "#173B5A"]
NEUTRAL_BLACK = "#272727"
NEUTRAL_MID = "#606060"
GRID_COLOR = "#D9D9D9"


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7.0,
            "axes.titlesize": 8.0,
            "axes.labelsize": 7.0,
            "xtick.labelsize": 6.3,
            "ytick.labelsize": 6.3,
            "legend.fontsize": 6.2,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "axes.edgecolor": NEUTRAL_BLACK,
            "axes.labelcolor": NEUTRAL_BLACK,
            "axes.titlecolor": NEUTRAL_BLACK,
            "xtick.color": NEUTRAL_BLACK,
            "ytick.color": NEUTRAL_BLACK,
            "legend.frameon": False,
        }
    )


def save_figure(fig: plt.Figure, out_path: Path, dpi: int = 600) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    for suffix in [".svg", ".pdf", ".tiff"]:
        fig.savefig(out_path.with_suffix(suffix), dpi=dpi, bbox_inches="tight", facecolor="white")


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.12,
        1.06,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.0,
        fontweight="bold",
        color=NEUTRAL_BLACK,
        clip_on=False,
    )


def soften_axis(ax: plt.Axes) -> None:
    ax.tick_params(axis="both", length=2.6, width=0.7, color=NEUTRAL_BLACK)
    for side in ["left", "bottom"]:
        ax.spines[side].set_linewidth(0.8)
        ax.spines[side].set_color(NEUTRAL_BLACK)


def load_rows(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                variance = float(row["variance"])
            except (TypeError, ValueError):
                continue
            if row.get("stage") != "raw" or not math.isfinite(variance):
                continue
            rows.append(
                {
                    "category": row["category"],
                    "k_shot": int(row["k_shot"]),
                    "repeat_idx": int(row["repeat_idx"]),
                    "state_metric": row["state_metric"],
                    "bin_index": int(row["bin_index"]),
                    "residual_type": row["residual_type"],
                    "variance": variance,
                    "mad": float(row["mad"]) if row["mad"] else float("nan"),
                }
            )
    return rows


def grouped_mean(rows: list[dict[str, object]], state: str, residual: str) -> np.ndarray:
    matrix = np.full((len(K_SHOTS), 5), np.nan, dtype=np.float64)
    for i, k in enumerate(K_SHOTS):
        for b in range(5):
            vals = [
                float(r["variance"])
                for r in rows
                if r["state_metric"] == state
                and r["residual_type"] == residual
                and int(r["k_shot"]) == k
                and int(r["bin_index"]) == b
            ]
            if vals:
                matrix[i, b] = float(np.mean(vals))
    return matrix


def draw_rgb_texture_box(
    ax: plt.Axes,
    rows: list[dict[str, object]],
    panel_label: str = "a",
    compact: bool = False,
) -> None:
    data = []
    rng = np.random.default_rng(7)
    for b in range(5):
        vals = [
            float(r["variance"])
            for r in rows
            if r["state_metric"] == "rgb_texture_strength"
            and r["residual_type"] == "rgb"
            and int(r["k_shot"]) == 1
            and int(r["bin_index"]) == b
        ]
        data.append(vals)

    rgb_color = RESIDUAL_COLORS["rgb"]
    box = ax.boxplot(
        data,
        positions=np.arange(1, 6),
        widths=0.56,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": rgb_color, "linewidth": 1.15},
        boxprops={"edgecolor": rgb_color, "linewidth": 0.8},
        whiskerprops={"color": rgb_color, "linewidth": 0.7},
        capprops={"color": rgb_color, "linewidth": 0.7},
    )
    for patch, color in zip(box["boxes"], RGB_BOX_FILLS):
        patch.set_facecolor(color)
        patch.set_alpha(0.95)

    for x, vals in enumerate(data, start=1):
        if not vals:
            continue
        sample = np.asarray(vals, dtype=np.float64)
        if sample.size > 90:
            sample = sample[rng.choice(sample.size, size=90, replace=False)]
        jitter = rng.normal(0.0, 0.045, size=sample.size)
        ax.scatter(
            np.full(sample.size, x) + jitter,
            sample,
            s=4.0,
            color=rgb_color,
            alpha=0.14,
            linewidths=0,
            zorder=1,
        )

    med_low = float(np.nanmedian(data[0])) if data[0] else float("nan")
    med_high = float(np.nanmedian(data[-1])) if data[-1] else float("nan")
    ratio = med_high / max(med_low, 1e-12)
    ax.set_yscale("log")
    ax.set_title("RGB texture" if compact else "RGB residual spread increases with texture", pad=7)
    ax.set_xlabel("Texture bin" if compact else "RGB texture strength bin")
    ax.set_ylabel("Variance" if compact else "Normal residual variance")
    ax.set_xticks(range(1, 6))
    ax.set_xticklabels(["1\nlow", "2", "3", "4", "5\nhigh"])
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.38, alpha=0.62)
    soften_axis(ax)
    add_panel_label(ax, panel_label)
    ax.text(
        0.03,
        0.97,
        "k=1 support",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.8 if compact else 6.2,
        color=NEUTRAL_MID,
    )
    ax.text(
        0.97,
        0.07,
        f"bin 5 / bin 1 = {ratio:.1f}x",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.4 if compact else 5.9,
        color=NEUTRAL_MID,
    )


def plot_rgb_texture_box(rows: list[dict[str, object]], out_dir: Path) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(3.42, 2.55))
    draw_rgb_texture_box(ax, rows, panel_label="a", compact=False)
    fig.tight_layout()
    save_figure(fig, out_dir / "intro_rgb_texture_residual_variance.png")
    plt.close(fig)


def draw_3d_sparsity_heatmap(
    ax: plt.Axes,
    rows: list[dict[str, object]],
    panel_label: str = "b",
    compact: bool = False,
) -> AxesImage:
    matrix = grouped_mean(rows, "point_sparsity", "3d")
    log_matrix = np.log10(np.maximum(matrix, 1e-6))
    cmap = LinearSegmentedColormap.from_list("residual_heat", HEATMAP_COLORS)

    im = ax.imshow(log_matrix, aspect="auto", cmap=cmap, origin="upper")
    ax.set_title("3D sparsity" if compact else "3D residual variance concentrates in sparse regions", pad=7)
    ax.set_xlabel("Point sparsity bin")
    ax.set_ylabel("Support size k")
    ax.set_xticks(range(5))
    ax.set_xticklabels(["1\nlow", "2", "3", "4", "5\nhigh"])
    ax.set_yticks(range(len(K_SHOTS)))
    ax.set_yticklabels([str(k) for k in K_SHOTS])
    ax.tick_params(axis="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    add_panel_label(ax, panel_label)
    ax.add_patch(
        Rectangle(
            (3.5, -0.5),
            1.0,
            len(K_SHOTS),
            fill=False,
            edgecolor="#16384F",
            linewidth=0.95,
            clip_on=False,
        )
    )

    threshold = float(np.nanpercentile(log_matrix, 72))
    for i in range(log_matrix.shape[0]):
        for j in range(log_matrix.shape[1]):
            value = matrix[i, j]
            if not math.isfinite(value):
                continue
            text_color = "white" if log_matrix[i, j] > threshold else NEUTRAL_BLACK
            ax.text(
                j,
                i,
                f"{value:.2g}",
                ha="center",
                va="center",
                fontsize=4.8 if compact else 5.4,
                color=text_color,
            )
    return im


def plot_3d_sparsity_heatmap(rows: list[dict[str, object]], out_dir: Path) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(3.42, 2.55))
    im = draw_3d_sparsity_heatmap(ax, rows, panel_label="b", compact=False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("log10 variance", rotation=270, labelpad=9)
    cbar.ax.tick_params(length=2.0, width=0.6)
    cbar.outline.set_linewidth(0.7)
    fig.tight_layout()
    save_figure(fig, out_dir / "intro_3d_sparsity_residual_variance.png")
    plt.close(fig)


def stability_detail(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[object, ...], list[float]] = defaultdict(list)
    for row in rows:
        key = (
            row["category"],
            row["state_metric"],
            row["residual_type"],
            row["k_shot"],
            row["bin_index"],
        )
        grouped[key].append(float(row["variance"]))

    detail = []
    for key, vals in grouped.items():
        if len(vals) < 2:
            continue
        mean_val = float(np.mean(vals))
        std_val = float(np.std(vals, ddof=0))
        detail.append(
            {
                "category": key[0],
                "state_metric": key[1],
                "residual_type": key[2],
                "k_shot": int(key[3]),
                "bin_index": int(key[4]),
                "cv": std_val / max(abs(mean_val), 1e-12),
            }
        )
    return detail


def draw_fewshot_stability_ribbon(
    ax: plt.Axes,
    rows: list[dict[str, object]],
    panel_label: str = "c",
    compact: bool = False,
) -> None:
    detail = stability_detail(rows)
    endpoint_labels = []
    for residual_type in RESIDUAL_TYPES:
        medians, q1s, q3s = [], [], []
        for k in K_SHOTS:
            vals = np.asarray(
                [
                    float(r["cv"])
                    for r in detail
                    if r["residual_type"] == residual_type and int(r["k_shot"]) == k
                ],
                dtype=np.float64,
            )
            medians.append(float(np.median(vals)))
            q1s.append(float(np.percentile(vals, 25)))
            q3s.append(float(np.percentile(vals, 75)))
        color = RESIDUAL_COLORS[residual_type]
        ax.fill_between(K_SHOTS, q1s, q3s, color=color, alpha=0.11, linewidth=0)
        ax.plot(
            K_SHOTS,
            medians,
            marker="o",
            markersize=3.2 if compact else 3.7,
            linewidth=1.2 if compact else 1.35,
            color=color,
            markeredgecolor="white",
            markeredgewidth=0.45,
            label=RESIDUAL_LABELS[residual_type],
        )
        endpoint_labels.append((medians[-1], RESIDUAL_LABELS[residual_type], color))

    ax.set_xscale("log", base=2)
    ax.set_xlim(0.86, 26.0)
    ax.set_xticks(K_SHOTS)
    ax.set_xticklabels([str(k) for k in K_SHOTS])
    ax.set_title("Few-shot support" if compact else "Residual statistics stabilize with more support", pad=7)
    ax.set_xlabel("Normal support size k")
    ax.set_ylabel("CV across repeats" if compact else "CV of variance across repeats")
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.38, alpha=0.62)
    soften_axis(ax)
    add_panel_label(ax, panel_label)
    label_offsets = {"RGB": 0.032, "3D": -0.012, "cross-modal": -0.008}
    for y, label, color in endpoint_labels:
        ax.text(
            17.4,
            y + label_offsets.get(label, 0.0),
            label,
            ha="left",
            va="center",
            fontsize=5.8 if compact else 6.2,
            color=color,
        )
    ax.text(
        0.03,
        0.97,
        "median + IQR",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.5 if compact else 5.9,
        color=NEUTRAL_MID,
    )


def plot_fewshot_stability_ribbon(rows: list[dict[str, object]], out_dir: Path) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(3.42, 2.55))
    draw_fewshot_stability_ribbon(ax, rows, panel_label="c", compact=False)
    fig.tight_layout()
    save_figure(fig, out_dir / "intro_fewshot_residual_stability.png")
    plt.close(fig)


def plot_figure1_composite(rows: list[dict[str, object]], out_dir: Path) -> None:
    apply_style()
    fig = plt.figure(figsize=(7.35, 2.42))
    gs = fig.add_gridspec(
        1,
        4,
        width_ratios=[1.06, 1.12, 0.045, 1.34],
        left=0.065,
        right=0.985,
        bottom=0.22,
        top=0.83,
        wspace=0.42,
    )

    ax_rgb = fig.add_subplot(gs[0, 0])
    ax_3d = fig.add_subplot(gs[0, 1])
    cax = fig.add_subplot(gs[0, 2])
    ax_k = fig.add_subplot(gs[0, 3])

    draw_rgb_texture_box(ax_rgb, rows, panel_label="a", compact=True)
    im = draw_3d_sparsity_heatmap(ax_3d, rows, panel_label="b", compact=True)
    pos = cax.get_position()
    cax.set_position([pos.x0 - 0.022, pos.y0, pos.width, pos.height])
    cbar = fig.colorbar(im, cax=cax)
    cbar.ax.set_title("log10\nvar.", fontsize=5.4, pad=3, color=NEUTRAL_BLACK)
    cbar.ax.yaxis.set_ticks_position("left")
    cbar.ax.tick_params(length=2.0, width=0.6, labelsize=5.6, pad=1.5)
    cbar.outline.set_linewidth(0.65)
    draw_fewshot_stability_ribbon(ax_k, rows, panel_label="c", compact=True)

    fig.text(
        0.5,
        0.965,
        "Normal residuals vary with surface state and few-shot support",
        ha="center",
        va="top",
        fontsize=8.8,
        color=NEUTRAL_BLACK,
    )
    save_figure(fig, out_dir / "figure1_residual_motivation.png")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Redraw rich-form Introduction residual motivation figures.")
    parser.add_argument("--stats_csv", type=Path, default=Path("outputs/residual_state_analysis/residual_state_stats.csv"))
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/residual_state_analysis"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_rows(args.stats_csv)
    if not rows:
        raise ValueError(f"No raw finite residual rows found in {args.stats_csv}")
    plot_rgb_texture_box(rows, args.output_dir)
    plot_3d_sparsity_heatmap(rows, args.output_dir)
    plot_fewshot_stability_ribbon(rows, args.output_dir)
    plot_figure1_composite(rows, args.output_dir)
    print(f"[done] redrew rich intro figures under {args.output_dir}")


if __name__ == "__main__":
    main()
