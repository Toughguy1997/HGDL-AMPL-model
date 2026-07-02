import os
import re
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, PowerNorm


# =============================================================================
# 1. User settings
# =============================================================================

DATA_DIR = r"F:\paper 4\第三次计算\绘图\4.3-附图2"

INPUT_TEMPLATE = "multi_lag_adjacency_lag{lag}.csv"

OUT_PNG = os.path.join(DATA_DIR, "Fig_4_3_appendix2_multi_lag_adjacency_heatmaps_GWlabels.png")
OUT_PDF = os.path.join(DATA_DIR, "Fig_4_3_appendix2_multi_lag_adjacency_heatmaps_GWlabels.pdf")

LAGS = [1, 2, 3, 4, 5, 6]

# 是否屏蔽对角线。True：对角线显示为空白；False：保留文件中的原值。
MASK_DIAGONAL = False

# 是否在格子内标注数值。6 个 13×13 热图标注会比较拥挤，默认关闭。
ANNOTATE_VALUES = False

# 是否使用非线性归一化增强低值差异。
# 如果差别不明显，可设 USE_POWER_NORM=True，并调整 POWER_GAMMA。
USE_POWER_NORM = False
POWER_GAMMA = 0.45

# 是否将 0 值显示为白色。若想突出非零边，可改为 True。
MASK_ZERO_AS_WHITE = False
ZERO_EPS = 1e-12

# 图幅大小
FIG_W = 7
FIG_H = 6

# 色带。可替换为 mpl.cm.YlGnBu、mpl.cm.viridis、mpl.cm.plasma、mpl.cm.turbo 等。
ADJ_CMAP = mpl.cm.YlGnBu


# =============================================================================
# 2. Plot style
# =============================================================================

mpl.rcParams["font.family"] = "Arial"
mpl.rcParams["axes.unicode_minus"] = False
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42

FONT_TITLE = 11
FONT_LABEL = 11
FONT_TICK = 9
FONT_TEXT = 6.5
FONT_CBAR = 10
FONT_PANEL = 11

AXIS_LW = 0.8
TICK_LW = 0.6
TICK_LEN = 3


# =============================================================================
# 3. Helper functions
# =============================================================================

def load_matrix(path, mask_diagonal=False, mask_zero=False, zero_eps=1e-12):

    if not os.path.exists(path):
        raise FileNotFoundError(f"Input CSV not found: {path}")

    df = pd.read_csv(path, index_col=0)
    df.index = [str(x).strip() for x in df.index]
    df.columns = [str(x).strip() for x in df.columns]

    values = df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if values.shape[0] != values.shape[1]:
        raise ValueError(f"The matrix must be square, but got shape {values.shape} for {path}.")

    values = values.copy()
    if mask_diagonal:
        np.fill_diagonal(values, np.nan)
    if mask_zero:
        values[np.abs(values) <= zero_eps] = np.nan

    return df.index.tolist(), df.columns.tolist(), values


def load_all_matrices(data_dir, lags):
    matrices = {}
    row_labels_ref = None
    col_labels_ref = None

    for lag in lags:
        path = os.path.join(data_dir, INPUT_TEMPLATE.format(lag=lag))
        row_labels, col_labels, values = load_matrix(
            path,
            mask_diagonal=MASK_DIAGONAL,
            mask_zero=MASK_ZERO_AS_WHITE,
            zero_eps=ZERO_EPS
        )
        if row_labels_ref is None:
            row_labels_ref = row_labels
            col_labels_ref = col_labels
        else:
            if row_labels != row_labels_ref or col_labels != col_labels_ref:
                raise ValueError(f"Row/column labels in lag{lag} do not match lag1.")
        matrices[lag] = values

    return row_labels_ref, col_labels_ref, matrices


def convert_A_labels_to_GW(labels):

    out = []
    for lab in labels:
        s = str(lab).strip()
        m = re.fullmatch(r"A(\d+)", s)
        if m:
            out.append(f"GW{int(m.group(1))}")
        else:
            out.append(s)
    return out


def add_grid_lines(ax, n_rows, n_cols):
    """Add light grid lines between heatmap cells."""
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.55)
    ax.tick_params(which="minor", bottom=False, left=False)


def annotate_heatmap(ax, values):
    n_rows, n_cols = values.shape
    for i in range(n_rows):
        for j in range(n_cols):
            val = values[i, j]
            if np.isnan(val):
                continue
            ax.text(
                j, i, f"{val:.2f}",
                ha="center", va="center",
                fontsize=FONT_TEXT,
                color="black"
            )


def get_global_norm(matrices):
    all_values = []
    for values in matrices.values():
        v = np.asarray(values, dtype=float)
        v = v[np.isfinite(v)]
        if v.size > 0:
            all_values.append(v)

    if len(all_values) == 0:
        vmin, vmax = 0.0, 1.0
    else:
        all_values = np.concatenate(all_values)
        vmin = float(np.nanmin(all_values))
        vmax = float(np.nanmax(all_values))
        if abs(vmax - vmin) < 1e-12:
            vmax = vmin + 1e-6

    if USE_POWER_NORM:
        norm = PowerNorm(gamma=POWER_GAMMA, vmin=vmin, vmax=vmax, clip=True)
    else:
        norm = Normalize(vmin=vmin, vmax=vmax)

    return norm, vmin, vmax


def style_axis(ax, row_labels, col_labels, show_x=True, show_y=True):
    """Apply consistent axis styling."""
    n_rows = len(row_labels)
    n_cols = len(col_labels)

    ax.set_xticks(np.arange(n_cols))
    ax.set_yticks(np.arange(n_rows))

    if show_x:
        ax.set_xticklabels(col_labels, fontsize=FONT_TICK, rotation=50, ha="right", rotation_mode="anchor")
        ax.tick_params(axis="x", bottom=True, labelbottom=True, width=TICK_LW, length=TICK_LEN, pad=2)
    else:
        ax.set_xticklabels([])
        ax.tick_params(axis="x", bottom=False, labelbottom=False)

    if show_y:
        ax.set_yticklabels(row_labels, fontsize=FONT_TICK)
        ax.tick_params(axis="y", left=True, labelleft=True, width=TICK_LW, length=TICK_LEN, pad=2)
    else:
        ax.set_yticklabels([])
        ax.tick_params(axis="y", left=False, labelleft=False)

    ax.set_xlabel("")
    ax.set_ylabel("")

    add_grid_lines(ax, n_rows, n_cols)

    for spine in ax.spines.values():
        spine.set_linewidth(AXIS_LW)

FONT_PANEL_LABEL = 11
def add_panel_label(ax, label):
    """Add panel label inside the upper-left corner of each subplot."""
    ax.text(
        0.035, 0.965, label,
        transform=ax.transAxes,
        ha="left", va="top",
        fontsize=FONT_PANEL_LABEL,
        fontweight="bold",
        color="black",
        zorder=10
    )


# =============================================================================
# 4. Main plotting
# =============================================================================

def main():
    row_labels, col_labels, matrices = load_all_matrices(DATA_DIR, LAGS)

    # Display labels: convert A1-A13 to GW1-GW13.
    # This does not affect matrix values or row/column matching.
    row_labels_plot = convert_A_labels_to_GW(row_labels)
    col_labels_plot = convert_A_labels_to_GW(col_labels)

    n_rows, n_cols = matrices[1].shape

    norm, vmin, vmax = get_global_norm(matrices)

    cmap = ADJ_CMAP.copy()
    cmap.set_bad(color="white")

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=150)
    gs = fig.add_gridspec(
        2, 3,
        left=0.075, right=0.985,
        bottom=0.200, top=0.925,
        wspace=0.03, hspace=0.03
    )

    axes = []
    panel_labels = ["a", "b", "c", "d", "e", "f"]
    im = None
    for idx, lag in enumerate(LAGS):
        r = 0 if idx < 3 else 1
        c = idx if idx < 3 else idx - 3
        ax = fig.add_subplot(gs[r, c])
        values = matrices[lag]
        im = ax.imshow(values, cmap=cmap, norm=norm, aspect="equal")

        # Only show x labels on the second row to reduce crowding.
        show_x = (r == 1)
        # Only show y labels on the first column to reduce crowding.
        show_y = (c == 0)
        style_axis(ax, row_labels_plot, col_labels_plot, show_x=show_x, show_y=show_y)
        add_panel_label(ax, panel_labels[idx])

        #ax.set_title(f"lag{lag}", fontsize=FONT_TITLE, pad=5)

        if ANNOTATE_VALUES:
            annotate_heatmap(ax, values)

        axes.append(ax)

    # Shared horizontal colorbar at the bottom.
    cax = fig.add_axes([0.318, 0.105, 0.44, 0.025])
    cbar = fig.colorbar(im, cax=cax, orientation="horizontal", extend="min")
    cbar.set_label("Edge weight", fontsize=FONT_CBAR, labelpad=3)
    cbar.ax.tick_params(labelsize=FONT_CBAR, width=TICK_LW, length=TICK_LEN, pad=2)
    cbar.outline.set_linewidth(AXIS_LW)

    os.makedirs(DATA_DIR, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=800, bbox_inches="tight")
    fig.savefig(OUT_PDF, bbox_inches="tight")
    plt.close(fig)

    print(f"Figure saved to:\n{OUT_PNG}\n{OUT_PDF}")


if __name__ == "__main__":
    main()
