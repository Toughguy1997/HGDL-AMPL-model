import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm


# =============================================================================
# 1. User settings
# =============================================================================

DATA_DIR = r"F:\paper 4\第三次计算\绘图\4.3-附图1"

INPUT_CSV = os.path.join(DATA_DIR, "DTW_dominant_lag_1to6.csv")

OUT_PNG = os.path.join(DATA_DIR, "Fig_4_3_appendix1_DTW_dominant_lag_heatmap.png")
OUT_PDF = os.path.join(DATA_DIR, "Fig_4_3_appendix1_DTW_dominant_lag_heatmap.pdf")

# 是否屏蔽对角线。True：对角线显示为空白；False：保留文件中的原值。
MASK_DIAGONAL = False

# 是否在格子内标注滞后值。
ANNOTATE_VALUES = True

# 滞后范围。当前文件为 1–6 月。
LAG_MIN = 1
LAG_MAX = 6

# 图幅大小
FIG_W = 4.55
FIG_H = 4.55

# 色带。可替换为 mpl.cm.YlOrRd、mpl.cm.viridis、mpl.cm.plasma、mpl.cm.turbo 等。
LAG_CMAP = mpl.cm.YlGnBu


# =============================================================================
# 2. Plot style
# =============================================================================

mpl.rcParams["font.family"] = "Arial"
mpl.rcParams["axes.unicode_minus"] = False
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42

FONT_TITLE = 10
FONT_LABEL = 10
FONT_TICK = 10
FONT_TEXT = 8
FONT_CBAR = 9

AXIS_LW = 0.8
TICK_LW = 0.6
TICK_LEN = 3


# =============================================================================
# 3. Helper functions
# =============================================================================

def load_lag_matrix(path):

    if not os.path.exists(path):
        raise FileNotFoundError(f"Input CSV not found: {path}")

    df = pd.read_csv(path, index_col=0)
    df.index = [str(x).strip() for x in df.index]
    df.columns = [str(x).strip() for x in df.columns]

    values = df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if values.shape[0] != values.shape[1]:
        raise ValueError(f"The lag matrix must be square, but got shape {values.shape}.")

    if MASK_DIAGONAL:
        values = values.copy()
        np.fill_diagonal(values, np.nan)

    return df.index.tolist(), df.columns.tolist(), values


def add_grid_lines(ax, n_rows, n_cols):
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.65)
    ax.tick_params(which="minor", bottom=False, left=False)


def annotate_heatmap(ax, values):
    n_rows, n_cols = values.shape
    for i in range(n_rows):
        for j in range(n_cols):
            if np.isnan(values[i, j]):
                continue
            ax.text(
                j, i, f"{int(round(values[i, j]))}",
                ha="center", va="center",
                fontsize=FONT_TEXT,
                color="black"
            )


# =============================================================================
# 4. Main plotting
# =============================================================================

def main():
    row_labels, col_labels, values = load_lag_matrix(INPUT_CSV)

    n_rows, n_cols = values.shape

    # Discrete normalization: each integer lag has one color interval.
    bounds = np.arange(LAG_MIN - 0.5, LAG_MAX + 1.5, 1.0)
    norm = BoundaryNorm(bounds, LAG_CMAP.N)

    # Handle NaN color if diagonal is masked.
    cmap = LAG_CMAP.copy()
    cmap.set_bad(color="white")

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=600)
    gs = fig.add_gridspec(
        1, 1,
        left=0.130, right=0.935,
        bottom=0.130, top=0.900
    )

    ax = fig.add_subplot(gs[0, 0])

    im = ax.imshow(values, cmap=cmap, norm=norm, aspect="equal")

    # Axis ticks and labels
    ax.set_xticks(np.arange(n_cols))
    ax.set_yticks(np.arange(n_rows))
    ax.set_xticklabels(
        col_labels,
        fontsize=FONT_TICK,
        rotation=45,
        ha="right",
        rotation_mode="anchor"
    )
    ax.set_yticklabels(row_labels, fontsize=FONT_TICK)

    ax.tick_params(axis="x", top=False, bottom=True, labeltop=False, labelbottom=True,
                   width=TICK_LW, length=TICK_LEN, pad=2)
    ax.tick_params(axis="y", width=TICK_LW, length=TICK_LEN, pad=2)

    ax.set_xlabel("")
    ax.set_ylabel("")

    add_grid_lines(ax, n_rows, n_cols)

    if ANNOTATE_VALUES:
        annotate_heatmap(ax, values)

    for spine in ax.spines.values():
        spine.set_linewidth(AXIS_LW)

    os.makedirs(DATA_DIR, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=800, bbox_inches="tight")
    fig.savefig(OUT_PDF, bbox_inches="tight")
    plt.close(fig)

    print(f"Figure saved to:\n{OUT_PNG}\n{OUT_PDF}")


if __name__ == "__main__":
    main()
