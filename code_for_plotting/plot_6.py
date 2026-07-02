import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.colors import Normalize
from matplotlib.ticker import FormatStrFormatter, MultipleLocator

# =============================
# 0) Global style
# =============================
mpl.rcParams["font.family"] = "Arial"
mpl.rcParams["font.sans-serif"] = ["Arial"]
mpl.rcParams["axes.unicode_minus"] = False

# -----------------------------
# 1) Paths
# -----------------------------
base_dir = r"F:\paper 4\第三次计算\绘图\4.3-1"

pth_xlsx = os.path.join(base_dir, "4.3-1.xlsx")

out_png = os.path.join(base_dir, "4.3-1_heatmap_best_model.png")
out_pdf = os.path.join(base_dir, "4.3-1_heatmap_best_model.pdf")

# -----------------------------
# 2) Figure and style settings
# -----------------------------
fig_w = 7
fig_h = 5

# Heatmap style
cmap_heat = "YlGnBu"

# If the three heatmaps represent comparable values, set True.
# If they represent different indicators, set False.
USE_COMMON_HEATMAP_SCALE = False

# Whether to display numbers inside heatmap cells.
ANNOTATE_HEATMAP = False

# Font sizes
axis_label_fontsize = 11
tick_fontsize = 8.5
title_fontsize = 10
cbar_tick_fontsize = 9
annotation_fontsize = 6.5
CBAR_TICK_INTERVALS = [0.1, 0.1, 0.2]

# Line and frame style
frame_lw = 0.8
tick_lw = 0.6
tick_len = 3

# Best-model panel style
best_grid_color = "#D9D9D9"
best_grid_lw = 0.45

# Best-model square marker style
best_marker_size = 130
best_marker = "s"
best_marker_color = "#2CCCD2"
best_marker_edgecolor = "black"
best_marker_lw = 0.45

# Panel label style
PANEL_LABEL_FONTSIZE = 11
PANEL_LABEL_DY = 0.001

# -----------------------------
# 3) Read Excel data
# -----------------------------
# Read without header because each data block has its own station-name row.
df_raw = pd.read_excel(pth_xlsx, header=None)

# Excel row ranges, converted to Python zero-based half-open intervals:
# 1-6  -> 0:6
# 8-13 -> 7:13
# 15-20 -> 14:20
block_ranges = [
    (0, 6),
    (7, 13),
    (14, 20)
]


def read_block(df, row_start, row_end):
    block = df.iloc[row_start:row_end, :].copy()

    stations = block.iloc[0, 1:].dropna().astype(str).tolist()
    n_stations = len(stations)

    models = block.iloc[1:, 0].dropna().astype(str).tolist()
    n_models = len(models)

    values = block.iloc[1:1+n_models, 1:1+n_stations].copy()
    values = values.apply(pd.to_numeric, errors="coerce")

    if values.shape != (n_models, n_stations):
        raise ValueError(
            f"Unexpected block shape at Excel rows {row_start + 1}-{row_end}. "
            f"Expected ({n_models}, {n_stations}), got {values.shape}."
        )

    return stations, models, values.to_numpy(dtype=float)


blocks = [read_block(df_raw, s, e) for s, e in block_ranges]

station_names = blocks[0][0]
model_names = blocks[0][1]

# Basic consistency check
for idx, (stations_i, models_i, values_i) in enumerate(blocks, start=1):
    if stations_i != station_names:
        raise ValueError(f"Station names in block {idx} are inconsistent with block 1.")
    if models_i != model_names:
        raise ValueError(f"Model names in block {idx} are inconsistent with block 1.")

n_models = len(model_names)
n_stations = len(station_names)

# -----------------------------
# 4) Color scale setup
# -----------------------------
if USE_COMMON_HEATMAP_SCALE:
    all_values = np.concatenate([b[2].ravel() for b in blocks])
    all_values = all_values[np.isfinite(all_values)]
    common_norm = Normalize(vmin=float(np.nanmin(all_values)), vmax=float(np.nanmax(all_values)))
    norms = [common_norm, common_norm, common_norm]
else:
    norms = []
    for _, _, values_i in blocks:
        norms.append(
            Normalize(
                vmin=float(np.nanmin(values_i)),
                vmax=float(np.nanmax(values_i))
            )
        )

# -----------------------------
# 5) Best model statistics based on rows 1-6 only
# -----------------------------
# First block values: shape = 5 models x 13 stations
values_first = blocks[0][2]

# Higher value is regarded as better.
# If your metric is error-type and smaller is better, replace nanargmax with nanargmin.
best_model_idx = np.nanargmax(values_first, axis=0)
best_model_names = [model_names[i] for i in best_model_idx]

# -----------------------------
# 6) Draw figure
# -----------------------------
fig = plt.figure(figsize=(fig_w, fig_h), dpi=300)

gs = fig.add_gridspec(
    nrows=3,
    ncols=2,
    width_ratios=[2.55, 1.2],
    height_ratios=[1.0, 1.0, 1.0],
    wspace=0.30,
    hspace=0.44   # smaller value -> three heatmaps are closer vertically
)

heat_axes = [fig.add_subplot(gs[i, 0]) for i in range(3)]
ax_best = fig.add_subplot(gs[:, 1])

# -----------------------------
# 6.1) Left column: three heatmaps
# -----------------------------
for i, ax in enumerate(heat_axes):
    stations_i, models_i, values_i = blocks[i]

    im = ax.imshow(
        values_i,
        cmap=cmap_heat,
        norm=norms[i],
        aspect="auto",
        interpolation="nearest"
    )

    ax.set_xticks(np.arange(n_stations))
    ax.set_xticklabels(station_names, rotation=35, ha="right", fontsize=tick_fontsize)

    ax.set_yticks(np.arange(n_models))
    ax.set_yticklabels(model_names, fontsize=tick_fontsize)

    ax.tick_params(axis="both", which="major", width=tick_lw, length=tick_len)

    # ax.set_title(heatmap_titles[i], fontsize=title_fontsize, pad=4)

    # Cell boundaries
    ax.set_xticks(np.arange(-0.5, n_stations, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_models, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.55)
    ax.tick_params(which="minor", bottom=False, left=False)

    for sp in ax.spines.values():
        sp.set_linewidth(frame_lw)
        sp.set_color("black")

    if ANNOTATE_HEATMAP:
        for r in range(n_models):
            for c in range(n_stations):
                val = values_i[r, c]
                if np.isfinite(val):
                    ax.text(
                        c,
                        r,
                        f"{val:.2f}",
                        ha="center",
                        va="center",
                        fontsize=annotation_fontsize,
                        color="black"
                    )

    cbar = fig.colorbar(
        im,
        ax=ax,
        orientation="vertical",
        fraction=0.02,
        pad=0.015,
        extend="min"
    )

    # Set colorbar tick interval
    cbar.ax.yaxis.set_major_locator(MultipleLocator(CBAR_TICK_INTERVALS[i]))

    # Set colorbar decimal format
    cbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))

    cbar.ax.tick_params(labelsize=cbar_tick_fontsize, width=0.5, length=2)

# Common axis labels for left column
# heat_axes[1].set_ylabel("Model", fontsize=axis_label_fontsize)
# heat_axes[2].set_xlabel("Station", fontsize=axis_label_fontsize)

# -----------------------------
# 6.2) Right column: best model marker plot
# -----------------------------
ax_best.set_xlim(-0.5, n_models - 0.5)
ax_best.set_ylim(-0.5, n_stations - 0.5)
ax_best.invert_yaxis()

ax_best.set_xticks(np.arange(n_models))
ax_best.set_xticklabels(model_names, rotation=45, ha="right", fontsize=tick_fontsize)

ax_best.set_yticks(np.arange(n_stations))
ax_best.set_yticklabels(station_names, fontsize=tick_fontsize)

# ax_best.set_xlabel("Model", fontsize=axis_label_fontsize)
# ax_best.set_ylabel("Station", fontsize=axis_label_fontsize)
# ax_best.set_title("Best model based on rows 1-6", fontsize=title_fontsize, pad=4)

# Light grid to show empty candidate cells
for x in np.arange(-0.5, n_models, 1):
    ax_best.axvline(x=x, color=best_grid_color, linewidth=best_grid_lw, zorder=0)
for y in np.arange(-0.5, n_stations, 1):
    ax_best.axhline(y=y, color=best_grid_color, linewidth=best_grid_lw, zorder=0)

# Mark best-model positions using small squares.
# Other cells remain empty.
for station_i, model_i in enumerate(best_model_idx):
    ax_best.scatter(
        model_i,
        station_i,
        s=best_marker_size,
        marker=best_marker,
        color=best_marker_color,
        edgecolors=best_marker_edgecolor,
        linewidths=best_marker_lw,
        zorder=3
    )

ax_best.tick_params(
    axis="both",
    which="major",
    width=tick_lw,
    length=tick_len
)

ax_best.tick_params(
    axis="x",
    which="major",
    pad=2
)

for sp in ax_best.spines.values():
    sp.set_linewidth(frame_lw)
    sp.set_color("black")

# -----------------------------
# 7) Save
# -----------------------------
# Increase left margin to avoid clipping model names;
# this also shifts the left heatmap column slightly to the right.
# Reduce hspace in GridSpec above to make three heatmaps closer vertically.
fig.subplots_adjust(left=0.112, right=0.98, top=0.95, bottom=0.13)

# -----------------------------
# 7.1) Panel labels outside axes
# -----------------------------
panel_label_items = [
    (heat_axes[0], "a"),
    (heat_axes[1], "b"),
    (heat_axes[2], "c"),
    (ax_best, "d")
]

# a、b、c 共用
PANEL_LABEL_DX_ABC = -0.3
PANEL_LABEL_DY_ABC = 0.001

# d 单独设置
PANEL_LABEL_DX_D = -0.073
PANEL_LABEL_DY_D = 0.001

for ax_i, label_i in panel_label_items:
    bbox = ax_i.get_position()

    if label_i in ["(a)", "(b)", "(c)"]:
        dx = PANEL_LABEL_DX_ABC
        dy = PANEL_LABEL_DY_ABC
    else:
        dx = PANEL_LABEL_DX_D
        dy = PANEL_LABEL_DY_D

    fig.text(
        bbox.x0 + dx,
        bbox.y1 + dy,
        label_i,
        ha="left",
        va="bottom",
        fontsize=PANEL_LABEL_FONTSIZE,
        fontweight="bold"
    )

fig.savefig(out_png, dpi=1000)
fig.savefig(out_pdf)
plt.close(fig)

print("Done!")
print("Station names:", station_names)
print("Model names:", model_names)
print("Best model for each station:")
for st, bm in zip(station_names, best_model_names):
    print(f"  {st}: {bm}")
print("PNG:", out_png)
print("PDF:", out_pdf)
