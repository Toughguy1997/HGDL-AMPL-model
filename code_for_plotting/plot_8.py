
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.colors import Normalize
from matplotlib.ticker import MultipleLocator, FormatStrFormatter, MaxNLocator
from matplotlib.gridspec import GridSpec
from scipy import stats

# =============================
# 0) Global style
# =============================
mpl.rcParams["font.family"] = "Arial"
mpl.rcParams["font.sans-serif"] = ["Arial"]
mpl.rcParams["axes.unicode_minus"] = False

# -----------------------------
# 1) Paths
# -----------------------------
base_dir = r"F:\paper 4\第三次计算\绘图\4.4-1"

# If the hard-coded Windows folder is unavailable, use the folder where this script is located.
if not os.path.isdir(base_dir):
    base_dir = os.path.dirname(os.path.abspath(__file__))


def find_existing_file(base_dir, candidates, fallback_keyword=None, suffix=".xlsx"):
    """Find a file in base_dir by candidate names, with an optional keyword fallback."""
    for name in candidates:
        p = os.path.join(base_dir, name)
        if os.path.exists(p):
            return p

    if fallback_keyword is not None and os.path.isdir(base_dir):
        matched = [
            f for f in os.listdir(base_dir)
            if f.lower().endswith(suffix.lower()) and fallback_keyword in f
        ]
        if matched:
            return os.path.join(base_dir, matched[0])

    raise FileNotFoundError(
        "Cannot find any of the following files in {}:\n{}".format(
            base_dir,
            "\n".join(candidates)
        )
    )


pth_xlsx = find_existing_file(
    base_dir,
    candidates=[
        "训练期各站点物理损失值与权重.xlsx",
        "训练期各站点物理损失值与权重 - 副本.xlsx"
    ],
    fallback_keyword="训练期各站点物理损失值与权重"
)

pth_xlsx_de = find_existing_file(
    base_dir,
    candidates=["图de数据.xlsx"],
    fallback_keyword="图de数据"
)

out_png = os.path.join(base_dir, "4.4-1_training_loss_weight_physical_loss_with_de_shared_x.png")
out_pdf = os.path.join(base_dir, "4.4-1_training_loss_weight_physical_loss_with_de_shared_x.pdf")

# -----------------------------
# 2) Figure and style settings
# -----------------------------
fig_w = 7.5
fig_h = 5.7

# Fonts
axis_label_fontsize = 11
tick_fontsize = 10.5
cbar_tick_fontsize = 9.5
heatmap_y_tick_fontsize = 9.5
panel_label_fontsize = 11
legend_fontsize = 9.5
annotation_fontsize = 8.5

# Lines and frame
frame_lw = 0.8
tick_lw = 0.6
tick_len = 3

# Heatmap settings
cmap_a = "RdPu"
cmap_b = "PuBuGn"

# If True, stations are displayed as GW1-GW13 whenever all columns exist.
REORDER_STATIONS_AS_GW1_TO_GW13 = True
station_order = [f"GW{i}" for i in range(1, 14)]

# Heatmap colorbar tick settings. Set to None to use automatic ticks.
CBAR_A_INTERVAL = 0.2
CBAR_B_INTERVAL = 0.4

# Epoch ticks
EPOCH_MAJOR_INTERVAL = 5

# Panel labels
PANEL_LABEL_DX = -0.075
PANEL_LABEL_DY = -0.012

# Line plot colors
line_colors = ["#CB0505", "#33B1E5", "#F89217"]
line_labels = ["Training loss", "Validation loss", "Weight"]
ci_alpha = 0.30
line_lw = 1

# Scatter settings for panels (d) and (e)
scatter_color_d = "#FFC919"
scatter_color_e = "#02B6F2"
scatter_size = 55
fit_lw = 1
fit_ci_alpha = 0.25
scatter_edge_lw = 0.7

SHOW_LINE_LEGEND = True
ANNOTATE_SCATTER_POINTS = False

# Layout settings
# These parameters allow independent control of the left-column and right-column spacing.
# - COLUMN_WIDTH_RATIOS controls the relative widths of the left column (a/b/c) and right column (d/e).
# - COLUMN_WSPACE controls the horizontal distance between the two columns.
# - LEFT_HSPACE controls the vertical spacing among panels (a), (b), and (c).
# - RIGHT_HSPACE controls the vertical spacing between panels (d) and (e).
# - LEFT_HEIGHT_RATIOS controls the relative heights of panels (a), (b), and (c).
# - RIGHT_HEIGHT_RATIOS controls the relative heights of panels (d) and (e).
COLUMN_WIDTH_RATIOS = [1.75, 1.00]
COLUMN_WSPACE = 0.42
LEFT_HEIGHT_RATIOS = [1.0, 1.0, 1.0]
RIGHT_HEIGHT_RATIOS = [1.0, 1.0]
LEFT_HSPACE = 0.11
RIGHT_HSPACE = 0.2

DE_COMMON_X_TICKS = [0.00, 0.06, 0.12, 0.18, 0.24]
DE_COMMON_X_TICK_LABELS = ["0", "0.06", "0.12", "0.18", "0.24"]
DE_COMMON_XLIM = (0.00, 0.24)
DE_COMMON_XLABEL = "Late-stage station data loss"

# -----------------------------
# 3) Helper functions
# -----------------------------
def clean_columns(df):
    df = df.copy()
    df.columns = [str(c).strip().replace("\n", " ") for c in df.columns]
    return df


def read_station_epoch_sheet(path, sheet_name):
    """
    Read a sheet whose first column is epoch and the remaining columns are stations.

    Return:
        epochs: 1D array
        stations: list[str]
        values_station_by_epoch: array, shape = n_stations x n_epochs
    """
    df = pd.read_excel(path, sheet_name=sheet_name)
    df = clean_columns(df)

    epoch_col = df.columns[0]
    station_cols = list(df.columns[1:])

    df[epoch_col] = pd.to_numeric(df[epoch_col], errors="coerce")
    for c in station_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=[epoch_col]).copy()

    # Reorder stations to GW1-GW13 if possible.
    if REORDER_STATIONS_AS_GW1_TO_GW13 and all(s in station_cols for s in station_order):
        station_cols = station_order

    epochs = df[epoch_col].to_numpy(dtype=float)
    values = df[station_cols].to_numpy(dtype=float).T

    return epochs, station_cols, values


def add_heatmap(ax, epochs, stations, values, cmap, cbar_interval=None):
    """Draw heatmap with x-axis in epoch coordinates and y-axis as station names."""
    x0 = float(np.nanmin(epochs))
    x1 = float(np.nanmax(epochs))

    im = ax.imshow(
        values,
        cmap=cmap,
        norm=Normalize(vmin=float(np.nanmin(values)), vmax=float(np.nanmax(values))),
        aspect="auto",
        interpolation="nearest",
        extent=[x0 - 0.5, x1 + 0.5, len(stations) - 0.5, -0.5]
    )

    ax.set_yticks(np.arange(len(stations)))

    # Keep all y-axis tick marks, but label every other station.
    ytick_labels = [station if idx % 2 == 0 else "" for idx, station in enumerate(stations)]
    ax.set_yticklabels(ytick_labels, fontsize=heatmap_y_tick_fontsize, rotation=0, va="center")

    ax.xaxis.set_major_locator(MultipleLocator(EPOCH_MAJOR_INTERVAL))
    ax.tick_params(axis="x", which="major", labelsize=tick_fontsize, width=tick_lw, length=tick_len)
    ax.tick_params(axis="y", which="major", labelsize=heatmap_y_tick_fontsize, width=tick_lw, length=tick_len)

    for sp in ax.spines.values():
        sp.set_linewidth(frame_lw)
        sp.set_color("black")

    cax = ax.inset_axes([1.015, 0.00, 0.030, 1.00])
    cbar = plt.colorbar(im, cax=cax, orientation="vertical", extend="min")

    if cbar_interval is not None:
        cbar.ax.yaxis.set_major_locator(MultipleLocator(cbar_interval))
    else:
        cbar.ax.yaxis.set_major_locator(MaxNLocator(nbins=5))

    cbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    cbar.ax.tick_params(labelsize=cbar_tick_fontsize, width=0.5, length=2)

    return im, cbar


def read_physical_loss_sheet(path, sheet_name="物理损失"):

    df = pd.read_excel(path, sheet_name=sheet_name)
    df = clean_columns(df)

    if df.shape[1] < 4:
        raise ValueError(f'Sheet "{sheet_name}" should contain at least 4 columns.')

    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=[df.columns[0]]).copy()
    epoch = df.iloc[:, 0].to_numpy(dtype=float)

    groups = []

    # Original 10-column format with confidence intervals.
    if df.shape[1] >= 10:
        group_col_ranges = [(1, 4), (4, 7), (7, 10)]
        for gi, (start, end) in enumerate(group_col_ranges):
            groups.append({
                "label": line_labels[gi],
                "mean": df.iloc[:, start].to_numpy(dtype=float),
                "lower": df.iloc[:, start + 1].to_numpy(dtype=float),
                "upper": df.iloc[:, start + 2].to_numpy(dtype=float)
            })
    else:
        # Current 4-column format without confidence intervals.
        for gi in range(3):
            groups.append({
                "label": line_labels[gi],
                "mean": df.iloc[:, gi + 1].to_numpy(dtype=float),
                "lower": None,
                "upper": None
            })

    return epoch, groups


def read_de_data(path):

    df = pd.read_excel(path, sheet_name=0)
    df = clean_columns(df)

    if df.shape[1] < 7:
        raise ValueError("图de数据.xlsx should contain at least 7 columns: A-G.")

    label_d = df.iloc[:, 0].astype(str).to_numpy()
    x_d = pd.to_numeric(df.iloc[:, 1], errors="coerce").to_numpy(dtype=float)
    y_d = pd.to_numeric(df.iloc[:, 2], errors="coerce").to_numpy(dtype=float)

    label_e = df.iloc[:, 4].astype(str).to_numpy()
    x_e = pd.to_numeric(df.iloc[:, 5], errors="coerce").to_numpy(dtype=float)
    y_e = pd.to_numeric(df.iloc[:, 6], errors="coerce").to_numpy(dtype=float)

    return (label_d, x_d, y_d), (label_e, x_e, y_e)


def format_p_value(p):
    if not np.isfinite(p):
        return r"$p$ = NA"
    if p < 0.001:
        return r"$p$ < 0.001"
    return rf"$p$ = {p:.3f}"


def add_linear_fit_with_ci(ax, x, y, color, x_grid=None):

    mask = np.isfinite(x) & np.isfinite(y)
    x = np.asarray(x[mask], dtype=float)
    y = np.asarray(y[mask], dtype=float)

    if x.size < 3 or np.nanmax(x) == np.nanmin(x):
        return np.nan, np.nan

    if x_grid is None:
        x_pad = (np.nanmax(x) - np.nanmin(x)) * 0.05
        x_grid = np.linspace(np.nanmin(x) - x_pad, np.nanmax(x) + x_pad, 200)

    slope, intercept = np.polyfit(x, y, 1)
    y_fit = intercept + slope * x_grid

    y_hat = intercept + slope * x
    residuals = y - y_hat
    n = len(x)
    dof = n - 2
    s_err = np.sqrt(np.sum(residuals ** 2) / dof)
    x_mean = np.mean(x)
    sxx = np.sum((x - x_mean) ** 2)

    if sxx > 0 and dof > 0:
        t_val = stats.t.ppf(0.975, dof)
        ci = t_val * s_err * np.sqrt(1.0 / n + (x_grid - x_mean) ** 2 / sxx)
        ax.fill_between(x_grid, y_fit - ci, y_fit + ci, color=color, alpha=fit_ci_alpha, linewidth=0.0, zorder=1)

    #ax.plot(x_grid, y_fit, color=color, linewidth=fit_lw, alpha=0.95, zorder=3)
    ax.plot(x_grid, y_fit, color="black", linewidth=fit_lw, alpha=0.95, zorder=3)

    return slope, intercept


def format_linear_equation(slope, intercept):
    if not (np.isfinite(slope) and np.isfinite(intercept)):
        return r"$y = Ax + b$"

    sign = "+" if intercept >= 0 else "-"
    return rf"$y = {slope:.2f}x {sign} {abs(intercept):.2f}$"


def add_correlation_scatter(
    ax, labels, x, y, color, xlabel, ylabel, annotation_mode,
    x_ticks=None, x_tick_labels=None, xlim=None
):
    """Draw scatter plot with linear fit, 95% CI, and correlation annotations."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    labels = np.asarray(labels)[mask]
    x = x[mask]
    y = y[mask]

    ax.scatter(
        x, y,
        s=scatter_size,
        color=color,
        edgecolor="black",
        linewidth=scatter_edge_lw,
        alpha=0.95,
        zorder=4
    )

    slope, intercept = add_linear_fit_with_ci(ax, x, y, color=color)
    fit_equation = format_linear_equation(slope, intercept)

    if ANNOTATE_SCATTER_POINTS:
        for lab, xi, yi in zip(labels, x, y):
            ax.text(xi, yi, str(lab), fontsize=7.5, ha="left", va="bottom")

    # Correlations
    pearson_r, pearson_p = stats.pearsonr(x, y)
    spearman_r, spearman_p = stats.spearmanr(x, y)

    if annotation_mode == "spearman_only":
        text = (
            f"{fit_equation}\n"
            rf"$\rho$ = {spearman_r:.3f}, {format_p_value(spearman_p)}"
        )
    elif annotation_mode == "pearson_and_spearman":
        text = (
                f"{fit_equation}\n"
                rf"$r$ = {pearson_r:.3f}, {format_p_value(pearson_p)}" + "\n" +
                rf"$\rho$ = {spearman_r:.3f}, {format_p_value(spearman_p)}"
        )
    else:
        raise ValueError("Unknown annotation_mode.")

    ax.text(
        0.06, 0.955,
        text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=annotation_fontsize,
        linespacing=1.45,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.78)
    )

    ax.set_xlabel(xlabel, fontsize=axis_label_fontsize, labelpad=2)
    ax.set_ylabel(ylabel, fontsize=axis_label_fontsize, labelpad=2)

    ax.tick_params(axis="both", which="major", labelsize=tick_fontsize, width=tick_lw, length=tick_len)

    if x_ticks is not None:
        ax.set_xticks(x_ticks)
        if x_tick_labels is not None:
            ax.set_xticklabels(x_tick_labels, fontsize=tick_fontsize)
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))

    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))

    for sp in ax.spines.values():
        sp.set_linewidth(frame_lw)
        sp.set_color("black")

    ax.grid(False)

    # Add a little data padding unless a fixed x-limit is requested.
    if x.size > 1:
        x_rng = np.nanmax(x) - np.nanmin(x)
        y_rng = np.nanmax(y) - np.nanmin(y)

        if xlim is not None:
            ax.set_xlim(xlim)
        else:
            ax.set_xlim(np.nanmin(x) - 0.08 * x_rng, np.nanmax(x) + 0.08 * x_rng)

        ax.set_ylim(np.nanmin(y) - 0.10 * y_rng, np.nanmax(y) + 0.10 * y_rng)

    return {
        "pearson_r": pearson_r,
        "pearson_p": pearson_p,
        "spearman_r": spearman_r,
        "spearman_p": spearman_p,
        "slope": slope,
        "intercept": intercept,
        "n": len(x)
    }

# -----------------------------
# 4) Read data
# -----------------------------
epochs_a, stations_a, values_a = read_station_epoch_sheet(
    pth_xlsx,
    "Dataonly训练期各站点损失值"
)

epochs_b, stations_b, values_b = read_station_epoch_sheet(
    pth_xlsx,
    "自适应损失训练期数据损失项权重"
)

epochs_c, physical_groups = read_physical_loss_sheet(
    pth_xlsx,
    "物理损失"
)

(panel_d_labels, panel_d_x, panel_d_y), (panel_e_labels, panel_e_x, panel_e_y) = read_de_data(pth_xlsx_de)

# -----------------------------
# 4.1) Common x-axis range for panels (a), (b), and (c)
# -----------------------------
common_epoch_min = float(np.nanmin([np.nanmin(epochs_a), np.nanmin(epochs_b)]))
common_epoch_max = float(np.nanmax([np.nanmax(epochs_a), np.nanmax(epochs_b)]))
common_xlim = (common_epoch_min - 0.5, common_epoch_max + 0.5)

# -----------------------------
# 5) Draw figure
# -----------------------------
fig = plt.figure(figsize=(fig_w, fig_h), dpi=300)

# Use nested GridSpec so the left column and right column can be adjusted independently.
# The left column contains panels (a), (b), and (c); the right column contains panels (d) and (e).
outer_gs = GridSpec(
    nrows=1,
    ncols=2,
    figure=fig,
    width_ratios=COLUMN_WIDTH_RATIOS,
    wspace=COLUMN_WSPACE
)

left_gs = outer_gs[0, 0].subgridspec(
    nrows=3,
    ncols=1,
    height_ratios=LEFT_HEIGHT_RATIOS,
    hspace=LEFT_HSPACE
)

right_gs = outer_gs[0, 1].subgridspec(
    nrows=2,
    ncols=1,
    height_ratios=RIGHT_HEIGHT_RATIOS,
    hspace=RIGHT_HSPACE
)

ax_a = fig.add_subplot(left_gs[0, 0])
ax_b = fig.add_subplot(left_gs[1, 0])
ax_c = fig.add_subplot(left_gs[2, 0])
ax_d = fig.add_subplot(right_gs[0, 0])
ax_e = fig.add_subplot(right_gs[1, 0])

# -----------------------------
# 5.1) Panel (a): heatmap
# -----------------------------
im_a, cbar_a = add_heatmap(
    ax=ax_a,
    epochs=epochs_a,
    stations=stations_a,
    values=values_a,
    cmap=cmap_a,
    cbar_interval=CBAR_A_INTERVAL
)
ax_a.set_ylabel("")
ax_a.set_xlim(common_xlim)
ax_a.tick_params(axis="x", labelbottom=False)

# -----------------------------
# 5.2) Panel (b): heatmap
# -----------------------------
im_b, cbar_b = add_heatmap(
    ax=ax_b,
    epochs=epochs_b,
    stations=stations_b,
    values=values_b,
    cmap=cmap_b,
    cbar_interval=CBAR_B_INTERVAL
)
ax_b.set_ylabel("")
ax_b.set_xlim(common_xlim)
ax_b.set_xlabel("")
ax_b.tick_params(axis="x", labelbottom=False)

# -----------------------------
# 5.3) Panel (c): physical loss and weight
# -----------------------------
ax_c2 = ax_c.twinx()

# Group 1 and group 2: left y-axis
for i in [0, 1]:
    group = physical_groups[i]
    color = line_colors[i]

    if group["lower"] is not None and group["upper"] is not None:
        ax_c.fill_between(
            epochs_c,
            group["lower"],
            group["upper"],
            color=color,
            alpha=ci_alpha,
            linewidth=0.0,
            zorder=1
        )

    ax_c.plot(
        epochs_c,
        group["mean"],
        color=color,
        linewidth=line_lw,
        label=group["label"],
        zorder=3
    )

# Group 3: right y-axis
physical_weight_group = physical_groups[2]
color = line_colors[2]

if physical_weight_group["lower"] is not None and physical_weight_group["upper"] is not None:
    ax_c2.fill_between(
        epochs_c,
        physical_weight_group["lower"],
        physical_weight_group["upper"],
        color=color,
        alpha=ci_alpha,
        linewidth=0.0,
        zorder=1
    )

ax_c2.plot(
    epochs_c,
    physical_weight_group["mean"],
    color=color,
    linewidth=line_lw,
    label=physical_weight_group["label"],
    zorder=3
)

ax_c.set_xlim(common_xlim)
ax_c.set_xlabel("Epoch", fontsize=axis_label_fontsize, labelpad=2)
ax_c.set_ylabel("Physical loss", fontsize=axis_label_fontsize)
ax_c2.set_ylabel("Physical loss weight", fontsize=axis_label_fontsize)

ax_c.xaxis.set_major_locator(MultipleLocator(EPOCH_MAJOR_INTERVAL))
ax_c.tick_params(axis="both", which="major", labelsize=tick_fontsize, width=tick_lw, length=tick_len)
ax_c2.tick_params(axis="y", which="major", labelsize=tick_fontsize, width=tick_lw, length=tick_len)

ax_c.yaxis.set_major_locator(MaxNLocator(nbins=6))
ax_c.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
ax_c2.yaxis.set_major_locator(MaxNLocator(nbins=5))
ax_c2.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

for sp in ax_c.spines.values():
    sp.set_linewidth(frame_lw)
    sp.set_color("black")

for sp in ax_c2.spines.values():
    sp.set_linewidth(frame_lw)
    sp.set_color("black")

ax_c.grid(False)

if SHOW_LINE_LEGEND:
    lines1, labels1 = ax_c.get_legend_handles_labels()
    lines2, labels2 = ax_c2.get_legend_handles_labels()
    ax_c.legend(
        lines1 + lines2,
        labels1 + labels2,
        frameon=False,
        fontsize=legend_fontsize,
        loc="upper right",
        bbox_to_anchor=(1.01, 0.83),
        handlelength=1.55,
        handletextpad=0.35,
        borderaxespad=0.25,
        labelspacing=0.30
    )

# -----------------------------
# 5.4) Panel (d): correlation between first-epoch and late-stage station losses
# -----------------------------
stats_d = add_correlation_scatter(
    ax=ax_d,
    labels=panel_d_labels,
    # Panel (d) is adjusted to use late-stage data loss as the shared x-axis.
    x=panel_d_y,
    y=panel_d_x,
    color=scatter_color_d,
    xlabel="",
    ylabel="First-epoch station data loss",
    annotation_mode="spearman_only",
    x_ticks=DE_COMMON_X_TICKS,
    x_tick_labels=DE_COMMON_X_TICK_LABELS,
    xlim=DE_COMMON_XLIM
)

# -----------------------------
# 5.5) Panel (e): correlation between late-stage data loss and adaptive weight
# -----------------------------
stats_e = add_correlation_scatter(
    ax=ax_e,
    labels=panel_e_labels,
    x=panel_e_x,
    y=panel_e_y,
    color=scatter_color_e,
    xlabel=DE_COMMON_XLABEL,
    ylabel="Adaptive data loss weight",
    annotation_mode="pearson_and_spearman",
    x_ticks=DE_COMMON_X_TICKS,
    x_tick_labels=DE_COMMON_X_TICK_LABELS,
    xlim=DE_COMMON_XLIM
)

# -----------------------------
# 6) Layout adjustment and panel labels
# -----------------------------
fig.subplots_adjust(left=0.075, right=0.975, top=0.970, bottom=0.095)

# Align panel (c) with the main heatmap area of panels (a) and (b), not with colorbars.
pos_a = ax_a.get_position()
pos_c = ax_c.get_position()
ax_c.set_position([pos_c.x0, pos_c.y0, pos_a.x1 - pos_c.x0, pos_c.height])
ax_c2.set_position(ax_c.get_position())
ax_c.set_xlim(common_xlim)
ax_c.xaxis.set_major_locator(MultipleLocator(EPOCH_MAJOR_INTERVAL))

panel_label_items = [
    (ax_a, "a"),
    (ax_b, "b"),
    (ax_c, "c"),
    (ax_d, "d"),
    (ax_e, "e")
]

for ax_i, label_i in panel_label_items:
    bbox = ax_i.get_position()
    fig.text(
        bbox.x0 + PANEL_LABEL_DX,
        bbox.y1 + PANEL_LABEL_DY,
        label_i,
        ha="left",
        va="bottom",
        fontsize=panel_label_fontsize,
        fontweight="bold"
    )

# -----------------------------
# 7) Save
# -----------------------------
fig.savefig(out_png, dpi=800)
fig.savefig(out_pdf)
plt.close(fig)

print("Done!")
print("Input Excel:", pth_xlsx)
print("Panel d/e Excel:", pth_xlsx_de)
print("Common x-axis range:", common_xlim)
print("Panel d statistics:", stats_d)
print("Panel e statistics:", stats_e)
print("Output PNG:", out_png)
print("Output PDF:", out_pdf)
