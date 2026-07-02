import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from matplotlib.ticker import MaxNLocator, FormatStrFormatter, LogLocator, FuncFormatter
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter

# =============================================================================
# 0) Global style
# =============================================================================
mpl.rcParams["font.family"] = "Arial"
mpl.rcParams["font.sans-serif"] = ["Arial"]
mpl.rcParams["axes.unicode_minus"] = False

# =============================================================================
# 1) Paths
# =============================================================================
base_dir_44b = r"F:\paper 4\第三次计算\绘图\4.4-2"
base_dir_w1 = r"F:\paper 4\第三次计算\绘图\4.4-2"

# Local fallback paths for testing in the ChatGPT sandbox.
sandbox_dir = r"/mnt/data"

pth_fig44b_candidates = [
    os.path.join(base_dir_44b, "fig4.4b_calculation_results1.xlsx"), #results1是DynSt-STSC-AdaLoss和DynSt-STSC，results是DynSt-STSC-AdaLoss和DynSt
    os.path.join(base_dir_44b, "fig44b_calculation_results1.xlsx"),
    os.path.join(sandbox_dir, "fig4.4b_calculation_results1.xlsx"),
    os.path.join(sandbox_dir, "fig44b_calculation_results1.xlsx"),
]

pth_w1_candidates = [
    os.path.join(base_dir_w1, "w1损失1.xlsx"), #w1损失1是DynSt-STSC-AdaLoss和DynSt-STSC，w1损失是DynSt-STSC-AdaLoss和DynSt
    os.path.join(sandbox_dir, "w1损失1.xlsx"),
]


def first_existing_path(candidates, desc):
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        f"Cannot find {desc}. Tried:\n" + "\n".join(candidates)
    )


pth_fig44b = first_existing_path(pth_fig44b_candidates, "fig4.4b calculation Excel")
pth_w1 = first_existing_path(pth_w1_candidates, "W1 loss Excel")

out_dir = base_dir_w1 if os.path.isdir(base_dir_w1) else sandbox_dir
out_png = os.path.join(out_dir, "Fig_4_4b_transition_with_edge_W1_panels_logxy.png")
out_pdf = os.path.join(out_dir, "Fig_4_4b_transition_with_edge_W1_panels_logxy.pdf")

# =============================================================================
# 2) Figure and style settings
# =============================================================================
# Keep figure size and main layout settings from the original Fig. 4.4b script.
fig_w = 6.4
fig_h = 5

axis_label_fontsize = 11
tick_fontsize = 11
panel_label_fontsize = 11
legend_fontsize = 9
size_legend_fontsize = 9
size_legend_title_fontsize = 9
cbar_tick_fontsize = 9

frame_lw = 0.8
tick_lw = 0.6
tick_len = 3

# Colors from the original Fig. 4.4b style.
color_dynst = "#fcf3f9"
color_adaptive = "#E03B98"
edge_color = "black"
pos_color = "#F89217"
neg_color = "#2CCCD2"
neutral_color = "#D9D9D9"
bar_color = "#CB819E"
err_color = "black"

# Panel labels
PANEL_LABEL_DX = -0.095
PANEL_LABEL_DY = 0.00

# Scatter and arrow settings for Panel (a), unchanged.
edge_lw = 0.6
alpha_point = 0.86
arrow_alpha = 1
arrow_lw = 0.75
arrow_mutation_scale = 9

# Size mapping for NSE circles
marker_size_min = 50
marker_size_max = 200

# If physical loss has strong outliers, log y-scale makes the transition readable.
USE_LOG_X_FOR_PANEL_A = True
USE_LOG_Y_FOR_PANEL_A = True

# Bottom layout kept from the original Fig. 4.4b script.
BOTTOM_WIDTH_RATIOS = [1.05, 1.58]
HEIGHT_RATIOS = [1.3, 1.00]

# W1 violin/paired plot settings from Fig. 4.4c style.
violin_alpha = 0.72
violin_width = 0.55
box_width = 0.17
mean_marker_size = 20
mean_marker_edge_lw = 0.65
mean_marker_edge_color = "black"
mean_marker_face_color = "none"
line_lw = 0.70
line_alpha = 0.72
point_size = 38
point_alpha = 0.88
point_edge_lw = 0.55
line_neutral = "#888888"
COLOR_LINES_BY_IMPROVEMENT = True
SHOW_W1_COLORBAR = True
USE_LOG_Y_FOR_W1 = False

# =============================================================================
# 3) Helper functions
# =============================================================================

def clean_columns(df):
    df = df.copy()
    df.columns = [str(c).strip().replace("\n", " ") for c in df.columns]
    return df


def read_first_nonempty_sheet(path, min_cols=1):
    xl = pd.ExcelFile(path)
    for sh in xl.sheet_names:
        df = pd.read_excel(path, sheet_name=sh)
        if df.shape[0] > 0 and df.shape[1] >= min_cols:
            return sh, clean_columns(df)
    raise ValueError(f"No non-empty sheet with at least {min_cols} columns found in {path}")


def read_fig44b_wide(path):

    xl = pd.ExcelFile(path)
    sheet = "Fig44b_Wide" if "Fig44b_Wide" in xl.sheet_names else xl.sheet_names[0]
    df = pd.read_excel(path, sheet_name=sheet)
    df = clean_columns(df)

    new_required = [
        "Station", "DataLoss_DynSt_STSC", "PhysLoss_DynSt_STSC", "NSE_DynSt_STSC",
        "DataLoss_AdaLoss", "PhysLoss_AdaLoss", "NSE_AdaLoss"
    ]
    old_required = [
        "Station", "DataLoss_DynSt", "PhysLoss_DynSt", "NSE_DynSt",
        "DataLoss_AdaLoss", "PhysLoss_AdaLoss", "NSE_AdaLoss"
    ]

    if all(c in df.columns for c in new_required):
        out = df[new_required].copy()
        out.columns = [
            "Station", "DataLoss_Base", "PhysLoss_Base", "NSE_Base",
            "DataLoss_AdaLoss", "PhysLoss_AdaLoss", "NSE_AdaLoss"
        ]
    elif all(c in df.columns for c in old_required):
        out = df[old_required].copy()
        out.columns = [
            "Station", "DataLoss_Base", "PhysLoss_Base", "NSE_Base",
            "DataLoss_AdaLoss", "PhysLoss_AdaLoss", "NSE_AdaLoss"
        ]
    else:
        if df.shape[1] < 7:
            raise ValueError(
                "Fig44b data should contain at least 7 columns: "
                "station, baseline data loss, baseline physical W1 distance, baseline NSE, "
                "Adaptive data loss, Adaptive physical W1 distance, Adaptive NSE."
            )
        out = df.iloc[:, 0:7].copy()
        out.columns = [
            "Station", "DataLoss_Base", "PhysLoss_Base", "NSE_Base",
            "DataLoss_AdaLoss", "PhysLoss_AdaLoss", "NSE_AdaLoss"
        ]

    numeric_cols = [c for c in out.columns if c != "Station"]
    for c in numeric_cols:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out["Station"] = out["Station"].astype(str)
    out = out.dropna(subset=numeric_cols).copy()
    out["Delta_NSE"] = out["NSE_AdaLoss"] - out["NSE_Base"]
    return out

def read_w1_loss_table(path):

    xl = pd.ExcelFile(path)
    sheet = None
    df = None
    for sh in xl.sheet_names:
        temp = pd.read_excel(path, sheet_name=sh)
        if temp.shape[0] > 0 and temp.shape[1] >= 3:
            sheet = sh
            df = clean_columns(temp)
            break
    if df is None:
        raise ValueError("No valid sheet found. The workbook should contain at least 3 columns.")

    out = pd.DataFrame({
        "Edge": df.iloc[:, 0].astype(str),
        "Adaptive": pd.to_numeric(df.iloc[:, 1], errors="coerce"),
        "DynSt_STSC": pd.to_numeric(df.iloc[:, 2], errors="coerce"),
    })
    out = out.dropna(subset=["Adaptive", "DynSt_STSC"]).reset_index(drop=True)
    if out.empty:
        raise ValueError("No valid numeric W1-loss rows found in columns 2 and 3.")

    out["Improvement"] = out["DynSt_STSC"] - out["Adaptive"]
    return sheet, out


def scale_sizes(values, vmin=None, vmax=None, smin=marker_size_min, smax=marker_size_max):
    values = np.asarray(values, dtype=float)
    if vmin is None:
        vmin = np.nanmin(values)
    if vmax is None:
        vmax = np.nanmax(values)
    if not np.isfinite(vmin) or not np.isfinite(vmax) or abs(vmax - vmin) < 1e-12:
        return np.full_like(values, (smin + smax) / 2.0, dtype=float)
    z = (values - vmin) / (vmax - vmin)
    z = np.clip(z, 0.0, 1.0)
    return smin + z * (smax - smin)


def set_axis_style(ax):
    ax.tick_params(axis="both", which="major", labelsize=tick_fontsize, width=tick_lw, length=tick_len)
    for sp in ax.spines.values():
        sp.set_linewidth(frame_lw)
        sp.set_color("black")


def add_unfilled_boxplot(ax, data, positions):
    bp = ax.boxplot(
        data,
        positions=positions,
        widths=box_width,
        patch_artist=True,
        showfliers=False,
        whis=(5, 95),
        medianprops=dict(color="black", linewidth=0.85),
        boxprops=dict(facecolor="white", edgecolor="black", linewidth=0.75),
        whiskerprops=dict(color="black", linewidth=0.70),
        capprops=dict(color="none", linewidth=0.0),
        zorder=5
    )
    for patch in bp["boxes"]:
        patch.set_facecolor("white")
        patch.set_alpha(1.0)

    for cap in bp["caps"]:
        cap.set_visible(False)
    return bp


def marker_radius_points(scatter_size, marker_edge_lw=0.0):

    return 0.5 * np.sqrt(float(scatter_size)) + 0.5 * float(marker_edge_lw)



def positive_axis_limits(values, lower_mult=0.70, upper_mult=1.35, eps=1e-8):
    values = np.asarray(values, dtype=float)
    positive = values[np.isfinite(values) & (values > 0)]
    if positive.size == 0:
        raise ValueError("Log-scaled axes require positive data values, but no positive values were found.")
    return max(float(np.nanmin(positive)) * lower_mult, eps), float(np.nanmax(positive)) * upper_mult


def compact_log_tick(x, pos=None):
    if not np.isfinite(x) or x <= 0:
        return ""
    if x >= 100:
        return f"{x:.0f}"
    if x >= 10:
        return f"{x:.1f}"
    if x >= 1:
        return f"{x:.2f}".rstrip("0").rstrip(".")
    return f"{x:.2g}"


def compact_log_tick_hide_0005(x, pos=None):
    if np.isclose(x, 0.005, rtol=1e-8, atol=1e-12):
        return ""
    return compact_log_tick(x, pos)

def edge_to_edge_arrow_points(ax, x_start, y_start, x_end, y_end,
                              s_start, s_end, marker_edge_lw=0.0):

    fig = ax.figure
    pt_to_px = fig.dpi / 72.0

    p0 = ax.transData.transform((x_start, y_start))
    p1 = ax.transData.transform((x_end, y_end))
    vec = p1 - p0
    dist = np.hypot(vec[0], vec[1])

    if not np.isfinite(dist) or dist <= 1e-12:
        return (x_start, y_start), (x_end, y_end), False

    unit_vec = vec / dist
    r0_px = marker_radius_points(s_start, marker_edge_lw) * pt_to_px
    r1_px = marker_radius_points(s_end, marker_edge_lw) * pt_to_px

    # If two circles overlap or nearly overlap in display space, draw a very
    # short edge-to-edge arrow along the same direction to avoid reversed arrows.
    if dist <= (r0_px + r1_px):
        mid = 0.5 * (p0 + p1)
        tiny = max(0.5, 0.01 * dist)
        p0_edge = mid - unit_vec * tiny
        p1_edge = mid + unit_vec * tiny
    else:
        p0_edge = p0 + unit_vec * r0_px
        p1_edge = p1 - unit_vec * r1_px

    xy_start = ax.transData.inverted().transform(p0_edge)
    xy_end = ax.transData.inverted().transform(p1_edge)
    return tuple(xy_start), tuple(xy_end), True

# =============================================================================
# 4) Read data
# =============================================================================
df_tr = read_fig44b_wide(pth_fig44b)
w1_sheet_name, df_w1 = read_w1_loss_table(pth_w1)

# Common NSE range for circle sizes in panel (a)
all_nse = np.r_[df_tr["NSE_Base"].values, df_tr["NSE_AdaLoss"].values]
nse_min, nse_max = np.nanmin(all_nse), np.nanmax(all_nse)

sizes_dyn = scale_sizes(df_tr["NSE_Base"].values, nse_min, nse_max)
sizes_ada = scale_sizes(df_tr["NSE_AdaLoss"].values, nse_min, nse_max)

# Color norm for Delta NSE in panel (a)
delta_vals = df_tr["Delta_NSE"].values
vabs = max(abs(float(np.nanmin(delta_vals))), abs(float(np.nanmax(delta_vals))), 1e-6)
norm_delta = TwoSlopeNorm(vmin=-vabs, vcenter=0.0, vmax=vabs)
cmap_delta = LinearSegmentedColormap.from_list(
    "delta_nse_teal_gold_magenta",
    ["#0096A6", "#F2F2F2", "#B0005A"],
    N=256
)

# W1 data for panels (b) and (c)
dynst = df_w1["DynSt_STSC"].to_numpy(dtype=float)
adaptive = df_w1["Adaptive"].to_numpy(dtype=float)
improve = df_w1["Improvement"].to_numpy(dtype=float)

w1_plot_data = [dynst, adaptive]
w1_plot_labels = ["HGDL", "HGDL-AMPL"]
w1_plot_colors = [color_dynst, color_adaptive]

y_all_w1 = np.r_[dynst, adaptive]
if USE_LOG_Y_FOR_W1:
    y_min_w1 = max(float(np.nanmin(y_all_w1[y_all_w1 > 0])) * 0.75, 1e-8)
    y_max_w1 = float(np.nanmax(y_all_w1)) * 1.35
else:
    y_range_w1 = float(np.nanmax(y_all_w1) - np.nanmin(y_all_w1))
    y_pad_w1 = 0.10 * (y_range_w1 + 1e-12)
    y_min_w1 = max(0.0, float(np.nanmin(y_all_w1)) - y_pad_w1)
    y_max_w1 = float(np.nanmax(y_all_w1)) + y_pad_w1

vabs_imp = max(abs(float(np.nanmin(improve))), abs(float(np.nanmax(improve))), 1e-8)
norm_imp = TwoSlopeNorm(vmin=-vabs_imp, vcenter=0.0, vmax=vabs_imp)
cmap_imp = LinearSegmentedColormap.from_list(
    "w1_improvement_teal_gold_magenta",
    ["#0096A6", "#F2F2F2", "#B0005A"],
    N=256
)

# =============================================================================
# 5) Draw figure
# =============================================================================
fig = plt.figure(figsize=(fig_w, fig_h), dpi=300)
gs = gridspec.GridSpec(
    nrows=2,
    ncols=2,
    figure=fig,
    height_ratios=HEIGHT_RATIOS,
    width_ratios=BOTTOM_WIDTH_RATIOS,
    hspace=0.32,
    wspace=0.1
)

ax_a = fig.add_subplot(gs[0, :])
ax_b = fig.add_subplot(gs[1, 0])
ax_c = fig.add_subplot(gs[1, 1])

# -----------------------------------------------------------------------------
# Panel (a): 2D transition arrows
# -----------------------------------------------------------------------------
x0 = df_tr["DataLoss_Base"].values
y0 = df_tr["PhysLoss_Base"].values
x1 = df_tr["DataLoss_AdaLoss"].values
y1 = df_tr["PhysLoss_AdaLoss"].values

# Axis scale and limits.
# Panel (a) uses double-log axes because both coordinates are positive error
# diagnostics and are usually right-skewed. This expands the dense lower-left
# cluster without removing any stations.
if USE_LOG_X_FOR_PANEL_A:
    ax_a.set_xscale("log")
if USE_LOG_Y_FOR_PANEL_A:
    ax_a.set_yscale("log")

ax_a.set_xlabel("Station-wise data error", fontsize=axis_label_fontsize, labelpad=2)
ax_a.set_ylabel(r"Station-wise mean $W_1$ distance", fontsize=axis_label_fontsize, labelpad=2)

all_x = np.r_[x0, x1]
all_y = np.r_[y0, y1]

if USE_LOG_X_FOR_PANEL_A:
    xmin, xmax = positive_axis_limits(all_x, lower_mult=0.70, upper_mult=1.35, eps=1e-8)
    ax_a.set_xlim(xmin, xmax)
else:
    x_pad = 0.08 * (np.nanmax(all_x) - np.nanmin(all_x) + 1e-12)
    ax_a.set_xlim(np.nanmin(all_x) - x_pad, np.nanmax(all_x) + x_pad)

if USE_LOG_Y_FOR_PANEL_A:
    ymin, ymax = positive_axis_limits(all_y, lower_mult=0.70, upper_mult=1.35, eps=1e-8)
    ax_a.set_ylim(ymin, ymax)
else:
    y_pad = 0.10 * (np.nanmax(all_y) - np.nanmin(all_y) + 1e-12)
    ax_a.set_ylim(max(0.0, np.nanmin(all_y) - y_pad), np.nanmax(all_y) + y_pad)

for idx, row in df_tr.reset_index(drop=True).iterrows():
    color_i = cmap_delta(norm_delta(row["Delta_NSE"]))
    shrink_tail = marker_radius_points(sizes_dyn[idx], marker_edge_lw=edge_lw)
    shrink_head = marker_radius_points(sizes_ada[idx], marker_edge_lw=edge_lw)

    arrow = FancyArrowPatch(
        posA=(row["DataLoss_Base"], row["PhysLoss_Base"]),
        posB=(row["DataLoss_AdaLoss"], row["PhysLoss_AdaLoss"]),
        arrowstyle="-",
        connectionstyle="arc3,rad=0",
        mutation_scale=arrow_mutation_scale,
        linewidth=arrow_lw,
        color=color_i,
        alpha=arrow_alpha,
        linestyle=(0, (3, 2)),
        shrinkA=shrink_tail,
        shrinkB=shrink_head,
        transform=ax_a.transData,
        zorder=5
    )
    ax_a.add_patch(arrow)

# DynSt-STSC points: solid grey/black
ax_a.scatter(
    x0,
    y0,
    s=sizes_dyn,
    marker="o",
    c=color_dynst,
    edgecolors=edge_color,
    linewidths=edge_lw,
    alpha=alpha_point,
    label="DynSt-STSC",
    zorder=3
)

# Adaptive loss points: single fixed color.
# Delta NSE is encoded only by arrow color, not by point color.
ax_a.scatter(
    x1,
    y1,
    s=sizes_ada,
    marker="o",
    c=color_adaptive,
    edgecolors=edge_color,
    linewidths=edge_lw,
    alpha=alpha_point,
    label="DynSt-STSC-AdaLoss",
    zorder=4
)

# Station labels: place numeric labels at the center of DynSt-STSC points.
# For example, GW1-GW13 are displayed as 1-13.
for _, row in df_tr.reset_index(drop=True).iterrows():
    station_label = str(row["Station"]).strip()
    station_label = station_label.replace("GW", "").replace("gw", "").strip()
    try:
        station_label = str(int(float(station_label)))
    except ValueError:
        pass

    ax_a.text(
        row["DataLoss_Base"],
        row["PhysLoss_Base"],
        station_label,
        fontsize=7,
        ha="center",
        va="center",
        color="black",
        zorder=6
    )

if USE_LOG_X_FOR_PANEL_A:
    ax_a.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0), numticks=7))
    ax_a.xaxis.set_major_formatter(FuncFormatter(compact_log_tick))
else:
    ax_a.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax_a.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))

if USE_LOG_Y_FOR_PANEL_A:
    ax_a.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0), numticks=7))
    ax_a.yaxis.set_major_formatter(FuncFormatter(compact_log_tick_hide_0005))
ax_a.grid(False)
set_axis_style(ax_a)

# Colorbar for arrow color: Delta NSE.
sm_delta = mpl.cm.ScalarMappable(norm=norm_delta, cmap=cmap_delta)
sm_delta.set_array([])
cbar = fig.colorbar(sm_delta, ax=ax_a, orientation="vertical", pad=0.012, fraction=0.030,extend="min",
    extendfrac=0.04)
cbar.ax.tick_params(labelsize=cbar_tick_fontsize, width=0.5, length=2)
# cbar.set_label(r"$\Delta$NSE", fontsize=9, labelpad=2)

# Model marker legend
handles_model = [
    Line2D([0], [0], marker="o", color="none", markerfacecolor=color_dynst,
           markeredgecolor=edge_color, markeredgewidth=edge_lw, markersize=6.5, label="HGDL"),
    Line2D([0], [0], marker="o", color="none", markerfacecolor=color_adaptive,
           markeredgecolor=edge_color, markeredgewidth=edge_lw, markersize=6.5, label="HGDL-AMPL"),
]
leg1 = ax_a.legend(
    handles=handles_model,
    frameon=False,
    fontsize=legend_fontsize,
    loc="upper left",
    bbox_to_anchor=(0.02, 0.95),
    handletextpad=0.25,
    borderaxespad=0.2,
    labelspacing=0.35
)
ax_a.add_artist(leg1)

# -----------------------------------------------------------------------------
# Horizontal bubble-size legend for NSE
# -----------------------------------------------------------------------------
# Only the layout of the bubble legend is changed here.
# Bubble sizes are still calculated by the original scale_sizes() function.
# Bubbles are drawn by scatter, with numeric labels placed below each bubble.
size_values = np.array([np.nanmin(all_nse), np.nanmedian(all_nse), np.nanmax(all_nse)])
size_labels = [f"{v:.2f}" for v in size_values]
size_legend_sizes = [
    scale_sizes([v], nse_min, nse_max)[0]
    for v in size_values
]

# Adjustable layout parameters for the horizontal NSE bubble legend.
# All coordinates are in ax_a axes coordinates.
NSE_LEGEND_X0 = 0.0605          # x position of the first bubble
NSE_LEGEND_Y0 = 0.72          # y position of the bubble row
NSE_LEGEND_DX = 0.065          # horizontal spacing between bubbles
NSE_LEGEND_TITLE_DY = -0.005    # title position above the bubble row
NSE_LEGEND_LABEL_DY = -0.086   # number position below bubbles; more negative = farther below

legend_xs = NSE_LEGEND_X0 + NSE_LEGEND_DX * np.arange(len(size_values))
legend_ys = np.full(len(size_values), NSE_LEGEND_Y0)

# Title
ax_a.text(
    NSE_LEGEND_X0 + NSE_LEGEND_DX+0.125,
    NSE_LEGEND_Y0 + NSE_LEGEND_TITLE_DY,
    "NSE",
    transform=ax_a.transAxes,
    ha="center",
    va="center",
    fontsize=size_legend_title_fontsize,
    clip_on=False,
    zorder=20
)

# Bubbles
ax_a.scatter(
    legend_xs,
    legend_ys,
    s=size_legend_sizes,
    marker="o",
    facecolors="white",
    edgecolors=edge_color,
    linewidths=edge_lw,
    alpha=0.9,
    transform=ax_a.transAxes,
    clip_on=False,
    zorder=20
)

# Numeric labels below bubbles
for x_i, label_i in zip(legend_xs, size_labels):
    ax_a.text(
        x_i,
        NSE_LEGEND_Y0 + NSE_LEGEND_LABEL_DY,
        label_i,
        transform=ax_a.transAxes,
        ha="center",
        va="center",
        fontsize=size_legend_fontsize,
        clip_on=False,
        zorder=20
    )

# -----------------------------------------------------------------------------
# Panel (b): W1 violin + embedded unfilled boxplot
# -----------------------------------------------------------------------------
positions = [1, 2]
vp = ax_b.violinplot(
    w1_plot_data,
    positions=positions,
    widths=violin_width,
    showmeans=False,
    showmedians=False,
    showextrema=False
)

for body, color in zip(vp["bodies"], w1_plot_colors):
    body.set_facecolor(color)
    body.set_edgecolor("black")
    body.set_linewidth(0.55)
    body.set_alpha(violin_alpha)

add_unfilled_boxplot(ax_b, w1_plot_data, positions)

# Add mean markers as adjustable open circles inside the embedded boxplots.
for pos, values in zip(positions, w1_plot_data):
    mean_val = float(np.nanmean(values))
    ax_b.scatter(
        pos, mean_val,
        s=mean_marker_size,
        facecolors=mean_marker_face_color,
        edgecolors=mean_marker_edge_color,
        linewidths=mean_marker_edge_lw,
        zorder=5
    )

ax_b.set_xticks(positions)
ax_b.set_xticklabels(["HGDL", "HGDL-AMPL"], fontsize=tick_fontsize)
ax_b.set_ylabel(r"Edge-wise $W_1$ distance", fontsize=axis_label_fontsize, labelpad=2)
ax_b.set_xlabel("")
ax_b.set_ylim(y_min_w1, y_max_w1)
if USE_LOG_Y_FOR_W1:
    ax_b.set_yscale("log")
else:
    ax_b.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax_b.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
ax_b.grid(False)
set_axis_style(ax_b)


# -----------------------------------------------------------------------------
# Panel (c): paired W1 loss plot
# -----------------------------------------------------------------------------
x_pair = np.array([1.0, 2.60])

# Connected paired lines.
for _, row in df_w1.iterrows():
    y_pair = [row["DynSt_STSC"], row["Adaptive"]]
    if COLOR_LINES_BY_IMPROVEMENT:
        line_color = cmap_imp(norm_imp(row["Improvement"]))
    else:
        line_color = line_neutral
    ax_c.plot(
        x_pair,
        y_pair,
        color=line_color,
        linewidth=line_lw,
        alpha=line_alpha,
        zorder=1
    )

# Points for the two models.
ax_c.scatter(
    np.full_like(dynst, x_pair[0], dtype=float),
    dynst,
    s=point_size,
    marker="o",
    facecolors=color_dynst,
    edgecolors=edge_color,
    linewidths=point_edge_lw,
    alpha=point_alpha,
    label="DynSt-STSC",
    zorder=4
)
ax_c.scatter(
    np.full_like(adaptive, x_pair[1], dtype=float),
    adaptive,
    s=point_size,
    marker="o",
    facecolors=color_adaptive,
    edgecolors=edge_color,
    linewidths=point_edge_lw,
    alpha=point_alpha,
    label="DynSt-STSC-AdaLoss",
    zorder=5
)

ax_c.set_xticks(x_pair)
ax_c.set_xticklabels(w1_plot_labels, fontsize=tick_fontsize)
ax_c.set_ylabel("")
ax_c.set_xlabel("")
ax_c.set_xlim(0.65, 2.95)
ax_c.set_ylim(y_min_w1, y_max_w1)
if USE_LOG_Y_FOR_W1:
    ax_c.set_yscale("log")
else:
    ax_c.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax_c.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
ax_c.grid(False)
set_axis_style(ax_c)
ax_c.tick_params(axis="y", which="both", labelleft=False, left=True)

# Legend for points.


# Optional colorbar for paired-line colors. Use an inset colorbar to avoid
# changing the original bottom-panel layout.
if COLOR_LINES_BY_IMPROVEMENT and SHOW_W1_COLORBAR:
    sm_imp = mpl.cm.ScalarMappable(norm=norm_imp, cmap=cmap_imp)
    sm_imp.set_array([])

    # 与图 c 主图等高，并设置为与图 a 色带相同的相对宽度
    cax_imp = ax_c.inset_axes([1.025, 0.00, 0.038, 1.00])

    cbar_imp = fig.colorbar(
        sm_imp,
        cax=cax_imp,
        orientation="vertical",
        extend="min"
    )
    cbar_imp.ax.tick_params(labelsize=cbar_tick_fontsize, width=0.5, length=2)
    #cbar_imp.set_label("W1 improvement", fontsize=9, labelpad=3)

# =============================================================================
# 6) Layout and panel labels
# =============================================================================
fig.subplots_adjust(left=0.115, right=0.935, top=0.965, bottom=0.095)

# Align the right edge of panel (c) with the right edge of panel (a) main axes.
pos_a = ax_a.get_position()
pos_c = ax_c.get_position()
new_c_width = max(0.05, pos_a.x1 - pos_c.x0)
ax_c.set_position([pos_c.x0, pos_c.y0, new_c_width, pos_c.height])

# Align panel (c)'s right edge with the main plotting area of panel (a),
# not with the colorbar/legend area to the right of panel (a).
pos_a = ax_a.get_position()
pos_c = ax_c.get_position()
ax_c.set_position([
    pos_c.x0,
    pos_c.y0,
    pos_a.x1 - pos_c.x0,
    pos_c.height
])

panel_label_items = [
    (ax_a, "a", -0.095),
    (ax_b, "b", -0.095),
    (ax_c, "c", -0.030),   # 图 c 单独减小左移量
]

for ax_i, label_i, dx_i in panel_label_items:
    bbox = ax_i.get_position()
    fig.text(
        bbox.x0 + dx_i,
        bbox.y1 + PANEL_LABEL_DY,
        label_i,
        ha="left",
        va="bottom",
        fontsize=panel_label_fontsize,
        fontweight="bold"
    )

# =============================================================================
# 7) Save
# =============================================================================
fig.savefig(out_png, dpi=800)
fig.savefig(out_pdf)
plt.close(fig)

print("Done!")
print("Input transition Excel:", pth_fig44b)
print("Input W1 Excel:", pth_w1)
print("Input W1 sheet:", w1_sheet_name)
print("Number of W1 edge pairs:", len(df_w1))
print("Output PNG:", out_png)
print("Output PDF:", out_pdf)
