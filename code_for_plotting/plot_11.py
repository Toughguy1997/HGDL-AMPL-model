import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.ticker import MaxNLocator, FormatStrFormatter

# =============================================================================
# 0) Global style
# =============================================================================
mpl.rcParams["font.family"] = "Arial"
mpl.rcParams["font.sans-serif"] = ["Arial"]
mpl.rcParams["axes.unicode_minus"] = False

# =============================================================================
# 1) Paths
# =============================================================================
base_dir = r"F:\paper 4\第三次计算\绘图\4.4-3"

# Local fallback paths for testing in the ChatGPT sandbox.
sandbox_dir = r"/mnt/data"

pth_nse_diff_candidates = [
    os.path.join(base_dir, "仅自适应数据损失与FULL model差值.xlsx"),
    os.path.join(sandbox_dir, "仅自适应数据损失与FULL model差值.xlsx"),
]

pth_weight_candidates = [
    os.path.join(base_dir, "不同权重的NSE.xlsx"),
    os.path.join(sandbox_dir, "不同权重的NSE.xlsx"),
]


def first_existing_path(candidates, desc):
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        f"Cannot find {desc}. Tried:\n" + "\n".join(candidates)
    )


pth_nse_diff = first_existing_path(pth_nse_diff_candidates, "NSE difference Excel")
pth_weight = first_existing_path(pth_weight_candidates, "fixed-weight NSE Excel")

out_dir = base_dir if os.path.isdir(base_dir) else sandbox_dir
out_png = os.path.join(out_dir, "Fig_4_4b_two_bar_panels_only.png")
out_pdf = os.path.join(out_dir, "Fig_4_4b_two_bar_panels_only.pdf")

# =============================================================================
# 2) Figure and style settings
# =============================================================================
fig_w = 6.5
fig_h = 3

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

# Colors
color_dataonly = "#fcf3f9" #"#F4EBF5"
color_adaptive = "#E03B98"
edge_color = "black"
pos_color = "#F89217"
neg_color = "#2CCCD2"
neutral_color = "#D9D9D9"
bar_color = "#CB819E"
err_color = "black"

# Panel labels
PANEL_LABEL_DX = -0.077
PANEL_LABEL_DY = 0.010

# Bottom layout: left panel is narrower than right panel.
BOTTOM_WIDTH_RATIOS = [0.6, 1.68]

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


def read_nse_diff(path):
    """Read station-level NSE difference for the left panel."""
    _, df = read_first_nonempty_sheet(path, min_cols=2)
    out = df.iloc[:, 0:2].copy()
    out.columns = ["Station", "NSE_Diff"]
    out["Station"] = out["Station"].astype(str)
    out["NSE_Diff"] = pd.to_numeric(out["NSE_Diff"], errors="coerce")
    out = out.dropna(subset=["NSE_Diff"]).copy()
    return out


def read_weight_sensitivity(path):
    """Read fixed physical-loss weight sensitivity data for the right panel."""
    xl = pd.ExcelFile(path)
    selected_df = None
    selected_sheet = None

    # Prefer sheets whose first three columns look like weight/NSE/std.
    for sh in xl.sheet_names:
        df = pd.read_excel(path, sheet_name=sh)
        if df.shape[0] == 0 or df.shape[1] < 3:
            continue
        df = clean_columns(df)
        first3 = df.iloc[:, 0:3].copy()
        # Keep the first sheet where columns can be converted to numeric.
        test_numeric = first3.apply(pd.to_numeric, errors="coerce")
        if test_numeric.iloc[:, 0].notna().sum() > 0 and test_numeric.iloc[:, 1].notna().sum() > 0:
            selected_df = first3
            selected_sheet = sh
            break

    if selected_df is None:
        raise ValueError(f"No usable fixed-weight NSE sheet found in {path}")

    out = selected_df.copy()
    out.columns = ["Weight", "NSE", "Std"]
    out["Weight"] = pd.to_numeric(out["Weight"], errors="coerce")
    out["NSE"] = pd.to_numeric(out["NSE"], errors="coerce")
    out["Std"] = pd.to_numeric(out["Std"], errors="coerce")
    out = out.dropna(subset=["Weight", "NSE"]).copy()
    out["Std"] = out["Std"].fillna(0.0)
    return selected_sheet, out


def set_axis_style(ax):
    ax.tick_params(axis="both", which="major", labelsize=tick_fontsize, width=tick_lw, length=tick_len)
    for sp in ax.spines.values():
        sp.set_linewidth(frame_lw)
        sp.set_color("black")


# =============================================================================
# 4) Read data
# =============================================================================
df_diff = read_nse_diff(pth_nse_diff)
weight_sheet, df_weight = read_weight_sensitivity(pth_weight)

# =============================================================================
# 5) Draw figure
# =============================================================================
fig = plt.figure(figsize=(fig_w, fig_h), dpi=300)
gs = gridspec.GridSpec(
    nrows=1,
    ncols=2,
    figure=fig,
    width_ratios=BOTTOM_WIDTH_RATIOS,
    wspace=0.32
)

ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])

# -----------------------------------------------------------------------------
# Panel (a): station NSE difference horizontal bar chart
# -----------------------------------------------------------------------------
# Preserve file order; reverse so first station appears at top.
df_diff_plot = df_diff.iloc[::-1].reset_index(drop=True)
y_pos = np.arange(len(df_diff_plot))
colors_diff = np.where(df_diff_plot["NSE_Diff"].values >= 0, pos_color, neg_color)

ax_a.barh(
    y_pos,
    df_diff_plot["NSE_Diff"].values,
    color=colors_diff,
    edgecolor="none",
    linewidth=0,
    alpha=0.88
)
# ax_a.axvline(0, color="#666666", linestyle="--", linewidth=0.75)

# Panel (a): show every other station label and control y-axis label font size.
# The y-axis font size is applied after set_axis_style(ax_a), because
# set_axis_style() resets tick label sizes to the global tick_fontsize.
B_YTICK_FONT_SIZE = 10  # Font size for station labels in panel (a); adjust as needed.

ytick_labels = []
for idx, station in enumerate(df_diff_plot["Station"].tolist()):
    if idx % 2 == 0:
        ytick_labels.append(station)
    else:
        ytick_labels.append("")

ax_a.set_yticks(y_pos)
ax_a.set_yticklabels(ytick_labels)
ax_a.set_xlabel(r"$\Delta$NSE", fontsize=axis_label_fontsize, labelpad=2)
ax_a.set_ylabel("")
ax_a.xaxis.set_major_locator(MaxNLocator(nbins=3))
ax_a.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
ax_a.grid(False)
set_axis_style(ax_a)
ax_a.tick_params(axis="y", labelsize=B_YTICK_FONT_SIZE)

# -----------------------------------------------------------------------------
# Panel (b): fixed-weight sensitivity bar chart with error bars
# -----------------------------------------------------------------------------
# 图 b：柱子宽度和柱子间隔
C_BAR_WIDTH = 0.6      # 柱子宽度，默认约为0.8；越小柱子越窄
C_BAR_STEP = 1.1       # 柱子中心间距，越大柱子之间越稀疏

x_cat = np.arange(len(df_weight)) * C_BAR_STEP
weight_labels = [f"{w:g}" for w in df_weight["Weight"].values]

# 图 b：不同柱子填充颜色

C_BAR_COLORS = [
    "#D9E8F5",
    "#C9DDBD",
    "#F2D6A2",
    "#E9B8A6",
    "#D7B5D8",
    "#B8D8D8",
    "#E6CFC3",
    "#C7C7D9",
    "#D6E4B8"
]
'''
C_BAR_COLORS = [
    "#0B8796",
    "#2C99A8",
    "#49A7B5",
    "#66B5C2",
    "#82C2CE",
    "#9DCFDA",
    "#B7DCE6",
    "#D0E8EF",
    "#E8F4F8"
]
'''
# 如果柱子数量超过颜色数量，则循环使用颜色；如果少于颜色数量，则自动截取
bar_colors_c = [C_BAR_COLORS[i % len(C_BAR_COLORS)] for i in range(len(df_weight))]

ax_b.bar(
    x_cat,
    df_weight["NSE"].values,
    yerr=df_weight["Std"].values,
    width=C_BAR_WIDTH,
    color=bar_colors_c,
    edgecolor="black",
    linewidth=0.35,
    alpha=0.86,
    error_kw=dict(ecolor=err_color, elinewidth=0.5, capsize=1, capthick=0.5)
)

ax_b.set_xticks(x_cat)
ax_b.set_xticklabels(weight_labels, fontsize=tick_fontsize)
ax_b.set_xlabel("Physical loss weight", fontsize=axis_label_fontsize, labelpad=2)
ax_b.set_ylabel("NSE", fontsize=axis_label_fontsize)
ax_b.yaxis.set_major_locator(MaxNLocator(nbins=4))
ax_b.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
ax_b.grid(False)
set_axis_style(ax_b)

# Make panel (b) y-limits slightly padded around error bars.
y_lower = np.nanmin(df_weight["NSE"].values - df_weight["Std"].values)
y_upper = np.nanmax(df_weight["NSE"].values + df_weight["Std"].values)
y_pad = 0.10 * (y_upper - y_lower + 1e-12)
#ax_b.set_ylim(max(0.0, y_lower - y_pad), min(1.0, y_upper + y_pad))
ax_b.set_ylim(0, 0.8)

# =============================================================================
# 6) Layout and panel labels
# =============================================================================
fig.subplots_adjust(left=0.115, right=0.935, top=0.925, bottom=0.210)

panel_label_items = [
    (ax_a, "a"),
    (ax_b, "b"),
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

# =============================================================================
# 7) Save
# =============================================================================
fig.savefig(out_png, dpi=800)
fig.savefig(out_pdf)
plt.close(fig)

print("Done!")
print("Input NSE-difference Excel:", pth_nse_diff)
print("Input weight-sensitivity Excel:", pth_weight)
print("Weight-sensitivity sheet:", weight_sheet)
print("Output PNG:", out_png)
print("Output PDF:", out_pdf)
