import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.ticker import MultipleLocator, FormatStrFormatter
from matplotlib.patches import Circle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

# =============================
# 0) Global style
# =============================
mpl.rcParams["font.family"] = "Arial"
mpl.rcParams["font.sans-serif"] = ["Arial"]
mpl.rcParams["axes.unicode_minus"] = False

# -----------------------------
# 1) Paths
# -----------------------------
base_dir = r"F:\paper 4\第三次计算\绘图\4.2-1"

pth_xlsx = os.path.join(base_dir, "4.2-1.xlsx")

out_png = os.path.join(base_dir, "4.2-1_散点气泡图.png")
out_pdf = os.path.join(base_dir, "4.2-1_散点气泡图.pdf")

# -----------------------------
# 2) Read data
# -----------------------------
df = pd.read_excel(pth_xlsx)
df.columns = [str(c).strip().replace("\n", " ") for c in df.columns]

if df.shape[1] < 8:
    raise ValueError(
        f"Excel 至少需要 8 列：A列为横坐标，B/C/D列为纵坐标，F/G/H列为气泡大小。当前列数为：{df.shape[1]}"
    )

col_x = df.columns[0]             # A
y_cols = list(df.columns[1:4])    # B, C, D
size_cols = list(df.columns[5:8]) # F, G, H

use_cols = [col_x] + y_cols + size_cols
for c in use_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df = df.dropna(subset=use_cols).copy()

# -----------------------------
# 3) Bubble size normalization
# -----------------------------
def normalize_bubble_size(values, s_min=45, s_max=420):
    """
    Convert raw bubble-size values to matplotlib scatter size.
    Matplotlib scatter parameter s represents marker area, not diameter.
    """
    values = np.asarray(values, dtype=float)

    vmin = np.nanmin(values)
    vmax = np.nanmax(values)

    if np.isclose(vmin, vmax):
        return np.full_like(values, (s_min + s_max) / 2.0, dtype=float)

    return s_min + (values - vmin) / (vmax - vmin) * (s_max - s_min)


USE_COMMON_SIZE_SCALE = True

S_MIN = 45
S_MAX = 420

if USE_COMMON_SIZE_SCALE:
    all_size_values = pd.concat([df[c] for c in size_cols], axis=0)
    global_s_min = float(all_size_values.min())
    global_s_max = float(all_size_values.max())

    def normalize_common(values, s_min=S_MIN, s_max=S_MAX):
        values = np.asarray(values, dtype=float)
        if np.isclose(global_s_min, global_s_max):
            return np.full_like(values, (s_min + s_max) / 2.0, dtype=float)
        return s_min + (values - global_s_min) / (global_s_max - global_s_min) * (s_max - s_min)

    bubble_sizes = [normalize_common(df[c].values) for c in size_cols]
else:
    bubble_sizes = [normalize_bubble_size(df[c].values, S_MIN, S_MAX) for c in size_cols]

# -----------------------------
# 4) Plot settings
# -----------------------------
fig_w = 5.0
fig_h = 3.5

marker = "o"
edge_color = "black"
edge_lw = 0.7
alpha = 0.78

colors = ["#F89217", "#2CCCD2", "#CB819E"]

REF_X = 0.6
REF_Y = 0.0
ref_line_color = "#666666"
ref_line_lw = 0.65
ref_line_style = "--"

# -----------------------------
# 4.1) Legend position controls
# -----------------------------
# 坐标说明：
# 这里的数值均为 ax.transAxes 坐标，即以绘图区为参考：
# x = 0 表示绘图区最左侧，x = 1 表示绘图区最右侧；
# y = 0 表示绘图区最下侧，y = 1 表示绘图区最上侧。
# 也可以设置为大于 1 或小于 0，把图例放到绘图区外。

# B/C/D 颜色图例位置与样式
GROUP_LEGEND_X = 0.64
GROUP_LEGEND_Y = 0.98

# 字母/图例文字更小
GROUP_LEGEND_FONTSIZE = 9

# 图例符号更小
GROUP_LEGEND_MARKERSCALE = 0.42

# 三个散点图例行距更宽
GROUP_LEGEND_LABELSPACING = 0.50

# 气泡大小图例位置与大小
# BUBBLE_LEGEND_X / Y 控制左下角位置
# BUBBLE_LEGEND_W / H 控制图例框宽度和高度
BUBBLE_LEGEND_X = 0.62
BUBBLE_LEGEND_Y = 0.64
BUBBLE_LEGEND_W = 0.18
BUBBLE_LEGEND_H = 0.18

BUBBLE_LEGEND_TITLE = " "
BUBBLE_LEGEND_LABEL_FONTSIZE = 9
BUBBLE_LEGEND_TITLE_FONTSIZE = 9

# 气泡图例内部控制
# 三个圆底部共同对齐的位置
BUBBLE_BOTTOM_Y = 0.18

# 圆圈水平位置
BUBBLE_CENTER_X = 0.28

# 最大圆半径，调大则图例圆更大
BUBBLE_MAX_RADIUS = 0.24

# 指引线终点与标签位置；数值越大，指引线越长
BUBBLE_LINE_END_X = 0.6
BUBBLE_LABEL_X = 0.62

# -----------------------------
# 5) Draw figure
# -----------------------------
fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)

x = df[col_x].values

for i, (y_col, size_col) in enumerate(zip(y_cols, size_cols)):
    ax.scatter(
        x,
        df[y_col].values,
        s=bubble_sizes[i],
        marker=marker,
        color=colors[i],
        edgecolors=edge_color,
        linewidths=edge_lw,
        alpha=alpha,
        label=str(y_col),
        zorder=3
    )

# -----------------------------
# 5.1) Reference dashed lines
# -----------------------------
ax.axhline(
    y=REF_Y,
    color=ref_line_color,
    linestyle=ref_line_style,
    linewidth=ref_line_lw,
    zorder=1
)

ax.axvline(
    x=REF_X,
    color=ref_line_color,
    linestyle=ref_line_style,
    linewidth=ref_line_lw,
    zorder=1
)

# -----------------------------
# 6) Axis labels and ticks
# -----------------------------
ax.set_xlabel("NSE of Dynonly", fontsize=11)
ax.set_ylabel("NSE improvement", fontsize=11)

ax.xaxis.set_major_locator(MultipleLocator(0.1))
ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))

# 纵坐标间隔，如需 0.1 可改为 MultipleLocator(0.1)
ax.yaxis.set_major_locator(MultipleLocator(0.2))
ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))

ax.tick_params(axis="both", which="major", labelsize=11, width=0.6, length=3)

ax.set_xlim(-0.15, 0.8)
ax.set_ylim(-0.18, 0.9)

# -----------------------------
# 7) Frame and B/C/D legend
# -----------------------------
for sp in ax.spines.values():
    sp.set_linewidth(0.8)
    sp.set_color("black")

ax.grid(False)

# B/C/D group legend controlled by coordinates
# loc="upper left" 只是表示图例自身的锚点是左上角；
# 真正位置由 bbox_to_anchor=(GROUP_LEGEND_X, GROUP_LEGEND_Y) 控制。
leg = ax.legend(
    frameon=False,
    fontsize=GROUP_LEGEND_FONTSIZE,
    loc="upper left",
    bbox_to_anchor=(GROUP_LEGEND_X, GROUP_LEGEND_Y),
    bbox_transform=ax.transAxes,
    markerscale=GROUP_LEGEND_MARKERSCALE,
    handlelength=1.0,
    handletextpad=0.3,
    borderaxespad=0.0,
    labelspacing=GROUP_LEGEND_LABELSPACING,
    scatterpoints=1
)

# -----------------------------
# 8) Bottom-aligned bubble-size legend
# -----------------------------
def format_size_label(v):
    return f"{v:.2f}".rstrip("0").rstrip(".")


def add_bottom_aligned_bubble_legend(ax, raw_size_values):
    """
    Add a bubble-size legend using two bottom-aligned circles.

    The two displayed values are:
        min, max

    The circles are not concentric.
    Their bottom edges have the same y coordinate:
        BUBBLE_BOTTOM_Y
    """
    raw_size_values = np.asarray(raw_size_values, dtype=float)
    raw_size_values = raw_size_values[np.isfinite(raw_size_values)]

    if raw_size_values.size == 0:
        return None

    v_min = float(np.nanmin(raw_size_values))
    v_max = float(np.nanmax(raw_size_values))

    legend_values = np.array([v_max, v_min], dtype=float)

    if USE_COMMON_SIZE_SCALE:
        legend_marker_sizes = normalize_common(legend_values)
    else:
        legend_marker_sizes = normalize_bubble_size(legend_values, S_MIN, S_MAX)

    # 数值坐标控制图例位置
    leg_ax = inset_axes(
        ax,
        width="100%",
        height="100%",
        bbox_to_anchor=(
            BUBBLE_LEGEND_X,
            BUBBLE_LEGEND_Y,
            BUBBLE_LEGEND_W,
            BUBBLE_LEGEND_H
        ),
        bbox_transform=ax.transAxes,
        borderpad=0.0
    )

    leg_ax.set_xlim(0, 1)
    leg_ax.set_ylim(0, 1)
    leg_ax.set_aspect("equal", adjustable="box")
    leg_ax.axis("off")

    max_marker_size = np.nanmax(legend_marker_sizes)
    radii = np.sqrt(legend_marker_sizes / max_marker_size) * BUBBLE_MAX_RADIUS

    # 关键：底部对齐
    # 每个圆的圆心 y = 共同底部 y + 半径
    cx = BUBBLE_CENTER_X

    for value, r in zip(legend_values, radii):
        cy = BUBBLE_BOTTOM_Y + float(r)

        circle = Circle(
            (cx, cy),
            radius=float(r),
            facecolor="none",
            edgecolor="black",
            linewidth=0.65
        )
        leg_ax.add_patch(circle)

        # 指引线从圆的顶部右侧附近引出，线条比之前更长
        y_lab = cy + float(r)
        x_start = cx + float(r) * 0.70

        leg_ax.plot(
            [x_start, BUBBLE_LINE_END_X],
            [y_lab, y_lab],
            color="black",
            linewidth=0.45
        )

        leg_ax.text(
            BUBBLE_LABEL_X,
            y_lab,
            format_size_label(value),
            ha="left",
            va="center",
            fontsize=BUBBLE_LEGEND_LABEL_FONTSIZE
        )

    leg_ax.text(
        0.02,
        0.98,
        BUBBLE_LEGEND_TITLE,
        ha="left",
        va="top",
        fontsize=BUBBLE_LEGEND_TITLE_FONTSIZE
    )

    return leg_ax


all_size_raw = pd.concat([df[c] for c in size_cols], axis=0).values
add_bottom_aligned_bubble_legend(ax, all_size_raw)

# -----------------------------
# 9) Save
# -----------------------------
fig.subplots_adjust(left=0.12, right=0.98, top=0.96, bottom=0.14)

fig.savefig(out_png, dpi=800)
fig.savefig(out_pdf)
plt.close(fig)

print("Done!")
print("X column:", col_x)
print("Y columns:", y_cols)
print("Bubble-size columns:", size_cols)
print("Group legend position:", GROUP_LEGEND_X, GROUP_LEGEND_Y)
print("Bubble legend position:", BUBBLE_LEGEND_X, BUBBLE_LEGEND_Y, BUBBLE_LEGEND_W, BUBBLE_LEGEND_H)
print("PNG:", out_png)
print("PDF:", out_pdf)
