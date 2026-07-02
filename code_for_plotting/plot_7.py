import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator


# =============================================================================
# 1. User settings
# =============================================================================

# 本地数据目录
DATA_DIR = r"F:\paper 4\第三次计算\绘图\4.3-2"

# 输入文件
COORD_FILE = os.path.join(DATA_DIR, "13站点经纬度.xlsx")

# 用户本地建议命名为 weighted_adjacency.csv；
# 若不存在，则自动尝试使用 learned_distance_adaptive_weighted_adjacency.csv。
ADJ_FILE = os.path.join(DATA_DIR, "weighted_adjacency.csv")
ADJ_FILE_FALLBACK = os.path.join(DATA_DIR, "learned_distance_adaptive_weighted_adjacency.csv")

# 输出文件
OUT_PNG = os.path.join(DATA_DIR, "Fig_4_3_2_graph_deltaNSE_network_red_weight1_hist_outline.png")
OUT_PDF = os.path.join(DATA_DIR, "Fig_4_3_2_graph_deltaNSE_network_red_weight1_hist_outline.pdf")

# 模型顺序：与 Excel D-H 列和 adjacency CSV 中的分块名称保持一致
MODEL_NAMES = ["DistGraph", "BinGraph", "CorrGraph", "AdaGraph", "HGDL"]

# 默认 None 表示显示全部非零边。
TOP_EDGE_RATIO = None

# 是否绘制方向边。False 表示将 A_ij 与 A_ji 合并为无向边。
DIRECTED_EDGES = False

# 节点大小范围。建议不要太大，否则 13 个点会遮挡。
NODE_SIZE_MIN = 16
NODE_SIZE_MAX = 150

# 边宽范围
EDGE_LW_MIN = 0.8
EDGE_LW_MAX = 1

# 经纬度边界留白比例
PAD_RATIO = 0.08

# -----------------------------------------------------------------------------.
# Inset histogram settings
# -----------------------------------------------------------------------------.
# 是否在每个子图左上角显示边权重直方图。
SHOW_EDGE_HIST = True

# 小插图位置：[left, bottom, width, height]，均为对应子图坐标轴内的相对位置。
# 如需微调位置，可优先调整前两个值；如需调整大小，可调整后两个值。
EDGE_HIST_INSET_POS = [0.1, 0.72, 0.34, 0.24]

# 直方图分箱数。
EDGE_HIST_BINS = 5

# 小插图字体大小。
FONT_HIST_TICK = 6.5
FONT_HIST_TITLE = 6

# Histogram axis/tick style.
EDGE_HIST_LINEWIDTH = 0.5
EDGE_HIST_Y_INTERVAL = 15
EDGE_HIST_X_NTICKS = 4

# 默认情况下，所有小插图横坐标显示 EDGE_HIST_X_NTICKS 个刻度。
# 仅对子图 (d) AdaGraph 单独修改为 3 个刻度；其他子图不变。
EDGE_HIST_X_NTICKS_BY_MODEL = {
    "AdaGraph": 3,      # 子图 (d)：只显示 3 个横坐标刻度
}

# 默认情况下，所有小插图横坐标最多显示 2 位小数。
# 仅对子图 (d) AdaGraph 单独修改横坐标小数位数；横坐标范围不变。
EDGE_HIST_X_DECIMALS_DEFAULT = 2
EDGE_HIST_X_DECIMALS_BY_MODEL = {
    "AdaGraph": 3,      # 子图 (d)：把 3 改为 2、4 等即可只改变小数位数
}

# -----------------------------------------------------------------------------
# Manual longitude / latitude ticks
# -----------------------------------------------------------------------------
# 这里可以手动控制每个子图显示的 3 个经纬度刻度，避免自动刻度导致
# 起始经纬度标签在左下角重叠。
#
# 写法 1：度-分元组，例如 (102, 20) 表示 102°20′E；
# 写法 2：十进制度数，例如 102.333333。
#
# 如果希望恢复自动 3 个刻度，可将对应变量设为 None。
MANUAL_LON_TICKS = [(102, 25), (102, 40), (102, 55)]
MANUAL_LAT_TICKS = [(38, 00), (38, 10), (38, 20)]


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
FONT_TEXT = 7.5
FONT_LEGEND = 8.5

NODE_POS_COLOR = "#F89217"
NODE_NEG_COLOR = "#2CCCD2"
NODE_EDGE_COLOR = "black"

EDGE_CMAP = mpl.cm.YlGnBu #winter
EDGE_WEIGHT_ONE_COLOR = "#D62728"
EDGE_WEIGHT_ONE_TOL = 1e-8


# =============================================================================
# 3. Helper functions
# =============================================================================

def _clean_name(x):
    """Convert station/model names to stripped strings."""
    if pd.isna(x):
        return ""
    return str(x).strip()


def load_coord_and_delta(path, model_names):

    df = pd.read_excel(path)

    # station names
    station_col = df.columns[0]
    stations = df[station_col].astype(str).str.strip().tolist()

    # longitude / latitude
    if "经度" in df.columns and "纬度" in df.columns:
        lon = df["经度"].astype(float).to_numpy()
        lat = df["纬度"].astype(float).to_numpy()
    else:
        lon = df.iloc[:, 1].astype(float).to_numpy()
        lat = df.iloc[:, 2].astype(float).to_numpy()

    # model ΔNSE columns
    missing = [m for m in model_names if m not in df.columns]
    if len(missing) == 0:
        delta_df = df[model_names].astype(float).copy()
    else:
        # fallback: D-H columns
        delta_df = df.iloc[:, 3:3 + len(model_names)].astype(float).copy()
        delta_df.columns = model_names

    coord_df = pd.DataFrame({
        "station": stations,
        "lon": lon,
        "lat": lat
    })
    for m in model_names:
        coord_df[m] = delta_df[m].values

    return coord_df


def parse_block_adjacency_csv(path, model_names, station_order):

    raw = pd.read_csv(path, header=None)
    first_col = raw.iloc[:, 0].map(_clean_name)

    n = len(station_order)
    mats = {}

    for model in model_names:
        idx_list = np.where(first_col.values == model)[0]
        if len(idx_list) == 0:
            raise ValueError(f"Cannot find adjacency block for model: {model}")

        start = int(idx_list[0])
        header_nodes = [_clean_name(x) for x in raw.iloc[start, 1:1 + n].tolist()]
        block = raw.iloc[start + 1:start + 1 + n, :1 + n].copy()

        row_nodes = block.iloc[:, 0].map(_clean_name).tolist()
        values = block.iloc[:, 1:1 + n].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)

        mat_df = pd.DataFrame(values, index=row_nodes, columns=header_nodes)

        # Reorder to coordinate station order.
        missing_rows = [s for s in station_order if s not in mat_df.index]
        missing_cols = [s for s in station_order if s not in mat_df.columns]
        if missing_rows or missing_cols:
            raise ValueError(
                f"Station names in adjacency block {model} do not match coordinate file.\n"
                f"Missing rows: {missing_rows}\nMissing columns: {missing_cols}"
            )

        mat_df = mat_df.loc[station_order, station_order]
        mat = mat_df.to_numpy(dtype=float)
        np.fill_diagonal(mat, 0.0)
        mats[model] = mat

    return mats


def get_undirected_edges(mat, station_xy, top_edge_ratio=None):

    n = mat.shape[0]
    edges = []

    for i in range(n):
        for j in range(i + 1, n):
            w = max(float(mat[i, j]), float(mat[j, i]))
            if np.isfinite(w) and w > 0:
                edges.append((i, j, w))

    if top_edge_ratio is not None and len(edges) > 0:
        top_edge_ratio = float(top_edge_ratio)
        top_edge_ratio = min(max(top_edge_ratio, 0.0), 1.0)
        if top_edge_ratio < 1.0:
            weights = np.array([e[2] for e in edges])
            thr = np.quantile(weights, 1.0 - top_edge_ratio)
            edges = [e for e in edges if e[2] >= thr]

    segments = []
    weights = []
    for i, j, w in edges:
        segments.append([station_xy[i], station_xy[j]])
        weights.append(w)

    return segments, np.asarray(weights, dtype=float)


def get_directed_edges(mat, station_xy, top_edge_ratio=None):

    n = mat.shape[0]
    edges = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            w = float(mat[i, j])
            if np.isfinite(w) and w > 0:
                edges.append((i, j, w))

    if top_edge_ratio is not None and len(edges) > 0:
        top_edge_ratio = float(top_edge_ratio)
        top_edge_ratio = min(max(top_edge_ratio, 0.0), 1.0)
        if top_edge_ratio < 1.0:
            weights = np.array([e[2] for e in edges])
            thr = np.quantile(weights, 1.0 - top_edge_ratio)
            edges = [e for e in edges if e[2] >= thr]

    return edges



def _format_hist_x_tick(x, pos=None, decimals=2):
    decimals = int(decimals)
    s = f"{x:.{decimals}f}"
    if decimals > 0:
        s = s.rstrip("0").rstrip(".")
    return s


def add_edge_weight_histogram(ax, weights, model_name=None):

    if not SHOW_EDGE_HIST:
        return

    weights = np.asarray(weights, dtype=float)
    weights = weights[np.isfinite(weights) & (weights > 0)]

    hist_ax = ax.inset_axes(EDGE_HIST_INSET_POS, transform=ax.transAxes, zorder=8)
    hist_ax.set_facecolor((1, 1, 1, 0.82))

    if weights.size == 0:
        hist_ax.text(
            0.5, 0.5, "No edge",
            fontsize=FONT_HIST_TICK,
            ha="center", va="center",
            transform=hist_ax.transAxes
        )
        hist_ax.set_xticks([])
        hist_ax.set_yticks([])
    else:
        w_min = float(np.nanmin(weights))
        w_max = float(np.nanmax(weights))

        if abs(w_max - w_min) < 1e-12:
            # Avoid zero-width bins when all edge weights are identical.
            pad = max(abs(w_max) * 0.05, 0.01)
            bin_edges = np.linspace(w_min - pad, w_max + pad, EDGE_HIST_BINS + 1)
        else:
            bin_edges = np.linspace(w_min, w_max, EDGE_HIST_BINS + 1)

        counts, bins = np.histogram(weights, bins=bin_edges)
        widths = np.diff(bins)

        for k, count in enumerate(counts):
            left = bins[k]
            hist_ax.bar(
                left, count,
                width=widths[k] * 1,
                align="edge",
                facecolor="#F0F0F0",
                edgecolor="black",
                linewidth=EDGE_HIST_LINEWIDTH,
                alpha=1.0,
                zorder=2
            )

        hist_ax.set_xlim(bins[0], bins[-1])

        y_top = max(float(counts.max()), 1.0)
        y_top = np.ceil(y_top / EDGE_HIST_Y_INTERVAL) * EDGE_HIST_Y_INTERVAL
        y_top = max(y_top, EDGE_HIST_Y_INTERVAL)
        hist_ax.set_ylim(0, y_top)

        # X-axis: default uses EDGE_HIST_X_NTICKS tick labels.
        # Only subplot (d) AdaGraph uses 3 ticks through EDGE_HIST_X_NTICKS_BY_MODEL;
        # the x-axis range is unchanged.
        n_xticks = EDGE_HIST_X_NTICKS_BY_MODEL.get(model_name, EDGE_HIST_X_NTICKS)
        x_ticks = np.linspace(bins[0], bins[-1], n_xticks)
        hist_ax.set_xticks(x_ticks)
        decimals = EDGE_HIST_X_DECIMALS_BY_MODEL.get(model_name, EDGE_HIST_X_DECIMALS_DEFAULT)
        hist_ax.xaxis.set_major_formatter(
            FuncFormatter(lambda x, pos: _format_hist_x_tick(x, pos, decimals=decimals))
        )

        # Y-axis: fixed interval of 10.
        hist_ax.yaxis.set_major_locator(MultipleLocator(EDGE_HIST_Y_INTERVAL))
        hist_ax.tick_params(axis="both", labelsize=FONT_HIST_TICK, width=0.45, length=1.8, pad=0.8)

    # Remove top and right borders; keep left/bottom thin.
    hist_ax.spines["top"].set_visible(False)
    hist_ax.spines["right"].set_visible(False)
    hist_ax.spines["left"].set_linewidth(0.45)
    hist_ax.spines["bottom"].set_linewidth(0.45)


def size_from_abs_delta(abs_delta, abs_max):

    abs_delta = np.asarray(abs_delta, dtype=float)
    if abs_max <= 0:
        return np.full_like(abs_delta, (NODE_SIZE_MIN + NODE_SIZE_MAX) / 2.0)
    ratio = np.sqrt(np.clip(abs_delta / abs_max, 0.0, 1.0))
    return NODE_SIZE_MIN + ratio * (NODE_SIZE_MAX - NODE_SIZE_MIN)



def degree_minute_to_decimal(value):

    if isinstance(value, (list, tuple, np.ndarray)):
        if len(value) < 2:
            raise ValueError("Manual tick tuple/list must be like (degree, minute).")
        degree = float(value[0])
        minute = float(value[1])
        sign = -1.0 if degree < 0 else 1.0
        return degree + sign * minute / 60.0
    return float(value)


def manual_ticks_to_decimal(ticks):
    if ticks is None:
        return None
    if len(ticks) != 3:
        raise ValueError("Please provide exactly three manual ticks, or set ticks to None.")
    return np.asarray([degree_minute_to_decimal(v) for v in ticks], dtype=float)


def decimal_degree_to_dms_label(value, suffix):

    value = float(value)
    av = abs(value)
    deg = int(np.floor(av))
    minutes = int(np.round((av - deg) * 60.0))
    if minutes >= 60:
        deg += 1
        minutes = 0
    return f"{deg}°{minutes:02d}′{suffix}"

def set_geo_axes(ax, lon, lat):

    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)

    lon_ticks = manual_ticks_to_decimal(MANUAL_LON_TICKS)
    lat_ticks = manual_ticks_to_decimal(MANUAL_LAT_TICKS)

    if lon_ticks is None:
        x_base = lon
    else:
        x_base = np.concatenate([lon, lon_ticks])

    if lat_ticks is None:
        y_base = lat
    else:
        y_base = np.concatenate([lat, lat_ticks])

    x_range = max(x_base.max() - x_base.min(), 1e-6)
    y_range = max(y_base.max() - y_base.min(), 1e-6)
    x_min = x_base.min() - x_range * PAD_RATIO
    x_max = x_base.max() + x_range * PAD_RATIO
    y_min = y_base.min() - y_range * PAD_RATIO
    y_max = y_base.max() + y_range * PAD_RATIO

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)

    # Approximate geographic aspect correction.
    mean_lat = np.deg2rad(np.nanmean(lat))
    ax.set_aspect(1.0 / max(np.cos(mean_lat), 1e-6), adjustable="box")

    ax.set_xlabel("")
    ax.set_ylabel("")

    # Exactly three longitude and three latitude tick labels.
    if lon_ticks is None:
        lon_ticks = np.linspace(x_min, x_max, 3)
    if lat_ticks is None:
        lat_ticks = np.linspace(y_min, y_max, 3)

    ax.set_xticks(lon_ticks)
    ax.set_yticks(lat_ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: decimal_degree_to_dms_label(x, "E")))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, pos: decimal_degree_to_dms_label(y, "N")))

    ax.tick_params(axis="both", labelsize=FONT_TICK, width=0.6, length=3)
    for label in ax.get_yticklabels():
        label.set_rotation(90)
        label.set_va("center")
        label.set_ha("center")
    ax.tick_params(axis="y", pad=5)

    for spine in ax.spines.values():
        spine.set_linewidth(0.8)

def draw_node_delta(ax, coord_df, model_name, abs_delta_max):

    lon = coord_df["lon"].to_numpy(dtype=float)
    lat = coord_df["lat"].to_numpy(dtype=float)
    delta = coord_df[model_name].to_numpy(dtype=float)
    sizes = size_from_abs_delta(np.abs(delta), abs_delta_max)

    pos = delta >= 0
    neg = delta < 0

    ax.scatter(
        lon[pos], lat[pos],
        s=sizes[pos],
        marker="o",
        facecolor=NODE_POS_COLOR,
        edgecolor=NODE_EDGE_COLOR,
        linewidth=0.45,
        alpha=0.78,
        zorder=4
    )
    ax.scatter(
        lon[neg], lat[neg],
        s=sizes[neg],
        marker="s",
        facecolor=NODE_NEG_COLOR,
        edgecolor=NODE_EDGE_COLOR,
        linewidth=0.45,
        alpha=0.78,
        zorder=4
    )

    # station labels
    # station labels: show only numeric ID, e.g., GW1 -> 1, GW01 -> 1
    for x, y, name in zip(lon, lat, coord_df["station"]):
        label = str(name).strip()
        label = label.replace("GW", "").replace("gw", "").strip()

        try:
            label = str(int(label))
        except ValueError:
            pass

        ax.text(
            x, y, label,
            fontsize=FONT_TEXT,
            ha="center", va="center",
            color="black",
            zorder=5
        )


def _format_delta_value(v):
    """Format ΔNSE legend values compactly."""
    av = abs(float(v))
    if av < 0.01:
        return f"{v:.3f}"
    if av < 0.1:
        return f"{v:.2f}"
    return f"{v:.1f}"


def add_two_row_legend(fig, cax, norm, cmap, neg_abs_max, pos_abs_max, global_abs_max):

    cax.set_axis_off()
    cax.set_xlim(0.0, 1.0)
    cax.set_ylim(0.0, 1.0)

    if not np.isfinite(global_abs_max) or global_abs_max <= 0:
        global_abs_max = 0.10
    if not np.isfinite(neg_abs_max) or neg_abs_max <= 0:
        neg_abs_max = global_abs_max
    if not np.isfinite(pos_abs_max) or pos_abs_max <= 0:
        pos_abs_max = global_abs_max

    vals = np.array(
        [-neg_abs_max, -0.50 * neg_abs_max, 0.50 * pos_abs_max, pos_abs_max],
        dtype=float
    )

    x_positions = [0.18, 0.36, 0.58, 0.76]
    y_marker = 0.7
    y_title = 0.81
    y_label = 0.62

    # Put ΔNSE above the legend symbols.
    cax.text(
        0.47, y_title, "ΔNSE",
        fontsize=FONT_LEGEND,
        ha="center", va="center",
        transform=cax.transAxes
    )

    for x, v in zip(x_positions, vals):
        marker = "s" if v < 0 else "o"
        face = NODE_NEG_COLOR if v < 0 else NODE_POS_COLOR
        size = float(size_from_abs_delta(abs(v), global_abs_max))
        cax.scatter(
            [x], [y_marker],
            s=size,
            marker=marker,
            facecolor=face,
            edgecolor=NODE_EDGE_COLOR,
            linewidth=0.45,
            alpha=0.78,
            transform=cax.transAxes,
            clip_on=False,
            zorder=3
        )
        cax.text(
            x, y_label, _format_delta_value(v),
            fontsize=FONT_LEGEND,
            ha="center", va="top",
            transform=cax.transAxes
        )

    # Horizontal shared colorbar in the second row.
    pos = cax.get_position()
    cb_left = pos.x0 + pos.width * 0.10
    cb_bottom = pos.y0 + pos.height * 0.32
    cb_width = pos.width * 0.77
    cb_height = pos.height * 0.075
    cb_ax = fig.add_axes([cb_left, cb_bottom, cb_width, cb_height])

    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cb_ax, orientation="horizontal",extend="min")
    cbar.locator = MaxNLocator(nbins=5)
    cb_ax.text(
        0.55, -1.7, "Edge weight",
        transform=cb_ax.transAxes,
        fontsize=FONT_LEGEND,
        ha="center", va="center"
    )
    cbar.ax.tick_params(labelsize=FONT_LEGEND, width=0.6, length=2.5, pad=1.5)
    cbar.outline.set_linewidth(0.8)


# =============================================================================
# 4. Main plotting
# =============================================================================

def main():
    if not os.path.exists(COORD_FILE):
        raise FileNotFoundError(f"Coordinate file not found: {COORD_FILE}")

    adj_file = ADJ_FILE
    if not os.path.exists(adj_file):
        if os.path.exists(ADJ_FILE_FALLBACK):
            adj_file = ADJ_FILE_FALLBACK
        else:
            raise FileNotFoundError(
                f"Adjacency file not found:\n{ADJ_FILE}\nFallback also not found:\n{ADJ_FILE_FALLBACK}"
            )

    coord_df = load_coord_and_delta(COORD_FILE, MODEL_NAMES)
    station_order = coord_df["station"].tolist()
    adj_mats = parse_block_adjacency_csv(adj_file, MODEL_NAMES, station_order)

    lon = coord_df["lon"].to_numpy(dtype=float)
    lat = coord_df["lat"].to_numpy(dtype=float)
    xy = np.column_stack([lon, lat])

    # Global scaling for node sizes.
    delta_values_all = coord_df[MODEL_NAMES].to_numpy(dtype=float)
    abs_delta_max = float(np.nanmax(np.abs(delta_values_all)))
    if not np.isfinite(abs_delta_max):
        abs_delta_max = 0.0

    neg_values = delta_values_all[delta_values_all < 0]
    pos_values = delta_values_all[delta_values_all > 0]
    neg_abs_max = float(np.nanmax(np.abs(neg_values))) if neg_values.size > 0 else 0.0
    pos_abs_max = float(np.nanmax(pos_values)) if pos_values.size > 0 else 0.0

    # Global edge color normalization.
    # Edge weight exactly equal to 1 is displayed in red and is excluded from
    # the continuous colorbar normalization. This prevents a few weight=1 edges
    # from compressing the color differences among the remaining edges.
    all_edge_weights = []
    for model in MODEL_NAMES:
        mat = adj_mats[model]
        if DIRECTED_EDGES:
            weights = mat[(mat > 0) & np.isfinite(mat)]
        else:
            _, weights = get_undirected_edges(mat, xy, top_edge_ratio=TOP_EDGE_RATIO)
        if len(weights) > 0:
            weights = np.asarray(weights, dtype=float)
            weights_for_cmap = weights[~np.isclose(weights, 1.0, atol=EDGE_WEIGHT_ONE_TOL)]
            all_edge_weights.extend(weights_for_cmap.tolist())

    if len(all_edge_weights) == 0:
        vmin, vmax = 0.0, 1.0
    else:
        vmin = float(np.nanmin(all_edge_weights))
        vmax = float(np.nanmax(all_edge_weights))
        if abs(vmax - vmin) < 1e-12:
            vmax = vmin + 1e-6

    norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)

    # Figure layout: 2 rows x 3 columns, last panel for colorbar and legends.
    fig = plt.figure(figsize=(7.25, 4.85), dpi=150)
    gs = fig.add_gridspec(
        2, 3,
        left=0.070, right=0.985,
        bottom=0.105, top=0.925,
        wspace=0.08, hspace=0.3
    )

    axes = {
        "DistGraph": fig.add_subplot(gs[0, 0]),
        "BinGraph": fig.add_subplot(gs[0, 1]),
        "CorrGraph": fig.add_subplot(gs[0, 2]),
        "AdaGraph": fig.add_subplot(gs[1, 0]),
        "HGDL": fig.add_subplot(gs[1, 1]),
    }
    cax = fig.add_subplot(gs[1, 2])

    panel_labels = {
        "DistGraph": "a",
        "BinGraph": "b",
        "CorrGraph": "c",
        "AdaGraph": "d",
        "HGDL": "e",
    }

    for model in MODEL_NAMES:
        ax = axes[model]
        mat = adj_mats[model]

        # Edge weights used for the inset histogram. Keep this consistent with
        # the displayed edge set, including TOP_EDGE_RATIO and directed/undirected setting.
        if DIRECTED_EDGES:
            _hist_edges = get_directed_edges(mat, xy, top_edge_ratio=TOP_EDGE_RATIO)
            hist_weights = np.asarray([e[2] for e in _hist_edges], dtype=float)
        else:
            _, hist_weights = get_undirected_edges(mat, xy, top_edge_ratio=TOP_EDGE_RATIO)

        # Draw edges first.
        if DIRECTED_EDGES:
            # Optional directed drawing. Kept simple to avoid visual clutter.
            # By default, DIRECTED_EDGES=False and LineCollection is used.
            edges = get_directed_edges(mat, xy, top_edge_ratio=TOP_EDGE_RATIO)
            for i, j, w in edges:
                x1, y1 = xy[i]
                x2, y2 = xy[j]
                if np.isclose(w, 1.0, atol=EDGE_WEIGHT_ONE_TOL):
                    color = EDGE_WEIGHT_ONE_COLOR
                    lw = EDGE_LW_MAX
                else:
                    color = EDGE_CMAP(norm(w))
                    lw = EDGE_LW_MIN + (norm(w) * (EDGE_LW_MAX - EDGE_LW_MIN))
                ax.annotate(
                    "",
                    xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(
                        arrowstyle="-|>",
                        color=color,
                        lw=lw,
                        alpha=0.75,
                        mutation_scale=5.5,
                        shrinkA=4.5,
                        shrinkB=4.5
                    ),
                    zorder=1
                )
        else:
            segments, weights = get_undirected_edges(mat, xy, top_edge_ratio=TOP_EDGE_RATIO)
            if len(segments) > 0:
                segments_arr = np.asarray(segments, dtype=float)
                weights = np.asarray(weights, dtype=float)
                is_weight_one = np.isclose(weights, 1.0, atol=EDGE_WEIGHT_ONE_TOL)

                # Continuous colorbar edges: weights not equal to 1.
                if np.any(~is_weight_one):
                    weights_cont = weights[~is_weight_one]
                    segments_cont = segments_arr[~is_weight_one]
                    lw = EDGE_LW_MIN + norm(weights_cont) * (EDGE_LW_MAX - EDGE_LW_MIN)
                    lc = LineCollection(
                        segments_cont,
                        array=weights_cont,
                        cmap=EDGE_CMAP,
                        norm=norm,
                        linewidths=lw,
                        alpha=0.82,
                        zorder=1
                    )
                    ax.add_collection(lc)

                # Weight=1 edges: red highlight, not part of the continuous colorbar.
                if np.any(is_weight_one):
                    segments_one = segments_arr[is_weight_one]
                    lw_one = np.full(np.sum(is_weight_one), EDGE_LW_MAX)
                    lc_one = LineCollection(
                        segments_one,
                        colors=EDGE_WEIGHT_ONE_COLOR,
                        linewidths=lw_one,
                        alpha=0.90,
                        zorder=2
                    )
                    ax.add_collection(lc_one)

        # Draw nodes.
        draw_node_delta(ax, coord_df, model, abs_delta_max)

        # Add edge-weight histogram inset in the upper-left region of each subplot.
        add_edge_weight_histogram(ax, hist_weights, model_name=model)

        set_geo_axes(ax, lon, lat)
        ax.set_title(model, fontsize=FONT_TITLE, pad=5)

        # Panel label, outside but close to the panel.
        FONT_PANEL = 11
        ax.text(
            -0.10, 1.04, panel_labels[model],
            transform=ax.transAxes,
            fontsize=FONT_PANEL,
            fontweight="bold",
            ha="left", va="bottom"
        )

    # Two-row legend in the blank panel:
    # row 1 for ΔNSE sign/size markers; row 2 for the shared horizontal colorbar.
    add_two_row_legend(fig, cax, norm, EDGE_CMAP, neg_abs_max, pos_abs_max, abs_delta_max)

    # Save.
    os.makedirs(DATA_DIR, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=800, bbox_inches="tight")
    fig.savefig(OUT_PDF, bbox_inches="tight")
    plt.close(fig)

    print(f"Figure saved to:\n{OUT_PNG}\n{OUT_PDF}")


if __name__ == "__main__":
    main()
