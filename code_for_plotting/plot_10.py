import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.ticker import MaxNLocator, FormatStrFormatter, FuncFormatter
from scipy.stats import gaussian_kde


# =============================================================================
# 0) Global style
# =============================================================================
mpl.rcParams["font.family"] = "Arial"
mpl.rcParams["font.sans-serif"] = ["Arial"]
mpl.rcParams["axes.unicode_minus"] = False
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42


# =============================================================================
# 1) Paths and user settings
# =============================================================================
BASE_DIR = r"F:\paper 4\第三次计算\绘图\4.4-4"
SANDBOX_DIR = r"/mnt/data"

XLSX_CANDIDATES = [
    os.path.join(BASE_DIR, "DynSt-STSC-AdaLoss-模拟数据1.xlsx"),
    os.path.join(SANDBOX_DIR, "DynSt-STSC-AdaLoss-模拟数据1.xlsx"),
]

ADJ_CANDIDATES = [
    os.path.join(BASE_DIR, "weighted_adjacency.csv"),
    os.path.join(SANDBOX_DIR, "weighted_adjacency.csv"),
]

COORD_CANDIDATES = [
    os.path.join(BASE_DIR, "13站点经纬度.xlsx"),
    r"F:\paper 4\第三次计算\绘图\4.3-2\13站点经纬度.xlsx",
    r"F:\paper 4\第三次计算\13站点经纬度.xlsx",
    os.path.join(SANDBOX_DIR, "13站点经纬度.xlsx"),
]

# Focal station for topology.
# GW8 corresponds to column I if column A is the station-name column.
FOCAL_STATION = "GW13"

# Use only the focal-station column from weighted_adjacency.csv.
# If False, the edge weight is max(A_ij, A_ji).
USE_FOCAL_COLUMN_ONLY = True

EDGE_THRESHOLD = 0.0

OUT_DIR = BASE_DIR if os.path.isdir(BASE_DIR) else SANDBOX_DIR
OUT_PNG = os.path.join(OUT_DIR, f"Fig_4_4_4_{FOCAL_STATION}_topology_gradient_KDE_all_wells1.png")
OUT_PDF = os.path.join(OUT_DIR, f"Fig_4_4_4_{FOCAL_STATION}_topology_gradient_KDE_all_wells1.pdf")


def first_existing_path(candidates, desc):
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        f"Cannot find {desc}. Tried:\n" + "\n".join(candidates)
    )


PTH_XLSX = first_existing_path(XLSX_CANDIDATES, "gradient Excel file")
PTH_ADJ = first_existing_path(ADJ_CANDIDATES, "weighted adjacency CSV")
PTH_COORD = first_existing_path(COORD_CANDIDATES, "coordinate Excel file")


# =============================================================================
# 2) Figure and style settings
# =============================================================================
fig_w = 6.2
fig_h = 5.5

axis_label_fontsize = 11
tick_fontsize = 9.8
legend_fontsize = 9
mean_text_fontsize = 8.5
network_text_fontsize = 8.0
MEAN_TEXT_FONTWEIGHT = "normal" #"bold" 加粗

frame_lw = 0.8
tick_lw = 0.6
tick_len = 3

# KDE colors, consistent with plot_kde_cdf_first_three_columns.py.
COLOR_OBS = "#F89217"
COLOR_ADA = "#2CCCD2"
COLOR_DYN = "#CB819E"
kde_colors = [COLOR_OBS, COLOR_ADA, COLOR_DYN]
kde_labels = ["Observed", "HGDL-AMPL", "HGDL"]

line_lw = 1.15
kde_fill_alpha = 0.16

# Network style.
edge_lw_network = 0.95
edge_color_network = "black"
edge_alpha_network = 0.72

node_size_focal = 130
node_size_normal = 70
node_face_focal = "#E03B98"
node_face_normal = "#F89217"
node_edge_color = "black"
node_edge_lw = 0.50
node_alpha = 0.88

# Mean value annotation in KDE panels.
MEAN_TEXT_X = 0.04
MEAN_TEXT_Y0 = 0.94
MEAN_TEXT_DY = 0.13
SHOW_MEAN_PREFIX = False

# Shared x-axis label below the third row.
SHARED_X_LABEL = r"Hydraulic gradient (m·km$^{-1}$)"
SHARED_X_LABEL_Y = 0.045


# =============================================================================
# 3) Helper functions
# =============================================================================

def clean_columns(df):
    df = df.copy()
    df.columns = [str(c).strip().replace("\n", " ") for c in df.columns]
    return df


def normalize_station_name(x):

    s = str(x).strip()
    if s == "" or s.lower() == "nan":
        return s

    s_upper = s.upper().replace(" ", "")
    if s_upper.startswith("GW"):
        num = s_upper.replace("GW", "")
        try:
            return f"GW{int(float(num))}"
        except Exception:
            return s_upper
    if s_upper.startswith("A"):
        num = s_upper.replace("A", "")
        try:
            return f"GW{int(float(num))}"
        except Exception:
            return s_upper
    try:
        return f"GW{int(float(s_upper))}"
    except Exception:
        return s_upper


def numeric_suffix_label(station):
    """Return only the numeric part of GW labels, e.g., GW8 -> 8."""
    s = normalize_station_name(station)
    if s.upper().startswith("GW"):
        return s[2:]
    return s


def _station_sort_key(s):
    s = normalize_station_name(s)
    if s.upper().startswith("GW") and s[2:].isdigit():
        return int(s[2:])
    return 9999


def read_gradient_table(path):

    xl = pd.ExcelFile(path)
    sheet_name = "真实和模拟的水力梯度" if "真实和模拟的水力梯度" in xl.sheet_names else xl.sheet_names[0]
    df = pd.read_excel(path, sheet_name=sheet_name)
    df = clean_columns(df)

    if df.shape[1] < 28:
        raise ValueError(
            "The gradient sheet must contain at least AB columns. "
            "Expected B-I, K-R, and U-AB gradient groups."
        )

    obs_df = df.iloc[:, 1:9].copy()    # B-I
    ada_df = df.iloc[:, 10:18].copy()  # K-R
    dyn_df = df.iloc[:, 20:28].copy()  # U-AB

    # Use observed-gradient column names as panel names.
    pair_labels = [str(c).strip() for c in obs_df.columns]

    for sub_df in [obs_df, ada_df, dyn_df]:
        for c in sub_df.columns:
            sub_df[c] = pd.to_numeric(sub_df[c], errors="coerce")

    return sheet_name, pair_labels, obs_df, ada_df, dyn_df


def load_coordinates(path):

    df = pd.read_excel(path)
    if df.shape[1] < 3:
        raise ValueError("Coordinate file must contain at least three columns: station, longitude, latitude.")

    station_col = df.columns[0]
    lon_col = None
    lat_col = None

    for c in df.columns:
        sc = str(c).strip().lower()
        if sc in ["lon", "longitude", "经度"]:
            lon_col = c
        if sc in ["lat", "latitude", "纬度"]:
            lat_col = c

    if lon_col is None:
        lon_col = df.columns[1]
    if lat_col is None:
        lat_col = df.columns[2]

    out = pd.DataFrame({
        "station_raw": df[station_col].astype(str),
        "station": df[station_col].map(normalize_station_name),
        "lon": pd.to_numeric(df[lon_col], errors="coerce"),
        "lat": pd.to_numeric(df[lat_col], errors="coerce"),
    })

    out = out.dropna(subset=["lon", "lat"]).copy()
    out = out.drop_duplicates(subset=["station"], keep="first")
    out = out.set_index("station", drop=False)
    return out


def parse_weighted_adjacency(path):

    raw = pd.read_csv(path, header=None)
    if raw.shape[0] < 2 or raw.shape[1] < 2:
        raise ValueError("weighted_adjacency.csv must contain row/column station names and a numeric matrix.")

    col_names = [normalize_station_name(x) for x in raw.iloc[0, 1:].tolist()]
    row_names = [normalize_station_name(x) for x in raw.iloc[1:, 0].tolist()]
    values = raw.iloc[1:, 1:].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)

    n = min(len(row_names), len(col_names), values.shape[0], values.shape[1])
    row_names = row_names[:n]
    col_names = col_names[:n]
    values = values[:n, :n]

    mat_df = pd.DataFrame(values, index=row_names, columns=col_names)
    mat_df = mat_df.loc[~mat_df.index.duplicated(keep="first"), :]
    mat_df = mat_df.loc[:, ~mat_df.columns.duplicated(keep="first")]
    return mat_df


def get_focal_edges(adj_df, focal_station, use_column_only=True, threshold=0.0):

    focal = normalize_station_name(focal_station)
    if focal not in adj_df.index and focal not in adj_df.columns:
        raise ValueError(f"Focal station {focal} was not found in weighted_adjacency.csv.")

    stations = sorted(set(adj_df.index).union(set(adj_df.columns)), key=_station_sort_key)
    edges = []

    for s in stations:
        if s == focal:
            continue
        w_col = float(adj_df.loc[s, focal]) if (s in adj_df.index and focal in adj_df.columns) else 0.0
        w_row = float(adj_df.loc[focal, s]) if (focal in adj_df.index and s in adj_df.columns) else 0.0
        w = w_col if use_column_only else max(w_col, w_row)

        if np.isfinite(w) and w > threshold:
            edges.append((s, focal, w))

    if len(edges) == 0:
        raise ValueError(
            f"No edges connected to {focal} were found. "
            "Check FOCAL_STATION, USE_FOCAL_COLUMN_ONLY, and EDGE_THRESHOLD."
        )

    return edges


def set_axis_style(ax):
    ax.tick_params(
        axis="both",
        which="major",
        labelsize=tick_fontsize,
        width=tick_lw,
        length=tick_len
    )
    for sp in ax.spines.values():
        sp.set_linewidth(frame_lw)
        sp.set_color("black")


def format_tick_remove_trailing_zero(x, pos=None):

    if not np.isfinite(x):
        return ""
    if abs(x - round(x)) < 1e-8:
        return f"{int(round(x))}"
    return f"{x:.1f}"


def format_x_tick_trim_trailing_zero_2dec(x, pos=None):

    if not np.isfinite(x):
        return ""
    return f"{x:.2f}".rstrip("0").rstrip(".")


def kde_curve(values, x_grid):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 2 or np.nanstd(values) <= 1e-12:
        return np.full_like(x_grid, np.nan, dtype=float)
    kde = gaussian_kde(values)
    return kde(x_grid)


def draw_kde_panel(ax, values_list, labels, colors, title):

    valid_values = []
    for vals in values_list:
        vals = np.asarray(vals, dtype=float)
        vals = vals[np.isfinite(vals)]
        valid_values.append(vals)

    all_vals = np.concatenate([v for v in valid_values if v.size > 0])
    x_min = float(np.nanmin(all_vals))
    x_max = float(np.nanmax(all_vals))
    x_range = max(x_max - x_min, 1e-12)
    x_pad = 0.10 * x_range
    x_grid = np.linspace(x_min - x_pad, x_max + x_pad, 350)

    y_max = 0.0
    for vals, label, color in zip(valid_values, labels, colors):
        y_kde = kde_curve(vals, x_grid)
        if np.all(~np.isfinite(y_kde)):
            ax.axvline(np.nanmean(vals), color=color, linewidth=line_lw, label=label, zorder=3)
        else:
            y_max = max(y_max, float(np.nanmax(y_kde)))
            ax.plot(
                x_grid,
                y_kde,
                color=color,
                linewidth=line_lw,
                label=label,
                zorder=3
            )
            ax.fill_between(
                x_grid,
                0,
                y_kde,
                color=color,
                alpha=kde_fill_alpha,
                linewidth=0.0,
                zorder=2
            )

    # Mean values, colored by corresponding KDE colors. Only numbers are shown.
    for i, (vals, color) in enumerate(zip(valid_values, colors)):
        mean_i = float(np.nanmean(vals))
        txt = f"{mean_i:.3f}"
        ax.text(
            MEAN_TEXT_X,
            MEAN_TEXT_Y0 - i * MEAN_TEXT_DY,
            txt,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=mean_text_fontsize,
            fontweight=MEAN_TEXT_FONTWEIGHT,
            color=color,
            zorder=5
        )

    ax.set_title(str(title), fontsize=axis_label_fontsize, pad=2)
    ax.set_xlabel("")
    ax.set_ylabel("Density", fontsize=axis_label_fontsize, labelpad=1)
    ax.set_xlim(x_grid[0], x_grid[-1])
    if y_max > 0:
        ax.set_ylim(0, y_max * 1.15)

    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.xaxis.set_major_formatter(FuncFormatter(format_x_tick_trim_trailing_zero_2dec))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_formatter(FuncFormatter(format_tick_remove_trailing_zero))

    ax.grid(False)
    set_axis_style(ax)


def draw_focal_network(ax, coord_df, adj_df, focal_station):

    focal = normalize_station_name(focal_station)
    edges = get_focal_edges(
        adj_df=adj_df,
        focal_station=focal,
        use_column_only=USE_FOCAL_COLUMN_ONLY,
        threshold=EDGE_THRESHOLD
    )

    all_stations = sorted(coord_df.index.tolist(), key=_station_sort_key)
    sub_coord = coord_df.loc[all_stations].copy()
    xy = {
        s: np.array([sub_coord.loc[s, "lon"], sub_coord.loc[s, "lat"]], dtype=float)
        for s in all_stations
    }

    # Keep only edges whose two end stations have coordinates.
    edge_segments = []
    for s, f, w in edges:
        if s in xy and f in xy:
            edge_segments.append([xy[s], xy[f]])

    if len(edge_segments) > 0:
        lc = LineCollection(
            np.asarray(edge_segments, dtype=float),
            colors=edge_color_network,
            linewidths=edge_lw_network,
            alpha=edge_alpha_network,
            zorder=1
        )
        ax.add_collection(lc)

    # Draw all nodes.
    for s in all_stations:
        is_focal = (s == focal)
        ax.scatter(
            xy[s][0], xy[s][1],
            s=node_size_focal if is_focal else node_size_normal,
            marker="o",
            facecolor=node_face_focal if is_focal else node_face_normal,
            edgecolor=node_edge_color,
            linewidth=node_edge_lw,
            alpha=node_alpha,
            zorder=3
        )
        ax.text(
            xy[s][0], xy[s][1],
            numeric_suffix_label(s),
            fontsize=network_text_fontsize,
            ha="center",
            va="center",
            color="black",
            zorder=4
        )

    lon = sub_coord["lon"].to_numpy(dtype=float)
    lat = sub_coord["lat"].to_numpy(dtype=float)
    x_range = max(float(np.nanmax(lon) - np.nanmin(lon)), 1e-6)
    y_range = max(float(np.nanmax(lat) - np.nanmin(lat)), 1e-6)

    pad_ratio = 0.10
    ax.set_xlim(float(np.nanmin(lon)) - x_range * pad_ratio, float(np.nanmax(lon)) + x_range * pad_ratio)
    ax.set_ylim(float(np.nanmin(lat)) - y_range * pad_ratio, float(np.nanmax(lat)) + y_range * pad_ratio)

    # Keep approximate geographic aspect.
    mean_lat = np.deg2rad(np.nanmean(lat))
    ax.set_aspect(1.0 / max(np.cos(mean_lat), 1e-6), adjustable="box")

    # No outer frame, ticks, or colorbar as requested.
    ax.set_axis_off()

    network_title_fontsize = 10
    ax.text(
        -0.12,
        1.075,
        f"{focal}-centered topology",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=network_title_fontsize,
        fontweight="normal"
    )


# =============================================================================
# 4) Main plotting
# =============================================================================
def main():
    sheet_name, pair_labels, obs_df, ada_df, dyn_df = read_gradient_table(PTH_XLSX)
    coord_df = load_coordinates(PTH_COORD)
    adj_df = parse_weighted_adjacency(PTH_ADJ)

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=300)
    gs = fig.add_gridspec(
        3, 3,
        left=0.070,
        right=0.985,
        bottom=0.105,
        top=0.940,
        wspace=0.22,
        hspace=0.35
    )

    # -------------------------------------------------------------------------
    # Spatial topology panel: first cell in a 3 × 3 layout.
    # -------------------------------------------------------------------------
    ax_net = fig.add_subplot(gs[0, 0])
    draw_focal_network(ax_net, coord_df, adj_df, FOCAL_STATION)

    # -------------------------------------------------------------------------
    # Eight KDE panels in the remaining eight grid cells.
    # -------------------------------------------------------------------------
    kde_positions = [
        (0, 1), (0, 2),
        (1, 0), (1, 1), (1, 2),
        (2, 0), (2, 1), (2, 2),
    ]

    kde_axes = []
    for k, (r, c) in enumerate(kde_positions):
        ax = fig.add_subplot(gs[r, c])
        kde_axes.append(ax)

        obs_vals = obs_df.iloc[:, k].to_numpy(dtype=float)
        ada_vals = ada_df.iloc[:, k].to_numpy(dtype=float)
        dyn_vals = dyn_df.iloc[:, k].to_numpy(dtype=float)

        draw_kde_panel(
            ax=ax,
            values_list=[obs_vals, ada_vals, dyn_vals],
            labels=kde_labels,
            colors=kde_colors,
            title=pair_labels[k]
        )

        # Keep the figure compact by reducing repeated y-axis labels.
        # Keep the y-axis label for the first-row second-column panel (13-1).
        if c != 0 and not (r == 0 and c == 1):
            ax.set_ylabel("")

    # -------------------------------------------------------------------------
    # Shared legend for KDE colors.
    # -------------------------------------------------------------------------
    legend_handles = [
        mpl.lines.Line2D([0], [0], color=COLOR_OBS, lw=line_lw, label="Observed"),
        mpl.lines.Line2D([0], [0], color=COLOR_ADA, lw=line_lw, label="HGDL-AMPL"),
        mpl.lines.Line2D([0], [0], color=COLOR_DYN, lw=line_lw, label="HGDL"),
    ]

    ax_net.legend(
        handles=legend_handles,
        frameon=False,
        fontsize=legend_fontsize,
        loc="lower left",
        bbox_to_anchor=(-0.14, -0.28),
        handlelength=1.5,
        handletextpad=0.4,
        borderaxespad=0.0,
        labelspacing=0.45
    )

    # -------------------------------------------------------------------------
    # Shared x-axis label below the third row.
    # -------------------------------------------------------------------------
    fig.text(
        0.54,
        SHARED_X_LABEL_Y,
        SHARED_X_LABEL,
        ha="center",
        va="center",
        fontsize=axis_label_fontsize
    )

    # Save.
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=800)
    fig.savefig(OUT_PDF)
    plt.close(fig)

    print("Done!")
    print("Input gradient Excel:", PTH_XLSX)
    print("Input gradient sheet:", sheet_name)
    print("Input adjacency CSV:", PTH_ADJ)
    print("Input coordinate Excel:", PTH_COORD)
    print("Focal station:", FOCAL_STATION)
    print("Use focal-station column only:", USE_FOCAL_COLUMN_ONLY)
    print("KDE pair labels:", pair_labels)
    print("Output PNG:", OUT_PNG)
    print("Output PDF:", OUT_PDF)


if __name__ == "__main__":
    main()
