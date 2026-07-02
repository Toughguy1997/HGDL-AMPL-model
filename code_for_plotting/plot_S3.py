
import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
import matplotlib as mpl

# =============================
# 0) Global style: keep close to the reference code
# =============================
mpl.rcParams["font.family"] = "Arial"
mpl.rcParams["font.serif"] = ["Arial"]
mpl.rcParams["axes.unicode_minus"] = False


try:
    gpd.options.io_engine = "pyogrio"
except Exception:
    pass

# -----------------------------
# 1) Paths
# -----------------------------
base_dir = r"F:\paper 4\第三次计算\绘图\空间差值图"

pth_xlsx     = os.path.join(base_dir, "结果4.2.xlsx")
pth_jingguan = os.path.join(base_dir, "六河井灌.shp")
pth_quguan   = os.path.join(base_dir, "六河渠灌.shp")

out_dir = base_dir
os.makedirs(out_dir, exist_ok=True)

out_png = os.path.join(out_dir, "结果4.2_六河灌区_三变量空间点图.png")
out_pdf = os.path.join(out_dir, "结果4.2_六河灌区_三变量空间点图.pdf")

# -----------------------------
# 2) Colors + line widths
# -----------------------------
# Boundary fill colors
col_jingguan_fill = (252/255, 250/255, 246/255)
col_quguan_fill   = (252/255, 250/255, 246/255)

# Boundary line color and widths
col_boundary_edge = "black"
lw_boundary = 0.35
lw_inner    = 0.25
lw_frame    = 0.40

# Points
pt_size = 85
pt_edge = "black"
pt_lw   = 0.45

# Figure size
# 注意：fig_h 主要控制整张画布高度，不一定能直接改变地图图框高度。
# 地图图框高度主要由 MAP_TARGET_HW_RATIO 控制。
fig_w = 7
fig_h = 3.5

# Control map extent.
# Larger -> more surrounding boundary visible; smaller -> points fill the panels more.
POINT_EXTENT_PAD_RATIO = 0.12

# 控制三个地图图框的实际高度。
# 数值越大，图框越高；数值越小，图框越矮。
# 推荐范围：0.65~0.90
# 0.70：略高；0.78：明显变高；0.85：更接近方形。
MAP_TARGET_HW_RATIO = 0.88

# If the three D/E/F columns are comparable, keep True.
# If they are different units/indicators, set False to give each panel an independent colorbar.
USE_COMMON_COLORBAR = True

# -----------------------------
# 3) Helper functions
# -----------------------------
def make_valid_if_needed(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Drop null geometries and repair invalid geometries when necessary."""
    gdf = gdf[gdf.geometry.notnull()].copy()
    try:
        invalid = ~gdf.geometry.is_valid
        if invalid.any():
            try:
                gdf.loc[invalid, "geometry"] = gdf.loc[invalid, "geometry"].make_valid()
            except Exception:
                gdf.loc[invalid, "geometry"] = gdf.loc[invalid, "geometry"].buffer(0)
    except Exception:
        pass
    return gdf


def set_or_convert_crs(gdf: gpd.GeoDataFrame, target_crs=None, default_crs="EPSG:4326") -> gpd.GeoDataFrame:

    if gdf.crs is None:
        gdf = gdf.set_crs(target_crs if target_crs is not None else default_crs, allow_override=True)
    elif target_crs is not None and gdf.crs != target_crs:
        gdf = gdf.to_crs(target_crs)
    return gdf


def get_point_extent(gdf_pts: gpd.GeoDataFrame, pad_ratio=0.12, target_hw_ratio=None):

    minx, miny, maxx, maxy = gdf_pts.total_bounds
    w = maxx - minx
    h = maxy - miny

    # Avoid zero width/height if points are very concentrated
    if w == 0:
        w = 1.0
        minx -= 0.5
        maxx += 0.5
    if h == 0:
        h = 1.0
        miny -= 0.5
        maxy += 0.5

    pad_x = w * pad_ratio
    pad_y = h * pad_ratio

    xmin = minx - pad_x
    xmax = maxx + pad_x
    ymin = miny - pad_y
    ymax = maxy + pad_y

    # Enforce target map-box height/width ratio.
    # If the current extent is too flat, expand only the Y range.
    if target_hw_ratio is not None:
        width = xmax - xmin
        height = ymax - ymin
        current_hw_ratio = height / width

        if current_hw_ratio < target_hw_ratio:
            target_height = width * target_hw_ratio
            extra_y = (target_height - height) / 2.0
            ymin -= extra_y
            ymax += extra_y

    return xmin, xmax, ymin, ymax


def make_norm_and_cmap(values):

    vmin = float(pd.Series(values).min())
    vmax = float(pd.Series(values).max())

    if vmin < 0 < vmax:
        m = max(abs(vmin), abs(vmax))
        norm = TwoSlopeNorm(vmin=-m, vcenter=0.0, vmax=m)
        cmap = plt.get_cmap("magma")
    else:
        norm = Normalize(vmin=vmin, vmax=vmax)
        cmap = plt.get_cmap("magma")

    return norm, cmap


def draw_boundary(ax, jingguan, quguan, extent):
    if len(quguan) > 0:
        quguan.plot(
            ax=ax,
            color=col_quguan_fill,
            edgecolor=col_boundary_edge,
            linewidth=lw_inner,
            zorder=2
        )

    if len(jingguan) > 0:
        jingguan.plot(
            ax=ax,
            color=col_jingguan_fill,
            edgecolor=col_boundary_edge,
            linewidth=lw_inner,
            zorder=3
        )

    # Draw boundaries again for clearer lines
    if len(quguan) > 0:
        quguan.boundary.plot(ax=ax, color=col_boundary_edge, linewidth=lw_boundary, zorder=4)
    if len(jingguan) > 0:
        jingguan.boundary.plot(ax=ax, color=col_boundary_edge, linewidth=lw_boundary, zorder=5)

    xmin, xmax, ymin, ymax = extent
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

    ax.set_aspect("equal", adjustable="box")

    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)

    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(lw_frame)
        sp.set_color("black")


# -----------------------------
# 4) Read boundary layers
# -----------------------------
jingguan = gpd.read_file(pth_jingguan)
quguan   = gpd.read_file(pth_quguan)

jingguan = make_valid_if_needed(jingguan)
quguan   = make_valid_if_needed(quguan)

# Use the first available boundary CRS as target CRS.
if jingguan.crs is not None:
    target_crs = jingguan.crs
elif quguan.crs is not None:
    target_crs = quguan.crs
else:
    target_crs = "EPSG:4326"

jingguan = set_or_convert_crs(jingguan, target_crs=target_crs)
quguan   = set_or_convert_crs(quguan,   target_crs=target_crs)

# -----------------------------
# 5) Read Excel points
# -----------------------------
df = pd.read_excel(pth_xlsx)
df.columns = [str(c).strip().replace("\n", " ") for c in df.columns]

# Use Excel column positions exactly:
# A: station id/name, B: longitude, C: latitude, D/E/F: values
if df.shape[1] < 6:
    raise ValueError(f"Excel 至少需要 6 列：A列站点，B/C列经纬度，D/E/F列数值。当前列数为：{df.shape[1]}")

col_station = df.columns[0]
col_lon     = df.columns[1]
col_lat     = df.columns[2]
value_cols  = list(df.columns[3:6])

for c in [col_lon, col_lat] + value_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df = df.dropna(subset=[col_lon, col_lat] + value_cols).copy()

gdf_pts = gpd.GeoDataFrame(
    df,
    geometry=gpd.points_from_xy(df[col_lon], df[col_lat]),
    crs="EPSG:4326"
).to_crs(target_crs)

# Use point distribution to set the map extent.
# MAP_TARGET_HW_RATIO is the key parameter for increasing panel height.
extent = get_point_extent(
    gdf_pts,
    pad_ratio=POINT_EXTENT_PAD_RATIO,
    target_hw_ratio=MAP_TARGET_HW_RATIO
)

# -----------------------------
# 6) Color mapping setup
# -----------------------------
if USE_COMMON_COLORBAR:
    all_values = pd.concat([gdf_pts[c] for c in value_cols], axis=0)
    common_norm, common_cmap = make_norm_and_cmap(all_values)
    norms = [common_norm, common_norm, common_norm]
    cmaps = [common_cmap, common_cmap, common_cmap]
else:
    norms, cmaps = [], []
    for c in value_cols:
        norm_i, cmap_i = make_norm_and_cmap(gdf_pts[c])
        norms.append(norm_i)
        cmaps.append(cmap_i)

# -----------------------------
# 7) Figure layout: 1 row x 3 maps + colorbar row
# -----------------------------
fig = plt.figure(figsize=(fig_w, fig_h), dpi=300)

gs = fig.add_gridspec(
    nrows=2, ncols=3,
    height_ratios=[1.0, 0.04],
    hspace=0.00,
    wspace=0.05
)

axes = [fig.add_subplot(gs[0, i]) for i in range(3)]

if USE_COMMON_COLORBAR:
    cax_common = fig.add_subplot(gs[1, :])
    caxes = [cax_common]
else:
    caxes = [fig.add_subplot(gs[1, i]) for i in range(3)]

# -----------------------------
# 8) Draw maps and points
# -----------------------------
sc_list = []
panel_labels = ["a", "b", "c"]

for i, ax in enumerate(axes):
    draw_boundary(ax, jingguan, quguan, extent)

    sc = ax.scatter(
        gdf_pts.geometry.x,
        gdf_pts.geometry.y,
        c=gdf_pts[value_cols[i]],
        cmap=cmaps[i],
        norm=norms[i],
        s=pt_size,
        edgecolors=pt_edge,
        linewidths=pt_lw,
        zorder=10
    )
    sc_list.append(sc)

    # Panel label
    ax.text(
        0.018, 0.985, panel_labels[i],
        transform=ax.transAxes,
        ha="left", va="top",
        fontsize=11,
        fontweight = "bold"
    )

    # Do not show A/B/C column names above panels.
    # If titles are needed later, uncomment the following line:
    # ax.set_title(str(value_cols[i]), fontsize=10, pad=2)

# -----------------------------
# 9) Colorbars
# -----------------------------
if USE_COMMON_COLORBAR:
    cax_common.set_frame_on(False)
    cax_common.set_xticks([])
    cax_common.set_yticks([])

    cb = fig.colorbar(sc_list[0], cax=cax_common, orientation="horizontal", extend="min")
    # cb.set_label("Value", fontsize=9)
    cb.ax.tick_params(labelsize=9, pad=1, width=0.5, length=2)

else:
    for i, cax in enumerate(caxes):
        cax.set_frame_on(False)
        cax.set_xticks([])
        cax.set_yticks([])

        cb = fig.colorbar(sc_list[i], cax=cax, orientation="horizontal", extend="both")
        cb.set_label(str(value_cols[i]), fontsize=9)
        cb.ax.tick_params(labelsize=8, pad=1, width=0.5, length=2)

# -----------------------------
# 10) Save
# -----------------------------
# 注意：此处只控制整张图边缘留白。
# 地图图框高度主要由 MAP_TARGET_HW_RATIO 控制。
fig.subplots_adjust(left=0.02, right=0.99, top=0.99, bottom=0.01)

CBAR_X0 = 0.22
CBAR_Y0 = 0.16
CBAR_WIDTH = 0.55
CBAR_HEIGHT = 0.042

if USE_COMMON_COLORBAR:
    cax_common.set_position([CBAR_X0, CBAR_Y0, CBAR_WIDTH, CBAR_HEIGHT])
else:
    # If using independent colorbars for the three panels, control them here.
    cbar_positions = [
        [0.08, CBAR_Y0, 0.22, CBAR_HEIGHT],
        [0.39, CBAR_Y0, 0.22, CBAR_HEIGHT],
        [0.70, CBAR_Y0, 0.22, CBAR_HEIGHT],
    ]
    for cax, pos in zip(caxes, cbar_positions):
        cax.set_position(pos)

fig.savefig(out_png, dpi=800)
fig.savefig(out_pdf)
plt.close(fig)

print("Done!")
print("Columns used:")
print("  station:", col_station)
print("  lon:", col_lon)
print("  lat:", col_lat)
print("  values:", value_cols)
print("Map target height/width ratio:", MAP_TARGET_HW_RATIO)
print("PNG:", out_png)
print("PDF:", out_pdf)
