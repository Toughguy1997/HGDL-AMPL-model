import warnings
warnings.filterwarnings('ignore')

import os
import copy
import math
import itertools
import numpy as np
import pandas as pd
import tensorflow as tf
from keras import backend as K
from scipy import stats
from datetime import datetime
from sklearn.preprocessing import StandardScaler


# =============================================================================
# Paths and model setting
# =============================================================================

# Root path on your computer
pth_cwd = r" "
os.chdir(pth_cwd)

pth_dt_gw = " "
pth_dt_meteo = " "
pth_adj = os.path.join(pth_cwd, " custom_adjacency_13wells.xlsx")
pth_coord = os.path.join(pth_cwd, " well_coordinates_13wells.xlsx")

pth_out = " "
os.makedirs(pth_out, exist_ok=True)

# =============================================================================
# Hyperparameters

HP_SEARCH_GRID = {
    "seed": [25],
    "n_steps_in": [14, 16, 18, 20],
    "lstm_units": [64, 128, 256, 512],
    "static_units": [64, 128, 256, 512],
    "comb_units": [128, 256, 512],
    "dropout": [0.1],
    "targetlr": [0.0001, 0.0003],
    "epochs": [150],
    "batchsize": [32, 64],
}

n_dynamic_features = 5

HPi_early_patience = 15
HPi_early_min_delta = 1e-6

DTW_MAX_LAG = 6
CMI_N_BINS = 5
ADD_EDGE_TOP_RATIO = 0.2
LAG_KERNEL_SIGMA = 1.0
EPS = 1e-10

NSE_DELTA = 0.1
ADAPT_EMA_BETA = 0.9
W_DATA_MIN = 0.5
W_DATA_MAX = 2.0
W_PHYS_MIN = 0.5
W_PHYS_MAX = 2.0
PHYS_TARGET_RATIO_MIN = 0.0
PHYS_TARGET_RATIO_MAX = 0.5
PHYS_WARMUP_EPOCHS = 10
LAMBDA_PHYS_MIN = 0.0
LAMBDA_PHYS_MAX = 2.0


# =============================================================================
# Utility functions
# =============================================================================

def lr_warmup_cosine_decay(global_step,
                           warmup_steps,
                           hold=0,
                           total_steps=0,
                           start_lr=0.0,
                           target_lr=0.001):
    """Warm-up + cosine learning-rate decay."""
    learning_rate = 0.5 * target_lr * (
        1 + np.cos(np.pi * (global_step - warmup_steps - hold) /
                   float(total_steps - warmup_steps - hold))
    )
    warmup_lr = target_lr * (global_step / warmup_steps)
    if hold > 0:
        learning_rate = np.where(global_step > warmup_steps + hold, learning_rate, target_lr)
    learning_rate = np.where(global_step < warmup_steps, warmup_lr, learning_rate)
    return learning_rate


class WarmupCosineDecay(tf.keras.callbacks.Callback):
    def __init__(self, total_steps=0, warmup_steps=0, start_lr=0.0, target_lr=1e-3, hold=0):
        super(WarmupCosineDecay, self).__init__()
        self.start_lr = start_lr
        self.hold = hold
        self.total_steps = total_steps
        self.global_step = 0
        self.target_lr = target_lr
        self.warmup_steps = warmup_steps
        self.lrs = []

    def on_batch_end(self, batch, logs=None):
        self.global_step += 1
        lr = self.model.optimizer.learning_rate.numpy()
        self.lrs.append(lr)

    def on_batch_begin(self, batch, logs=None):
        lr = lr_warmup_cosine_decay(global_step=self.global_step,
                                    total_steps=self.total_steps,
                                    warmup_steps=self.warmup_steps,
                                    start_lr=self.start_lr,
                                    target_lr=self.target_lr,
                                    hold=self.hold)
        self.model.optimizer.learning_rate.assign(lr)


def natural_sort_key(s):
    import re
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', s)]


def ensure_gwl_column(df):
    if "GWL" in df.columns:
        return df
    if len(df.columns) == 1:
        df = df.copy()
        df.columns = ["GWL"]
        return df
    raise ValueError("Groundwater CSV must contain a column named 'GWL' or exactly one value column.")


def haversine_km(lon1, lat1, lon2, lat2):

    R = 6371.0
    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c


def minmax_normalize_matrix(mat, mask=None):
    out = np.zeros_like(mat, dtype=float)
    if mask is None:
        mask = np.ones_like(mat, dtype=bool)
    vals = mat[mask]
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return out
    vmin, vmax = np.min(vals), np.max(vals)
    if abs(vmax - vmin) < EPS:
        out[mask] = 1.0
    else:
        out[mask] = (mat[mask] - vmin) / (vmax - vmin + EPS)
        out[out < 0] = 0.0
        out[out > 1] = 1.0
    return out


def dtw_average_squared_distance(x, y):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n, m = len(x), len(y)
    if n == 0 or m == 0:
        return np.inf
    dp = np.full((n + 1, m + 1), np.inf)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        xi = x[i - 1]
        for j in range(1, m + 1):
            cost = (xi - y[j - 1]) ** 2
            dp[i, j] = cost + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    # average by approximate path length to reduce length effect
    return dp[n, m] / (n + m)


def dtw_similarity(x, y):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) == 0 or len(y) == 0:
        return 0.0
    dist = dtw_average_squared_distance(x, y)
    all_vals = np.concatenate([x, y])
    dtw_max_theo = (np.nanmax(all_vals) - np.nanmin(all_vals)) ** 2
    if not np.isfinite(dist) or dtw_max_theo < EPS:
        return 0.0
    sim = 1.0 - min(dist / (dtw_max_theo + EPS), 1.0)
    return float(max(0.0, min(1.0, sim)))


def equal_frequency_bins(x, n_bins=5):
    x = np.asarray(x, dtype=float)
    valid = np.isfinite(x)
    bins = np.zeros(len(x), dtype=int)
    if valid.sum() == 0:
        return bins
    ranks = pd.Series(x[valid]).rank(method='first').values
    q = np.floor((ranks - 1) / max(valid.sum(), 1) * n_bins).astype(int)
    q[q >= n_bins] = n_bins - 1
    q[q < 0] = 0
    bins[valid] = q
    return bins


def conditional_mutual_information(x, y, z, n_bins=5, eps=1e-10):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    x, y, z = x[valid], y[valid], z[valid]
    if len(x) < n_bins * 2:
        return 0.0

    xb = equal_frequency_bins(x, n_bins)
    yb = equal_frequency_bins(y, n_bins)
    zb = equal_frequency_bins(z, n_bins)

    counts = np.zeros((n_bins, n_bins, n_bins), dtype=float)
    for a, b, c in zip(xb, yb, zb):
        counts[a, b, c] += 1.0

    n = counts.sum()
    if n <= 0:
        return 0.0

    p_xyz = counts / n
    p_xz = p_xyz.sum(axis=1)       # x,z
    p_yz = p_xyz.sum(axis=0)       # y,z
    p_z = p_xyz.sum(axis=(0, 1))   # z

    cmi = 0.0
    for a in range(n_bins):
        for b in range(n_bins):
            for c in range(n_bins):
                p = p_xyz[a, b, c]
                if p <= 0:
                    continue
                num = p * p_z[c]
                den = p_xz[a, c] * p_yz[b, c]
                cmi += p * np.log((num + eps) / (den + eps))
    return float(max(cmi, 0.0))


def load_adjacency_matrix(path, node_codes):

    if not os.path.exists(path):
        raise FileNotFoundError(f"Adjacency matrix file not found: {path}")

    # Try labeled format first
    try:
        df = pd.read_excel(path, index_col=0)
        idx = [str(x).strip() for x in df.index]
        cols = [str(x).strip() for x in df.columns]
        df.index = idx
        df.columns = cols
        if all(code in df.index for code in node_codes) and all(code in df.columns for code in node_codes):
            mat = df.loc[node_codes, node_codes].values.astype(float)
        else:
            # Maybe the first column is not an index, fallback to raw numeric
            raw = pd.read_excel(path, header=None).values
            raw = raw.astype(float)
            if raw.shape[0] != len(node_codes) or raw.shape[1] != len(node_codes):
                raise ValueError("Adjacency matrix shape does not match the number of stations.")
            mat = raw
    except Exception:
        raw = pd.read_excel(path, header=None).values
        raw = raw.astype(float)
        if raw.shape[0] != len(node_codes) or raw.shape[1] != len(node_codes):
            raise ValueError("Adjacency matrix shape does not match the number of stations.")
        mat = raw

    mat = (mat > 0).astype(float)
    np.fill_diagonal(mat, 0.0)
    return mat


def load_coordinates(path, node_codes):

    if not os.path.exists(path):
        raise FileNotFoundError(f"Coordinate file not found: {path}")
    df = pd.read_excel(path)
    if df.shape[1] < 3:
        raise ValueError("Coordinate file must have at least three columns: station, longitude, latitude.")
    df = df.iloc[:, :3].copy()
    df.columns = ["station", "lon", "lat"]
    df["station"] = df["station"].astype(str).str.strip()
    if not all(code in set(df["station"]) for code in node_codes):
        raise ValueError("Coordinate file station names must include A1 to A13 corresponding to GW files.")
    df = df.set_index("station").loc[node_codes]
    coords = df[["lon", "lat"]].values.astype(float)
    return coords


def build_stsc_lag_adjacency(gw_train, initial_adj, coords,
                             max_lag=6, n_bins=5, add_top_ratio=0.20,
                             sigma_tau=1.0):

    T, N = gw_train.shape
    B = initial_adj.astype(float).copy()
    np.fill_diagonal(B, 0.0)

    # Distance matrix
    dist = np.zeros((N, N), dtype=float)
    for i in range(N):
        for j in range(N):
            if i == j:
                dist[i, j] = 0.0
            else:
                dist[i, j] = haversine_km(coords[i, 0], coords[i, 1], coords[j, 0], coords[j, 1])
                dist[i, j] = max(dist[i, j], EPS)

    dtw_best = np.zeros((N, N), dtype=float)
    tau_mat = np.ones((N, N), dtype=int)
    cmi_mat = np.zeros((N, N), dtype=float)

    # Compute directional DTW lag and synchronous CMI for all off-diagonal pairs.
    for i in range(N):
        for j in range(N):
            if i == j:
                continue

            # DTW lag: source j at t-l explains target i at t; l from 1 to max_lag.
            best_sim = -np.inf
            best_lag = 1
            for lag in range(1, max_lag + 1):
                target_i = gw_train[lag:, i]
                source_j = gw_train[:-lag, j]
                valid = np.isfinite(target_i) & np.isfinite(source_j)
                if valid.sum() < 5:
                    sim = 0.0
                else:
                    sim = dtw_similarity(target_i[valid], source_j[valid])
                if sim > best_sim:
                    best_sim = sim
                    best_lag = lag
            dtw_best[i, j] = max(best_sim, 0.0)
            tau_mat[i, j] = best_lag

            # CMI conditioned on signed hydraulic gradient. Use synchronous series as a stable physical-dependence filter.
            hi = gw_train[:, i]
            hj = gw_train[:, j]
            grad = (hi - hj) / dist[i, j]
            valid = np.isfinite(hi) & np.isfinite(hj) & np.isfinite(grad)
            if valid.sum() < n_bins * 2:
                cmi = 0.0
            else:
                cmi = conditional_mutual_information(hi[valid], hj[valid], grad[valid], n_bins=n_bins)
            cmi_mat[i, j] = cmi

    offdiag_mask = ~np.eye(N, dtype=bool)
    dtw_norm = minmax_normalize_matrix(dtw_best, mask=offdiag_mask)
    cmi_norm = minmax_normalize_matrix(cmi_mat, mask=offdiag_mask)
    stsc_raw = dtw_norm * cmi_norm
    np.fill_diagonal(stsc_raw, 0.0)

    # Add top 20% initially unconnected undirected pairs based on pair STSC score.
    retained = (B > 0).astype(float)
    pair_scores = []
    for i in range(N):
        for j in range(i + 1, N):
            if retained[i, j] == 0 and retained[j, i] == 0:
                score = max(stsc_raw[i, j], stsc_raw[j, i])
                pair_scores.append((score, i, j))

    if len(pair_scores) > 0 and add_top_ratio > 0:
        pair_scores = sorted(pair_scores, key=lambda x: x[0], reverse=True)
        n_add = int(math.ceil(len(pair_scores) * add_top_ratio))
        n_add = max(1, n_add) if len(pair_scores) > 0 else 0
        for score, i, j in pair_scores[:n_add]:
            if score > 0:
                retained[i, j] = 1.0
                retained[j, i] = 1.0

    # Final directional STSC edge weights for retained edges.
    edge_mask = (retained > 0) & offdiag_mask
    stsc_weight = minmax_normalize_matrix(stsc_raw, mask=edge_mask)
    stsc_weight[~edge_mask] = 0.0
    np.fill_diagonal(stsc_weight, 0.0)

    # Construct soft-lag multi-lag adjacency matrices for l = 1..K.
    A_lags = np.zeros((max_lag, N, N), dtype=float)
    for i in range(N):
        for j in range(N):
            if i == j or stsc_weight[i, j] <= 0:
                continue
            tau = tau_mat[i, j]
            lags = np.arange(1, max_lag + 1)
            kernel = np.exp(-((lags - tau) ** 2) / (2 * sigma_tau ** 2))
            kernel = kernel / (kernel.sum() + EPS)
            for idx_l, lag in enumerate(lags):
                A_lags[idx_l, i, j] = stsc_weight[i, j] * kernel[idx_l]

    # Normalize over all source wells and all lag steps for each target well.
    for i in range(N):
        total = A_lags[:, i, :].sum()
        if total > EPS:
            A_lags[:, i, :] = A_lags[:, i, :] / total

    return A_lags.astype(np.float32), stsc_weight, tau_mat, retained


def make_graph_sequences(X_full, Y_full, dates, n_steps_in):

    X, Y, target_dates = [], [], []
    for idx in range(n_steps_in, len(dates)):
        X.append(X_full[idx - n_steps_in:idx, :, :])
        Y.append(Y_full[idx, :])
        target_dates.append(dates[idx])
    return np.asarray(X, dtype=np.float32), np.asarray(Y, dtype=np.float32), pd.to_datetime(target_dates)


def compute_station_loss_table(sim_df, obs_df, station_names, y_std_raw, nse_delta=0.1):

    sim_arr = np.asarray(sim_df.values, dtype=float)
    obs_arr = np.asarray(obs_df.values, dtype=float)
    y_std_raw = np.asarray(y_std_raw, dtype=float).reshape(1, -1)

    err = sim_arr - obs_arr
    denom = (y_std_raw + nse_delta) ** 2
    station_data_loss = np.mean((err ** 2) / denom, axis=0)

    mse = np.mean(err ** 2, axis=0)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(err), axis=0)
    bias = np.mean(err, axis=0)

    out = pd.DataFrame({
        "Station": station_names,
        "DataLoss_NSEstar": station_data_loss,
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "Bias": bias
    })
    return out


def compute_station_physics_loss_table(sim_df, obs_df, station_names, edge_pairs, edge_distances):

    sim_arr = np.asarray(sim_df.values, dtype=float)
    obs_arr = np.asarray(obs_df.values, dtype=float)
    edge_pairs = np.asarray(edge_pairs, dtype=np.int32)
    edge_distances = np.asarray(edge_distances, dtype=float).reshape(-1)
    n_nodes = len(station_names)

    if edge_distances.shape[0] != edge_pairs.shape[0]:
        raise ValueError("edge_distances length must match the number of edge pairs.")

    edge_errors = []
    edge_records = []
    for e_idx, ((i, j), d_ij) in enumerate(zip(edge_pairs, edge_distances)):
        d_ij = max(float(d_ij), EPS)
        obs_grad = (obs_arr[:, i] - obs_arr[:, j]) / d_ij
        sim_grad = (sim_arr[:, i] - sim_arr[:, j]) / d_ij
        edge_w1 = np.mean(np.abs(np.sort(sim_grad) - np.sort(obs_grad)))
        edge_errors.append(edge_w1)
        edge_records.append({
            "edge_id": e_idx,
            "i_index": int(i),
            "j_index": int(j),
            "i_station": station_names[int(i)],
            "j_station": station_names[int(j)],
            "edge_distance_km": d_ij,
            "PhysLoss_W1_Gradient": edge_w1
        })

    edge_errors = np.asarray(edge_errors, dtype=float)
    station_sum = np.zeros(n_nodes, dtype=float)
    station_degree = np.zeros(n_nodes, dtype=float)
    for edge_w1, (i, j) in zip(edge_errors, edge_pairs):
        station_sum[int(i)] += edge_w1
        station_sum[int(j)] += edge_w1
        station_degree[int(i)] += 1.0
        station_degree[int(j)] += 1.0

    station_mean = np.full(n_nodes, np.nan, dtype=float)
    valid = station_degree > 0
    station_mean[valid] = station_sum[valid] / station_degree[valid]

    station_phys_loss = pd.DataFrame({
        "Station": station_names,
        "PhysLoss_IncidentW1Gradient_Mean": station_mean,
        "PhysLoss_IncidentW1Gradient_Sum": station_sum,
        "Incident_Edge_Count": station_degree.astype(int)
    })
    edge_phys_loss = pd.DataFrame(edge_records)
    return station_phys_loss, edge_phys_loss



def make_unique_undirected_edge_pairs(edge_adj):

    edge_adj = np.asarray(edge_adj)
    n_nodes = edge_adj.shape[0]
    pairs = []
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if edge_adj[i, j] > 0 or edge_adj[j, i] > 0:
                pairs.append((i, j))
    if len(pairs) == 0:
        raise ValueError("No edge pairs found for hydraulic-gradient consistency loss.")
    return np.asarray(pairs, dtype=np.int32)


def make_edge_distances_km(edge_pairs, coords, eps=1e-10):

    edge_pairs = np.asarray(edge_pairs, dtype=np.int32)
    coords = np.asarray(coords, dtype=float)
    distances = []
    for i, j in edge_pairs:
        d_ij = haversine_km(coords[i, 0], coords[i, 1], coords[j, 0], coords[j, 1])
        distances.append(max(float(d_ij), float(eps)))
    return np.asarray(distances, dtype=np.float32)


class AdaptivePhysicsInformedModel(tf.keras.Model):

    def __init__(self,
                 base_model,
                 y_mean,
                 y_std,
                 edge_pairs,
                 edge_distances,
                 steps_per_epoch,
                 nse_delta=0.1,
                 ema_beta=0.9,
                 w_data_min=0.5,
                 w_data_max=2.0,
                 w_phys_min=0.5,
                 w_phys_max=2.0,
                 phys_target_ratio_min=0.02,
                 phys_target_ratio_max=0.20,
                 phys_warmup_epochs=10,
                 lambda_phys_min=0.0,
                 lambda_phys_max=2.0,
                 eps=1e-10,
                 station_names=None,
                 **kwargs):
        super().__init__(**kwargs)
        self.base_model = base_model

        self.y_mean = tf.constant(np.asarray(y_mean, dtype=np.float32), dtype=tf.float32)
        self.y_std = tf.constant(np.asarray(y_std, dtype=np.float32), dtype=tf.float32)
        self.n_nodes = int(len(y_mean))
        if station_names is None:
            self.station_names = [f"S{i + 1}" for i in range(self.n_nodes)]
        else:
            if len(station_names) != self.n_nodes:
                raise ValueError("station_names length must match the number of nodes.")
            # Use simple, safe metric names for Keras history columns.
            self.station_names = [str(s).replace(" ", "_").replace("-", "_") for s in station_names]

        edge_pairs = np.asarray(edge_pairs, dtype=np.int32)
        if edge_pairs.ndim != 2 or edge_pairs.shape[1] != 2:
            raise ValueError("edge_pairs must have shape (n_edges, 2).")
        self.edge_i = tf.constant(edge_pairs[:, 0], dtype=tf.int32)
        self.edge_j = tf.constant(edge_pairs[:, 1], dtype=tf.int32)
        self.n_edges = int(edge_pairs.shape[0])

        edge_distances = np.asarray(edge_distances, dtype=np.float32).reshape(-1)
        if edge_distances.shape[0] != self.n_edges:
            raise ValueError("edge_distances length must match the number of edge pairs.")
        edge_distances = np.maximum(edge_distances, np.float32(eps))
        self.edge_distances = tf.constant(edge_distances, dtype=tf.float32)

        self.steps_per_epoch = int(max(1, steps_per_epoch))
        self.nse_delta = float(nse_delta)
        self.ema_beta = float(ema_beta)

        self.w_data_min = float(w_data_min)
        self.w_data_max = float(w_data_max)
        self.w_phys_min = float(w_phys_min)
        self.w_phys_max = float(w_phys_max)

        self.phys_target_ratio_min = float(phys_target_ratio_min)
        self.phys_target_ratio_max = float(phys_target_ratio_max)
        self.phys_warmup_steps = int(max(1, phys_warmup_epochs * self.steps_per_epoch))
        self.lambda_phys_min = float(lambda_phys_min)
        self.lambda_phys_max = float(lambda_phys_max)
        self.eps = float(eps)

        # EMA states for station errors, edge errors, and loss-level balance.
        self.ema_station_error = tf.Variable(
            tf.zeros((self.n_nodes,), dtype=tf.float32),
            trainable=False,
            name="ema_station_error"
        )
        self.ema_edge_error = tf.Variable(
            tf.zeros((self.n_edges,), dtype=tf.float32),
            trainable=False,
            name="ema_edge_error"
        )
        self.ema_data_loss = tf.Variable(0.0, trainable=False, dtype=tf.float32, name="ema_data_loss")
        self.ema_phys_loss = tf.Variable(0.0, trainable=False, dtype=tf.float32, name="ema_phys_loss")

        # Initial smoothed loss values used to compute relative reduction rates
        # in Sect. 2.3.3. They are initialized from the first training batch.
        self.initial_data_loss = tf.Variable(0.0, trainable=False, dtype=tf.float32, name="initial_data_loss")
        self.initial_phys_loss = tf.Variable(0.0, trainable=False, dtype=tf.float32, name="initial_phys_loss")
        self.initial_loss_initialized = tf.Variable(False, trainable=False, dtype=tf.bool, name="initial_loss_initialized")

        self.train_step_counter = tf.Variable(0, trainable=False, dtype=tf.int64, name="adaptive_step")

        # Metrics shown in model.fit history.
        self.loss_tracker = tf.keras.metrics.Mean(name="loss")
        self.data_loss_tracker = tf.keras.metrics.Mean(name="data_loss")
        self.phys_loss_tracker = tf.keras.metrics.Mean(name="phys_loss")
        self.lambda_tracker = tf.keras.metrics.Mean(name="lambda_phys")

        # Per-epoch station-wise data-loss trackers.
        # Keras will automatically create validation columns with the prefix "val_".
        self.station_loss_trackers = [
            tf.keras.metrics.Mean(name=f"data_loss_{name}")
            for name in self.station_names
        ]

        # Per-epoch station-wise physical-loss trackers.
        # The physical loss is edge/pair based. Here each edge loss is assigned
        # to its two incident stations and averaged by station degree.
        self.station_phys_loss_trackers = [
            tf.keras.metrics.Mean(name=f"phys_loss_{name}")
            for name in self.station_names
        ]

        # Per-epoch station-wise adaptive data-loss weight trackers.
        # These weights are used inside the station-adaptive NSE*-type data fitting loss.
        self.station_data_weight_trackers = [
            tf.keras.metrics.Mean(name=f"w_data_{name}")
            for name in self.station_names
        ]

        # Per-epoch edge-wise adaptive physical-loss weight trackers.
        # Each connected well pair has one adaptive weight in the W1 hydraulic-gradient loss.
        self.edge_names = [
            f"{self.station_names[int(i)]}_{self.station_names[int(j)]}"
            for i, j in edge_pairs
        ]
        self.edge_phys_weight_trackers = [
            tf.keras.metrics.Mean(name=f"w_phys_{name}")
            for name in self.edge_names
        ]

    @property
    def metrics(self):
        return [
            self.loss_tracker,
            self.data_loss_tracker,
            self.phys_loss_tracker,
            self.lambda_tracker
        ] + self.station_loss_trackers + self.station_phys_loss_trackers \
          + self.station_data_weight_trackers + self.edge_phys_weight_trackers

    def call(self, inputs, training=False):
        return self.base_model(inputs, training=training)

    def _minmax01(self, x):
        xmin = tf.reduce_min(x)
        xmax = tf.reduce_max(x)
        return tf.cond(
            tf.greater(xmax - xmin, self.eps),
            lambda: (x - xmin) / (xmax - xmin + self.eps),
            lambda: tf.zeros_like(x)
        )

    def _mean_normalize(self, w):
        return w / (tf.reduce_mean(w) + self.eps)

    def _ema_assign(self, ema_var, current_value):
        is_first = tf.equal(self.train_step_counter, 0)
        new_value = tf.cond(
            is_first,
            lambda: current_value,
            lambda: self.ema_beta * ema_var + (1.0 - self.ema_beta) * current_value
        )
        ema_var.assign(new_value)
        return new_value

    def _compute_adaptive_loss(self, y_true, y_pred, update_state):

        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)

        y_true_raw = y_true * self.y_std + self.y_mean
        y_pred_raw = y_pred * self.y_std + self.y_mean

        # ------------------------------------------------------------------
        # 1. Station-adaptive NSE*-type data fitting loss
        # ------------------------------------------------------------------
        denom = tf.square(self.y_std + self.nse_delta)
        station_error = tf.reduce_mean(tf.square(y_pred_raw - y_true_raw) / denom, axis=0)

        if update_state:
            station_error_smooth = self._ema_assign(self.ema_station_error, station_error)
        else:
            station_error_smooth = self.ema_station_error

        station_error_norm = self._minmax01(station_error_smooth)
        w_data = self.w_data_min + (self.w_data_max - self.w_data_min) * station_error_norm
        w_data = self._mean_normalize(w_data)
        data_loss = tf.reduce_mean(w_data * station_error)

        # ------------------------------------------------------------------
        # 2. Edge-adaptive signed relative-water-level consistency loss
        # ------------------------------------------------------------------
        obs_i = tf.gather(y_true_raw, self.edge_i, axis=1)
        obs_j = tf.gather(y_true_raw, self.edge_j, axis=1)
        sim_i = tf.gather(y_pred_raw, self.edge_i, axis=1)
        sim_j = tf.gather(y_pred_raw, self.edge_j, axis=1)

        # Distance-normalized signed hydraulic gradient.
        # y is in groundwater-level units and distance is in kilometers, so the
        # loss uses a consistent m/km-type gradient scale.
        obs_diff = (obs_i - obs_j) / self.edge_distances
        sim_diff = (sim_i - sim_j) / self.edge_distances

        # Empirical one-dimensional W1 distance by sorted order statistics.
        obs_sort = tf.sort(obs_diff, axis=0)
        sim_sort = tf.sort(sim_diff, axis=0)
        edge_error = tf.reduce_mean(tf.abs(sim_sort - obs_sort), axis=0)

        if update_state:
            edge_error_smooth = self._ema_assign(self.ema_edge_error, edge_error)
        else:
            edge_error_smooth = self.ema_edge_error

        edge_error_norm = self._minmax01(edge_error_smooth)
        w_phys = self.w_phys_min + (self.w_phys_max - self.w_phys_min) * edge_error_norm
        w_phys = self._mean_normalize(w_phys)
        weighted_edge_error = w_phys * edge_error
        phys_loss = tf.reduce_mean(weighted_edge_error)

        # Convert edge-level physical loss to station-level physical loss.
        # Each unique undirected edge contributes the same weighted edge loss to
        # the two incident stations. The station value is the mean over incident edges.
        station_phys_sum = (
            tf.math.unsorted_segment_sum(weighted_edge_error, self.edge_i, self.n_nodes) +
            tf.math.unsorted_segment_sum(weighted_edge_error, self.edge_j, self.n_nodes)
        )
        edge_ones = tf.ones_like(weighted_edge_error, dtype=tf.float32)
        station_phys_degree = (
            tf.math.unsorted_segment_sum(edge_ones, self.edge_i, self.n_nodes) +
            tf.math.unsorted_segment_sum(edge_ones, self.edge_j, self.n_nodes)
        )
        station_phys_error = tf.math.divide_no_nan(station_phys_sum, station_phys_degree)

        # ------------------------------------------------------------------
        # 3. Dynamic balance between data loss and physical loss
        # ------------------------------------------------------------------
        if update_state:
            data_loss_smooth = self._ema_assign(self.ema_data_loss, data_loss)
            phys_loss_smooth = self._ema_assign(self.ema_phys_loss, phys_loss)

            # Initialize reference losses from the first training batch.
            # These values correspond to the initial losses used in Sect. 2.3.3
            # for calculating relative reduction rates.
            def _init_initial_losses():
                self.initial_data_loss.assign(tf.maximum(data_loss_smooth, self.eps))
                self.initial_phys_loss.assign(tf.maximum(phys_loss_smooth, self.eps))
                self.initial_loss_initialized.assign(True)
                return tf.constant(0, dtype=tf.int32)

            tf.cond(
                tf.logical_not(self.initial_loss_initialized),
                _init_initial_losses,
                lambda: tf.constant(0, dtype=tf.int32)
            )
        else:
            data_loss_smooth = self.ema_data_loss
            phys_loss_smooth = self.ema_phys_loss

        # Relative loss reduction rates with respect to the initial smoothed losses.
        # r_data and r_phys are clipped to [0, 1] to avoid unstable behavior when
        # a loss temporarily increases above its initial value.
        initial_data = tf.maximum(self.initial_data_loss, self.eps)
        initial_phys = tf.maximum(self.initial_phys_loss, self.eps)
        r_data = tf.clip_by_value((initial_data - data_loss_smooth) / (initial_data + self.eps), 0.0, 1.0)
        r_phys = tf.clip_by_value((initial_phys - phys_loss_smooth) / (initial_phys + self.eps), 0.0, 1.0)

        # Relative training difficulty indicator.
        # R < 1 means the hydraulic-gradient consistency loss is reduced more slowly
        # than the data fitting loss, so the physical contribution should be increased.
        # R > 1 means physical consistency is improving faster, so the physical
        # contribution can be relaxed.
        R_reduce = (r_phys + self.eps) / (r_data + self.eps)

        # Map R to a target physical-loss contribution T_phys and constrain it
        # between Tmin and Tmax. T0 is the midpoint of the prescribed range.
        T0 = 0.5 * (self.phys_target_ratio_min + self.phys_target_ratio_max)
        target_ratio_raw = T0 / (R_reduce + self.eps)
        target_ratio_raw = tf.clip_by_value(
            target_ratio_raw,
            self.phys_target_ratio_min,
            self.phys_target_ratio_max
        )

        # Warm-up function. The physical-loss contribution is weak at the beginning
        # and gradually increases as the model first learns basic GWL dynamics.
        step_float = tf.cast(self.train_step_counter, tf.float32)
        warmup_steps_float = tf.cast(self.phys_warmup_steps, tf.float32)
        phi_warmup = tf.minimum(1.0, step_float / (warmup_steps_float + self.eps))
        target_ratio = phi_warmup * target_ratio_raw
        target_ratio = tf.clip_by_value(target_ratio, 0.0, 1.0 - 1e-6)

        # Update lambda_phys so that lambda_phys * L_phys occupies the target
        # contribution of the total objective: T = lambda*L_phys/(L_data + lambda*L_phys).
        lambda_raw = (
            target_ratio / (1.0 - target_ratio + self.eps)
            * data_loss_smooth / (phys_loss_smooth + self.eps)
        )
        lambda_phys = tf.clip_by_value(lambda_raw, self.lambda_phys_min, self.lambda_phys_max)

        total_loss = data_loss + lambda_phys * phys_loss
        return total_loss, data_loss, phys_loss, lambda_phys, station_error, station_phys_error, w_data, w_phys

    def train_step(self, data):
        if len(data) == 3:
            x, y, sample_weight = data
        else:
            x, y = data
            sample_weight = None

        with tf.GradientTape() as tape:
            y_pred = self(x, training=True)
            total_loss, data_loss, phys_loss, lambda_phys, station_error, station_phys_error, w_data, w_phys = self._compute_adaptive_loss(
                y, y_pred, update_state=True
            )
            if self.losses:
                total_loss = total_loss + tf.add_n(self.losses)

        gradients = tape.gradient(total_loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.trainable_variables))
        self.train_step_counter.assign_add(1)

        batch_size_float = tf.cast(tf.shape(y)[0], tf.float32)

        self.loss_tracker.update_state(total_loss)
        self.data_loss_tracker.update_state(data_loss)
        self.phys_loss_tracker.update_state(phys_loss)
        self.lambda_tracker.update_state(lambda_phys)
        for idx, tracker in enumerate(self.station_loss_trackers):
            tracker.update_state(station_error[idx], sample_weight=batch_size_float)
        for idx, tracker in enumerate(self.station_phys_loss_trackers):
            tracker.update_state(station_phys_error[idx], sample_weight=batch_size_float)
        for idx, tracker in enumerate(self.station_data_weight_trackers):
            tracker.update_state(w_data[idx], sample_weight=batch_size_float)
        for idx, tracker in enumerate(self.edge_phys_weight_trackers):
            tracker.update_state(w_phys[idx], sample_weight=batch_size_float)

        results = {
            "loss": self.loss_tracker.result(),
            "data_loss": self.data_loss_tracker.result(),
            "phys_loss": self.phys_loss_tracker.result(),
            "lambda_phys": self.lambda_tracker.result()
        }
        for name, tracker in zip(self.station_names, self.station_loss_trackers):
            results[f"data_loss_{name}"] = tracker.result()
        for name, tracker in zip(self.station_names, self.station_phys_loss_trackers):
            results[f"phys_loss_{name}"] = tracker.result()
        for name, tracker in zip(self.station_names, self.station_data_weight_trackers):
            results[f"w_data_{name}"] = tracker.result()
        for name, tracker in zip(self.edge_names, self.edge_phys_weight_trackers):
            results[f"w_phys_{name}"] = tracker.result()
        return results

    def test_step(self, data):
        if len(data) == 3:
            x, y, sample_weight = data
        else:
            x, y = data
            sample_weight = None

        y_pred = self(x, training=False)
        total_loss, data_loss, phys_loss, lambda_phys, station_error, station_phys_error, w_data, w_phys = self._compute_adaptive_loss(
            y, y_pred, update_state=False
        )
        if self.losses:
            total_loss = total_loss + tf.add_n(self.losses)

        batch_size_float = tf.cast(tf.shape(y)[0], tf.float32)

        self.loss_tracker.update_state(total_loss)
        self.data_loss_tracker.update_state(data_loss)
        self.phys_loss_tracker.update_state(phys_loss)
        self.lambda_tracker.update_state(lambda_phys)
        for idx, tracker in enumerate(self.station_loss_trackers):
            tracker.update_state(station_error[idx], sample_weight=batch_size_float)
        for idx, tracker in enumerate(self.station_phys_loss_trackers):
            tracker.update_state(station_phys_error[idx], sample_weight=batch_size_float)
        for idx, tracker in enumerate(self.station_data_weight_trackers):
            tracker.update_state(w_data[idx], sample_weight=batch_size_float)
        for idx, tracker in enumerate(self.edge_phys_weight_trackers):
            tracker.update_state(w_phys[idx], sample_weight=batch_size_float)

        results = {
            "loss": self.loss_tracker.result(),
            "data_loss": self.data_loss_tracker.result(),
            "phys_loss": self.phys_loss_tracker.result(),
            "lambda_phys": self.lambda_tracker.result()
        }
        for name, tracker in zip(self.station_names, self.station_loss_trackers):
            results[f"data_loss_{name}"] = tracker.result()
        for name, tracker in zip(self.station_names, self.station_phys_loss_trackers):
            results[f"phys_loss_{name}"] = tracker.result()
        for name, tracker in zip(self.station_names, self.station_data_weight_trackers):
            results[f"w_data_{name}"] = tracker.result()
        for name, tracker in zip(self.edge_names, self.edge_phys_weight_trackers):
            results[f"w_phys_{name}"] = tracker.result()
        return results


# =============================================================================
# Custom STSC-guided lag-aware GC-LSTM layer
# =============================================================================

class STSCLagGCLSTM(tf.keras.layers.Layer):

    def __init__(self, units, A_lags, **kwargs):
        super(STSCLagGCLSTM, self).__init__(**kwargs)
        self.units = int(units)
        self.A_lags_np = np.asarray(A_lags, dtype=np.float32)
        self.K_lag = self.A_lags_np.shape[0]
        self.N_nodes = self.A_lags_np.shape[1]
        self.A_lags = tf.constant(self.A_lags_np, dtype=tf.float32)

    def build(self, input_shape):
        # input_shape: (batch, time, N, F)
        input_dim = int(input_shape[-1])
        u = self.units

        # Input-to-gate weights
        self.W_xi = self.add_weight(shape=(input_dim, u), initializer='glorot_uniform', name='W_xi')
        self.W_xf = self.add_weight(shape=(input_dim, u), initializer='glorot_uniform', name='W_xf')
        self.W_xo = self.add_weight(shape=(input_dim, u), initializer='glorot_uniform', name='W_xo')
        self.W_xc = self.add_weight(shape=(input_dim, u), initializer='glorot_uniform', name='W_xc')

        # Self hidden-state-to-gate weights
        self.W_hi = self.add_weight(shape=(u, u), initializer='orthogonal', name='W_hi')
        self.W_hf = self.add_weight(shape=(u, u), initializer='orthogonal', name='W_hf')
        self.W_ho = self.add_weight(shape=(u, u), initializer='orthogonal', name='W_ho')
        self.W_hc = self.add_weight(shape=(u, u), initializer='orthogonal', name='W_hc')

        # Lag-aware neighbor message-to-gate weights
        self.W_mi = self.add_weight(shape=(u, u), initializer='glorot_uniform', name='W_mi')
        self.W_mf = self.add_weight(shape=(u, u), initializer='glorot_uniform', name='W_mf')
        self.W_mo = self.add_weight(shape=(u, u), initializer='glorot_uniform', name='W_mo')
        self.W_mc = self.add_weight(shape=(u, u), initializer='glorot_uniform', name='W_mc')

        # Biases
        self.b_i = self.add_weight(shape=(u,), initializer='zeros', name='b_i')
        self.b_f = self.add_weight(shape=(u,), initializer='ones', name='b_f')
        self.b_o = self.add_weight(shape=(u,), initializer='zeros', name='b_o')
        self.b_c = self.add_weight(shape=(u,), initializer='zeros', name='b_c')

        super(STSCLagGCLSTM, self).build(input_shape)

    def call(self, x_seq):
        # x_seq: (batch, time, N, F)
        batch_size = tf.shape(x_seq)[0]
        h = tf.zeros((batch_size, self.N_nodes, self.units), dtype=x_seq.dtype)
        c = tf.zeros((batch_size, self.N_nodes, self.units), dtype=x_seq.dtype)
        h_history = []

        time_slices = tf.unstack(x_seq, axis=1)
        for x_t in time_slices:
            # Lag-aware neighbor groundwater-state message M_t.
            m_t = tf.zeros_like(h)
            for lag in range(1, self.K_lag + 1):
                if len(h_history) >= lag:
                    h_lag = h_history[-lag]
                else:
                    h_lag = tf.zeros_like(h)
                A_l = self.A_lags[lag - 1]  # (N, N), target i, source j
                # Aggregate source-node hidden states into target nodes.
                m_l = tf.einsum('ij,bju->biu', A_l, h_lag)
                m_t = m_t + m_l

            i_t = tf.sigmoid(tf.tensordot(x_t, self.W_xi, axes=1) +
                             tf.tensordot(h, self.W_hi, axes=1) +
                             tf.tensordot(m_t, self.W_mi, axes=1) + self.b_i)
            f_t = tf.sigmoid(tf.tensordot(x_t, self.W_xf, axes=1) +
                             tf.tensordot(h, self.W_hf, axes=1) +
                             tf.tensordot(m_t, self.W_mf, axes=1) + self.b_f)
            o_t = tf.sigmoid(tf.tensordot(x_t, self.W_xo, axes=1) +
                             tf.tensordot(h, self.W_ho, axes=1) +
                             tf.tensordot(m_t, self.W_mo, axes=1) + self.b_o)
            c_hat = tf.tanh(tf.tensordot(x_t, self.W_xc, axes=1) +
                            tf.tensordot(h, self.W_hc, axes=1) +
                            tf.tensordot(m_t, self.W_mc, axes=1) + self.b_c)

            c = f_t * c + i_t * c_hat
            h = o_t * tf.tanh(c)
            h_history.append(h)

        return h  # (batch, N, units)

    def get_config(self):
        config = super().get_config()
        config.update({"units": self.units, "A_lags": self.A_lags_np.tolist()})
        return config


# =============================================================================
# Load time series data
# =============================================================================

# List and sort groundwater files, assumed to correspond to A1-A13 in order.
dt_list_files = sorted([f for f in os.listdir(pth_dt_gw) if f.lower().endswith('.csv')],
                       key=natural_sort_key)
if len(dt_list_files) == 0:
    raise FileNotFoundError(f"No groundwater CSV files found in {pth_dt_gw}")

dt_list_gw = []
for f in dt_list_files:
    temp = pd.read_csv(os.path.join(pth_dt_gw, f),
                       parse_dates=['Date'], index_col=0,
                       dayfirst=True, decimal='.', sep=',')
    temp = ensure_gwl_column(temp)
    dt_list_gw.append(temp)

# ID names from files, e.g., BB_27381001_GW-Data.csv -> BB_27381001
dt_list_names = [f.replace('_GW.csv', '') for f in dt_list_files]
N_nodes = len(dt_list_names)
node_codes = [f"A{i+1}" for i in range(N_nodes)]

# Load meteorological/dynamic data for each station
dt_list_meteo = []
for name in dt_list_names:
    pth_m = os.path.join(pth_dt_meteo, name + '_meteo.csv')
    if not os.path.exists(pth_m):
        raise FileNotFoundError(f"Meteorological file not found: {pth_m}")
    temp = pd.read_csv(pth_m, parse_dates=['Date'], index_col=0,
                       dayfirst=True, decimal='.', sep=',')
    dt_list_meteo.append(temp)

pd.DataFrame({"ID": dt_list_names, "NodeCode": node_codes}).to_csv("IDremaining_graph.csv", sep=';', index=False)


# =============================================================================
# Load static features: direct input, no GCN
# =============================================================================

# Keep the baseline environmental static features by default.
# If you need tsfeat.csv, replace this path with './01data/features/tsfeat.csv'.
dt_static_features = pd.read_csv('static_attribute.csv', index_col=[0], encoding='ISO-8859-1')

missing_static = [name for name in dt_list_names if name not in dt_static_features.index]
if missing_static:
    raise ValueError(f"Static feature file is missing stations: {missing_static}")

dt_static_features = dt_static_features.loc[dt_list_names]
scaler_static = StandardScaler()
dt_static_features_n = scaler_static.fit_transform(dt_static_features)


# =============================================================================
# Data preprocessing and graph construction
# =============================================================================

# Define split dates
date_start_stop = pd.to_datetime("2016-01-01", format="%Y-%m-%d")
date_start_test = pd.to_datetime("2018-01-01", format="%Y-%m-%d")

# Merge meteo + GWL for every station; keep common dates across all stations.
station_data = []
for i in range(N_nodes):
    tempdata = dt_list_meteo[i].join(dt_list_gw[i], how='inner')
    if "GWL" not in tempdata.columns:
        raise ValueError(f"Merged data for {dt_list_names[i]} does not contain 'GWL'.")
    station_data.append(tempdata.sort_index())

common_dates = station_data[0].index
for df in station_data[1:]:
    common_dates = common_dates.intersection(df.index)
common_dates = pd.to_datetime(common_dates).sort_values()
max_n_steps_in = max(HP_SEARCH_GRID["n_steps_in"])
if len(common_dates) <= max_n_steps_in + 10:
    raise ValueError("Too few common dates across stations for graph sequence modelling.")

# Fit scalers on train+validation period, same logic as the baseline code.
scalers = []
scalers_y = []
station_scaled = []
for i in range(N_nodes):
    df = station_data[i].loc[common_dates].copy()
    train_stop_df = df[df.index < date_start_test]
    scalers.append(StandardScaler().fit(train_stop_df))
    scalers_y.append(StandardScaler().fit(pd.DataFrame(train_stop_df["GWL"])))
    arr_n = scalers[i].transform(df)
    station_scaled.append(pd.DataFrame(arr_n, index=df.index, columns=df.columns))

# Dynamic features are the first n_dynamic_features columns, following the baseline code.
dyn_cols = station_scaled[0].columns[:n_dynamic_features].tolist()
if "GWL" in dyn_cols:
    print("Warning: 'GWL' is among dynamic input columns. Ensure it contains historical GWL only in sequences.")

# Target is normalized GWL.
T_all = len(common_dates)
X_full = np.zeros((T_all, N_nodes, n_dynamic_features), dtype=np.float32)
Y_full = np.zeros((T_all, N_nodes), dtype=np.float32)
GW_raw = np.zeros((T_all, N_nodes), dtype=np.float32)

for i in range(N_nodes):
    df_n = station_scaled[i].loc[common_dates]
    X_full[:, i, :] = df_n[dyn_cols].values.astype(np.float32)
    Y_full[:, i] = df_n["GWL"].values.astype(np.float32)
    GW_raw[:, i] = station_data[i].loc[common_dates, "GWL"].values.astype(np.float32)

# Load prior adjacency and coordinates.
initial_adj = load_adjacency_matrix(pth_adj, node_codes)
coords = load_coordinates(pth_coord, node_codes)

# Build STSC and multi-lag adjacency using training period only to avoid leakage.
train_mask_for_graph = common_dates < date_start_stop
GW_train_for_graph = GW_raw[train_mask_for_graph, :]
if GW_train_for_graph.shape[0] <= DTW_MAX_LAG + 10:
    raise ValueError("Training period is too short for STSC/DTW lag calculation.")

A_lags, stsc_weight, tau_mat, retained_adj = build_stsc_lag_adjacency(
    gw_train=GW_train_for_graph,
    initial_adj=initial_adj,
    coords=coords,
    max_lag=DTW_MAX_LAG,
    n_bins=CMI_N_BINS,
    add_top_ratio=ADD_EDGE_TOP_RATIO,
    sigma_tau=LAG_KERNEL_SIGMA
)

# Export graph products for checking.
graph_out_dir = os.path.join(pth_out, "graph_products")
os.makedirs(graph_out_dir, exist_ok=True)
pd.DataFrame(initial_adj, index=node_codes, columns=node_codes).to_csv(os.path.join(graph_out_dir, "initial_binary_adjacency.csv"))
pd.DataFrame(retained_adj, index=node_codes, columns=node_codes).to_csv(os.path.join(graph_out_dir, "retained_binary_adjacency_after_STSC.csv"))
pd.DataFrame(stsc_weight, index=node_codes, columns=node_codes).to_csv(os.path.join(graph_out_dir, "final_STSC_weighted_adjacency.csv"))
pd.DataFrame(tau_mat, index=node_codes, columns=node_codes).to_csv(os.path.join(graph_out_dir, "DTW_dominant_lag_1to6.csv"))
for lag in range(1, DTW_MAX_LAG + 1):
    pd.DataFrame(A_lags[lag - 1], index=node_codes, columns=node_codes).to_csv(
        os.path.join(graph_out_dir, f"multi_lag_adjacency_lag{lag}.csv")
    )

# Static feature input base matrix: direct station-wise static features.
# It is repeated for each sample inside every hyperparameter trial because
# n_steps_in changes the number of generated graph sequences.
static_node_features = dt_static_features_n.astype(np.float32)  # (N, S)


# =============================================================================
# Parameters for adaptive physics-informed loss
# =============================================================================

# These values are used to convert normalized model outputs back to original
# groundwater-level units inside the custom loss.
y_mean_raw = np.asarray([scalers_y[i].mean_[0] for i in range(N_nodes)], dtype=np.float32)
y_std_raw = np.asarray([scalers_y[i].scale_[0] for i in range(N_nodes)], dtype=np.float32)

# Use final retained graph edges. For the hydraulic-gradient consistency loss,
# each undirected edge pair is kept only once.
loss_edge_pairs = make_unique_undirected_edge_pairs(retained_adj)
loss_edge_distances_km = make_edge_distances_km(loss_edge_pairs, coords, eps=EPS)

edge_pair_df = pd.DataFrame({
    "edge_i_index": loss_edge_pairs[:, 0],
    "edge_j_index": loss_edge_pairs[:, 1],
    "edge_i_node": [node_codes[i] for i in loss_edge_pairs[:, 0]],
    "edge_j_node": [node_codes[j] for j in loss_edge_pairs[:, 1]],
    "edge_i_station": [dt_list_names[i] for i in loss_edge_pairs[:, 0]],
    "edge_j_station": [dt_list_names[j] for j in loss_edge_pairs[:, 1]],
    "edge_distance_km": loss_edge_distances_km
})
edge_pair_path = os.path.join(graph_out_dir, "physics_loss_unique_edge_pairs.csv")
edge_pair_df.to_csv(edge_pair_path, index=False, encoding="utf-8-sig")
print("Number of unique edge pairs used in physics loss:", len(loss_edge_pairs))
print(f"Physics-loss edge pairs exported to: {edge_pair_path}")


# =============================================================================
# Model construction
# =============================================================================

def build_model(n_steps, n_nodes, n_dyn_features, n_static_features,
                A_lags, lstm_units, static_units, comb_units, dropout_rate):
    dyn_in = tf.keras.Input(shape=(n_steps, n_nodes, n_dyn_features), name="dynamic_input")
    stat_in = tf.keras.Input(shape=(n_nodes, n_static_features), name="static_input")

    # STSC-lag GC-LSTM: graph convolution is inside LSTM gates.
    dyn_h = STSCLagGCLSTM(lstm_units, A_lags, name="stsc_lag_gclstm")(dyn_in)
    dyn_h = tf.keras.layers.Dropout(dropout_rate)(dyn_h)

    # Static features: direct MLP, no GCN.
    stat_h = tf.keras.layers.Dense(static_units, activation='relu', name="static_mlp")(stat_in)
    stat_h = tf.keras.layers.Dropout(dropout_rate)(stat_h)

    comb = tf.keras.layers.Concatenate(axis=-1)([dyn_h, stat_h])
    comb = tf.keras.layers.Dense(comb_units, activation='relu')(comb)
    comb = tf.keras.layers.Dropout(dropout_rate)(comb)

    # Station-wise output, one GWL prediction for every well.
    out = tf.keras.layers.Dense(1, activation='linear')(comb)
    out = tf.keras.layers.Reshape((n_nodes,), name="gwl_output")(out)

    return tf.keras.Model(inputs=[dyn_in, stat_in], outputs=out)


# =============================================================================
# Hyperparameter optimization, prediction, evaluation
# =============================================================================

def compute_metrics_from_normalized_prediction(sim_n, y_true_n, dates_index):
    """Inverse-transform normalized predictions and observations, then compute station-wise metrics."""
    sim_df = pd.DataFrame(index=dates_index)
    obs_df = pd.DataFrame(index=dates_index)
    results_df = pd.DataFrame(index=dates_index)

    for i, name in enumerate(dt_list_names):
        sim_i = scalers_y[i].inverse_transform(sim_n[:, i].reshape(-1, 1)).flatten()
        obs_i = scalers_y[i].inverse_transform(y_true_n[:, i].reshape(-1, 1)).flatten()
        sim_df[i] = sim_i
        obs_df[i] = obs_i
        results_df[name + "_sim"] = sim_i
        results_df[name + "_obs"] = obs_i

    err = sim_df - obs_df
    err_nash = obs_df - np.mean(obs_df, axis=0)

    MSE = np.mean(err ** 2, axis=0)
    RMSE = np.sqrt(MSE)
    MAE = np.mean(np.abs(err), axis=0)

    if sim_df.isnull().any().any():
        rr = np.full(N_nodes, np.nan)
    else:
        rr = np.zeros(N_nodes)
        for i in range(N_nodes):
            rr[i] = stats.pearsonr(sim_df.iloc[:, i], obs_df.iloc[:, i])[0]

    NSE = 1 - (np.sum(err ** 2, axis=0) / np.sum(err_nash ** 2, axis=0))
    Bias = np.mean(err, axis=0)
    alpha = np.std(sim_df, axis=0) / np.std(obs_df, axis=0)
    beta = np.mean(sim_df, axis=0) / np.mean(obs_df, axis=0)
    KGE = 1 - np.sqrt((rr - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)

    scores_df = pd.DataFrame([NSE, KGE, rr ** 2, Bias, MAE, RMSE]).transpose()
    scores_df.index = dt_list_names
    scores_df.columns = ['NSE', 'KGE', 'R2', 'Bias', 'MAE', 'RMSE']
    return sim_df, obs_df, results_df, scores_df


def make_hyperparameter_combinations(grid):
    """Create a list of hyperparameter dictionaries from HP_SEARCH_GRID."""
    keys = list(grid.keys())
    values = [grid[k] for k in keys]
    combos = []
    for vals in itertools.product(*values):
        combos.append(dict(zip(keys, vals)))
    return combos


hyperparameter_combinations = make_hyperparameter_combinations(HP_SEARCH_GRID)
print("Total hyperparameter combinations:", len(hyperparameter_combinations))
print("NSE objective period:", HP_OBJECTIVE_PERIOD)

hp_out_dir = os.path.join(pth_out, "hyperparameter_optimization")
os.makedirs(hp_out_dir, exist_ok=True)

all_trial_results = []
all_station_results = []
best_objective = -np.inf
best_trial_info = None

for trial_id, hp in enumerate(hyperparameter_combinations):
    K.clear_session()

    HPi_seed = int(hp["seed"])
    HPi_n_steps_in = int(hp["n_steps_in"])
    HPi_lstm_size = int(hp["lstm_units"])
    HPi_static_size = int(hp["static_units"])
    HPi_comb_size = int(hp["comb_units"])
    HPi_dropout = float(hp["dropout"])
    HPi_targetlr = float(hp["targetlr"])
    HPi_epochs = int(hp["epochs"])
    HPi_batchsize = int(hp["batchsize"])

    # Keep trial folder names short to avoid Windows path-length issues.
    # Full hyperparameter values are preserved in the summary CSV/Excel files.
    trial_name = f"trial_{trial_id:04d}"
    trial_label = (
        f"{trial_name}"
        f"_step{HPi_n_steps_in}"
        f"_lstm{HPi_lstm_size}"
        f"_static{HPi_static_size}"
        f"_comb{HPi_comb_size}"
        f"_drop{str(HPi_dropout).replace('.', 'p')}"
        f"_lr{str(HPi_targetlr).replace('.', 'p')}"
        f"_bs{HPi_batchsize}"
        f"_seed{HPi_seed}"
    )
    pth_out_i = os.path.join(hp_out_dir, trial_name)
    os.makedirs(pth_out_i, exist_ok=True)

    print("\n" + "=" * 90)
    print(f"Starting {trial_label}")
    print("Hyperparameters:", hp)
    print("=" * 90)

    now1 = datetime.now()
    np.random.seed(HPi_seed)
    tf.random.set_seed(HPi_seed)

    # n_steps_in is optimized, so graph sequences must be generated inside each trial.
    # STSC, A_lags, static features, scalers, and raw time series remain outside the loop.
    X_all, Y_all, target_dates = make_graph_sequences(X_full, Y_full, common_dates, HPi_n_steps_in)

    train_mask = target_dates < date_start_stop
    stop_mask = (target_dates >= date_start_stop) & (target_dates < date_start_test)
    test_mask = target_dates >= date_start_test

    X_train = X_all[train_mask]
    Y_train = Y_all[train_mask]
    X_stop = X_all[stop_mask]
    Y_stop = Y_all[stop_mask]
    X_test = X_all[test_mask]
    Y_test = Y_all[test_mask]
    stop_dates = target_dates[stop_mask]
    test_dates = target_dates[test_mask]

    if len(X_train) == 0 or len(X_stop) == 0 or len(X_test) == 0:
        print("Skipped because train/validation/test samples are insufficient.")
        continue

    X_train_stat = np.repeat(static_node_features[None, :, :], X_train.shape[0], axis=0)
    X_stop_stat = np.repeat(static_node_features[None, :, :], X_stop.shape[0], axis=0)
    X_test_stat = np.repeat(static_node_features[None, :, :], X_test.shape[0], axis=0)

    print("Data shapes:")
    print("X_train:", X_train.shape, "Y_train:", Y_train.shape, "X_train_stat:", X_train_stat.shape)
    print("X_stop :", X_stop.shape, "Y_stop :", Y_stop.shape)
    print("X_test :", X_test.shape, "Y_test :", Y_test.shape)

    base_model = build_model(n_steps=HPi_n_steps_in,
                             n_nodes=N_nodes,
                             n_dyn_features=X_train.shape[-1],
                             n_static_features=X_train_stat.shape[-1],
                             A_lags=A_lags,
                             lstm_units=HPi_lstm_size,
                             static_units=HPi_static_size,
                             comb_units=HPi_comb_size,
                             dropout_rate=HPi_dropout)

    steps_per_epoch = int(np.ceil(len(X_train) / HPi_batchsize))

    model = AdaptivePhysicsInformedModel(
        base_model=base_model,
        y_mean=y_mean_raw,
        y_std=y_std_raw,
        edge_pairs=loss_edge_pairs,
        edge_distances=loss_edge_distances_km,
        steps_per_epoch=steps_per_epoch,
        nse_delta=NSE_DELTA,
        ema_beta=ADAPT_EMA_BETA,
        w_data_min=W_DATA_MIN,
        w_data_max=W_DATA_MAX,
        w_phys_min=W_PHYS_MIN,
        w_phys_max=W_PHYS_MAX,
        phys_target_ratio_min=PHYS_TARGET_RATIO_MIN,
        phys_target_ratio_max=PHYS_TARGET_RATIO_MAX,
        phys_warmup_epochs=PHYS_WARMUP_EPOCHS,
        lambda_phys_min=LAMBDA_PHYS_MIN,
        lambda_phys_max=LAMBDA_PHYS_MAX,
        eps=EPS,
        station_names=node_codes,
        name="adaptive_physics_informed_model"
    )

    # Build variables before summary and checkpoint.
    _ = model([X_train[:1], X_train_stat[:1]], training=False)

    optimizer = tf.keras.optimizers.Adam(epsilon=0.0001)
    model.compile(optimizer=optimizer)
    base_model.summary()

    weights_path = os.path.join(pth_out_i, 'model.weights.h5')
    model_mc = tf.keras.callbacks.ModelCheckpoint(filepath=weights_path,
                                                  save_best_only=True,
                                                  save_weights_only=True,
                                                  monitor='val_loss')
    model_es = tf.keras.callbacks.EarlyStopping(monitor='val_loss',
                                                patience=HPi_early_patience,
                                                min_delta=HPi_early_min_delta,
                                                mode='min',
                                                restore_best_weights=False,
                                                verbose=1)
    total_steps = int(np.ceil(len(X_train) / HPi_batchsize) * HPi_epochs)
    warmup_steps = max(1, int(np.ceil(len(X_train) / HPi_batchsize)))
    model_wcd = WarmupCosineDecay(total_steps=total_steps,
                                  warmup_steps=warmup_steps,
                                  hold=0,
                                  target_lr=HPi_targetlr)

    model_history = model.fit([X_train, X_train_stat], Y_train,
                              validation_data=([X_stop, X_stop_stat], Y_stop),
                              epochs=HPi_epochs,
                              verbose=2,
                              batch_size=HPi_batchsize,
                              shuffle=True,
                              callbacks=[model_mc, model_es, model_wcd])

    now2 = datetime.now()
    timetaken = round((now2 - now1).total_seconds()) / 60
    print('\n timetaken = ' + str(timetaken) + '\n')

    # Predict with best checkpoint weights.
    model.load_weights(weights_path)
    sim_stop_n = model.predict([X_stop, X_stop_stat])
    sim_test_n = model.predict([X_test, X_test_stat])

    sim_stop, obs_stop, results_stop, scores_stop = compute_metrics_from_normalized_prediction(
        sim_stop_n, Y_stop, stop_dates
    )
    sim_test, obs_test, results_test, scores_test = compute_metrics_from_normalized_prediction(
        sim_test_n, Y_test, test_dates
    )

    # Validation NSE is used for hyperparameter selection, consistent with the manuscript.
    MSEvalmin = float(np.min(model_history.history['val_loss']))
    NSE_stop_mean = float(np.nanmean(scores_stop['NSE'].values))
    NSE_test_mean = float(np.nanmean(scores_test['NSE'].values))
    KGE_stop_mean = float(np.nanmean(scores_stop['KGE'].values))
    KGE_test_mean = float(np.nanmean(scores_test['KGE'].values))
    RMSE_stop_mean = float(np.nanmean(scores_stop['RMSE'].values))
    RMSE_test_mean = float(np.nanmean(scores_test['RMSE'].values))

    if HP_OBJECTIVE_PERIOD.lower() == "validation":
        objective_nse = NSE_stop_mean
    elif HP_OBJECTIVE_PERIOD.lower() == "test":
        objective_nse = NSE_test_mean
    else:
        raise ValueError("HP_OBJECTIVE_PERIOD must be either 'validation' or 'test'.")

    # Station-wise loss values for the test period.
    station_loss = compute_station_loss_table(
        sim_df=sim_test,
        obs_df=obs_test,
        station_names=dt_list_names,
        y_std_raw=y_std_raw,
        nse_delta=NSE_DELTA
    )
    station_phys_loss, edge_phys_loss = compute_station_physics_loss_table(
        sim_df=sim_test,
        obs_df=obs_test,
        station_names=dt_list_names,
        edge_pairs=loss_edge_pairs,
        edge_distances=loss_edge_distances_km
    )
    station_loss = station_loss.merge(station_phys_loss, on="Station", how="left")

    # Per-epoch station-wise training and validation data/physical-loss history.
    loss_history_df = pd.DataFrame(model_history.history)
    epoch_station_loss = pd.DataFrame({"epoch": np.arange(1, len(loss_history_df) + 1)})
    for code, station_name in zip(node_codes, dt_list_names):
        train_data_col = f"data_loss_{code}"
        val_data_col = f"val_data_loss_{code}"
        train_phys_col = f"phys_loss_{code}"
        val_phys_col = f"val_phys_loss_{code}"
        if train_data_col in loss_history_df.columns:
            epoch_station_loss[f"train_data_{station_name}"] = loss_history_df[train_data_col].values
        if val_data_col in loss_history_df.columns:
            epoch_station_loss[f"val_data_{station_name}"] = loss_history_df[val_data_col].values
        if train_phys_col in loss_history_df.columns:
            epoch_station_loss[f"train_phys_{station_name}"] = loss_history_df[train_phys_col].values
        if val_phys_col in loss_history_df.columns:
            epoch_station_loss[f"val_phys_{station_name}"] = loss_history_df[val_phys_col].values

    # Per-epoch adaptive weights used during training and validation.
    epoch_station_data_weight = pd.DataFrame({"epoch": np.arange(1, len(loss_history_df) + 1)})
    for code, station_name in zip(node_codes, dt_list_names):
        train_w_col = f"w_data_{code}"
        val_w_col = f"val_w_data_{code}"
        if train_w_col in loss_history_df.columns:
            epoch_station_data_weight[f"train_w_data_{station_name}"] = loss_history_df[train_w_col].values
        if val_w_col in loss_history_df.columns:
            epoch_station_data_weight[f"val_w_data_{station_name}"] = loss_history_df[val_w_col].values

    epoch_edge_phys_weight = pd.DataFrame({"epoch": np.arange(1, len(loss_history_df) + 1)})
    for i_edge, j_edge in loss_edge_pairs:
        i_edge = int(i_edge)
        j_edge = int(j_edge)
        code_pair = f"{node_codes[i_edge]}_{node_codes[j_edge]}"
        station_pair = f"{dt_list_names[i_edge]}__{dt_list_names[j_edge]}"
        train_w_col = f"w_phys_{code_pair}"
        val_w_col = f"val_w_phys_{code_pair}"
        if train_w_col in loss_history_df.columns:
            epoch_edge_phys_weight[f"train_w_phys_{station_pair}"] = loss_history_df[train_w_col].values
        if val_w_col in loss_history_df.columns:
            epoch_edge_phys_weight[f"val_w_phys_{station_pair}"] = loss_history_df[val_w_col].values

    # Per-trial exports. Existing test-period filenames are kept for compatibility.
    loss_history_df.to_csv(os.path.join(pth_out_i, 'losshistory.csv'), float_format='%.6f')
    scores_stop.to_csv(os.path.join(pth_out_i, 'scores_validation.csv'), float_format='%.6f')
    scores_test.to_csv(os.path.join(pth_out_i, 'scores.csv'), float_format='%.4f')
    scores_test.to_csv(os.path.join(pth_out_i, 'scores_test.csv'), float_format='%.6f')
    results_stop.to_csv(os.path.join(pth_out_i, 'results_validation.csv'), float_format='%.6f')
    results_test.to_csv(os.path.join(pth_out_i, 'results.csv'), float_format='%.4f')
    results_test.to_csv(os.path.join(pth_out_i, 'results_test.csv'), float_format='%.6f')
    station_loss.to_csv(os.path.join(pth_out_i, 'station_loss.csv'), index=False, float_format='%.6f')
    edge_phys_loss.to_csv(os.path.join(pth_out_i, 'edge_physics_loss.csv'), index=False, float_format='%.6f')
    epoch_station_loss.to_csv(os.path.join(pth_out_i, 'epoch_station_loss.csv'), index=False, float_format='%.6f')
    epoch_station_data_weight.to_csv(os.path.join(pth_out_i, 'epoch_station_data_weight.csv'), index=False, float_format='%.6f')
    epoch_edge_phys_weight.to_csv(os.path.join(pth_out_i, 'epoch_edge_phys_weight.csv'), index=False, float_format='%.6f')

    results_excel_path = os.path.join(pth_out_i, 'results_with_station_loss.xlsx')
    with pd.ExcelWriter(results_excel_path, engine='openpyxl') as writer:
        results_test.to_excel(writer, sheet_name='Predictions_Test')
        results_stop.to_excel(writer, sheet_name='Predictions_Validation')
        scores_test.to_excel(writer, sheet_name='Scores_Test')
        scores_stop.to_excel(writer, sheet_name='Scores_Validation')
        station_loss.to_excel(writer, sheet_name='Station_Loss_Test', index=False)
        edge_phys_loss.to_excel(writer, sheet_name='Edge_Physics_Loss_Test', index=False)
        epoch_station_loss.to_excel(writer, sheet_name='Epoch_Station_Loss', index=False)
        epoch_station_data_weight.to_excel(writer, sheet_name='Epoch_Station_Data_Weight', index=False)
        epoch_edge_phys_weight.to_excel(writer, sheet_name='Epoch_Edge_Phys_Weight', index=False)
        loss_history_df.to_excel(writer, sheet_name='Loss_History', index=False)

    trial_summary = {
        "trial_id": trial_id,
        "trial_name": trial_name,
        "trial_label": trial_label,
        "objective_period": HP_OBJECTIVE_PERIOD,
        "objective_NSE_mean": objective_nse,
        "validation_NSE_mean": NSE_stop_mean,
        "test_NSE_mean": NSE_test_mean,
        "validation_KGE_mean": KGE_stop_mean,
        "test_KGE_mean": KGE_test_mean,
        "validation_RMSE_mean": RMSE_stop_mean,
        "test_RMSE_mean": RMSE_test_mean,
        "min_val_loss": MSEvalmin,
        "epochs_trained": int(len(loss_history_df)),
        "time_minutes": float(timetaken),
        "n_steps_in": HPi_n_steps_in,
        "lstm_units": HPi_lstm_size,
        "static_units": HPi_static_size,
        "comb_units": HPi_comb_size,
        "dropout": HPi_dropout,
        "targetlr": HPi_targetlr,
        "epochs": HPi_epochs,
        "batchsize": HPi_batchsize,
        "seed": HPi_seed,
    }

    for station_name in dt_list_names:
        trial_summary[f"validation_NSE_{station_name}"] = float(scores_stop.loc[station_name, 'NSE'])
        trial_summary[f"test_NSE_{station_name}"] = float(scores_test.loc[station_name, 'NSE'])

    all_trial_results.append(trial_summary)

    for period_name, scores_df in [("validation", scores_stop), ("test", scores_test)]:
        for station_name in dt_list_names:
            row = {
                "trial_id": trial_id,
                "trial_name": trial_name,
                "trial_label": trial_label,
                "period": period_name,
                "station": station_name,
                "n_steps_in": HPi_n_steps_in,
                "lstm_units": HPi_lstm_size,
                "static_units": HPi_static_size,
                "comb_units": HPi_comb_size,
                "dropout": HPi_dropout,
                "targetlr": HPi_targetlr,
                "epochs": HPi_epochs,
                "batchsize": HPi_batchsize,
                "seed": HPi_seed,
            }
            for metric_name in scores_df.columns:
                row[metric_name] = float(scores_df.loc[station_name, metric_name])
            all_station_results.append(row)

    # Save accumulated hyperparameter results after every trial.
    all_trials_df = pd.DataFrame(all_trial_results).sort_values("objective_NSE_mean", ascending=False)
    all_station_df = pd.DataFrame(all_station_results)
    all_trials_df.to_csv(os.path.join(hp_out_dir, 'hyperparameter_all_trials.csv'), index=False, float_format='%.6f')
    all_station_df.to_csv(os.path.join(hp_out_dir, 'hyperparameter_station_metrics_long.csv'), index=False, float_format='%.6f')

    if objective_nse > best_objective:
        best_objective = objective_nse
        best_trial_info = trial_summary.copy()
        best_trial_info["best_trial_folder"] = pth_out_i
        pd.DataFrame([best_trial_info]).to_csv(
            os.path.join(hp_out_dir, 'best_hyperparameters_so_far.csv'),
            index=False,
            float_format='%.6f'
        )

    print("Minimum validation loss:", MSEvalmin)
    print("Validation mean NSE:", NSE_stop_mean)
    print("Test mean NSE:", NSE_test_mean)
    print("Current objective NSE:", objective_nse)
    print("Best objective NSE so far:", best_objective)
    print("Validation scores:")
    print(scores_stop)
    print("Test scores:")
    print(scores_test)
    print(f"Trial outputs exported to: {pth_out_i}")

# Final exports for all hyperparameter combinations.
if len(all_trial_results) > 0:
    all_trials_df = pd.DataFrame(all_trial_results).sort_values("objective_NSE_mean", ascending=False)
else:
    all_trials_df = pd.DataFrame()

all_station_df = pd.DataFrame(all_station_results)
best_df = pd.DataFrame([best_trial_info]) if best_trial_info is not None else pd.DataFrame()

all_trials_df.to_csv(os.path.join(hp_out_dir, 'hyperparameter_all_trials.csv'), index=False, float_format='%.6f')
all_station_df.to_csv(os.path.join(hp_out_dir, 'hyperparameter_station_metrics_long.csv'), index=False, float_format='%.6f')
best_df.to_csv(os.path.join(hp_out_dir, 'best_hyperparameters.csv'), index=False, float_format='%.6f')

hyperparameter_excel_path = os.path.join(hp_out_dir, 'hyperparameter_optimization_results.xlsx')
with pd.ExcelWriter(hyperparameter_excel_path, engine='openpyxl') as writer:
    all_trials_df.to_excel(writer, sheet_name='All_Trials', index=False)
    all_station_df.to_excel(writer, sheet_name='Station_Metrics_Long', index=False)
    best_df.to_excel(writer, sheet_name='Best_Hyperparameters', index=False)

print("\nHyperparameter optimization finished.")
print("All trial results exported to:", os.path.join(hp_out_dir, 'hyperparameter_all_trials.csv'))
print("Station-level metrics exported to:", os.path.join(hp_out_dir, 'hyperparameter_station_metrics_long.csv'))
print("Excel summary exported to:", hyperparameter_excel_path)
print("Best hyperparameters:")
print(best_df)
