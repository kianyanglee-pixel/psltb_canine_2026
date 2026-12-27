"""
Exact Stage 4 Inference Architectures (Branch A: 24-pt Body Pose + ST-GCN / Bi-LSTM).
Replicates the exact PyTorch layer names and feature kinematics from the trained checkpoints.
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

CANINE_24_KPTS = [
    "front_left_paw", "front_left_knee", "front_left_elbow",
    "rear_left_paw",  "rear_left_knee",  "rear_left_elbow",
    "front_right_paw","front_right_knee","front_right_elbow",
    "rear_right_paw", "rear_right_knee", "rear_right_elbow",
    "tail_start", "tail_end",
    "left_ear_base", "right_ear_base", "nose", "chin",
    "left_ear_tip", "right_ear_tip", "left_eye", "right_eye",
    "withers", "throat",
]

CANINE_24_SKELETON = [
    (0, 1), (1, 2), (2, 22), (3, 4), (4, 5), (5, 12),
    (6, 7), (7, 8), (8, 22), (9, 10), (10, 11), (11, 12),
    (22, 12), (12, 13),
    (22, 23), (23, 17), (17, 16), (16, 20), (16, 21),
    (20, 14), (14, 18), (21, 15), (15, 19),
]


def soft_argmax_2d(heatmaps: torch.Tensor):
    """Differentiable 2D Spatial Soft-Argmax: (B, K, H, W) -> (B, K, 2) in [0,1] + (B, K) vis prob."""
    B, K, H, W = heatmaps.shape
    probs = F.softmax(heatmaps.view(B, K, -1), dim=-1).view(B, K, H, W)
    xs = torch.linspace(0.0, 1.0, W, device=heatmaps.device, dtype=probs.dtype)
    ys = torch.linspace(0.0, 1.0, H, device=heatmaps.device, dtype=probs.dtype)
    exp_x = (probs.sum(dim=2) * xs).sum(dim=-1)
    exp_y = (probs.sum(dim=3) * ys).sum(dim=-1)
    vis_p = torch.sigmoid(heatmaps.amax(dim=(2, 3)))
    return torch.stack([exp_x, exp_y], dim=-1), vis_p


class DualCaninePoseHead(nn.Module):
    def __init__(self, in_channels: int, num_keypoints: int = 24, dropout: float = 0.1):
        super().__init__()
        self.num_keypoints = num_keypoints
        self.heatmap_head = nn.Sequential(
            nn.Conv2d(in_channels, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, num_keypoints, kernel_size=1),
        )

    def forward(self, feat_map):
        heatmaps = self.heatmap_head(feat_map)
        xy, vis = soft_argmax_2d(heatmaps)
        coords = torch.cat([xy, vis.unsqueeze(-1)], dim=-1)
        return heatmaps, coords


class HRNetW32Canine24(nn.Module):
    def __init__(self, num_keypoints: int = 24, pretrained: bool = False):
        super().__init__()
        self.backbone = timm.create_model("hrnet_w32", pretrained=pretrained, features_only=True)
        chs = self.backbone.feature_info.channels()
        self.fuse = nn.Sequential(
            nn.Conv2d(chs[1] + chs[2], 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.head = DualCaninePoseHead(in_channels=256, num_keypoints=num_keypoints)

    def forward(self, x):
        feats = self.backbone(x)
        f1 = feats[1]
        f2 = F.interpolate(feats[2], size=f1.shape[-2:], mode="bilinear", align_corners=False)
        fused = self.fuse(torch.cat([f1, f2], dim=1))
        return self.head(fused)


def build_canine24_adjacency(num_nodes: int = 24, center_node: int = 22) -> np.ndarray:
    """3-subset Spatial Configuration Partitioning adjacency (3, 24, 24) centered at withers #22."""
    adj = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    for i, j in CANINE_24_SKELETON:
        adj[i, j] = adj[j, i] = 1.0
    dist = np.full(num_nodes, 999)
    dist[center_node] = 0
    q = [center_node]
    while q:
        u = q.pop(0)
        for v in np.where(adj[u] > 0)[0]:
            if dist[v] > dist[u] + 1:
                dist[v] = dist[u] + 1
                q.append(v)

    A_root = np.eye(num_nodes, dtype=np.float32)
    A_in = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    A_out = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    for i, j in CANINE_24_SKELETON:
        if dist[j] < dist[i]:
            A_in[i, j] = 1.0
            A_out[j, i] = 1.0
        elif dist[j] > dist[i]:
            A_out[i, j] = 1.0
            A_in[j, i] = 1.0
        else:
            A_in[i, j] = A_in[j, i] = 1.0

    def norm(M):
        d = M.sum(axis=1, keepdims=True)
        d[d == 0] = 1.0
        return M / d

    return np.stack([norm(A_root), norm(A_in), norm(A_out)], axis=0)


CANINE_A = torch.tensor(build_canine24_adjacency(), dtype=torch.float32)


class STGCNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, A, stride=1, dropout=0.25):
        super().__init__()
        self.register_buffer("A", A)
        self.M = nn.Parameter(torch.ones_like(A))
        self.gcn = nn.Conv2d(in_ch, out_ch * A.shape[0], kernel_size=1)
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=(9, 1), stride=(stride, 1), padding=(4, 0)),
            nn.BatchNorm2d(out_ch), nn.Dropout(dropout, inplace=True),
        )
        self.res = (
            nn.Identity()
            if (in_ch == out_ch and stride == 1)
            else nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride=(stride, 1)), nn.BatchNorm2d(out_ch))
        )

    def forward(self, x):
        B, C, T, V = x.shape
        feat = self.gcn(x).view(B, self.A.shape[0], -1, T, V)
        y = torch.einsum("bkctv,kvw->bctw", feat, self.A * self.M)
        return F.relu(self.tcn(y) + self.res(x))


class ActionSTGCN(nn.Module):
    """5-Ch (x,y,dx,dy,conf) ST-GCN with Avg+Max Pool & optional 6-Feature Bio Fusion."""
    def __init__(self, num_classes, dropout=0.25, in_ch=5, bio_dim=0, A=None):
        super().__init__()
        self.bio_dim = bio_dim
        A_mat = CANINE_A if A is None else A
        self.net = nn.Sequential(
            STGCNBlock(in_ch, 64, A_mat, stride=1, dropout=dropout),
            STGCNBlock(64, 64, A_mat, stride=1, dropout=dropout),
            STGCNBlock(64, 128, A_mat, stride=2, dropout=dropout),
            STGCNBlock(128, 256, A_mat, stride=2, dropout=dropout),
        )
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(512 + bio_dim, num_classes)

    def forward(self, x, bio=None):
        x = x.permute(0, 3, 1, 2).contiguous()
        h = self.net(x)
        feat = torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=1)
        if self.bio_dim > 0 and bio is not None:
            feat = torch.cat([feat, bio], dim=1)
        return self.fc(self.drop(feat))


class ActionBiLSTM(nn.Module):
    """5-Ch (x,y,dx,dy,conf) Bi-LSTM with Mean+Max Pool & optional 6-Feature Bio Fusion."""
    def __init__(self, num_classes, hidden=128, dropout=0.3, in_ch=5, bio_dim=0):
        super().__init__()
        self.bio_dim = bio_dim
        self.lstm = nn.LSTM(
            24 * in_ch, hidden, num_layers=2, batch_first=True,
            bidirectional=True, dropout=dropout,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden * 4 + bio_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden * 4 + bio_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x, bio=None):
        B, T, V, C = x.shape
        out, _ = self.lstm(x.reshape(B, T, V * C))
        feat = torch.cat([out.mean(dim=1), out.amax(dim=1)], dim=1)
        if self.bio_dim > 0 and bio is not None:
            feat = torch.cat([feat, bio], dim=1)
        return self.head(feat)


def kalman_smooth_sequence(seq_t24x3: np.ndarray, blur_flags=None, process_var=1e-4, base_meas_var=1e-2) -> np.ndarray:
    """Adaptive 1D Kalman Smoother inflating R by 5x on Gate-1 motion-blurred frames."""
    T_len, K, _ = seq_t24x3.shape
    smoothed = seq_t24x3.copy().astype(np.float32)
    for k in range(K):
        for dim in (0, 1):
            x_est = smoothed[0, k, dim]
            p_est = 1.0
            for t in range(1, T_len):
                p_pred = p_est + process_var
                if smoothed[t, k, 2] > 0.2:
                    r_var = base_meas_var * 5.0 if (blur_flags is not None and blur_flags[t]) else base_meas_var
                    k_gain = p_pred / (p_pred + r_var)
                    x_est = x_est + k_gain * (smoothed[t, k, dim] - x_est)
                    p_est = (1.0 - k_gain) * p_pred
                else:
                    p_est = p_pred
                smoothed[t, k, dim] = x_est
    return smoothed


def torso_normalize_seq(seq_t24x3: np.ndarray) -> np.ndarray:
    """Centers every frame at withers (#22) & scales by torso length (#22-#12)."""
    out = seq_t24x3.copy().astype(np.float32)
    xy, vis = out[:, :, :2], out[:, :, 2] > 0.25
    v_t = vis[:, 22] & vis[:, 12]
    if v_t.sum() >= 3:
        center = np.median(xy[v_t, 22], axis=0)
        scale = float(np.median(np.linalg.norm(xy[v_t, 12] - xy[v_t, 22], axis=-1))) + 1e-4
    else:
        vp = xy[vis]
        center = vp.mean(axis=0) if len(vp) > 0 else np.array([0.5, 0.5])
        scale = 0.25
    out[:, :, 0] = (xy[:, :, 0] - center[0]) / scale
    out[:, :, 1] = (xy[:, :, 1] - center[1]) / scale
    return out


def add_velocity_channels(X_seq: np.ndarray) -> np.ndarray:
    """Upgrades (..., T, 24, 3) -> (..., T, 24, 5) [x, y, dx, dy, conf]."""
    single = X_seq.ndim == 3
    arr = X_seq[None, ...] if single else X_seq
    xy, conf = arr[..., :2], arr[..., 2:3]
    vel = np.zeros_like(xy)
    vel[:, 1:] = xy[:, 1:] - xy[:, :-1]
    out = np.concatenate([xy, vel, conf], axis=-1).astype(np.float32)
    return out[0] if single else out


def extract_bio_features(X_seq: np.ndarray) -> np.ndarray:
    """Extracts 6 CMPS-SF Biomechanical Features per (T, 24, 3) clip."""
    single = X_seq.ndim == 3
    arr = X_seq[None, ...] if single else X_seq
    feats = []
    for seq in arr:
        xy = seq[:, :, :2]
        vel = np.linalg.norm(xy[1:] - xy[:-1], axis=-1) if len(xy) > 1 else np.zeros((1, 24))
        v_left = float(vel[:, [0, 3]].mean())
        v_right = float(vel[:, [6, 9]].mean())
        paw_asym = abs(v_left - v_right) / (v_left + v_right + 1e-4)

        hip_y = float(np.median(xy[:, [5, 11], 1]))
        tail_y = float(np.median(xy[:, 13, 1]))
        tail_drop = tail_y - hip_y

        xs, ys = xy[:, :20, 0], xy[:, :20, 1]
        body_w = float(np.percentile(xs, 90) - np.percentile(xs, 10)) + 1e-4
        body_h = float(np.percentile(ys, 90) - np.percentile(ys, 10)) + 1e-4
        aspect_ratio = body_h / body_w

        nose_y = float(np.median(xy[:, 16, 1]))
        shld_y = float(np.median(xy[:, [2, 8], 1]))
        head_down = nose_y - shld_y

        d_nose_paws = np.linalg.norm(xy[:, 16:17, :] - xy[:, [0, 3, 6, 9], :], axis=-1)
        nose_paw_prox = float(np.percentile(d_nose_paws, 15))
        motion_energy = float(vel[:, :20].mean())

        feats.append([paw_asym, tail_drop, aspect_ratio, head_down, nose_paw_prox, motion_energy])
    out = np.array(feats, dtype=np.float32)
    return out[0] if single else out
