"""
Branch B: 46-Point Canine Facial Landmarks (Lightweight Pure-PyTorch DLC 3.0 HRNet-w32 Loader)
+ 108-dim Inter-Ocular Distance (IOD) Geometric Bridge + 4-Class Facial Emotion Inference.

Zero DeepLabCut dependency required on Render/production! Loads dlc3_dogflw_best.pt directly
using timm HRNet-w32 + DLC's exact HeatmapHead & locref decoder.
"""
import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import timm

LEFT_EYE_IDX  = [36, 37, 38, 39, 40, 41]
RIGHT_EYE_IDX = [42, 43, 44, 45]
LEFT_EAR_IDX  = [0, 1, 2, 3, 4]
RIGHT_EAR_IDX = [5, 6, 7, 8, 9]
NOSE_IDX      = [27, 28, 29, 30]
MOUTH_IDX     = [31, 32, 33, 34, 35]

BBOX_EXPAND_RATIO = 0.15
MIN_IOD_PX        = 10.0
IMAGENET_MEAN     = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD      = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class StandaloneDLCHRNet46(nn.Module):
    """
    Lightweight pure-PyTorch inference wrapper for DeepLabCut 3.0 HRNet-w32 (46 facial keypoints).
    Loads weights directly from dlc3_dogflw_best.pt without needing the full deeplabcut package.
    """
    def __init__(self, num_keypoints: int = 46, locref_std: float = 7.2801):
        super().__init__()
        self.num_keypoints = num_keypoints
        self.locref_std = locref_std
        # Use features_only=False so stages(x)[0] outputs the exact 32-channel HRNet high-res stream DLC 3.0 expects
        self.backbone = timm.create_model("hrnet_w32", pretrained=False, features_only=False)
        # DLC 3.0 HRNet-w32 HeatmapHead: ConvTranspose2d(32, 46, kernel_size=3, stride=2)
        self.heatmap_head = nn.ConvTranspose2d(32, num_keypoints, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.locref_head = nn.ConvTranspose2d(32, num_keypoints * 2, kernel_size=3, stride=2, padding=1, output_padding=1)

    def load_dlc_checkpoint(self, ckpt_path: str, device: torch.device) -> bool:
        if not os.path.exists(ckpt_path):
            return False
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = raw.get("model", raw.get("state_dict", raw)) if isinstance(raw, dict) else {}

        # Map DLC 3.0 state_dict keys -> backbone / heatmap_head / locref_head
        bb_sd, hm_sd, lr_sd = {}, {}, {}
        for k, v in sd.items():
            if k.startswith("backbone.model."):
                bb_sd[k[len("backbone.model."):]] = v
            elif k.startswith("backbone."):
                bb_sd[k[len("backbone."):]] = v
            elif "heatmap_head" in k:
                sub = k.split("heatmap_head.")[-1]
                if sub.startswith("0."):
                    sub = sub[2:]
                hm_sd[sub] = v
            elif "locref_head" in k:
                sub = k.split("locref_head.")[-1]
                if sub.startswith("0."):
                    sub = sub[2:]
                lr_sd[sub] = v

        self.backbone.load_state_dict(bb_sd, strict=False)
        if hm_sd:
            self.heatmap_head.load_state_dict(hm_sd, strict=False)
        if lr_sd:
            self.locref_head.load_state_dict(lr_sd, strict=False)
        self.to(device).eval()
        return len(bb_sd) > 0 and len(hm_sd) > 0

    @torch.no_grad()
    def predict_bgr(self, img_bgr: np.ndarray, device: torch.device) -> np.ndarray:
        """Predicts (46, 3) [x, y, conf] in original img_bgr pixel coordinates."""
        H, W = img_bgr.shape[:2]
        # Pad to multiple of 32 (matches DLC 3.0 auto_padding)
        pad_h = (32 - H % 32) % 32
        pad_w = (32 - W % 32) % 32
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        if pad_h or pad_w:
            rgb = cv2.copyMakeBorder(rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
        x = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        t = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(device)

        # HRNet-w32 stem + stages -> highest-res branch [0] has exact 32 channels (stride 4)
        s = self.backbone.act1(self.backbone.bn1(self.backbone.conv1(t)))
        s = self.backbone.act2(self.backbone.bn2(self.backbone.conv2(s)))
        f_hi = self.backbone.stages(s)[0]  # (1, 32, H/4, W/4)
        hms = self.heatmap_head(f_hi)      # (1, 46, H/2, W/2)
        lrs = self.locref_head(f_hi)       # (1, 92, H/2, W/2)

        hm = torch.sigmoid(hms[0]).cpu().numpy()   # (46, hh, hw)
        lr = lrs[0].cpu().numpy()                  # (92, hh, hw)
        _, hh, hw = hm.shape
        stride_x = float(rgb.shape[1]) / float(hw)
        stride_y = float(rgb.shape[0]) / float(hh)

        pts = np.zeros((self.num_keypoints, 3), dtype=np.float32)
        for k in range(self.num_keypoints):
            flat_idx = int(np.argmax(hm[k]))
            py, px = divmod(flat_idx, hw)
            conf = float(np.clip(hm[k, py, px], 0.0, 1.0))
            dx = float(lr[2 * k, py, px]) * self.locref_std
            dy = float(lr[2 * k + 1, py, px]) * self.locref_std
            pts[k, 0] = np.clip((px + 0.5) * stride_x + dx, 0, W - 1)
            pts[k, 1] = np.clip((py + 0.5) * stride_y + dy, 0, H - 1)
            pts[k, 2] = conf
        return pts


def crop_face_and_shift_landmarks(image: np.ndarray, landmarks: np.ndarray, expand_ratio: float = BBOX_EXPAND_RATIO):
    h, w = image.shape[:2]
    xs, ys = landmarks[:, 0], landmarks[:, 1]
    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()
    pad_x = (x_max - x_min) * expand_ratio
    pad_y = (y_max - y_min) * expand_ratio
    x1 = int(max(0, np.floor(x_min - pad_x)))
    y1 = int(max(0, np.floor(y_min - pad_y)))
    x2 = int(min(w, np.ceil(x_max + pad_x)))
    y2 = int(min(h, np.ceil(y_max + pad_y)))
    crop = image[y1:y2, x1:x2].copy()
    shifted = landmarks.copy()
    shifted[:, 0] -= x1
    shifted[:, 1] -= y1
    return crop, shifted, (x1, y1, x2, y2)


def normalize_inter_ocular(landmarks: np.ndarray):
    xy = landmarks[:, :2].astype(np.float32)
    left_eye_c = xy[LEFT_EYE_IDX].mean(axis=0)
    right_eye_c = xy[RIGHT_EYE_IDX].mean(axis=0)
    iod = float(np.linalg.norm(right_eye_c - left_eye_c))
    if iod < MIN_IOD_PX:
        return None, None
    eye_mid = 0.5 * (left_eye_c + right_eye_c)
    return (xy - eye_mid) / iod, iod


def _pairwise_dist(p1: np.ndarray, p2: np.ndarray) -> float:
    return float(np.linalg.norm(p1 - p2))


def _angle_deg(v1: np.ndarray, v2: np.ndarray) -> float:
    denom = (np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-8
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))))


def extract_geometric_features(norm_pts: np.ndarray, confs: np.ndarray) -> dict:
    feats = {}
    left_eye_c = norm_pts[LEFT_EYE_IDX].mean(axis=0)
    right_eye_c = norm_pts[RIGHT_EYE_IDX].mean(axis=0)
    left_ear_c = norm_pts[LEFT_EAR_IDX].mean(axis=0)
    right_ear_c = norm_pts[RIGHT_EAR_IDX].mean(axis=0)
    nose_c = norm_pts[NOSE_IDX].mean(axis=0)
    mouth_c = norm_pts[MOUTH_IDX].mean(axis=0)

    feats["dist_left_ear_eye"] = _pairwise_dist(left_ear_c, left_eye_c)
    feats["dist_right_ear_eye"] = _pairwise_dist(right_ear_c, right_eye_c)
    feats["dist_ears"] = _pairwise_dist(left_ear_c, right_ear_c)
    feats["dist_nose_mouth"] = _pairwise_dist(nose_c, mouth_c)
    feats["dist_eye_nose_l"] = _pairwise_dist(left_eye_c, nose_c)
    feats["dist_eye_nose_r"] = _pairwise_dist(right_eye_c, nose_c)

    mouth_pts = norm_pts[MOUTH_IDX]
    feats["mouth_width"] = float(mouth_pts[:, 0].max() - mouth_pts[:, 0].min())
    feats["mouth_height"] = float(mouth_pts[:, 1].max() - mouth_pts[:, 1].min())
    feats["mouth_aspect_ratio"] = feats["mouth_height"] / (feats["mouth_width"] + 1e-6)

    for side, idx in [("l", LEFT_EYE_IDX), ("r", RIGHT_EYE_IDX)]:
        ep = norm_pts[idx]
        ew = float(ep[:, 0].max() - ep[:, 0].min())
        eh = float(ep[:, 1].max() - ep[:, 1].min())
        feats[f"eye_{side}_aspect_ratio"] = eh / (ew + 1e-6)

    eye_axis = right_eye_c - left_eye_c
    feats["left_ear_angle"] = _angle_deg(left_ear_c - left_eye_c, -eye_axis)
    feats["right_ear_angle"] = _angle_deg(right_ear_c - right_eye_c, eye_axis)
    feats["sym_ear_eye_diff"] = abs(feats["dist_left_ear_eye"] - feats["dist_right_ear_eye"])
    feats["sym_ear_ang_diff"] = abs(feats["left_ear_angle"] - feats["right_ear_angle"])
    feats["mean_conf"] = float(np.mean(confs))

    for i in range(46):
        feats[f"pt{i:02d}_x"] = float(norm_pts[i, 0])
        feats[f"pt{i:02d}_y"] = float(norm_pts[i, 1])
    return feats


def predict_branch_b_emotion(bgr_img: np.ndarray, lms_46x3: np.ndarray, emo_model, emo_spec: dict) -> dict:
    if emo_model is None or emo_spec is None or lms_46x3 is None or len(lms_46x3) != 46:
        return {}
    _, shifted, _ = crop_face_and_shift_landmarks(bgr_img, lms_46x3)
    norm_pts, _ = normalize_inter_ocular(shifted)
    if norm_pts is None:
        return {}
    feats = extract_geometric_features(norm_pts, shifted[:, 2])
    vec = np.array([[feats.get(c, 0.0) for c in emo_spec["feature_cols"]]], dtype=np.float32)
    probs = emo_model.predict_proba(vec)[0] * 100.0
    return {c: round(float(p), 1) for c, p in zip(emo_spec["classes"], probs)}
