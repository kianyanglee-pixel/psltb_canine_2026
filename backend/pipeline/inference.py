"""
Stage 4 Unified Multi-Dog Inference Engine (Inference-Only — Zero Training Code).
Loads all 5 best trained models from backend/models/ (auto-remapping HPC paths by basename)
and produces:
  - Full annotated multi-dog H.264 video (24-pt body + 46-pt face)
  - Per-dog live real-time animated bar-chart + zoomed 46-pt face inset H.264 video
  - Structured multi-label JSON (Action %, Clinical Pain %, Facial Emotion %)
  - Optional Gemini 2.5 Flash grounded plain-text interpretation per dog
"""
import os
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Any, List, Optional

import cv2
import joblib
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from ultralytics import YOLO

from .architectures import (
    CANINE_24_SKELETON,
    HRNetW32Canine24,
    ActionSTGCN,
    ActionBiLSTM,
    kalman_smooth_sequence,
    torso_normalize_seq,
    add_velocity_channels,
    extract_bio_features,
)
from .face_bridge import StandaloneDLCHRNet46, predict_branch_b_emotion
from .interpreter import interpret_dog_multimodal

DOG_COLORS = [
    (0, 230, 120), (255, 165, 0), (0, 200, 255),
    (255, 80, 200), (180, 255, 80), (255, 100, 100),
]

_TF_HRNET = T.Compose([
    T.Resize((256, 256)),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def _resolve_model_file(models_dir: Path, spec_path_str: Optional[str], fallback_names: List[str]) -> Optional[Path]:
    """Resolves a checkpoint path inside models_dir even if the JSON spec contains an HPC /home/user/... path."""
    candidates = []
    if spec_path_str:
        candidates.append(Path(spec_path_str))
        candidates.append(models_dir / Path(spec_path_str).name)
        candidates.append(models_dir / "branch_b_dlc_pose" / Path(spec_path_str).name)
    for fn in fallback_names:
        candidates.append(models_dir / fn)
        candidates.append(models_dir / "branch_b_dlc_pose" / fn)
    for c in candidates:
        if c.exists() and c.is_file():
            return c
    return None


def _encode_h264(raw_mp4: str, out_mp4: str) -> str:
    ff_bin = shutil.which("ffmpeg")
    if ff_bin is None:
        try:
            import imageio_ffmpeg
            ff_bin = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ff_bin = None
    if ff_bin:
        subprocess.run(
            [
                ff_bin, "-y", "-loglevel", "error", "-i", raw_mp4,
                "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_mp4,
            ],
            check=True,
        )
    else:
        shutil.copy2(raw_mp4, out_mp4)
    return out_mp4


def gate1_quality_and_enhance(bgr: np.ndarray) -> dict:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0]
    if L.mean() < 85 or L.std() < 35:
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(L)
        clahe = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    else:
        clahe = bgr
    is_blur = cv2.Laplacian(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() < 100.0
    return {"clahe_bgr": clahe, "is_blurred": bool(is_blur)}


def _box_iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter + 1e-6)


def _norm_center_dist(a, b, W: int, H: int) -> float:
    ax, ay = (a[0] + a[2]) * 0.5 / W, (a[1] + a[3]) * 0.5 / H
    bx, by = (b[0] + b[2]) * 0.5 / W, (b[1] + b[3]) * 0.5 / H
    return float(np.hypot(ax - bx, ay - by))


def _coat_hist(bgr: np.ndarray, box):
    x1, y1, x2, y2 = box
    crop = bgr[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist


def _estimate_face_roi_from_k24(box, k24: np.ndarray, W: int, H: int):
    head_pts = k24[14:22]
    vis = head_pts[head_pts[:, 2] > 0.25]
    if len(vis) >= 2:
        xs, ys = vis[:, 0] * W, vis[:, 1] * H
        bw = max(48.0, (xs.max() - xs.min()) * 2.0)
        bh = max(48.0, (ys.max() - ys.min()) * 2.0)
        cx, cy = xs.mean(), ys.mean()
        x1, y1 = max(0, int(cx - bw * 0.5)), max(0, int(cy - bh * 0.5))
        x2, y2 = min(W, int(cx + bw * 0.5)), min(H, int(cy + bh * 0.5))
        if x2 - x1 >= 24 and y2 - y1 >= 24:
            return (x1, y1, x2, y2)
    return box


def _draw_live_bar_section(canvas, x0, y0, width, title, data_dict, bar_bgr, max_items=6):
    cv2.putText(canvas, title, (x0 + 10, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (15, 41, 66), 2, cv2.LINE_AA)
    items = sorted(data_dict.items(), key=lambda x: -x[1])[:max_items]
    y = y0 + 26
    bar_x = x0 + 115
    bar_max_w = width - 175
    for lbl, val in items:
        v = float(np.clip(val, 0.0, 100.0))
        cv2.putText(canvas, lbl[:12], (x0 + 10, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (40, 50, 65), 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (bar_x, y + 2), (bar_x + bar_max_w, y + 14), (226, 232, 240), -1)
        fill_w = int(bar_max_w * (v / 100.0))
        if fill_w > 0:
            cv2.rectangle(canvas, (bar_x, y + 2), (bar_x + fill_w, y + 14), bar_bgr, -1)
        cv2.putText(canvas, f"{v:4.1f}%", (bar_x + bar_max_w + 6, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (30, 41, 59), 1, cv2.LINE_AA)
        y += 20
    return y + 8


class CanineStage4Engine:
    """Singleton inference engine holding all 5 best Stage 4 models in memory."""

    def __init__(self, models_dir: Path):
        self.models_dir = Path(models_dir)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.detector = None
        self.pose_type: Optional[str] = None
        self.pose_model = None
        self.act_spec: Optional[dict] = None
        self.act_model = None
        self.clin_spec: Optional[dict] = None
        self.clin_model = None
        self.face_model: Optional[StandaloneDLCHRNet46] = None
        self.emo_spec: Optional[dict] = None
        self.emo_model = None
        self._live_buffers: Dict[str, List[np.ndarray]] = {}

        self.status: Dict[str, Any] = {}
        self.reload_models()

    def reload_models(self):
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.status = {
            "device": str(self.device),
            "gemini_configured": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
            "models": {},
        }

        # 0) Multi-dog detector (YOLOv11s/m — auto-downloads lightweight yolo11s.pt if yolo11m.pt not cached)
        det_file = _resolve_model_file(self.models_dir, None, ["yolo11m.pt", "yolo11s.pt"])
        try:
            self.detector = YOLO(str(det_file) if det_file else "yolo11s.pt")
            self.status["models"]["detector"] = {"loaded": True, "name": det_file.name if det_file else "yolo11s.pt"}
        except Exception as e:
            self.detector = None
            self.status["models"]["detector"] = {"loaded": False, "error": str(e)}

        # 1) Branch A — 24-pt Body Pose (HRNet-w32 or YOLO11-Pose)
        pose_spec_p = self.models_dir / "BEST_POSE_SPEC.json"
        pose_spec = json.loads(pose_spec_p.read_text(encoding="utf-8")) if pose_spec_p.exists() else {}
        pose_ckpt = _resolve_model_file(
            self.models_dir, pose_spec.get("path"), ["HRNet_w32_Best.pt", "YOLO11_Pose_Best.pt"]
        )
        if pose_ckpt:
            try:
                ptype = pose_spec.get("type", "hrnet" if "hrnet" in pose_ckpt.name.lower() else "yolo")
                if ptype == "hrnet":
                    m = HRNetW32Canine24(num_keypoints=24, pretrained=False).to(self.device)
                    m.load_state_dict(torch.load(pose_ckpt, map_location=self.device, weights_only=False))
                    m.eval()
                    self.pose_type, self.pose_model = "hrnet", m
                else:
                    self.pose_type, self.pose_model = "yolo", YOLO(str(pose_ckpt))
                self.status["models"]["body_pose_24pt"] = {"loaded": True, "name": f"{self.pose_type.upper()} ({pose_ckpt.name})"}
            except Exception as e:
                self.pose_model = None
                self.status["models"]["body_pose_24pt"] = {"loaded": False, "error": str(e)}
        else:
            self.status["models"]["body_pose_24pt"] = {"loaded": False, "expected": "HRNet_w32_Best.pt + BEST_POSE_SPEC.json"}

        # 2) Branch A — Everyday Action ST-GCN / Bi-LSTM
        self.act_spec, self.act_model, self.status["models"]["action"] = self._load_seq_model(
            "BEST_ACTION_SPEC.json", ["stgcn_action_best.pt", "bilstm_action_best.pt"], default_bio=0
        )

        # 3) Branch A — Clinical Pain ST-GCN / Bi-LSTM
        self.clin_spec, self.clin_model, self.status["models"]["clinical"] = self._load_seq_model(
            "BEST_CLINICAL_SPEC.json", ["stgcn_clinical_best.pt", "bilstm_clinical_best.pt"], default_bio=6
        )

        # 4) Branch B — 46-pt Facial Landmarks (DLC 3.0 HRNet-w32 standalone PyTorch loader)
        dlc_ckpt = _resolve_model_file(self.models_dir, None, ["dlc3_dogflw_best.pt"])
        if dlc_ckpt:
            try:
                fm = StandaloneDLCHRNet46(num_keypoints=46)
                ok = fm.load_dlc_checkpoint(str(dlc_ckpt), self.device)
                self.face_model = fm if ok else None
                self.status["models"]["face_pose_46pt"] = {"loaded": ok, "name": f"DLC 3.0 HRNet-w32 ({dlc_ckpt.name})"}
            except Exception as e:
                self.face_model = None
                self.status["models"]["face_pose_46pt"] = {"loaded": False, "error": str(e)}
        else:
            self.status["models"]["face_pose_46pt"] = {"loaded": False, "expected": "branch_b_dlc_pose/dlc3_dogflw_best.pt"}

        # 5) Branch B — 4-Class Facial Emotion Classifier
        emo_spec_p = self.models_dir / "BEST_EMOTION_SPEC.json"
        emo_ckpt = _resolve_model_file(self.models_dir, None, ["BEST_EMOTION_MODEL.joblib"])
        if emo_spec_p.exists() and emo_ckpt:
            try:
                self.emo_spec = json.loads(emo_spec_p.read_text(encoding="utf-8"))
                self.emo_model = joblib.load(emo_ckpt)
                self.status["models"]["emotion"] = {"loaded": True, "name": f"{self.emo_spec.get('type', 'RF')} ({emo_ckpt.name})"}
            except Exception as e:
                self.emo_model = None
                self.status["models"]["emotion"] = {"loaded": False, "error": str(e)}
        else:
            self.status["models"]["emotion"] = {"loaded": False, "expected": "BEST_EMOTION_MODEL.joblib + BEST_EMOTION_SPEC.json"}

    def _load_seq_model(self, spec_filename: str, fallbacks: List[str], default_bio: int):
        spec_p = self.models_dir / spec_filename
        if not spec_p.exists():
            return None, None, {"loaded": False, "expected": f"{spec_filename} + {fallbacks[0]}"}
        spec = json.loads(spec_p.read_text(encoding="utf-8"))
        ckpt = _resolve_model_file(self.models_dir, spec.get("path"), fallbacks)
        if not ckpt:
            return spec, None, {"loaded": False, "expected": fallbacks[0]}
        try:
            in_ch = int(spec.get("in_ch", 5))
            bio_dim = int(spec.get("bio_dim", default_bio))
            n_cls = len(spec["classes"])
            mtype = spec.get("type", "stgcn").lower()
            if "stgcn" in mtype:
                model = ActionSTGCN(num_classes=n_cls, in_ch=in_ch, bio_dim=bio_dim).to(self.device)
            else:
                model = ActionBiLSTM(num_classes=n_cls, in_ch=in_ch, bio_dim=bio_dim).to(self.device)
            model.load_state_dict(torch.load(ckpt, map_location=self.device, weights_only=False))
            model.eval()
            return spec, model, {"loaded": True, "name": f"{mtype.upper()} ({ckpt.name})", "classes": spec["classes"]}
        except Exception as e:
            return spec, None, {"loaded": False, "error": str(e)}

    def _infer_kpts_24_multi(self, raw_bgr: np.ndarray, clahe_bgr: np.ndarray, conf: float = 0.25, min_area_pct: float = 0.5):
        if self.detector is None or self.pose_model is None:
            return []
        H, W = raw_bgr.shape[:2]
        det_r = self.detector.predict(clahe_bgr, classes=[16], conf=conf, iou=0.50, imgsz=640, verbose=False)[0]
        if det_r.boxes is None or len(det_r.boxes) == 0:
            det_r = self.detector.predict(raw_bgr, classes=[16], conf=conf, iou=0.50, imgsz=640, verbose=False)[0]
        if det_r.boxes is None or len(det_r.boxes) == 0:
            return []

        boxes = det_r.boxes.xyxy.cpu().numpy().astype(int)
        confs = det_r.boxes.conf.cpu().numpy()
        results = []
        for idx in np.argsort(-confs):
            bx1, by1, bx2, by2 = boxes[idx]
            bw, bh = bx2 - bx1, by2 - by1
            area_pct = 100.0 * (bw * bh) / float(max(1, W * H))
            if bw < 24 or bh < 24 or area_pct < min_area_pct:
                continue
            x1, y1 = max(0, int(bx1 - 0.15 * bw)), max(0, int(by1 - 0.15 * bh))
            x2, y2 = min(W, int(bx2 + 0.15 * bw)), min(H, int(by2 + 0.15 * bh))
            crop = clahe_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            if self.pose_type == "hrnet":
                with torch.no_grad():
                    inp = _TF_HRNET(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(self.device)
                    _, pr = self.pose_model(inp)
                k24 = pr[0].cpu().numpy()
                k24[:, 0] = (x1 + k24[:, 0] * max(1, x2 - x1)) / float(W)
                k24[:, 1] = (y1 + k24[:, 1] * max(1, y2 - y1)) / float(H)
            else:
                r = self.pose_model.predict(crop, imgsz=640, conf=0.15, verbose=False)[0]
                k24 = np.zeros((24, 3), dtype=np.float32)
                if r.keypoints is not None and len(r.keypoints.xyn) > 0:
                    xy = r.keypoints.xyn[0].cpu().numpy()[:24]
                    cf = r.keypoints.conf[0].cpu().numpy()[:24] if r.keypoints.conf is not None else np.ones(len(xy))
                    k24[:len(xy), 0] = (x1 + xy[:, 0] * max(1, x2 - x1)) / float(W)
                    k24[:len(xy), 1] = (y1 + xy[:, 1] * max(1, y2 - y1)) / float(H)
                    k24[:len(xy), 2] = cf
            box_t = (int(bx1), int(by1), int(bx2), int(by2))
            results.append((box_t, k24, _coat_hist(raw_bgr, box_t)))
        return results

    def _predict_windows(self, seq_tx24x3: np.ndarray, model, spec: Optional[dict]) -> dict:
        if model is None or spec is None or len(seq_tx24x3) == 0:
            return {}
        T_len = len(seq_tx24x3)
        if T_len < 30:
            windows = [np.concatenate([seq_tx24x3, np.repeat(seq_tx24x3[-1:], 30 - T_len, axis=0)], axis=0)]
        else:
            starts = list(range(0, T_len - 30 + 1, 15))
            if starts[-1] != T_len - 30:
                starts.append(T_len - 30)
            windows = [seq_tx24x3[s : s + 30] for s in starts]

        in_ch = int(spec.get("in_ch", 5))
        bio_dim = int(spec.get("bio_dim", 0))
        probs_all = []
        with torch.no_grad():
            for w in windows:
                w_norm = torso_normalize_seq(w)[None, ...]
                w_in = add_velocity_channels(w_norm) if in_ch == 5 else w_norm
                if bio_dim > 0:
                    bio = extract_bio_features(w_norm)
                    logits = model(torch.tensor(w_in, device=self.device), torch.tensor(bio, device=self.device))
                else:
                    logits = model(torch.tensor(w_in, device=self.device))
                probs_all.append(torch.sigmoid(logits).cpu().numpy()[0] * 100.0)
        mean_p = np.mean(probs_all, axis=0)
        return {c: round(float(p), 1) for c, p in zip(spec["classes"], mean_p)}

    def analyze_video(
        self,
        video_path: str,
        out_dir: Path,
        max_frames: int = 300,
        conf: float = 0.25,
        min_track_frames: int = 4,
        enable_gemini: bool = True,
        gemini_api_key: str = "",
    ) -> dict:
        out_dir.mkdir(parents=True, exist_ok=True)
        if self.pose_model is None or self.detector is None:
            raise RuntimeError(
                "Core Branch A models are missing in backend/models/. "
                "Download HRNet_w32_Best.pt and BEST_POSE_SPEC.json from your HPC into backend/models/."
            )

        cap = cv2.VideoCapture(video_path)
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(round(src_fps / 15.0)))

        raw_frames, blur_flags = [], []
        tracks: Dict[int, dict] = {}
        next_id, idx_f = 1, 0

        while True:
            if max_frames and len(raw_frames) >= max_frames:
                break
            ret, fr = cap.read()
            if not ret:
                break
            if idx_f % step == 0:
                H, W = fr.shape[:2]
                if max(W, H) > 640:
                    s = 640.0 / float(max(W, H))
                    fr = cv2.resize(fr, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA)
                    H, W = fr.shape[:2]
                g1 = gate1_quality_and_enhance(fr)
                dets = self._infer_kpts_24_multi(fr, g1["clahe_bgr"], conf=conf)
                f_idx = len(raw_frames)
                raw_frames.append(fr)
                blur_flags.append(g1["is_blurred"])

                used_ids = set()
                for box, k24, hist in dets:
                    best_id, best_score = None, -1.0
                    for tid, tr in tracks.items():
                        if tid in used_ids or (f_idx - tr["last_f"]) > 45:
                            continue
                        iou = _box_iou(box, tr["last_box"])
                        dist = _norm_center_dist(box, tr["last_box"], W, H)
                        h_sim = 0.0
                        if hist is not None and tr["hist"] is not None:
                            h_sim = max(0.0, float(cv2.compareHist(hist, tr["hist"], cv2.HISTCMP_CORREL)))
                        if iou >= 0.10 or (dist <= 0.25 and h_sim >= 0.35) or dist <= 0.15:
                            score = iou * 1.5 + max(0.0, 0.25 - dist) + 0.4 * h_sim
                            if score > best_score:
                                best_score, best_id = score, tid
                    if best_id is None:
                        best_id = next_id
                        next_id += 1
                        tracks[best_id] = {"last_box": box, "last_f": f_idx, "hist": hist, "frames": {}}
                    tracks[best_id]["last_box"] = box
                    tracks[best_id]["last_f"] = f_idx
                    if hist is not None:
                        tracks[best_id]["hist"] = (
                            hist if tracks[best_id]["hist"] is None else (0.7 * tracks[best_id]["hist"] + 0.3 * hist)
                        )
                    tracks[best_id]["frames"][f_idx] = (box, k24)
                    used_ids.add(best_id)
            idx_f += 1
        cap.release()

        if len(raw_frames) < 3:
            raise ValueError("Could not read enough frames from the uploaded video.")

        valid_ids = [tid for tid, tr in tracks.items() if len(tr["frames"]) >= min_track_frames]
        if not valid_ids:
            valid_ids = sorted(tracks.keys())
        if not valid_ids:
            return {
                "num_dogs": 0,
                "total_frames_15fps": len(raw_frames),
                "full_video_file": None,
                "dogs": [],
                "message": "No dogs were detected in this video.",
            }

        H0, W0 = raw_frames[0].shape[:2]
        dog_results = {}

        # Simultaneous Dual-Branch inference per tracked dog
        for k_idx, tid in enumerate(valid_ids):
            tr = tracks[tid]
            f_indices = sorted(tr["frames"].keys())
            seq_raw = np.stack([tr["frames"][fi][1] for fi in f_indices])
            b_flags = [blur_flags[fi] for fi in f_indices]
            seq_sm = kalman_smooth_sequence(seq_raw, blur_flags=b_flags)

            act_out = self._predict_windows(seq_sm, self.act_model, self.act_spec)
            clin_out = self._predict_windows(seq_sm, self.clin_model, self.clin_spec)

            emo_samples, face_lms_map = [], {}
            sample_step = max(1, len(f_indices) // 15)
            for j_i, fi in enumerate(f_indices):
                if self.face_model is None:
                    break
                fx1, fy1, fx2, fy2 = _estimate_face_roi_from_k24(tr["frames"][fi][0], seq_sm[j_i], W0, H0)
                fcrop = raw_frames[fi][fy1:fy2, fx1:fx2]
                if fcrop.size == 0:
                    continue
                lms_local = self.face_model.predict_bgr(fcrop, self.device)
                lms_global = lms_local.copy()
                lms_global[:, 0] += fx1
                lms_global[:, 1] += fy1
                face_lms_map[fi] = lms_global
                if j_i % sample_step == 0 and self.emo_model is not None and self.emo_spec is not None:
                    ep = predict_branch_b_emotion(fcrop, lms_local, self.emo_model, self.emo_spec)
                    if ep:
                        emo_samples.append(ep)

            if emo_samples and self.emo_spec:
                emo_out = {c: round(float(np.mean([s[c] for s in emo_samples])), 1) for c in self.emo_spec["classes"]}
            else:
                emo_out = {c: 0.0 for c in (self.emo_spec["classes"] if self.emo_spec else ["angry", "happy", "relaxed", "sad"])}

            dog_results[tid] = {
                "color": DOG_COLORS[k_idx % len(DOG_COLORS)],
                "f_indices": f_indices,
                "boxes": {fi: tr["frames"][fi][0] for fi in f_indices},
                "kpts_sm": {fi: seq_sm[j] for j, fi in enumerate(f_indices)},
                "face_lms": face_lms_map,
                "action": act_out,
                "clinical": clin_out,
                "emotion": emo_out,
            }

        # 1) Render full multi-dog annotated video
        full_raw = str(out_dir / "_tmp_full.mp4")
        full_mp4 = str(out_dir / "full_annotated.mp4")
        vw = cv2.VideoWriter(full_raw, cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (W0, H0))
        for fi, fr in enumerate(raw_frames):
            vis = fr.copy()
            for tid in valid_ids:
                res = dog_results[tid]
                if fi not in res["boxes"]:
                    continue
                bx1, by1, bx2, by2 = res["boxes"][fi]
                k24 = res["kpts_sm"][fi]
                col = res["color"]
                cv2.rectangle(vis, (bx1, by1), (bx2, by2), col, 2)
                for a, b in CANINE_24_SKELETON:
                    if k24[a, 2] > 0.25 and k24[b, 2] > 0.25:
                        cv2.line(vis, (int(k24[a, 0] * W0), int(k24[a, 1] * H0)),
                                 (int(k24[b, 0] * W0), int(k24[b, 1] * H0)), (248, 189, 56), 2)
                for kx, ky, kc in k24:
                    if kc > 0.25:
                        cv2.circle(vis, (int(kx * W0), int(ky * H0)), 3, (70, 70, 255), -1)
                if fi in res["face_lms"]:
                    for lx, ly, lc in res["face_lms"][fi]:
                        if lc > 0.15:
                            cv2.circle(vis, (int(lx), int(ly)), 2, (0, 230, 255), -1)
                ta = max(res["action"].items(), key=lambda x: x[1]) if res["action"] else ("N/A", 0.0)
                tc = max(res["clinical"].items(), key=lambda x: x[1]) if res["clinical"] else ("N/A", 0.0)
                te = max(res["emotion"].items(), key=lambda x: x[1]) if res["emotion"] else ("N/A", 0.0)
                cv2.putText(vis, f"Dog {tid}: {ta[0]}({ta[1]:.0f}%) | {tc[0]}({tc[1]:.0f}%) | {te[0]}({te[1]:.0f}%)",
                            (bx1, max(18, by1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 2)
            vw.write(vis)
        vw.release()
        _encode_h264(full_raw, full_mp4)
        if os.path.exists(full_raw):
            os.remove(full_raw)

        # 2) Render per-dog live bar-chart + zoomed 46-pt face inset video + Gemini summary
        PANEL_W = 420
        VID_H = max(H0, 480)
        VID_W = int(round(W0 * (VID_H / float(H0))))
        OUT_W = VID_W + PANEL_W

        dogs_payload = []
        for tid in valid_ids:
            res = dog_results[tid]
            f_indices = res["f_indices"]
            seq_full = np.stack([res["kpts_sm"][fi] for fi in f_indices])
            act_classes = list(res["action"].keys())
            clin_classes = list(res["clinical"].keys())
            emo_classes = list(res["emotion"].keys())

            frame_act, frame_clin, frame_emo = {}, {}, {}
            ema_a, ema_c, ema_e = dict(res["action"]), dict(res["clinical"]), dict(res["emotion"])
            for pos, fi in enumerate(f_indices):
                if pos % 3 == 0:
                    start = max(0, min(len(seq_full) - 30, pos - 15))
                    w = seq_full[start : start + 30]
                    if len(w) < 30:
                        w = np.concatenate([w, np.repeat(w[-1:], 30 - len(w), axis=0)], axis=0)
                    la = self._predict_windows(w, self.act_model, self.act_spec)
                    lc = self._predict_windows(w, self.clin_model, self.clin_spec)
                    for k in act_classes:
                        ema_a[k] = 0.65 * ema_a.get(k, 0.0) + 0.35 * la.get(k, 0.0)
                    for k in clin_classes:
                        ema_c[k] = 0.65 * ema_c.get(k, 0.0) + 0.35 * lc.get(k, 0.0)
                    if fi in res["face_lms"] and self.emo_model is not None and self.emo_spec is not None:
                        fx1, fy1, fx2, fy2 = _estimate_face_roi_from_k24(res["boxes"][fi], res["kpts_sm"][fi], W0, H0)
                        fcrop = raw_frames[fi][fy1:fy2, fx1:fx2]
                        if fcrop.size > 0:
                            lms_loc = res["face_lms"][fi].copy()
                            lms_loc[:, 0] -= fx1
                            lms_loc[:, 1] -= fy1
                            le_cur = predict_branch_b_emotion(fcrop, lms_loc, self.emo_model, self.emo_spec)
                            if le_cur:
                                for k in emo_classes:
                                    ema_e[k] = 0.60 * ema_e.get(k, 0.0) + 0.40 * le_cur.get(k, 0.0)
                frame_act[fi], frame_clin[fi], frame_emo[fi] = dict(ema_a), dict(ema_c), dict(ema_e)

            dog_raw = str(out_dir / f"_tmp_dog{tid}.mp4")
            dog_mp4 = str(out_dir / f"dog_{tid}_live.mp4")
            vw_d = cv2.VideoWriter(dog_raw, cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (OUT_W, VID_H))
            for fi in f_indices:
                fr_cur = raw_frames[fi]
                bx1, by1, bx2, by2 = res["boxes"][fi]
                k24 = res["kpts_sm"][fi]
                col = res["color"]
                if len(valid_ids) > 1:
                    vis = (fr_cur * 0.55).astype(np.uint8)
                    vis[max(0, by1):min(H0, by2), max(0, bx1):min(W0, bx2)] = fr_cur[max(0, by1):min(H0, by2), max(0, bx1):min(W0, bx2)]
                else:
                    vis = fr_cur.copy()
                cv2.rectangle(vis, (bx1, by1), (bx2, by2), col, 2)
                for a, b in CANINE_24_SKELETON:
                    if k24[a, 2] > 0.25 and k24[b, 2] > 0.25:
                        cv2.line(vis, (int(k24[a, 0] * W0), int(k24[a, 1] * H0)),
                                 (int(k24[b, 0] * W0), int(k24[b, 1] * H0)), (248, 189, 56), 2)
                for kx, ky, kc in k24:
                    if kc > 0.25:
                        cv2.circle(vis, (int(kx * W0), int(ky * H0)), 3, (70, 70, 255), -1)
                if fi in res["face_lms"]:
                    for lx, ly, lc in res["face_lms"][fi]:
                        if lc > 0.15:
                            cv2.circle(vis, (int(lx), int(ly)), 3, (0, 0, 0), -1)
                            cv2.circle(vis, (int(lx), int(ly)), 2, (0, 230, 255), -1)

                vis_rs = cv2.resize(vis, (VID_W, VID_H), interpolation=cv2.INTER_AREA)
                if fi in res["face_lms"]:
                    fx1, fy1, fx2, fy2 = _estimate_face_roi_from_k24(res["boxes"][fi], k24, W0, H0)
                    fcrop = fr_cur[fy1:fy2, fx1:fx2].copy()
                    if fcrop.size > 0:
                        fh, fw = fcrop.shape[:2]
                        pip = cv2.resize(fcrop, (135, 135), interpolation=cv2.INTER_CUBIC)
                        for lx, ly, lc in res["face_lms"][fi]:
                            if lc > 0.15:
                                px = int((lx - fx1) * 135.0 / max(1, fw))
                                py = int((ly - fy1) * 135.0 / max(1, fh))
                                if 0 <= px < 135 and 0 <= py < 135:
                                    cv2.circle(pip, (px, py), 3, (0, 0, 0), -1)
                                    cv2.circle(pip, (px, py), 2, (0, 230, 255), -1)
                        cv2.rectangle(pip, (0, 0), (134, 134), (0, 230, 255), 2)
                        cv2.putText(pip, "46-pt Face", (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 230, 255), 1, cv2.LINE_AA)
                        vis_rs[VID_H - 143 : VID_H - 8, 8 : 143] = pip

                cv2.rectangle(vis_rs, (0, 0), (VID_W, 28), (15, 23, 42), -1)
                cv2.putText(vis_rs, f"Dog #{tid} | Frame {fi:03d} ({fi/15.0:.1f}s) | 24-pt Body + 46-pt Face",
                            (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (248, 250, 252), 1, cv2.LINE_AA)

                panel = np.full((VID_H, PANEL_W, 3), 248, dtype=np.uint8)
                cv2.line(panel, (0, 0), (0, VID_H), (180, 195, 210), 2)
                y_cur = 10
                y_cur = _draw_live_bar_section(panel, 4, y_cur, PANEL_W - 8, "1. Everyday Action (%)", frame_act[fi], (233, 165, 14), max_items=6)
                cv2.line(panel, (12, y_cur - 4), (PANEL_W - 12, y_cur - 4), (215, 222, 232), 1)
                y_cur = _draw_live_bar_section(panel, 4, y_cur, PANEL_W - 8, "2. Clinical Pain (%)", frame_clin[fi], (11, 158, 245), max_items=5)
                cv2.line(panel, (12, y_cur - 4), (PANEL_W - 12, y_cur - 4), (215, 222, 232), 1)
                _draw_live_bar_section(panel, 4, y_cur, PANEL_W - 8, "3. Facial Emotion (%)", frame_emo[fi], (247, 85, 168), max_items=4)
                vw_d.write(np.hstack([vis_rs, panel]))
            vw_d.release()
            _encode_h264(dog_raw, dog_mp4)
            if os.path.exists(dog_raw):
                os.remove(dog_raw)

            mid_fi = f_indices[len(f_indices) // 2]
            interpretation = (
                interpret_dog_multimodal(
                    raw_frames[mid_fi], tid, res["action"], res["clinical"], res["emotion"],
                    multi_dog=(len(valid_ids) > 1), box=res["boxes"][mid_fi], color=res["color"],
                    api_key_override=gemini_api_key,
                )
                if enable_gemini
                else ""
            )

            dogs_payload.append({
                "dog_id": tid,
                "frames_visible": len(f_indices),
                "duration_sec": round(len(f_indices) / 15.0, 1),
                "frame_span": [f_indices[0], f_indices[-1]],
                "live_video_file": f"dog_{tid}_live.mp4",
                "action_pct": dict(sorted(res["action"].items(), key=lambda x: -x[1])),
                "clinical_pct": dict(sorted(res["clinical"].items(), key=lambda x: -x[1])),
                "emotion_pct": dict(sorted(res["emotion"].items(), key=lambda x: -x[1])),
                "interpretation": interpretation,
            })

        return {
            "num_dogs": len(valid_ids),
            "total_frames_15fps": len(raw_frames),
            "full_video_file": "full_annotated.mp4",
            "dogs": dogs_payload,
        }

    def analyze_live_frame(self, frame_bgr: np.ndarray, session_id: str = "default", conf: float = 0.25) -> dict:
        """
        Real-time single-frame inference for Live Camera Record mode.
        Maintains a rolling 30-frame skeleton buffer per session_id to stream live
        24-pt body keypoints, 46-pt facial landmarks, and all 3 label probabilities.
        """
        if self.pose_model is None or self.detector is None:
            return {"dogs": [], "skeleton_edges": CANINE_24_SKELETON}

        H, W = frame_bgr.shape[:2]
        if max(W, H) > 640:
            s = 640.0 / float(max(W, H))
            frame_bgr = cv2.resize(frame_bgr, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA)
            H, W = frame_bgr.shape[:2]

        g1 = gate1_quality_and_enhance(frame_bgr)
        dets = self._infer_kpts_24_multi(frame_bgr, g1["clahe_bgr"], conf=conf, min_area_pct=0.5)
        if not dets:
            return {"dogs": [], "frame_w": W, "frame_h": H, "skeleton_edges": CANINE_24_SKELETON}

        dogs_out = []
        for idx, (box, k24, _) in enumerate(dets[:3]):  # cap to 3 dogs for real-time responsiveness
            buf_key = f"{session_id}_{idx}"
            buf = self._live_buffers.setdefault(buf_key, [])
            buf.append(k24)
            if len(buf) > 30:
                del buf[:-30]

            seq_arr = np.stack(buf)
            act_out = self._predict_windows(seq_arr, self.act_model, self.act_spec)
            clin_out = self._predict_windows(seq_arr, self.clin_model, self.clin_spec)

            face_pts_norm = []
            emo_out = {}
            if self.face_model is not None:
                fx1, fy1, fx2, fy2 = _estimate_face_roi_from_k24(box, k24, W, H)
                fcrop = frame_bgr[fy1:fy2, fx1:fx2]
                if fcrop.size > 0:
                    lms_local = self.face_model.predict_bgr(fcrop, self.device)
                    for lx, ly, lc in lms_local:
                        face_pts_norm.append([
                            round(float((lx + fx1) / max(1, W)), 4),
                            round(float((ly + fy1) / max(1, H)), 4),
                            round(float(lc), 3),
                        ])
                    if self.emo_model is not None and self.emo_spec is not None:
                        emo_out = predict_branch_b_emotion(fcrop, lms_local, self.emo_model, self.emo_spec)

            dogs_out.append({
                "dog_id": idx + 1,
                "box_norm": [round(box[0] / W, 4), round(box[1] / H, 4), round(box[2] / W, 4), round(box[3] / H, 4)],
                "kpts_24": [[round(float(x), 4), round(float(y), 4), round(float(c), 3)] for x, y, c in k24],
                "face_46": face_pts_norm,
                "action_pct": dict(sorted(act_out.items(), key=lambda x: -x[1])),
                "clinical_pct": dict(sorted(clin_out.items(), key=lambda x: -x[1])),
                "emotion_pct": dict(sorted(emo_out.items(), key=lambda x: -x[1])),
            })

        return {
            "dogs": dogs_out,
            "frame_w": W,
            "frame_h": H,
            "skeleton_edges": CANINE_24_SKELETON,
        }
