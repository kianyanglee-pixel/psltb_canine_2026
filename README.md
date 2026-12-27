# Posture Speaks Louder Than Barks: Automated Emotion, Behavior, and Pain Recognition in the Domestic Dog (*Canis familiaris*) Using Computer Vision

**Course:** CSC3014 Computer Vision — Project Part II  
**Repository Contents:** Production Stage 4 Inference Web App (FastAPI + Next.js, Render & Vercel ready) **+** Complete Reproducible Training & Evaluation Notebook (`notebooks/canine_pipeline_complete.ipynb`) **+** Genuine Execution Evidence (`evidence/`).

---

## 1. Repository Structure

```text
PSLTB/
├── backend/                                  # Inference-only FastAPI server (Stage 4 & onwards, Docker/Render ready)
│   ├── main.py                               # REST API: /api/health, /api/analyze, /outputs video streaming
│   ├── pipeline/
│   │   ├── architectures.py                  # HRNetW32Canine24, ActionSTGCN, ActionBiLSTM, Adaptive Kalman, 6 Bio Features
│   │   ├── face_bridge.py                    # Pure-PyTorch DLC 3.0 HRNet-w32 (46-pt) + 108-dim IOD Geometric Bridge
│   │   ├── inference.py                      # Multi-Dog Tracker + Simultaneous Dual-Branch Video & Live Bar-Chart Renderer
│   │   └── interpreter.py                    # Optional Gemini 2.5 Flash Role-Based Multimodal Interpretation
│   ├── models/                               # Shared pre-trained best model weights (used by BOTH Web App & Notebook)
│   ├── Dockerfile                            # Production container with ffmpeg + OpenCV
│   ├── requirements.txt                      # Clean inference-only Python dependencies
│   └── .env.example                          # Template for GEMINI_API_KEY
├── frontend/                                 # Next.js 15 + Tailwind CSS web studio (Vercel ready)
│   ├── src/app/page.tsx                      # Drag-and-drop dog video upload, live model pills, per-dog results
│   └── vercel.json
├── notebooks/
│   └── canine_pipeline_complete.ipynb        # Full Stages 0–4 notebook (434 preserved real outputs + No-Training Quick-Start)
├── evidence/                                 # Genuine plots & execution results extracted directly from notebook runs
└── render.yaml                               # 1-click Render Blueprint for backend deployment
```

---

## 2. Model Weights Setup (Shared by Both Web App & Notebook)

Copy your trained best model files from the notebook you trained into **`backend/models/`**:

```bash
# Run on HPC to bundle all required inference weights:
cd /home/user/24103947/canine_saved_models
zip -r ~/psltb_models.zip \
  BEST_POSE_SPEC.json HRNet_w32_Best.pt YOLO11_Pose_Best.pt \
  BEST_ACTION_SPEC.json stgcn_action_best.pt \
  BEST_CLINICAL_SPEC.json stgcn_clinical_best.pt \
  BEST_EMOTION_SPEC.json BEST_EMOTION_MODEL.joblib \
  branch_b_dlc_pose/dlc3_dogflw_best.pt
```

Extract `psltb_models.zip` into **`PSLTB/backend/models/`**.  
*(Paths inside `BEST_*_SPEC.json` are automatically remapped to `backend/models/` at runtime — no manual path edits needed.)*

---

## 3. Quick-Start: Running the Notebook on Your Laptop (No Training Required)

You can inspect all **434 preserved training & evaluation outputs** and run **live Stage 4 inference** immediately without re-running hours of training. First, make sure the pre-trained weights are inside `backend/models/` (Section 2).

### Option A: If You Have Anaconda
1. Open **Anaconda Prompt** (Windows Start Menu → search *Anaconda Prompt*; or macOS/Linux terminal).
2. Create a clean environment and install the required packages once:
   ```bash
   cd path/to/PSLTB
   conda create -n psltb python=3.11 -y
   conda activate psltb
   pip install -r backend/requirements.txt jupyterlab ipykernel
   python -m ipykernel install --user --name psltb --display-name "Python (PSLTB)"
   ```
3. Launch the notebook:
   - **Browser (JupyterLab):** Run `jupyter lab notebooks/canine_pipeline_complete.ipynb` and select kernel **`Python (PSLTB)`**.
   - **VS Code:** Open `notebooks/canine_pipeline_complete.ipynb` → click **Select Kernel** (top right) → **Python Environments** → choose **`psltb`**.

### Option B: If You Do NOT Have Anaconda (Easiest Standard Python Setup)
> You are simply running the notebook inside the **same Python virtual environment (`.venv`)** that powers the website's backend — so you only need to install the dependencies once!

1. Install **Python 3.10+** from [python.org/downloads](https://www.python.org/downloads/) *(Windows users: check **"Add Python to PATH"** during installation)*.
2. Open **PowerShell** (Windows) or **Terminal** (macOS/Linux) inside the `PSLTB` folder and run:
   ```bash
   cd path/to/PSLTB
   python -m venv .venv
   # Activate the environment:
   .venv\Scripts\activate          # Windows PowerShell / CMD
   # source .venv/bin/activate     # macOS / Linux

   pip install -r backend/requirements.txt jupyterlab ipykernel
   ```
3. Launch the notebook:
   - **Browser (JupyterLab):** Run `jupyter lab notebooks/canine_pipeline_complete.ipynb` — it opens automatically in your browser.
   - **VS Code (Recommended):** Install Microsoft's **Python** & **Jupyter** extensions → open `notebooks/canine_pipeline_complete.ipynb` → click **Select Kernel** (top right) → choose **`.venv`**.

### Running Stage 4 Immediately (Skip Training)
1. In `notebooks/canine_pipeline_complete.ipynb`, **run ONLY the very first code cell (`QUICK-START CELL — NO TRAINING REQUIRED`)** — it automatically loads all architectures, helpers, and shared weights from `backend/models/`.
2. Scroll directly to **Section 5 (Stage 4: `CELL 4.1-1` through `CELL 4.2-2`)** and run them to test live pose estimation, multi-dog tracking, 3-label probability charts, and multimodal interpretation.
3. **For `CELL 4.2-2` (First-Person Canine Translation):** Paste your own Gemini API key into `GEMINI_API_KEY = "PASTE_YOUR_GEMINI_API_KEY_HERE"` (or set the `GEMINI_API_KEY` environment variable) so the real-time translation into the dog's first-person inner voice works.
4. *(Optional)* All earlier training, Optuna Bayesian Optimization, and evaluation cells (Stages 0–2) remain intact with **434 genuine saved outputs** for full reproducibility.

---

## 4. Running the Web Application Locally

### A. Backend (FastAPI — Port 8000)
```bash
cd backend
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env            # Optional: add your GEMINI_API_KEY inside backend/.env
uvicorn main:app --reload --port 8000
```

### B. Frontend (Next.js — Port 3000)
```bash
cd frontend
npm install
copy .env.example .env.local      # Points NEXT_PUBLIC_API_URL=http://localhost:8000
npm run dev
```

Open **http://localhost:3000**, verify the **Stage 4 Live Model Registry** status pills at the top, drag-and-drop any `.mp4` dog video, and click **Run Dual-Branch AI**.

---

## 5. Cloud Deployment (Render + Vercel)

1. **Backend on Render:** Connect this GitHub repository in Render → **New Blueprint** (`render.yaml` builds `backend/Dockerfile` with `ffmpeg` preinstalled). Add `GEMINI_API_KEY` in Render Environment Variables.
2. **Frontend on Vercel:** Import the same GitHub repository in Vercel → set **Root Directory** to `frontend` → add `NEXT_PUBLIC_API_URL=https://<your-render-service>.onrender.com` → **Deploy**.

---

## 6. Genuine Execution Evidence & Experimental Results

All figures below were exported directly from actual notebook execution outputs in `notebooks/canine_pipeline_complete.ipynb` (consistent with the final assignment report).

### Key Summary Metrics
- **Branch A — 24-pt Body Pose (Stage 2i-a):** HRNet-w32 (Spatial Soft-Argmax) vs. YOLOv11-Pose via 15-Trial Optuna BO (Mean OKS & Per-Joint PCK@0.05).
- **Branch A — Everyday Action (Stage 2i-b) & Clinical Pain (CMPS-SF, 8-Fold Video-Disjoint CV):** ActionSTGCN vs. ActionBiLSTM via 20-Trial Optuna BO with 5-Ch Velocity, 6 Biomechanical Features, Label Smoothing (0.05), and Lipton (2014) F1-Optimal Thresholds.
- **Branch B — 46-pt Canine Facial Landmarks (Stage 2ii-a, Full-Res DogFLW):** DeepLabCut 3.0 HRNet-w32 (4-Trial Optuna BO + 25-Epoch Winner) achieving **Test mAP = 93.73%**, **Test mAR = 96.14%**, **Test RMSE = 7.70 px** (**2.85 px** @ `p ≥ 0.6`), **PCK@0.05 = 90.46%**, **PCK@0.10 = 95.75%**.
- **Branch B — 4-Class Facial Emotion (Stage 2ii-b, 108-dim IOD Geometric Bridge):** 20-Trial Optuna BO (RandomForest vs. MLP vs. XGBoost) — Winner: **RandomForest (Val Macro F1 = 0.6436)**.

### Execution Output Gallery (`evidence/`)

| Stage 1: 5-Gate Adaptive Preprocessing | Stage 2i(a): Body Pose Pareto & Optuna BO |
| :---: | :---: |
| ![Stage 1](evidence/01_stage1_5gate_preprocessing.png) | ![Stage 2i BO](evidence/02_stage2i_body_pose_pareto_bo.png) |

| Stage 2i(a): Per-Joint PCK@0.05 (HRNet vs YOLO11) | Stage 2i(b): Everyday Action Confusion & ROC |
| :---: | :---: |
| ![Per-Joint PCK](evidence/03_stage2i_per_joint_pck_comparison.png) | ![Action ROC](evidence/04_stage2iia_action_confusion_roc.png) |

| Stage 2i(b): Clinical Pain 8-Fold OOF Results | Stage 2ii(a): DLC 3.0 46-pt CED Curve |
| :---: | :---: |
| ![Clinical Pain](evidence/05_stage2iib_clinical_pain_8fold_oof.png) | ![DLC CED](evidence/06_stage2ib_dlc3_46pt_ced_curve.png) |

| Stage 2ii(a): DogFLW GT vs DLC 3.0 Predicted | Stage 2ii(b): 4-Class Emotion GT vs Predicted |
| :---: | :---: |
| ![DogFLW GT vs Pred](evidence/07_stage2ib_dogflw_gt_vs_pred_46pt.png) | ![Emotion Grid](evidence/08_stage2iib_emotion_gt_vs_pred_grid.png) |

| Stage 4: Top-5 Highest-Confidence Error Analysis | Stage 2i(b): Everyday Action Multi-Class ROC Curves |
| :---: | :---: |
| ![Error Analysis](evidence/09_stage4_top5_error_analysis.png) | ![Action ROC](evidence/action_roc_curves.png) |

| Stage 2ii(a): DLC 3.0 Optuna BO & Official Eval |
| :---: |
| ![DLC 3.0 BO](evidence/facial_dlc3_bo_eval.png) |
