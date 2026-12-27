# Model Weights to Download from School HPC

Copy these exact files from your HPC folder (`/home/user/24103947/canine_saved_models/`) into this `backend/models/` directory:

## Required (Branch A — 24-pt Body Pose + Action + Clinical Pain)
1. `BEST_POSE_SPEC.json`
2. `HRNet_w32_Best.pt` *(and/or `YOLO11_Pose_Best.pt`)*
3. `BEST_ACTION_SPEC.json`
4. `stgcn_action_best.pt` *(or `bilstm_action_best.pt` if listed in `BEST_ACTION_SPEC.json`)*
5. `BEST_CLINICAL_SPEC.json`
6. `stgcn_clinical_best.pt` *(or `bilstm_clinical_best.pt` if listed in `BEST_CLINICAL_SPEC.json`)*

## Required (Branch B — 46-pt Facial Landmarks + 4-Class Facial Emotion)
7. `branch_b_dlc_pose/dlc3_dogflw_best.pt` *(can also be placed directly in `backend/models/dlc3_dogflw_best.pt`)*
8. `BEST_EMOTION_SPEC.json`
9. `BEST_EMOTION_MODEL.joblib`

> Note: You do **NOT** need to edit the `/home/user/24103947/...` paths inside the `BEST_*_SPEC.json` files — the backend automatically resolves every checkpoint by filename inside `backend/models/`!
> Also, `yolo11s.pt` (multi-dog detector) auto-downloads on first startup if not present.
