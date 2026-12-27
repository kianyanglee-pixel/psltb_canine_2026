"use client";

import { useState } from "react";
import { BarChart3, X, ZoomIn } from "lucide-react";

interface ResultFigure {
  src: string;
  caption: string;
}

interface ModelSection {
  id: string;
  badge: string;
  title: string;
  winner: string;
  metrics: { label: string; value: string }[];
  figures: ResultFigure[];
}

const SECTIONS: ModelSection[] = [
  {
    id: "pose",
    badge: "Model 1 · Branch A",
    title: "Posture Keypoints (24-pt Body Pose)",
    winner: "HRNet-w32 vs YOLOv11-Pose · 15-Trial Optuna BO",
    metrics: [
      { label: "Winner", value: "HRNet-w32" },
      { label: "Best Mean OKS", value: "0.7781" },
      { label: "PCK@0.05", value: "81.61%" },
      { label: "mAP@0.5", value: "95.83%" },
    ],
    figures: [
      { src: "/results/02_0_train_pose_bo_trials.png", caption: "All 15 Optuna BO Trials (HRNet-w32 vs YOLOv11-Pose)" },
      { src: "/results/02_1_pose_bo_and_pareto.png", caption: "Pareto Trade-off & BO Convergence (1/2)" },
      { src: "/results/02_2_pose_bo_and_pareto.png", caption: "Per-Joint Evaluation Breakdown (2/2)" },
      { src: "/results/03_pose_per_joint_pck_comparison.png", caption: "Side-by-Side Per-Joint PCK@0.05" },
      { src: "/results/09_1_top5_errors_body_pose_hrnet.png", caption: "Top-5 Worst Mistakes — 24-pt Body Pose" },
    ],
  },
  {
    id: "action",
    badge: "Model 2 · Branch A",
    title: "Action Labels (Everyday Action)",
    winner: "ST-GCN vs BiLSTM · 20-Trial BO + 5-Ch Velocity",
    metrics: [
      { label: "Winner", value: "ST-GCN" },
      { label: "Macro ROC-AUC", value: "0.7087" },
      { label: "Weighted F1", value: "0.5120" },
      { label: "Bal Acc", value: "0.4079" },
    ],
    figures: [
      { src: "/results/04_0_train_action_bo_trials_1.png", caption: "Action Optuna BO Trials & Comparison (1/2)" },
      { src: "/results/04_0_train_action_bo_trials_2.png", caption: "Action Optuna BO Trials & Comparison (2/2)" },
      { src: "/results/04_1_action_confusion_matrix.png", caption: "Action Confusion Matrices (1/3)" },
      { src: "/results/04_2_action_roc_curves.png", caption: "Multi-Class ROC Curves (2/3)" },
      { src: "/results/04_3_action_kalman_denoising.png", caption: "Adaptive Kalman Denoising Proof (3/3)" },
      { src: "/results/09_2_top5_errors_action_stgcn.png", caption: "Top-5 Worst Mistakes — Everyday Action" },
    ],
  },
  {
    id: "clinical",
    badge: "Model 3 · Branch A",
    title: "Clinical Labels (CMPS-SF Pain · 8-Fold CV)",
    winner: "ST-GCN vs BiLSTM · 20-Trial BO + 6 Bio Features",
    metrics: [
      { label: "Winner", value: "ST-GCN" },
      { label: "Macro ROC-AUC", value: "0.771" },
      { label: "Bal Acc", value: "0.615" },
      { label: "MCC", value: "0.515" },
    ],
    figures: [
      { src: "/results/05_0_train_clinical_bo_trials_1.png", caption: "Clinical Optuna BO Trials & Ablation (1/2)" },
      { src: "/results/05_0_train_clinical_bo_trials_2.png", caption: "Clinical Optuna BO Trials & Ablation (2/2)" },
      { src: "/results/05_1_clinical_pain_8fold_oof.png", caption: "8-Fold Unseen-Dog OOF Confusion Matrix & ROC" },
      { src: "/results/09_3_top5_errors_clinical_stgcn.png", caption: "Top-5 Worst Mistakes — Clinical Pain" },
    ],
  },
  {
    id: "facial",
    badge: "Model 4 · Branch B",
    title: "Facial Keypoints (46-pt DogFLW)",
    winner: "DeepLabCut 3.0 HRNet-w32 · Optuna BO + 25-Epoch Winner",
    metrics: [
      { label: "Test mAP", value: "93.16%" },
      { label: "Test mAR", value: "95.78%" },
      { label: "RMSE (p≥0.6)", value: "2.79 px" },
      { label: "PCK@0.10", value: "95.75%" },
    ],
    figures: [
      { src: "/results/06_0_train_facial_dlc3_bo_trials.png", caption: "DLC 3.0 BO Trials, Official Eval & Metrics Table" },
      { src: "/results/06_1_facial_dlc3_bo_plot.png", caption: "DLC 3.0 BO Trial Comparison Plot (1/2)" },
      { src: "/results/06_2_facial_dlc3_ced_curve.png", caption: "Cumulative Error Distribution (CED) Curve (2/2)" },
      { src: "/results/07_facial_dogflw_gt_vs_pred_46pt.png", caption: "GT vs Predicted 46-pt Facial Landmarks" },
      { src: "/results/09_4_top5_errors_facial_dlc3.png", caption: "Top-5 Worst Mistakes — 46-pt Facial Landmarks" },
    ],
  },
  {
    id: "emotion",
    badge: "Model 5 · Branch B",
    title: "Emotion Classification (4-Class Facial Emotion)",
    winner: "RandomForest vs MLP vs XGBoost · 20-Trial BO (108-dim IOD)",
    metrics: [
      { label: "Winner", value: "RandomForest" },
      { label: "Val ROC-AUC", value: "0.9122" },
      { label: "Val Bal Acc", value: "0.6625" },
      { label: "Val Macro F1", value: "0.6436" },
    ],
    figures: [
      { src: "/results/08_0_train_emotion_bo_trials_1.png", caption: "Emotion Benchmark + All 20 BO Trials (1/2)" },
      { src: "/results/08_0_train_emotion_bo_trials_2.png", caption: "Emotion MLP & XGBoost 20 BO Trials (2/2)" },
      { src: "/results/08_1_emotion_gt_vs_pred_grid.png", caption: "Validation GT vs Predicted Emotion Grid" },
      { src: "/results/09_5_top5_errors_emotion_rf.png", caption: "Top-5 Worst Mistakes — Facial Emotion" },
    ],
  },
];

export function TrainingResultsGallery() {
  const [zoomed, setZoomed] = useState<ResultFigure | null>(null);

  return (
    <section className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-3xl border-2 border-orange-200 bg-white/95 px-5 py-4 shadow-[0_6px_20px_rgba(120,53,15,0.06)]">
        <div className="flex items-center gap-2.5">
          <BarChart3 className="h-5 w-5 text-orange-500" />
          <h2 className="font-display text-xl font-bold text-[#431407]">Training &amp; Benchmark Results</h2>
        </div>
        <span className="text-xs font-bold text-[#8C5A3C]">Click any screenshot to zoom</span>
      </div>

      {SECTIONS.map((sec) => (
        <div
          key={sec.id}
          className="space-y-4 rounded-3xl border-2 border-orange-200 bg-white/95 p-5 shadow-[0_8px_24px_rgba(120,53,15,0.06)]"
        >
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <span className="inline-block rounded-full bg-amber-100 px-3 py-0.5 text-[11px] font-extrabold text-amber-900">
                {sec.badge}
              </span>
              <h3 className="font-display mt-1 text-xl font-bold text-[#431407]">{sec.title}</h3>
              <p className="text-xs font-bold text-[#8C5A3C]">{sec.winner}</p>
            </div>

            <div className="flex flex-wrap gap-2">
              {sec.metrics.map((m) => (
                <div
                  key={m.label}
                  className="rounded-2xl border border-orange-200 bg-[#FFF8F0] px-3 py-1.5 text-center"
                >
                  <div className="text-[10px] font-extrabold uppercase tracking-wide text-[#8C5A3C]">{m.label}</div>
                  <div className="font-display text-sm font-bold text-orange-600">{m.value}</div>
                </div>
              ))}
            </div>
          </div>

          <div className="grid gap-4 md:grid-cols-2">
            {sec.figures.map((fig) => (
              <button
                key={fig.src}
                type="button"
                onClick={() => setZoomed(fig)}
                className="group overflow-hidden rounded-2xl border-2 border-orange-200 bg-[#FFFBF5] text-left transition hover:border-orange-400 hover:shadow-md"
              >
                <div className="relative overflow-hidden bg-white p-2">
                  <img
                    src={fig.src}
                    alt={fig.caption}
                    className="mx-auto max-h-72 w-full object-contain transition duration-200 group-hover:scale-[1.02]"
                  />
                  <span className="absolute right-2.5 top-2.5 inline-flex items-center gap-1 rounded-full bg-[#431407]/80 px-2.5 py-1 text-[10px] font-bold text-yellow-200 opacity-0 transition group-hover:opacity-100">
                    <ZoomIn className="h-3 w-3" />
                    Zoom
                  </span>
                </div>
                <div className="border-t border-orange-100 bg-[#FFF8F0] px-3.5 py-2 text-xs font-bold text-[#5C2D0C]">
                  {fig.caption}
                </div>
              </button>
            ))}
          </div>
        </div>
      ))}

      {zoomed && (
        <div
          onClick={() => setZoomed(null)}
          className="fixed inset-0 z-50 flex items-center justify-center bg-[#431407]/80 p-4 backdrop-blur-sm"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="relative max-h-[92vh] max-w-6xl overflow-auto rounded-3xl border-2 border-orange-300 bg-white p-4 shadow-2xl"
          >
            <button
              onClick={() => setZoomed(null)}
              aria-label="Close zoom"
              className="absolute right-3 top-3 rounded-full bg-orange-500 p-1.5 text-white hover:bg-orange-600"
            >
              <X className="h-4 w-4" />
            </button>
            <img src={zoomed.src} alt={zoomed.caption} className="mx-auto max-h-[82vh] w-auto object-contain" />
            <p className="mt-3 text-center text-sm font-bold text-[#431407]">{zoomed.caption}</p>
          </div>
        </div>
      )}
    </section>
  );
}
