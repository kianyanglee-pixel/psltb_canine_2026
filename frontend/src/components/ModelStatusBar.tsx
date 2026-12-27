"use client";

import { CheckCircle2, AlertTriangle, RefreshCw } from "lucide-react";

export interface HealthData {
  ok: boolean;
  device: string;
  gemini_configured: boolean;
  models: Record<string, { loaded: boolean; name?: string; expected?: string; error?: string }>;
}

const LABELS: Record<string, string> = {
  detector: "Dog Detector",
  body_pose_24pt: "24-pt Pose",
  action: "Action",
  clinical: "Clinical Pain",
  face_pose_46pt: "46-pt Face",
  emotion: "Emotion",
};

export function ModelStatusBar({
  health,
  loading,
  onRefresh,
}: {
  health: HealthData | null;
  loading: boolean;
  onRefresh: () => void;
}) {
  return (
    <div className="rounded-3xl border-2 border-orange-200/80 bg-white/90 p-4 shadow-[0_6px_20px_rgba(120,53,15,0.06)]">
      <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-sm font-bold text-[#5C2D0C]">
          <span className="font-display text-base">Models</span>
          {health && (
            <span className="rounded-full bg-amber-100 px-2.5 py-0.5 text-[11px] font-extrabold text-amber-900">
              {health.device.toUpperCase()}
            </span>
          )}
        </div>
        <button
          onClick={onRefresh}
          disabled={loading}
          className="inline-flex items-center gap-1.5 rounded-full border border-orange-200 bg-orange-50 px-3 py-1 text-xs font-bold text-[#7C3A12] transition hover:bg-orange-100 disabled:opacity-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          Refresh
        </button>
      </div>

      {!health ? (
        <p className="text-xs font-semibold text-orange-700">
          Backend offline — start FastAPI on port 8000.
        </p>
      ) : (
        <div className="flex flex-wrap gap-2">
          {Object.entries(LABELS).map(([key, label]) => {
            const m = health.models?.[key];
            const ok = Boolean(m?.loaded);
            return (
              <div
                key={key}
                title={ok ? m?.name : m?.error || `Missing: ${m?.expected || key}`}
                className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-bold ${
                  ok
                    ? "border-amber-300 bg-amber-50 text-[#5C2D0C]"
                    : "border-orange-300 bg-orange-100/80 text-orange-800"
                }`}
              >
                {ok ? (
                  <CheckCircle2 className="h-3.5 w-3.5 text-orange-500" />
                ) : (
                  <AlertTriangle className="h-3.5 w-3.5 text-amber-600" />
                )}
                <span>{label}</span>
              </div>
            );
          })}
          <div
            className={`inline-flex items-center rounded-full border px-3 py-1 text-xs font-bold ${
              health.gemini_configured
                ? "border-yellow-400 bg-yellow-100/80 text-[#5C2D0C]"
                : "border-orange-200 bg-[#FFF6EC] text-[#8C5A3C]"
            }`}
          >
            <span>{health.gemini_configured ? "Gemini Ready" : "Gemini Off"}</span>
          </div>
        </div>
      )}
    </div>
  );
}
