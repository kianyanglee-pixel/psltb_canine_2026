"use client";

import { useState, useEffect, useRef } from "react";
import { UploadCloud, Play, Loader2, Film, SlidersHorizontal, Camera, Volume2, KeyRound, Eye, EyeOff, BarChart3 } from "lucide-react";
import { ModelStatusBar, type HealthData } from "@/components/ModelStatusBar";
import {
  DogResultCard,
  type DogAnalysis,
  buildSpeechSummary,
  speakEnglishText,
} from "@/components/DogResultCard";
import { LiveRecorder } from "@/components/LiveRecorder";
import { TrainingResultsGallery } from "@/components/TrainingResultsGallery";

const API_BASE = (process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000").replace(/\/$/, "");

interface AnalyzeResponse {
  job_id: string;
  filename: string;
  num_dogs: number;
  total_frames_15fps: number;
  full_video_url: string | null;
  dogs: DogAnalysis[];
  message?: string;
}

export default function HomePage() {
  const [health, setHealth] = useState<HealthData | null>(null);
  const [healthLoading, setHealthLoading] = useState(true);
  const [mode, setMode] = useState<"upload" | "record" | "results">("upload");

  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);

  const [maxFrames, setMaxFrames] = useState(225);
  const [conf, setConf] = useState(0.25);
  const [minTrackFrames, setMinTrackFrames] = useState(4);
  const [enableGemini, setEnableGemini] = useState(true);
  const [geminiKey, setGeminiKey] = useState("");
  const [showKey, setShowKey] = useState(false);
  const [autoSpeak, setAutoSpeak] = useState(true);

  const [analyzing, setAnalyzing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AnalyzeResponse | null>(null);

  const inputRef = useRef<HTMLInputElement | null>(null);

  const fetchHealth = async () => {
    setHealthLoading(true);
    try {
      const res = await fetch(`${API_BASE}/api/health`, { cache: "no-store" });
      if (!res.ok) throw new Error("Health check failed");
      setHealth(await res.json());
    } catch {
      setHealth(null);
    } finally {
      setHealthLoading(false);
    }
  };

  useEffect(() => {
    fetchHealth();
    try {
      const saved = window.localStorage.getItem("psltb_gemini_key");
      if (saved) setGeminiKey(saved);
    } catch {
      // ignore storage errors
    }
  }, []);

  const handleGeminiKeyChange = (val: string) => {
    setGeminiKey(val);
    try {
      if (val.trim()) window.localStorage.setItem("psltb_gemini_key", val.trim());
      else window.localStorage.removeItem("psltb_gemini_key");
    } catch {
      // ignore storage errors
    }
  };

  const handleSelectFile = (f: File | null) => {
    if (!f) return;
    setFile(f);
    setError(null);
    setResult(null);
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl(URL.createObjectURL(f));
  };

  const runAnalysis = async (targetFile: File) => {
    setAnalyzing(true);
    setError(null);
    setResult(null);
    try {
      const form = new FormData();
      form.append("file", targetFile);
      form.append("max_frames", String(maxFrames));
      form.append("conf", String(conf));
      form.append("min_track_frames", String(minTrackFrames));
      form.append("enable_gemini", String(enableGemini));
      if (geminiKey.trim()) {
        form.append("gemini_api_key", geminiKey.trim());
      }

      const res = await fetch(`${API_BASE}/api/analyze`, {
        method: "POST",
        body: form,
      });

      const data: AnalyzeResponse & { detail?: string } = await res.json();
      if (!res.ok) {
        throw new Error(data?.detail || `Request failed (${res.status})`);
      }
      setResult(data);

      if (autoSpeak && data.dogs && data.dogs.length > 0) {
        const spoken = data.dogs.map((d) => buildSpeechSummary(d)).join(" ");
        speakEnglishText(spoken);
      }
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to analyze video.");
    } finally {
      setAnalyzing(false);
    }
  };

  const handleRecordingComplete = (recordedFile: File) => {
    handleSelectFile(recordedFile);
    void runAnalysis(recordedFile);
  };

  return (
    <main className="mx-auto max-w-6xl space-y-6 px-4 py-8 sm:px-6 lg:px-8">
      {/* Top-Left Logo + Playful Crisp Title */}
      <header className="flex flex-col gap-4 rounded-3xl border-2 border-orange-200 bg-white/90 p-5 shadow-[0_10px_28px_rgba(120,53,15,0.08)] sm:flex-row sm:items-center">
        <img
          src="/logo.png"
          alt="Posture Speaks Louder Than Barks Logo"
          className="h-24 w-24 shrink-0 object-contain sm:h-28 sm:w-28"
        />
        <div className="space-y-1">
          <h1 className="font-display text-2xl font-bold leading-tight text-[#431407] sm:text-3xl">
            Posture Speaks Louder Than Barks
          </h1>
          <p className="text-sm font-bold text-[#7C3A12] sm:text-base">
            Automated Emotion, Behavior, and Pain Recognition in the Domestic Dog (
            <em className="italic text-orange-600">Canis familiaris</em>) Using Computer Vision
          </p>
        </div>
      </header>

      {/* Model Registry */}
      <ModelStatusBar health={health} loading={healthLoading} onRefresh={fetchHealth} />

      {/* Mode Switcher */}
      <div className="inline-flex flex-wrap rounded-full border-2 border-orange-200 bg-white p-1 shadow-sm">
        <button
          onClick={() => setMode("upload")}
          className={`inline-flex items-center gap-2 rounded-full px-5 py-2 text-xs font-extrabold transition ${
            mode === "upload"
              ? "bg-orange-500 text-white shadow-sm"
              : "text-[#7C3A12] hover:bg-orange-50"
          }`}
        >
          <UploadCloud className="h-4 w-4" />
          Upload Video
        </button>
        <button
          onClick={() => setMode("record")}
          className={`inline-flex items-center gap-2 rounded-full px-5 py-2 text-xs font-extrabold transition ${
            mode === "record"
              ? "bg-orange-500 text-white shadow-sm"
              : "text-[#7C3A12] hover:bg-orange-50"
          }`}
        >
          <Camera className="h-4 w-4" />
          Live Record
        </button>
        <button
          onClick={() => setMode("results")}
          className={`inline-flex items-center gap-2 rounded-full px-5 py-2 text-xs font-extrabold transition ${
            mode === "results"
              ? "bg-orange-500 text-white shadow-sm"
              : "text-[#7C3A12] hover:bg-orange-50"
          }`}
        >
          <BarChart3 className="h-4 w-4" />
          Training Results
        </button>
      </div>

      {mode === "results" ? (
        <TrainingResultsGallery />
      ) : (
      <>
      {/* Main Input + Settings Grid */}
      <section className="grid gap-6 lg:grid-cols-3">
        {mode === "upload" ? (
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragActive(false);
              const dropped = e.dataTransfer.files?.[0];
              if (dropped) handleSelectFile(dropped);
            }}
            onClick={() => inputRef.current?.click()}
            className={`flex cursor-pointer flex-col items-center justify-center rounded-3xl border-2 border-dashed p-8 text-center transition lg:col-span-2 ${
              dragActive
                ? "border-orange-500 bg-orange-100/70"
                : "border-orange-300 bg-white/90 hover:border-orange-400 hover:bg-[#FFF7ED]"
            }`}
          >
            <input
              ref={inputRef}
              type="file"
              accept=".mp4,.mov,.avi,.webm"
              className="hidden"
              onChange={(e) => handleSelectFile(e.target.files?.[0] || null)}
            />
            {previewUrl ? (
              <div className="w-full space-y-3" onClick={(e) => e.stopPropagation()}>
                <video
                  src={previewUrl}
                  controls
                  muted
                  className="mx-auto max-h-64 w-full rounded-2xl border-2 border-orange-200 bg-[#2C1408] object-contain"
                />
                <div className="flex items-center justify-between text-xs font-bold text-[#7C3A12]">
                  <span className="truncate">{file?.name}</span>
                  <button
                    onClick={() => inputRef.current?.click()}
                    className="rounded-full bg-orange-100 px-3 py-1 text-orange-700 hover:bg-orange-200"
                  >
                    Change
                  </button>
                </div>
              </div>
            ) : (
              <>
                <div className="mb-3 flex h-16 w-16 items-center justify-center rounded-2xl bg-gradient-to-br from-yellow-200 to-orange-200 text-orange-600 shadow-sm">
                  <UploadCloud className="h-8 w-8" />
                </div>
                <p className="font-display text-lg font-bold text-[#431407]">Drop a dog video here</p>
                <p className="mt-1 text-xs font-semibold text-[#8C5A3C]">MP4 · MOV · AVI · WEBM</p>
              </>
            )}
          </div>
        ) : (
          <LiveRecorder apiBase={API_BASE} conf={conf} onRecordingComplete={handleRecordingComplete} />
        )}

        {/* Settings Card */}
        <div className="flex flex-col justify-between rounded-3xl border-2 border-orange-200 bg-white/95 p-5 shadow-[0_8px_24px_rgba(120,53,15,0.06)]">
          <div className="space-y-4">
            <div className="flex items-center gap-2 text-sm font-bold text-[#431407]">
              <SlidersHorizontal className="h-4 w-4 text-orange-500" />
              <span className="font-display text-base">Settings</span>
            </div>

            <div>
              <div className="mb-1 flex justify-between text-xs font-bold text-[#7C3A12]">
                <span>Max Length</span>
                <span className="font-mono text-orange-600">{(maxFrames / 15).toFixed(0)}s</span>
              </div>
              <input
                type="range"
                min={75}
                max={450}
                step={75}
                value={maxFrames}
                onChange={(e) => setMaxFrames(Number(e.target.value))}
                className="w-full accent-orange-500"
              />
            </div>

            <div>
              <div className="mb-1 flex justify-between text-xs font-bold text-[#7C3A12]">
                <span>Confidence</span>
                <span className="font-mono text-orange-600">{conf.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.12}
                max={0.6}
                step={0.05}
                value={conf}
                onChange={(e) => setConf(Number(e.target.value))}
                className="w-full accent-orange-500"
              />
            </div>

            <div>
              <div className="mb-1 flex justify-between text-xs font-bold text-[#7C3A12]">
                <span>Min Frames</span>
                <span className="font-mono text-orange-600">{minTrackFrames}</span>
              </div>
              <input
                type="range"
                min={1}
                max={15}
                step={1}
                value={minTrackFrames}
                onChange={(e) => setMinTrackFrames(Number(e.target.value))}
                className="w-full accent-orange-500"
              />
            </div>

            <label className="flex cursor-pointer items-center justify-between rounded-2xl border border-orange-200 bg-[#FFF8F0] px-3.5 py-2.5 text-xs font-bold text-[#431407]">
              <span>AI Summary</span>
              <input
                type="checkbox"
                checked={enableGemini}
                onChange={(e) => setEnableGemini(e.target.checked)}
                className="h-4 w-4 accent-orange-500"
              />
            </label>

            {enableGemini && (
              <div className="space-y-1">
                <label className="flex items-center gap-1.5 text-[11px] font-extrabold text-[#7C3A12]">
                  <KeyRound className="h-3.5 w-3.5 text-orange-500" />
                  <span>Gemini API Key</span>
                </label>
                <div className="relative">
                  <input
                    type={showKey ? "text" : "password"}
                    value={geminiKey}
                    onChange={(e) => handleGeminiKeyChange(e.target.value)}
                    placeholder="Paste your Gemini API key..."
                    autoComplete="off"
                    className="w-full rounded-2xl border border-orange-200 bg-[#FFFBF5] py-2 pl-3 pr-9 text-xs font-semibold text-[#431407] placeholder:text-[#B07D56] focus:border-orange-400 focus:outline-none"
                  />
                  <button
                    type="button"
                    onClick={() => setShowKey((s) => !s)}
                    aria-label={showKey ? "Hide API key" : "Show API key"}
                    className="absolute right-2.5 top-1/2 -translate-y-1/2 text-[#8C5A3C] hover:text-orange-600"
                  >
                    {showKey ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
                  </button>
                </div>
              </div>
            )}

            <label className="flex cursor-pointer items-center justify-between rounded-2xl border border-orange-200 bg-[#FFF8F0] px-3.5 py-2.5 text-xs font-bold text-[#431407]">
              <span className="inline-flex items-center gap-1.5">
                <Volume2 className="h-3.5 w-3.5 text-orange-500" />
                Auto Speak Voice
              </span>
              <input
                type="checkbox"
                checked={autoSpeak}
                onChange={(e) => setAutoSpeak(e.target.checked)}
                className="h-4 w-4 accent-orange-500"
              />
            </label>
          </div>

          {mode === "upload" && (
            <button
              onClick={() => file && runAnalysis(file)}
              disabled={!file || analyzing}
              className="font-display mt-5 inline-flex w-full items-center justify-center gap-2 rounded-full bg-gradient-to-r from-orange-500 via-amber-500 to-yellow-500 px-5 py-3 text-base font-bold text-white shadow-lg shadow-orange-500/25 transition hover:brightness-105 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {analyzing ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  <span>Analyzing...</span>
                </>
              ) : (
                <>
                  <Play className="h-4 w-4 fill-current" />
                  <span>Analyze Dog</span>
                </>
              )}
            </button>
          )}
        </div>
      </section>

      {/* Error Banner */}
      {error && (
        <div className="rounded-2xl border-2 border-orange-400 bg-orange-100 p-4 text-sm font-bold text-[#7C2D12]">
          {error}
        </div>
      )}

      {/* Results Section */}
      {result && (
        <section className="space-y-6">
          <div className="rounded-3xl border-2 border-orange-200 bg-white/95 p-5 shadow-[0_8px_24px_rgba(120,53,15,0.06)]">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div className="font-display flex items-center gap-2 text-lg font-bold text-[#431407]">
                <Film className="h-5 w-5 text-orange-500" />
                <span>
                  {result.num_dogs} Dog{result.num_dogs === 1 ? "" : "s"} Tracked · {result.total_frames_15fps} frames
                </span>
              </div>
            </div>
            {result.full_video_url ? (
              <video
                src={`${API_BASE}${result.full_video_url}`}
                controls
                autoPlay
                loop
                muted
                playsInline
                className="w-full max-h-[520px] rounded-2xl border-2 border-orange-200 bg-[#2C1408] object-contain"
              />
            ) : (
              <p className="text-sm font-bold text-orange-700">{result.message || "No dogs detected."}</p>
            )}
          </div>

          <div className="space-y-6">
            {result.dogs.map((dog) => (
              <DogResultCard key={dog.dog_id} dog={dog} apiBase={API_BASE} />
            ))}
          </div>
        </section>
      )}
      </>
      )}
    </main>
  );
}
