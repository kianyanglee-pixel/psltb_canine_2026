"use client";

import { useState, useRef, useEffect, useCallback } from "react";
import { Video, Square, Camera, Activity, HeartPulse, Smile } from "lucide-react";

interface LiveDog {
  dog_id: number;
  box_norm: [number, number, number, number];
  kpts_24: [number, number, number][];
  face_46: [number, number, number][];
  action_pct: Record<string, number>;
  clinical_pct: Record<string, number>;
  emotion_pct: Record<string, number>;
}

interface LiveResponse {
  dogs: LiveDog[];
  skeleton_edges: [number, number][];
}

function MiniLiveBars({
  title,
  data,
  barClass,
  icon,
}: {
  title: string;
  data: Record<string, number>;
  barClass: string;
  icon: React.ReactNode;
}) {
  const entries = Object.entries(data || {})
    .filter(([, v]) => v > 0)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 4);

  return (
    <div className="rounded-2xl border border-orange-200 bg-[#FFF8F0] p-3">
      <div className="mb-2 flex items-center gap-1.5 text-[11px] font-extrabold uppercase tracking-wider text-[#7C3A12]">
        {icon}
        <span>{title}</span>
      </div>
      {entries.length === 0 ? (
        <p className="text-[11px] font-semibold text-[#A16B47]">Waiting...</p>
      ) : (
        <div className="space-y-1.5">
          {entries.map(([k, v]) => (
            <div key={k}>
              <div className="flex justify-between text-[11px] font-bold">
                <span className="capitalize text-[#431407]">{k.replace(/_/g, " ")}</span>
                <span className="font-mono text-[#7C3A12]">{v.toFixed(0)}%</span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-orange-100">
                <div className={`h-full rounded-full ${barClass}`} style={{ width: `${Math.min(100, v)}%` }} />
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export function LiveRecorder({
  apiBase,
  conf,
  onRecordingComplete,
}: {
  apiBase: string;
  conf: number;
  onRecordingComplete: (recordedFile: File) => void;
}) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const timerRef = useRef<number | null>(null);
  const busyRef = useRef(false);
  const sessionIdRef = useRef(`live_${Date.now()}`);

  const [cameraReady, setCameraReady] = useState(false);
  const [recording, setRecording] = useState(false);
  const [camError, setCamError] = useState<string | null>(null);
  const [liveData, setLiveData] = useState<LiveResponse | null>(null);

  const stopCamera = useCallback(() => {
    if (timerRef.current) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (recorderRef.current && recorderRef.current.state !== "inactive") {
      recorderRef.current.stop();
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    setCameraReady(false);
    setRecording(false);
  }, []);

  useEffect(() => {
    return () => stopCamera();
  }, [stopCamera]);

  const drawOverlay = useCallback((resp: LiveResponse) => {
    const canvas = canvasRef.current;
    const video = videoRef.current;
    if (!canvas || !video) return;
    const w = video.clientWidth || 640;
    const h = video.clientHeight || 360;
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, w, h);

    const colors = ["#fb923c", "#facc15", "#f97316"];
    resp.dogs.forEach((dog, idx) => {
      const col = colors[idx % colors.length];
      const [x1, y1, x2, y2] = dog.box_norm;
      ctx.strokeStyle = col;
      ctx.lineWidth = 2.5;
      ctx.strokeRect(x1 * w, y1 * h, (x2 - x1) * w, (y2 - y1) * h);

      ctx.strokeStyle = "#fde047";
      ctx.lineWidth = 2;
      for (const [a, b] of resp.skeleton_edges || []) {
        const pa = dog.kpts_24[a];
        const pb = dog.kpts_24[b];
        if (pa && pb && pa[2] > 0.25 && pb[2] > 0.25) {
          ctx.beginPath();
          ctx.moveTo(pa[0] * w, pa[1] * h);
          ctx.lineTo(pb[0] * w, pb[1] * h);
          ctx.stroke();
        }
      }
      ctx.fillStyle = "#f97316";
      for (const [kx, ky, kc] of dog.kpts_24) {
        if (kc > 0.25) {
          ctx.beginPath();
          ctx.arc(kx * w, ky * h, 3.2, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      for (const [lx, ly, lc] of dog.face_46 || []) {
        if (lc > 0.15) {
          ctx.fillStyle = "#431407";
          ctx.beginPath();
          ctx.arc(lx * w, ly * h, 3, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillStyle = "#fef08a";
          ctx.beginPath();
          ctx.arc(lx * w, ly * h, 2, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      const topA = Object.entries(dog.action_pct)[0];
      const topC = Object.entries(dog.clinical_pct)[0];
      const topE = Object.entries(dog.emotion_pct)[0];
      const tag = `Dog #${dog.dog_id}: ${topA ? `${topA[0]} ${topA[1].toFixed(0)}%` : ""} | ${
        topC ? `${topC[0]} ${topC[1].toFixed(0)}%` : ""
      } | ${topE ? `${topE[0]} ${topE[1].toFixed(0)}%` : ""}`;
      ctx.fillStyle = "rgba(67,20,7,0.85)";
      ctx.fillRect(x1 * w, Math.max(0, y1 * h - 22), Math.min(w - x1 * w, 310), 20);
      ctx.fillStyle = "#fef08a";
      ctx.font = "bold 11px sans-serif";
      ctx.fillText(tag, x1 * w + 5, Math.max(14, y1 * h - 8));
    });
  }, []);

  const sendLiveSnapshot = useCallback(async () => {
    if (busyRef.current || !videoRef.current || videoRef.current.readyState < 2) return;
    busyRef.current = true;
    try {
      if (!captureCanvasRef.current) {
        captureCanvasRef.current = document.createElement("canvas");
      }
      const cap = captureCanvasRef.current;
      const vw = videoRef.current.videoWidth || 640;
      const vh = videoRef.current.videoHeight || 360;
      const scale = Math.min(1, 512 / Math.max(vw, vh));
      cap.width = Math.round(vw * scale);
      cap.height = Math.round(vh * scale);
      const cctx = cap.getContext("2d");
      if (!cctx) return;
      cctx.drawImage(videoRef.current, 0, 0, cap.width, cap.height);

      const blob: Blob | null = await new Promise((resolve) => cap.toBlob(resolve, "image/jpeg", 0.78));
      if (!blob) return;

      const form = new FormData();
      form.append("file", blob, "frame.jpg");
      form.append("session_id", sessionIdRef.current);
      form.append("conf", String(conf));

      const res = await fetch(`${apiBase}/api/live-frame`, { method: "POST", body: form });
      if (res.ok) {
        const data: LiveResponse = await res.json();
        setLiveData(data);
        drawOverlay(data);
      }
    } catch {
      // Ignore transient frame drop during live preview
    } finally {
      busyRef.current = false;
    }
  }, [apiBase, conf, drawOverlay]);

  const startCamera = async () => {
    setCamError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 960 }, height: { ideal: 540 } },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setCameraReady(true);
      sessionIdRef.current = `live_${Date.now()}`;
      timerRef.current = window.setInterval(() => {
        void sendLiveSnapshot();
      }, 650);
    } catch (err: unknown) {
      setCamError(err instanceof Error ? err.message : "Allow camera permissions to record.");
    }
  };

  const startRecording = () => {
    if (!streamRef.current) return;
    chunksRef.current = [];
    const mime = MediaRecorder.isTypeSupported("video/webm;codecs=vp9") ? "video/webm;codecs=vp9" : "video/webm";
    const mr = new MediaRecorder(streamRef.current, { mimeType: mime });
    mr.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) chunksRef.current.push(e.data);
    };
    mr.onstop = () => {
      const blob = new Blob(chunksRef.current, { type: "video/webm" });
      if (blob.size > 0) {
        const recorded = new File([blob], `live_dog_${Date.now()}.webm`, { type: "video/webm" });
        onRecordingComplete(recorded);
      }
    };
    recorderRef.current = mr;
    mr.start(250);
    setRecording(true);
  };

  const stopAndAnalyze = () => {
    if (recorderRef.current && recorderRef.current.state !== "inactive") {
      recorderRef.current.stop();
    }
    setRecording(false);
  };

  const primaryDog = liveData?.dogs?.[0];

  return (
    <div className="space-y-4 rounded-3xl border-2 border-orange-200 bg-white/95 p-5 shadow-[0_8px_24px_rgba(120,53,15,0.06)] lg:col-span-2">
      <div className="relative overflow-hidden rounded-2xl border-2 border-orange-200 bg-[#2C1408] aspect-video">
        <video ref={videoRef} playsInline muted className="h-full w-full object-contain" />
        <canvas ref={canvasRef} className="pointer-events-none absolute inset-0 h-full w-full" />
        {!cameraReady && (
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 bg-[#FFF5E8]/95 p-4 text-center">
            <div className="flex h-14 w-14 items-center justify-center rounded-2xl bg-orange-100 text-orange-500">
              <Camera className="h-7 w-7" />
            </div>
            <p className="font-display text-base font-bold text-[#431407]">Live Camera</p>
            <p className="max-w-xs text-xs font-semibold text-[#8C5A3C]">
              Real-time keypoints &amp; labels while recording.
            </p>
            <button
              onClick={startCamera}
              className="inline-flex items-center gap-2 rounded-full bg-orange-500 px-5 py-2 text-xs font-extrabold text-white shadow-md transition hover:bg-orange-600"
            >
              <Camera className="h-4 w-4" />
              Open Camera
            </button>
          </div>
        )}
        {recording && (
          <div className="absolute left-3 top-3 inline-flex items-center gap-2 rounded-full bg-orange-600 px-3 py-1 text-xs font-extrabold text-white shadow">
            <span className="h-2 w-2 animate-pulse rounded-full bg-yellow-300" />
            REC
          </div>
        )}
      </div>

      {camError && <p className="text-xs font-bold text-orange-700">{camError}</p>}

      {cameraReady && (
        <div className="flex flex-wrap items-center gap-2.5">
          {!recording ? (
            <button
              onClick={startRecording}
              className="inline-flex items-center gap-2 rounded-full bg-orange-500 px-4 py-2 text-xs font-extrabold text-white shadow hover:bg-orange-600"
            >
              <Video className="h-4 w-4" />
              Record
            </button>
          ) : (
            <button
              onClick={stopAndAnalyze}
              className="inline-flex items-center gap-2 rounded-full bg-[#5C2D0C] px-4 py-2 text-xs font-extrabold text-yellow-200 shadow hover:bg-[#431407]"
            >
              <Square className="h-3.5 w-3.5 fill-current" />
              Stop &amp; Analyze
            </button>
          )}
          <button
            onClick={stopCamera}
            className="rounded-full border border-orange-200 bg-orange-50 px-3.5 py-2 text-xs font-bold text-[#7C3A12] hover:bg-orange-100"
          >
            Close
          </button>
          <span className="text-xs font-semibold text-[#8C5A3C]">
            {liveData?.dogs?.length ? `Tracking ${liveData.dogs.length} dog(s)` : "Aim at a dog"}
          </span>
        </div>
      )}

      {cameraReady && (
        <div className="grid gap-3 sm:grid-cols-3">
          <MiniLiveBars
            title="Action"
            data={primaryDog?.action_pct || {}}
            barClass="bg-orange-500"
            icon={<Activity className="h-3.5 w-3.5 text-orange-500" />}
          />
          <MiniLiveBars
            title="Clinical"
            data={primaryDog?.clinical_pct || {}}
            barClass="bg-amber-500"
            icon={<HeartPulse className="h-3.5 w-3.5 text-amber-500" />}
          />
          <MiniLiveBars
            title="Emotion"
            data={primaryDog?.emotion_pct || {}}
            barClass="bg-[#7C3A12]"
            icon={<Smile className="h-3.5 w-3.5 text-[#7C3A12]" />}
          />
        </div>
      )}
    </div>
  );
}
