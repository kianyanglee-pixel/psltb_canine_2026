"use client";

import { useState } from "react";
import { Activity, HeartPulse, Smile, MessageSquareQuote, Volume2, VolumeX } from "lucide-react";

export interface DogAnalysis {
  dog_id: number;
  frames_visible: number;
  duration_sec: number;
  frame_span: [number, number];
  live_video_url: string;
  action_pct: Record<string, number>;
  clinical_pct: Record<string, number>;
  emotion_pct: Record<string, number>;
  interpretation: string;
}

export function buildSpeechSummary(dog: DogAnalysis): string {
  // Read ONLY "3. Dog's Inner Voice" when Gemini interpretation is present
  if (dog.interpretation) {
    const match = dog.interpretation.match(/3\.\s*Dog'?s Inner Voice[:\-\s]*([\s\S]*)/i);
    const voiceText = match ? match[1].replace(/\s+/g, " ").trim() : "";
    if (voiceText) {
      return voiceText;
    }
  }

  // Fallback lively first-person inner voice if Gemini is disabled
  const topA = Object.entries(dog.action_pct || {}).sort((a, b) => b[1] - a[1])[0];
  const topC = Object.entries(dog.clinical_pct || {}).sort((a, b) => b[1] - a[1])[0];
  const topE = Object.entries(dog.emotion_pct || {}).sort((a, b) => b[1] - a[1])[0];

  const act = topA ? topA[0].replace(/_/g, " ") : "moving around";
  const emo = topE && topE[1] > 0 ? topE[0].replace(/_/g, " ") : "curious";
  const clin = topC ? topC[0].replace(/_/g, " ") : "normal";

  return `Hey there! Right now I'm ${act} and feeling pretty ${emo}, with my body showing ${clin} posture!`;
}

function pickLivelyEnglishVoice(): SpeechSynthesisVoice | null {
  if (typeof window === "undefined" || !("speechSynthesis" in window)) return null;
  const voices = window.speechSynthesis.getVoices();
  if (!voices || voices.length === 0) return null;

  const preferredNames = [
    "Aria Online (Natural)",
    "Jenny Online (Natural)",
    "Ana Online (Natural)",
    "Google US English",
    "Samantha",
    "Microsoft Zira",
    "Google UK English Female",
  ];
  for (const name of preferredNames) {
    const found = voices.find((v) => v.name.toLowerCase().includes(name.toLowerCase()));
    if (found) return found;
  }
  return (
    voices.find((v) => v.lang.toLowerCase().startsWith("en-us")) ||
    voices.find((v) => v.lang.toLowerCase().startsWith("en")) ||
    null
  );
}

export function speakEnglishText(text: string, onEnd?: () => void) {
  if (typeof window === "undefined" || !("speechSynthesis" in window)) return;
  const clean = text.trim();
  if (!clean) {
    if (onEnd) onEnd();
    return;
  }

  window.speechSynthesis.cancel();
  const utter = new SpeechSynthesisUtterance(clean);
  const voice = pickLivelyEnglishVoice();
  if (voice) utter.voice = voice;
  utter.lang = voice?.lang || "en-US";
  utter.rate = 1.07;
  utter.pitch = 1.2;
  utter.volume = 1.0;
  if (onEnd) {
    utter.onend = onEnd;
    utter.onerror = onEnd;
  }
  window.speechSynthesis.speak(utter);
}

function ProbBars({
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
    .sort((a, b) => b[1] - a[1]);

  return (
    <div className="rounded-2xl border border-orange-200 bg-[#FFF8F0] p-4">
      <div className="mb-2.5 flex items-center gap-2 text-xs font-extrabold uppercase tracking-wider text-[#7C3A12]">
        {icon}
        <span>{title}</span>
      </div>
      {entries.length === 0 ? (
        <p className="text-xs text-[#A16B47]">No signal</p>
      ) : (
        <div className="space-y-2">
          {entries.slice(0, 6).map(([label, val]) => (
            <div key={label} className="space-y-0.5">
              <div className="flex justify-between text-xs font-bold">
                <span className="capitalize text-[#431407]">{label.replace(/_/g, " ")}</span>
                <span className="font-mono text-[#7C3A12]">{val.toFixed(1)}%</span>
              </div>
              <div className="h-2.5 w-full overflow-hidden rounded-full bg-orange-100">
                <div
                  className={`h-full rounded-full ${barClass}`}
                  style={{ width: `${Math.min(100, Math.max(0, val))}%` }}
                />
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export function DogResultCard({ dog, apiBase }: { dog: DogAnalysis; apiBase: string }) {
  const [speaking, setSpeaking] = useState(false);
  const videoSrc = `${apiBase}${dog.live_video_url}`;

  const toggleSpeak = () => {
    if (typeof window === "undefined" || !("speechSynthesis" in window)) return;
    if (speaking) {
      window.speechSynthesis.cancel();
      setSpeaking(false);
      return;
    }
    setSpeaking(true);
    speakEnglishText(buildSpeechSummary(dog), () => setSpeaking(false));
  };

  return (
    <div className="overflow-hidden rounded-3xl border-2 border-orange-200 bg-white/95 shadow-[0_10px_28px_rgba(120,53,15,0.08)]">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-orange-100 bg-[#FFF3E4] px-5 py-3.5">
        <div className="flex items-center gap-3">
          <span className="font-display flex h-9 w-9 items-center justify-center rounded-2xl bg-orange-500 text-sm font-bold text-white shadow-sm">
            #{dog.dog_id}
          </span>
          <div>
            <h3 className="font-display text-lg font-bold text-[#431407]">Dog #{dog.dog_id}</h3>
            <p className="text-xs font-semibold text-[#8C5A3C]">
              {dog.frames_visible} frames · {dog.duration_sec}s
            </p>
          </div>
        </div>

        <button
          onClick={toggleSpeak}
          className={`inline-flex items-center gap-1.5 rounded-full border-2 px-4 py-1.5 text-xs font-extrabold transition ${
            speaking
              ? "border-amber-700 bg-amber-800 text-white"
              : "border-orange-400 bg-orange-500 text-white shadow-sm hover:bg-orange-600"
          }`}
        >
          {speaking ? <VolumeX className="h-3.5 w-3.5" /> : <Volume2 className="h-3.5 w-3.5" />}
          <span>{speaking ? "Stop Voice" : "Play Dog's Voice"}</span>
        </button>
      </div>

      <div className="space-y-5 p-5">
        <div className="overflow-hidden rounded-2xl border-2 border-orange-200 bg-[#2C1408]">
          <video
            src={videoSrc}
            controls
            autoPlay
            loop
            muted
            playsInline
            className="w-full max-h-[540px] object-contain"
          />
        </div>

        <div className="grid gap-4 md:grid-cols-3">
          <ProbBars
            title="Action"
            data={dog.action_pct}
            barClass="bg-gradient-to-r from-orange-400 to-orange-500"
            icon={<Activity className="h-4 w-4 text-orange-500" />}
          />
          <ProbBars
            title="Clinical Pain"
            data={dog.clinical_pct}
            barClass="bg-gradient-to-r from-yellow-400 to-amber-500"
            icon={<HeartPulse className="h-4 w-4 text-amber-500" />}
          />
          <ProbBars
            title="Emotion"
            data={dog.emotion_pct}
            barClass="bg-gradient-to-r from-amber-600 to-[#7C3A12]"
            icon={<Smile className="h-4 w-4 text-[#7C3A12]" />}
          />
        </div>

        {dog.interpretation && (
          <div className="rounded-2xl border-2 border-amber-200 bg-[#FFFBEA] p-4">
            <div className="mb-2 flex items-center gap-2 text-xs font-extrabold uppercase tracking-wider text-[#7C3A12]">
              <MessageSquareQuote className="h-4 w-4 text-orange-500" />
              <span>AI Summary</span>
            </div>
            <div className="whitespace-pre-line text-sm font-medium leading-relaxed text-[#431407]">
              {dog.interpretation}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
