import React, { useEffect, useRef, useState } from 'react';
import {
  AudioLines,
  Download,
  Eye,
  Image as ImageIcon,
  Layers,
  Loader2,
  Mic,
  Sparkles,
  Square,
  Upload,
  Volume2,
} from 'lucide-react';
import { heliosApi } from '../lib/api';

type StudioTab = 'image' | 'audio' | 'vision' | 'embed';

export const Studio: React.FC = () => {
  const [tab, setTab] = useState<StudioTab>('image');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Image Generation (Flux2 / SD)
  const [imgModel, setImgModel] = useState('flux2-klein-4b');
  const [imgPrompt, setImgPrompt] = useState('A sleek obsidian glass supercomputer glowing with cyan light rays, studio photography, 8k');
  const [imgSize, setImgSize] = useState('512x512');
  const [imgSteps, setImgSteps] = useState(4);
  const [gallery, setGallery] = useState<{ src: string; prompt: string; ms: number }[]>([]);

  // Audio (ASR + TTS)
  const [ttsText, setTtsText] = useState('Helios unified inference control plane is online and ready.');
  const [ttsVoice, setTtsVoice] = useState('ryan');
  const [voices, setVoices] = useState<string[]>(['ryan', 'serena', 'vivian', 'aiden']);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [asrText, setAsrText] = useState('');
  const [recording, setRecording] = useState(false);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);

  // Mirage Vision
  const [visionImgUrl, setVisionImgUrl] = useState<string | null>(null);
  const [visionRes, setVisionRes] = useState<Record<string, unknown> | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  // Embed & Rerank
  const [rerankQuery, setRerankQuery] = useState('How does Helios achieve zero-leak model swapping?');
  const [rerankDocs, setRerankDocs] = useState(
    'Helios isolates each GPU LLM inside a child worker process so SIGTERM reclaims 100% of GTT and VRAM.\nFresh sourdough bread needs flour, water, salt, and starter.\nAMD Strix Halo unifies 128 GB of LPDDR5X across 40 RDNA 3.5 CUs and an XDNA2 NPU.'
  );
  const [rerankResults, setRerankResults] = useState<{ index: number; relevance_score: number; text: string }[]>([]);
  const [embedSummary, setEmbedSummary] = useState<string>('');

  useEffect(() => {
    heliosApi
      .getVoices()
      .then((res) => {
        if (Array.isArray(res.voices) && res.voices.length > 0) {
          setVoices(res.voices);
          setTtsVoice(res.voices[0]);
        } else if (Array.isArray(res.data) && res.data.length > 0) {
          const ids = res.data.map((v) => v.id);
          setVoices(ids);
          setTtsVoice(ids[0]);
        }
      })
      .catch(() => {});
  }, []);

  const runImageGen = async () => {
    setBusy(true);
    setError(null);
    const t0 = performance.now();
    try {
      const res = await heliosApi.generateImage({
        model: imgModel,
        prompt: imgPrompt,
        size: imgSize,
        steps: imgSteps,
      });
      const b64 = res.data?.[0]?.b64_json;
      const url = res.data?.[0]?.url;
      const src = b64 ? `data:image/png;base64,${b64}` : url || '';
      if (!src) throw new Error('No image returned from backend');
      setGallery((prev) => [{ src, prompt: imgPrompt, ms: performance.now() - t0 }, ...prev]);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const runTts = async () => {
    setBusy(true);
    setError(null);
    try {
      const blob = await heliosApi.textToSpeech({
        model: 'qwen3-tts',
        input: ttsText,
        voice: ttsVoice,
      });
      if (audioUrl) URL.revokeObjectURL(audioUrl);
      setAudioUrl(URL.createObjectURL(blob));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleAudioUpload = async (file: File | Blob) => {
    setBusy(true);
    setError(null);
    try {
      const res = await heliosApi.transcribeAudio(file, 'qwen3-asr-0.6b');
      setAsrText(res.text || JSON.stringify(res));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const toggleMic = async () => {
    if (recording) {
      recorderRef.current?.stop();
      setRecording(false);
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const rec = new MediaRecorder(stream);
      chunksRef.current = [];
      rec.ondataavailable = (ev) => {
        if (ev.data.size > 0) chunksRef.current.push(ev.data);
      };
      rec.onstop = () => {
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(chunksRef.current, { type: 'audio/webm' });
        handleAudioUpload(blob);
      };
      recorderRef.current = rec;
      rec.start();
      setRecording(true);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Microphone access denied');
    }
  };

  const handleVisionFile = (file: File) => {
    const reader = new FileReader();
    reader.onload = async () => {
      const dataUrl = reader.result as string;
      setVisionImgUrl(dataUrl);
      setBusy(true);
      setError(null);
      try {
        const res = await heliosApi.mirageInfer({
          image_url: dataUrl,
          masks: true,
          ocr: true,
        });
        setVisionRes(res);
        drawMirageBoxes(dataUrl, res);
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
      } finally {
        setBusy(false);
      }
    };
    reader.readAsDataURL(file);
  };

  const drawMirageBoxes = (dataUrl: string, res: Record<string, unknown>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const img = new Image();
    img.onload = () => {
      canvas.width = img.width;
      canvas.height = img.height;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.drawImage(img, 0, 0);
      const dets = (res.detections || res.objects || []) as Array<{
        bbox?: number[];
        box?: number[];
        label?: string;
        score?: number;
      }>;
      ctx.lineWidth = Math.max(2, img.width / 320);
      ctx.font = `600 ${Math.max(13, img.width / 45)}px Inter, sans-serif`;
      dets.forEach((d, idx) => {
        const b = d.bbox || d.box;
        if (!b || b.length < 4) return;
        const [x1, y1, x2, y2] = b;
        const color = idx % 2 === 0 ? '#38bdf8' : '#34d399';
        ctx.strokeStyle = color;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
        const tag = `${d.label || 'obj'} ${d.score ? `${Math.round(d.score * 100)}%` : ''}`;
        ctx.fillStyle = 'rgba(7,9,14,0.82)';
        const tw = ctx.measureText(tag).width + 10;
        ctx.fillRect(x1, Math.max(0, y1 - 22), tw, 22);
        ctx.fillStyle = color;
        ctx.fillText(tag, x1 + 5, Math.max(15, y1 - 6));
      });
    };
    img.src = dataUrl;
  };

  const runEmbedAndRerank = async () => {
    setBusy(true);
    setError(null);
    const docs = rerankDocs
      .split('\n')
      .map((s) => s.trim())
      .filter(Boolean);
    try {
      const [emb, rr] = await Promise.all([
        heliosApi.embeddings('qwen3-embedding-0.6b', [rerankQuery, ...docs]).catch(() => null),
        heliosApi.rerank('qwen3-reranker-0.6b', rerankQuery, docs),
      ]);
      if (emb?.data?.length) {
        setEmbedSummary(`Generated ${emb.data.length} embeddings × ${emb.data[0].embedding.length} dims`);
      }
      setRerankResults(
        (rr.results || [])
          .map((r) => ({
            index: r.index,
            relevance_score: r.relevance_score,
            text: docs[r.index] || r.document?.text || '',
          }))
          .sort((a, b) => b.relevance_score - a.relevance_score)
      );
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="mx-auto max-w-[1440px] px-4 sm:px-6 py-6 space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl sm:text-2xl font-semibold tracking-tight text-white">Multimodal & NPU Studio</h1>
          <p className="mt-1 text-xs sm:text-sm text-slate-400">
            Exercise always-on NPU sidecars (Flux2, Qwen3-ASR, Qwen3-TTS, Embeddings, Reranker) and GPU Mirage Vision.
          </p>
        </div>

        <div className="inline-flex rounded-xl border border-white/[0.08] bg-white/[0.03] p-1 text-xs">
          {(
            [
              ['image', 'Image Gen', ImageIcon],
              ['audio', 'Audio ASR/TTS', AudioLines],
              ['vision', 'Mirage Vision', Eye],
              ['embed', 'Embed & Rerank', Layers],
            ] as const
          ).map(([id, label, Icon]) => (
            <button
              key={id}
              onClick={() => {
                setTab(id);
                setError(null);
              }}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 transition ${
                tab === id ? 'bg-sky-500/20 text-sky-200 font-medium' : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
              {label}
            </button>
          ))}
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/35 bg-rose-500/10 px-4 py-2.5 text-xs text-rose-200">
          {error}
        </div>
      )}

      {/* IMAGE GEN */}
      {tab === 'image' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          <div className="lg:col-span-4 rounded-2xl border border-white/[0.08] bg-[#0c1019]/90 p-5 space-y-4 text-xs">
            <label className="block space-y-1">
              <span className="text-slate-400">Model</span>
              <input
                value={imgModel}
                onChange={(e) => setImgModel(e.target.value)}
                className="w-full rounded-xl border border-white/[0.1] bg-black/35 px-3 py-2 font-mono text-slate-100"
              />
            </label>
            <label className="block space-y-1">
              <span className="text-slate-400">Prompt</span>
              <textarea
                rows={4}
                value={imgPrompt}
                onChange={(e) => setImgPrompt(e.target.value)}
                className="w-full rounded-xl border border-white/[0.1] bg-black/35 p-3 text-slate-100 outline-none focus:border-sky-400/50"
              />
            </label>
            <div className="grid grid-cols-2 gap-3">
              <label className="space-y-1">
                <span className="text-slate-400">Resolution</span>
                <select
                  value={imgSize}
                  onChange={(e) => setImgSize(e.target.value)}
                  className="w-full rounded-xl border border-white/[0.1] bg-[#0a0e17] px-2.5 py-2 text-slate-100"
                >
                  <option value="256x256">256 × 256</option>
                  <option value="512x512">512 × 512</option>
                  <option value="768x768">768 × 768</option>
                  <option value="1024x1024">1024 × 1024</option>
                </select>
              </label>
              <label className="space-y-1">
                <span className="text-slate-400">Steps</span>
                <input
                  type="number"
                  min={1}
                  max={50}
                  value={imgSteps}
                  onChange={(e) => setImgSteps(Number(e.target.value))}
                  className="w-full rounded-xl border border-white/[0.1] bg-black/35 px-2.5 py-2 font-mono text-slate-100"
                />
              </label>
            </div>
            <button
              onClick={runImageGen}
              disabled={busy}
              className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-sky-500 px-4 py-2.5 text-xs font-semibold text-slate-950 hover:bg-sky-400 disabled:opacity-50"
            >
              {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
              Generate Image
            </button>
          </div>

          <div className="lg:col-span-8 rounded-2xl border border-white/[0.08] bg-[#0c1019]/90 p-5">
            {gallery.length === 0 ? (
              <div className="flex h-80 flex-col items-center justify-center text-slate-500 text-xs gap-2">
                <ImageIcon className="h-8 w-8 opacity-40" />
                Generated images appear here with latency & download links.
              </div>
            ) : (
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                {gallery.map((g, i) => (
                  <div key={i} className="rounded-xl border border-white/[0.08] bg-black/30 overflow-hidden">
                    <img src={g.src} alt={g.prompt} className="w-full aspect-square object-contain bg-black" />
                    <div className="p-3 flex items-center justify-between gap-2 text-[11px]">
                      <span className="truncate text-slate-300">{g.prompt}</span>
                      <div className="flex items-center gap-2 shrink-0">
                        <span className="font-mono text-sky-400">{(g.ms / 1000).toFixed(1)}s</span>
                        <a
                          href={g.src}
                          download={`helios-img-${i}.png`}
                          className="rounded p-1 bg-white/[0.06] text-slate-200 hover:bg-sky-500/20"
                        >
                          <Download className="h-3.5 w-3.5" />
                        </a>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}

      {/* AUDIO ASR / TTS */}
      {tab === 'audio' && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5 text-xs">
          {/* TTS */}
          <div className="rounded-2xl border border-white/[0.08] bg-[#0c1019]/90 p-5 space-y-4">
            <div className="flex items-center gap-2 text-sm font-semibold text-white">
              <Volume2 className="h-4 w-4 text-sky-400" /> Text-to-Speech (Qwen3-TTS)
            </div>
            <label className="block space-y-1">
              <span className="text-slate-400">Voice</span>
              <select
                value={ttsVoice}
                onChange={(e) => setTtsVoice(e.target.value)}
                className="w-full rounded-xl border border-white/[0.1] bg-[#0a0e17] px-3 py-2 text-slate-100"
              >
                {voices.map((v) => (
                  <option key={v} value={v}>
                    {v}
                  </option>
                ))}
              </select>
            </label>
            <textarea
              rows={4}
              value={ttsText}
              onChange={(e) => setTtsText(e.target.value)}
              className="w-full rounded-xl border border-white/[0.1] bg-black/35 p-3 text-slate-100 outline-none focus:border-sky-400/50"
            />
            <button
              onClick={runTts}
              disabled={busy}
              className="inline-flex items-center gap-2 rounded-xl bg-sky-500 px-4 py-2 font-semibold text-slate-950 hover:bg-sky-400 disabled:opacity-50"
            >
              {busy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Volume2 className="h-3.5 w-3.5" />}
              Synthesize Speech
            </button>
            {audioUrl && (
              <div className="pt-2">
                <audio controls src={audioUrl} className="w-full" />
              </div>
            )}
          </div>

          {/* ASR */}
          <div className="rounded-2xl border border-white/[0.08] bg-[#0c1019]/90 p-5 space-y-4">
            <div className="flex items-center gap-2 text-sm font-semibold text-white">
              <Mic className="h-4 w-4 text-emerald-400" /> Speech-to-Text (Qwen3-ASR)
            </div>
            <div className="flex flex-wrap gap-3">
              <button
                onClick={toggleMic}
                className={`inline-flex items-center gap-2 rounded-xl px-4 py-2 font-semibold transition ${
                  recording
                    ? 'bg-rose-500 text-white animate-pulse'
                    : 'bg-emerald-500/20 border border-emerald-400/35 text-emerald-200 hover:bg-emerald-500/30'
                }`}
              >
                {recording ? <Square className="h-3.5 w-3.5 fill-current" /> : <Mic className="h-3.5 w-3.5" />}
                {recording ? 'Stop & Transcribe' : 'Record Microphone'}
              </button>
              <label className="inline-flex items-center gap-2 rounded-xl border border-white/[0.1] bg-white/[0.04] px-4 py-2 text-slate-200 cursor-pointer hover:bg-white/[0.08]">
                <Upload className="h-3.5 w-3.5" />
                Upload WAV/MP3
                <input
                  type="file"
                  accept="audio/*"
                  className="hidden"
                  onChange={(e) => e.target.files?.[0] && handleAudioUpload(e.target.files[0])}
                />
              </label>
            </div>
            <div className="min-h-[160px] rounded-xl border border-white/[0.08] bg-black/35 p-3.5 font-mono text-slate-200 whitespace-pre-wrap">
              {asrText || '// Transcription output appears here.'}
            </div>
          </div>
        </div>
      )}

      {/* MIRAGE VISION */}
      {tab === 'vision' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 text-xs">
          <div className="lg:col-span-7 rounded-2xl border border-white/[0.08] bg-[#0c1019]/90 p-5 space-y-4">
            <div className="flex items-center justify-between">
              <span className="text-sm font-semibold text-white">Cactus Mirage 51M Overlay</span>
              <label className="inline-flex items-center gap-1.5 rounded-xl bg-sky-500 px-3.5 py-1.5 font-semibold text-slate-950 cursor-pointer hover:bg-sky-400">
                <Upload className="h-3.5 w-3.5" /> Select Image
                <input
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={(e) => e.target.files?.[0] && handleVisionFile(e.target.files[0])}
                />
              </label>
            </div>
            <div className="flex min-h-[340px] items-center justify-center rounded-xl border border-white/[0.08] bg-black/40 overflow-hidden p-2">
              {visionImgUrl ? (
                <canvas ref={canvasRef} className="max-h-[460px] max-w-full rounded-lg" />
              ) : (
                <span className="text-slate-500">Upload an image to run GPU bounding-box detection, masks, and OCR.</span>
              )}
            </div>
          </div>
          <div className="lg:col-span-5 rounded-2xl border border-white/[0.08] bg-[#0c1019]/90 p-5 space-y-3">
            <div className="text-sm font-semibold text-white">Detection JSON</div>
            <pre className="h-[380px] overflow-auto rounded-xl border border-white/[0.08] bg-black/40 p-3 font-mono text-[11px] text-sky-200">
              {visionRes ? JSON.stringify(visionRes, null, 2) : '// Detections, OCR lines, and timings appear here.'}
            </pre>
          </div>
        </div>
      )}

      {/* EMBED & RERANK */}
      {tab === 'embed' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 text-xs">
          <div className="lg:col-span-5 rounded-2xl border border-white/[0.08] bg-[#0c1019]/90 p-5 space-y-4">
            <label className="block space-y-1">
              <span className="text-slate-400">Query</span>
              <input
                value={rerankQuery}
                onChange={(e) => setRerankQuery(e.target.value)}
                className="w-full rounded-xl border border-white/[0.1] bg-black/35 px-3 py-2 text-slate-100"
              />
            </label>
            <label className="block space-y-1">
              <span className="text-slate-400">Candidate Documents (one per line)</span>
              <textarea
                rows={6}
                value={rerankDocs}
                onChange={(e) => setRerankDocs(e.target.value)}
                className="w-full rounded-xl border border-white/[0.1] bg-black/35 p-3 text-slate-100"
              />
            </label>
            <button
              onClick={runEmbedAndRerank}
              disabled={busy}
              className="inline-flex items-center gap-2 rounded-xl bg-sky-500 px-4 py-2 font-semibold text-slate-950 hover:bg-sky-400 disabled:opacity-50"
            >
              {busy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Layers className="h-3.5 w-3.5" />}
              Run NPU Embed + Rerank
            </button>
            {embedSummary && <div className="font-mono text-emerald-300">{embedSummary}</div>}
          </div>

          <div className="lg:col-span-7 rounded-2xl border border-white/[0.08] bg-[#0c1019]/90 p-5 space-y-3">
            <div className="text-sm font-semibold text-white">Reranked Relevance Scores</div>
            {rerankResults.length === 0 ? (
              <div className="py-16 text-center text-slate-500">Click Run to score documents on the NPU reranker.</div>
            ) : (
              <div className="space-y-3">
                {rerankResults.map((r, idx) => {
                  const pct = Math.max(0, Math.min(100, r.relevance_score * 100));
                  return (
                    <div key={idx} className="rounded-xl border border-white/[0.08] bg-black/30 p-3.5 space-y-2">
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-mono text-[11px] text-slate-400">Rank #{idx + 1} (doc {r.index})</span>
                        <span className="font-mono font-semibold text-sky-300 tabular-nums">
                          {r.relevance_score.toFixed(4)}
                        </span>
                      </div>
                      <div className="h-1.5 w-full overflow-hidden rounded-full bg-white/[0.08]">
                        <div className="h-full rounded-full bg-gradient-to-r from-sky-400 to-emerald-400" style={{ width: `${pct}%` }} />
                      </div>
                      <p className="text-slate-200">{r.text}</p>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
