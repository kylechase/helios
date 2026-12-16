import React, { useEffect, useMemo, useRef, useState } from 'react';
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
import type { ManagedModel } from '../types/helios';

type StudioTab = 'image' | 'audio' | 'vision' | 'embed';

interface StudioProps {
  models: ManagedModel[];
}

function cosineSim(a: number[], b: number[]): number {
  let dot = 0;
  let na = 0;
  let nb = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom > 0 ? dot / denom : 0;
}

export const Studio: React.FC<StudioProps> = ({ models }) => {
  const imageModels = useMemo(
    () => models.filter((m) => m.capabilities.image_gen && m.runner !== 'proxy'),
    [models]
  );
  const asrModels = useMemo(
    () => models.filter((m) => m.capabilities.audio && !m.id.includes('tts')),
    [models]
  );
  const hasTts = useMemo(() => models.some((m) => m.id.includes('tts')), [models]);
  const hasReranker = useMemo(() => models.some((m) => m.id.includes('rerank')), [models]);
  const hasMirage = useMemo(() => models.some((m) => m.id.includes('mirage')), [models]);
  const embedModel = useMemo(
    () => models.find((m) => m.capabilities.embed && m.id.includes('embed'))?.id || 'qwen3-embedding-0.6b',
    [models]
  );

  const [tab, setTab] = useState<StudioTab>('image');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Image Generation (defaults to 4 steps for distilled Flux2-klein-4B)
  const [imgModel, setImgModel] = useState('');
  const [imgPrompt, setImgPrompt] = useState(
    'Brushed aluminum espresso machine on a walnut counter, morning window light, 50mm lens'
  );
  const [imgSize, setImgSize] = useState('512x512');
  const [imgSteps, setImgSteps] = useState(4);
  const [gallery, setGallery] = useState<{ src: string; prompt: string; model: string; ms: number }[]>([]);

  // Audio (ASR + TTS)
  const [asrModel, setAsrModel] = useState('');
  const [ttsText, setTtsText] = useState('Helios local speech synthesis on the XDNA2 NPU is online.');
  const [ttsVoice, setTtsVoice] = useState('default');
  const [voices, setVoices] = useState<string[]>(['default']);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [asrText, setAsrText] = useState('');
  const [recording, setRecording] = useState(false);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);

  // Mirage Vision
  const [visionImgUrl, setVisionImgUrl] = useState<string | null>(null);
  const [visionRes, setVisionRes] = useState<Record<string, unknown> | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  // Embed & Rank
  const [rerankQuery, setRerankQuery] = useState('How does Helios reclaim GPU memory when swapping models?');
  const [rerankDocs, setRerankDocs] = useState(
    'Helios isolates each GPU LLM inside a child worker process so SIGTERM reclaims 100% of GTT and VRAM.\nFresh sourdough bread needs flour, water, salt, and starter.\nAMD Strix Halo unifies 128 GB of LPDDR5X across 40 RDNA 3.5 CUs and an XDNA2 NPU.'
  );
  const [rankedResults, setRankedResults] = useState<
    { index: number; score: number; mode: 'reranker' | 'cosine'; text: string }[]
  >([]);
  const [embedSummary, setEmbedSummary] = useState<string>('');

  useEffect(() => {
    if (!imgModel && imageModels.length > 0) {
      const first = imageModels[0].id;
      setImgModel(first);
      setImgSteps(first.includes('flux2') ? 4 : 8);
    }
  }, [imageModels, imgModel]);

  useEffect(() => {
    if (!asrModel && asrModels.length > 0) setAsrModel(asrModels[0].id);
  }, [asrModels, asrModel]);

  useEffect(() => {
    if (!hasTts) return;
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
  }, [hasTts]);

  const runImageGen = async () => {
    const model = imgModel || imageModels[0]?.id || 'flux2-klein-4b';
    setBusy(true);
    setError(null);
    const t0 = performance.now();
    try {
      const res = await heliosApi.generateImage({
        model,
        prompt: imgPrompt,
        size: imgSize,
        steps: imgSteps,
      });
      const ms = performance.now() - t0;
      const item = res.data?.[0];
      if (!item) throw new Error('No image returned from backend');
      const src = item.b64_json ? `data:image/png;base64,${item.b64_json}` : item.url || '';
      setGallery((prev) => [{ src, prompt: imgPrompt, model, ms }, ...prev]);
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
        response_format: 'wav',
      });
      if (audioUrl) URL.revokeObjectURL(audioUrl);
      setAudioUrl(URL.createObjectURL(blob));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleAudioUpload = async (file: File) => {
    const model = asrModel || asrModels[0]?.id || 'qwen3-asr-0.6b';
    setBusy(true);
    setError(null);
    try {
      const res = await heliosApi.transcribeAudio(file, model);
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
      const model = asrModel || asrModels[0]?.id || 'qwen3-asr-0.6b';
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mr = new MediaRecorder(stream);
      chunksRef.current = [];
      mr.ondataavailable = (ev) => {
        if (ev.data.size > 0) chunksRef.current.push(ev.data);
      };
      mr.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(chunksRef.current, { type: 'audio/webm' });
        setBusy(true);
        setError(null);
        try {
          const res = await heliosApi.transcribeAudio(blob, model);
          setAsrText(res.text || JSON.stringify(res));
        } catch (e) {
          setError(e instanceof Error ? e.message : String(e));
        } finally {
          setBusy(false);
        }
      };
      mr.start();
      recorderRef.current = mr;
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
          frame_base64: dataUrl,
          include_masks: true,
          include_ocr: true,
          include_scene: true,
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
      const visionObj = (res.vision || {}) as Record<string, unknown>;
      const dets = (visionObj.objects || res.detections || res.objects || []) as Array<{
        bbox?: number[];
        box?: number[];
        name?: string;
        label?: string;
        score?: number;
      }>;
      const isNorm1000 = Boolean(visionObj.objects);
      const scaleBox = (b: number[]) =>
        isNorm1000
          ? [
              (b[0] / 1000) * img.width,
              (b[1] / 1000) * img.height,
              (b[2] / 1000) * img.width,
              (b[3] / 1000) * img.height,
            ]
          : b;
      ctx.lineWidth = Math.max(2, img.width / 320);
      ctx.font = `600 ${Math.max(13, img.width / 45)}px system-ui, sans-serif`;
      dets.forEach((d, idx) => {
        const rawB = d.bbox || d.box;
        if (!rawB || rawB.length < 4) return;
        const [x1, y1, x2, y2] = scaleBox(rawB);
        const color = idx % 2 === 0 ? '#e5a00d' : '#22c55e';
        ctx.strokeStyle = color;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
        const tag = `${d.name || d.label || 'obj'} ${d.score ? `${Math.round(d.score * 100)}%` : ''}`;
        ctx.fillStyle = 'rgba(9,9,11,0.84)';
        const tw = ctx.measureText(tag).width + 10;
        ctx.fillRect(x1, Math.max(0, y1 - 22), tw, 22);
        ctx.fillStyle = color;
        ctx.fillText(tag, x1 + 5, Math.max(15, y1 - 6));
      });
      const texts = (visionObj.text || []) as Array<{ bbox?: number[]; text?: string }>;
      texts.forEach((t) => {
        if (!t.bbox || t.bbox.length < 4) return;
        const [x1, y1, x2, y2] = scaleBox(t.bbox);
        ctx.strokeStyle = '#f5b942';
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      });
    };
    img.src = dataUrl;
  };

  const runEmbedAndScore = async () => {
    setBusy(true);
    setError(null);
    const docs = rerankDocs
      .split('\n')
      .map((s) => s.trim())
      .filter(Boolean);
    const t0 = performance.now();
    try {
      const emb = await heliosApi.embeddings(embedModel, [rerankQuery, ...docs]);
      const ms = performance.now() - t0;
      const dims = emb.data?.[0]?.embedding?.length || 0;
      setEmbedSummary(`Embedded ${emb.data.length} texts × ${dims}d on ${embedModel} in ${ms.toFixed(0)} ms`);

      if (hasReranker) {
        try {
          const rr = await heliosApi.rerank('qwen3-reranker-0.6b', rerankQuery, docs);
          setRankedResults(
            (rr.results || [])
              .map((r) => ({
                index: r.index,
                score: r.relevance_score,
                mode: 'reranker' as const,
                text: docs[r.index] || '',
              }))
              .sort((a, b) => b.score - a.score)
          );
          return;
        } catch {
          // Fall back to cosine similarity
        }
      }

      const qVec = emb.data?.[0]?.embedding || [];
      const scored = docs
        .map((text, idx) => ({
          index: idx,
          score: cosineSim(qVec, emb.data?.[idx + 1]?.embedding || []),
          mode: 'cosine' as const,
          text,
        }))
        .sort((a, b) => b.score - a.score);
      setRankedResults(scored);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="mx-auto max-w-[1320px] px-4 sm:px-6 py-6 space-y-5">
      {/* Header & Tabs */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-[20px] font-semibold tracking-tight">Studio</h1>
          <p className="mt-0.5 text-[13px]" style={{ color: 'var(--ink-secondary)' }}>
            XDNA2 NPU image generation, speech, embeddings, reranking, and GPU Mirage Vision
          </p>
        </div>

        <div
          className="inline-flex flex-wrap rounded-md border p-0.5"
          style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-subtle)' }}
        >
          {(
            [
              ['image', 'Images', ImageIcon],
              ['audio', 'Audio', AudioLines],
              ['vision', 'Mirage Vision', Eye],
              ['embed', 'Embed & Rank', Layers],
            ] as const
          ).map(([id, label, Icon]) => {
            const active = tab === id;
            return (
              <button
                key={id}
                onClick={() => {
                  setTab(id);
                  setError(null);
                }}
                className="inline-flex items-center gap-1.5 rounded-[4px] px-3 py-1.5 text-[13px] font-medium transition-colors cursor-pointer"
                style={{
                  backgroundColor: active ? 'var(--bg-elevated)' : 'transparent',
                  color: active ? 'var(--ink)' : 'var(--ink-secondary)',
                }}
              >
                <Icon className="h-3.5 w-3.5" style={{ color: active ? 'var(--accent-text)' : undefined }} />
                {label}
              </button>
            );
          })}
        </div>
      </div>

      {error && (
        <div
          role="alert"
          className="rounded-[10px] border px-4 py-2.5 text-[13px]"
          style={{
            backgroundColor: 'var(--status-err-soft)',
            borderColor: 'var(--status-err-border)',
            color: 'var(--status-err-text)',
          }}
        >
          {error}
        </div>
      )}

      {/* IMAGE GEN */}
      {tab === 'image' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          <div className="lg:col-span-4 h-panel p-4 space-y-4">
            <label className="block space-y-1.5">
              <span className="text-[12px] font-medium" style={{ color: 'var(--ink-secondary)' }}>
                Model
              </span>
              <select
                value={imgModel}
                onChange={(e) => {
                  const v = e.target.value;
                  setImgModel(v);
                  setImgSteps(v.includes('flux2') ? 4 : 8);
                }}
                className="h-input w-full px-3 py-2"
              >
                {imageModels.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.display_name || m.id}
                  </option>
                ))}
                {imageModels.length === 0 && <option value="flux2-klein-4b">flux2-klein-4b</option>}
              </select>
            </label>

            <label className="block space-y-1.5">
              <span className="text-[12px] font-medium" style={{ color: 'var(--ink-secondary)' }}>
                Prompt
              </span>
              <textarea
                rows={4}
                value={imgPrompt}
                onChange={(e) => setImgPrompt(e.target.value)}
                className="h-input w-full p-2.5 resize-y"
              />
            </label>

            <div className="grid grid-cols-2 gap-3">
              <label className="space-y-1.5">
                <span className="text-[12px] font-medium" style={{ color: 'var(--ink-secondary)' }}>
                  Resolution
                </span>
                <select
                  value={imgSize}
                  onChange={(e) => setImgSize(e.target.value)}
                  className="h-input w-full px-2.5 py-2"
                >
                  <option value="256x256">256 × 256</option>
                  <option value="512x512">512 × 512</option>
                  <option value="768x768">768 × 768</option>
                  <option value="1024x1024">1024 × 1024</option>
                </select>
              </label>
              <label className="space-y-1.5">
                <span className="text-[12px] font-medium" style={{ color: 'var(--ink-secondary)' }}>
                  Steps
                </span>
                <input
                  type="number"
                  min={1}
                  max={50}
                  value={imgSteps}
                  onChange={(e) => setImgSteps(Number(e.target.value))}
                  className="h-input w-full px-2.5 py-2 font-mono tabular-nums"
                />
              </label>
            </div>

            <button
              onClick={runImageGen}
              disabled={busy}
              className="h-btn h-btn-primary w-full py-2.5"
            >
              {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
              Generate image
            </button>
          </div>

          <div className="lg:col-span-8 h-panel p-4">
            {gallery.length === 0 ? (
              <div
                className="flex h-80 flex-col items-center justify-center gap-2 text-[13px]"
                style={{ color: 'var(--ink-muted)' }}
              >
                <ImageIcon className="h-7 w-7 opacity-40" />
                <span>Generated images appear here.</span>
              </div>
            ) : (
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                {gallery.map((g, i) => (
                  <div
                    key={i}
                    className="rounded-md border overflow-hidden"
                    style={{ borderColor: 'var(--border-subtle)', backgroundColor: 'var(--bg-elevated)' }}
                  >
                    <img src={g.src} alt={g.prompt} className="w-full aspect-square object-contain bg-black/80" />
                    <div className="px-3 py-2 flex items-center justify-between gap-2 text-[12px]">
                      <span className="truncate" style={{ color: 'var(--ink-secondary)' }}>
                        {g.model}
                      </span>
                      <div className="flex items-center gap-2.5 shrink-0">
                        <span className="font-mono tabular-nums" style={{ color: 'var(--accent-text)' }}>
                          {(g.ms / 1000).toFixed(1)}s
                        </span>
                        <a
                          href={g.src}
                          download={`helios-${g.model}-${i}.png`}
                          aria-label="Download image"
                          className="h-btn h-btn-ghost p-1"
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
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          {/* ASR */}
          <div className="h-panel p-4 space-y-4">
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-[14px] font-semibold">Speech-to-Text</h2>
              <select
                value={asrModel}
                onChange={(e) => setAsrModel(e.target.value)}
                aria-label="ASR model"
                className="h-input px-2.5 py-1.5 text-[12px] font-mono"
              >
                {asrModels.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.display_name || m.id}
                  </option>
                ))}
                {asrModels.length === 0 && <option value="qwen3-asr-0.6b">qwen3-asr-0.6b</option>}
              </select>
            </div>

            <div className="flex flex-wrap gap-2.5">
              <button
                onClick={toggleMic}
                className={`h-btn px-3.5 py-2 ${recording ? 'h-btn-danger' : 'h-btn-primary'}`}
              >
                {recording ? <Square className="h-3.5 w-3.5 fill-current" /> : <Mic className="h-3.5 w-3.5" />}
                {recording ? 'Stop & transcribe' : 'Record mic'}
              </button>
              <label className="h-btn h-btn-secondary px-3.5 py-2">
                <Upload className="h-3.5 w-3.5" />
                Upload audio
                <input
                  type="file"
                  accept="audio/*"
                  className="hidden"
                  onChange={(e) => e.target.files?.[0] && handleAudioUpload(e.target.files[0])}
                />
              </label>
            </div>

            <div
              className="min-h-[160px] rounded-md border p-3.5 font-mono text-[13px] whitespace-pre-wrap"
              style={{
                backgroundColor: 'var(--code-bg)',
                borderColor: 'var(--border-subtle)',
                color: asrText ? 'var(--ink)' : 'var(--ink-muted)',
              }}
            >
              {asrText || 'Transcription output appears here.'}
            </div>
          </div>

          {/* TTS */}
          <div className="h-panel p-4 space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-[14px] font-semibold">Text-to-Speech</h2>
              <span className="font-mono text-[12px]" style={{ color: 'var(--ink-muted)' }}>
                {hasTts ? 'qwen3-tts' : 'Not mounted'}
              </span>
            </div>

            {!hasTts ? (
              <div
                className="rounded-md border border-dashed p-5 text-[13px] leading-relaxed"
                style={{ borderColor: 'var(--border-strong)', color: 'var(--ink-secondary)' }}
              >
                Mount Qwen3-TTS weights under <code>/models/npu/qwen3-tts</code> and add{' '}
                <code>qwen3-tts</code> to <code>HELIOS_NPU_MODELS</code> to enable local speech synthesis.
              </div>
            ) : (
              <>
                <label className="block space-y-1.5">
                  <span className="text-[12px] font-medium" style={{ color: 'var(--ink-secondary)' }}>
                    Voice
                  </span>
                  <select
                    value={ttsVoice}
                    onChange={(e) => setTtsVoice(e.target.value)}
                    className="h-input w-full px-3 py-2"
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
                  aria-label="Text to synthesize"
                  className="h-input w-full p-2.5"
                />
                <button
                  onClick={runTts}
                  disabled={busy}
                  className="h-btn h-btn-primary px-4 py-2"
                >
                  {busy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Volume2 className="h-3.5 w-3.5" />}
                  Synthesize WAV
                </button>
                {audioUrl && (
                  <div className="pt-1">
                    <audio controls src={audioUrl} className="w-full" />
                  </div>
                )}
              </>
            )}
          </div>
        </div>
      )}

      {/* MIRAGE VISION */}
      {tab === 'vision' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          <div className="lg:col-span-7 h-panel p-4 space-y-3">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <h2 className="text-[14px] font-semibold">Cactus Mirage 54.1M</h2>
                <span
                  className="font-mono text-[12px]"
                  style={{ color: hasMirage ? 'var(--status-ok-text)' : 'var(--ink-muted)' }}
                >
                  {hasMirage ? 'GPU ready' : 'Not mounted'}
                </span>
              </div>
              <label className="h-btn h-btn-primary px-3 py-1.5">
                <Upload className="h-3.5 w-3.5" />
                Select image
                <input
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={(e) => e.target.files?.[0] && handleVisionFile(e.target.files[0])}
                />
              </label>
            </div>
            <div
              className="flex min-h-[340px] items-center justify-center rounded-md border overflow-hidden p-2"
              style={{ backgroundColor: 'var(--code-bg)', borderColor: 'var(--border-subtle)' }}
            >
              {visionImgUrl ? (
                <canvas ref={canvasRef} className="max-h-[460px] max-w-full rounded" />
              ) : (
                <span className="text-[13px]" style={{ color: 'var(--ink-muted)' }}>
                  Select an image to run object detection, masks, scene graph, and OCR.
                </span>
              )}
            </div>
          </div>

          <div className="lg:col-span-5 h-panel p-4 space-y-3">
            <h2 className="text-[14px] font-semibold">Detection payload</h2>
            <pre
              className="h-[380px] overflow-auto rounded-md border p-3 font-mono text-[12px]"
              style={{
                backgroundColor: 'var(--code-bg)',
                borderColor: 'var(--border-subtle)',
                color: 'var(--ink-secondary)',
              }}
            >
              {visionRes ? JSON.stringify(visionRes, null, 2) : 'Detections, OCR lines, and timings appear here.'}
            </pre>
          </div>
        </div>
      )}

      {/* EMBED & RANK */}
      {tab === 'embed' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          <div className="lg:col-span-5 h-panel p-4 space-y-4">
            <label className="block space-y-1.5">
              <span className="text-[12px] font-medium" style={{ color: 'var(--ink-secondary)' }}>
                Query
              </span>
              <input
                value={rerankQuery}
                onChange={(e) => setRerankQuery(e.target.value)}
                className="h-input w-full px-3 py-2"
              />
            </label>
            <label className="block space-y-1.5">
              <span className="text-[12px] font-medium" style={{ color: 'var(--ink-secondary)' }}>
                Candidate documents (one per line)
              </span>
              <textarea
                rows={6}
                value={rerankDocs}
                onChange={(e) => setRerankDocs(e.target.value)}
                className="h-input w-full p-2.5"
              />
            </label>
            <button
              onClick={runEmbedAndScore}
              disabled={busy}
              className="h-btn h-btn-primary px-4 py-2"
            >
              {busy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Layers className="h-3.5 w-3.5" />}
              Embed & rank
            </button>
            {embedSummary && (
              <div className="font-mono text-[12px]" style={{ color: 'var(--status-ok-text)' }}>
                {embedSummary}
              </div>
            )}
          </div>

          <div className="lg:col-span-7 h-panel p-4 space-y-3">
            <div className="flex items-center justify-between">
              <h2 className="text-[14px] font-semibold">Ranked results</h2>
              <span className="font-mono text-[12px]" style={{ color: 'var(--ink-muted)' }}>
                {hasReranker ? 'qwen3-reranker-0.6b' : embedModel}
              </span>
            </div>

            {rankedResults.length === 0 ? (
              <div className="py-16 text-center text-[13px]" style={{ color: 'var(--ink-muted)' }}>
                Run to score candidate documents on the XDNA2 NPU.
              </div>
            ) : (
              <div className="space-y-3">
                {rankedResults.map((r, idx) => {
                  const pct = Math.max(0, Math.min(100, r.score * 100));
                  return (
                    <div
                      key={idx}
                      className="rounded-md border p-3 space-y-2"
                      style={{
                        backgroundColor: 'var(--bg-elevated)',
                        borderColor: 'var(--border-subtle)',
                      }}
                    >
                      <div className="flex items-center justify-between gap-2 font-mono text-[12px]">
                        <span style={{ color: 'var(--ink-muted)' }}>
                          #{idx + 1} · doc {r.index} · {r.mode}
                        </span>
                        <span className="font-semibold tabular-nums" style={{ color: 'var(--accent-text)' }}>
                          {r.score.toFixed(4)}
                        </span>
                      </div>
                      <div
                        className="h-1.5 w-full overflow-hidden rounded-full"
                        style={{ backgroundColor: 'var(--bg-canvas)' }}
                      >
                        <div
                          className="h-full rounded-full"
                          style={{ width: `${pct}%`, backgroundColor: 'var(--accent)' }}
                        />
                      </div>
                      <p className="text-[13.5px] leading-relaxed">{r.text}</p>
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
