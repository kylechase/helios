import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AudioLines,
  Check,
  Copy,
  Download,
  Eye,
  FileSpreadsheet,
  Image as ImageIcon,
  Layers,
  Loader2,
  Mic,
  Phone,
  PhoneOff,
  Plus,
  RefreshCw,
  Search,
  Send,
  Sparkles,
  Square,
  Type,
  Upload,
  Volume2,
  X,
} from 'lucide-react';
import { heliosApi } from '../lib/api';
import type { ManagedModel } from '../types/helios';

type StudioTab = 'image' | 'audio' | 'voice' | 'vision' | 'embed' | 'batches';
type MirageMode = 'default' | 'search';

const MIRAGE_PRESET_OBJECTS = [
  'hot dog',
  'person',
  'dog',
  'cat',
  'car',
  'laptop',
  'coffee mug',
  'package',
] as const;

const MIRAGE_DEFAULT_SEARCH_OBJECTS = ['hot dog', 'person', 'dog', 'car', 'laptop'];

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
  const chatModels = useMemo(
    () =>
      models.filter(
        (m) =>
          !m.capabilities.image_gen &&
          !m.capabilities.audio &&
          !m.capabilities.embed &&
          m.runner !== 'npu' &&
          !m.id.includes('mirage')
      ),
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
  const [visionMode, setVisionMode] = useState<MirageMode>('default');
  const [visionObjects, setVisionObjects] = useState<string[]>(MIRAGE_DEFAULT_SEARCH_OBJECTS);
  const [visionObjectInput, setVisionObjectInput] = useState('');
  const [visionFilterWatch, setVisionFilterWatch] = useState(true);
  const [visionThreshold, setVisionThreshold] = useState(0.24);
  const [copiedVisionText, setCopiedVisionText] = useState(false);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  // Realtime Voice (/v1/realtime WebSocket + Server VAD + Barge-In)
  const [rtModel, setRtModel] = useState('');
  const [rtVoice, setRtVoice] = useState('default');
  const [rtAudioOut, setRtAudioOut] = useState(true);
  const [rtVadMode, setRtVadMode] = useState<'server_vad' | 'ptt'>('server_vad');
  const [rtVadThreshold, setRtVadThreshold] = useState(0.018);
  const [rtVadSilenceMs, setRtVadSilenceMs] = useState(700);
  const [rtBargeIn, setRtBargeIn] = useState(true);
  const [rtInstructions, setRtInstructions] = useState(
    'You are Helios, a helpful, concise voice assistant. Respond naturally in 1 to 3 clear spoken sentences.'
  );
  const [rtStatus, setRtStatus] = useState<'disconnected' | 'connecting' | 'connected'>('disconnected');
  const [rtRecording, setRtRecording] = useState(false);
  const [rtSpeaking, setRtSpeaking] = useState(false);
  const [rtVadState, setRtVadState] = useState<'idle' | 'listening' | 'speech' | 'interrupted'>('idle');
  const [rtMicLevel, setRtMicLevel] = useState(0);
  const [rtTextInput, setRtTextInput] = useState('');
  const [rtTurns, setRtTurns] = useState<{ id: string; role: 'user' | 'assistant'; text: string }[]>([]);
  const rtWsRef = useRef<WebSocket | null>(null);
  const rtPlayCtxRef = useRef<AudioContext | null>(null);
  const rtPlayNextTimeRef = useRef<number>(0);
  const rtActiveSourcesRef = useRef<Set<AudioBufferSourceNode>>(new Set());
  const rtAudioOutRef = useRef<boolean>(true);
  const rtMicCtxRef = useRef<AudioContext | null>(null);
  const rtMicStreamRef = useRef<MediaStream | null>(null);
  const rtMicProcRef = useRef<ScriptProcessorNode | null>(null);

  // Embed & Rank
  const [rerankQuery, setRerankQuery] = useState('How does Helios reclaim GPU memory when swapping models?');
  const [rerankDocs, setRerankDocs] = useState(
    'Helios isolates each GPU LLM inside a child worker process so SIGTERM reclaims 100% of GTT and VRAM.\nFresh sourdough bread needs flour, water, salt, and starter.\nAMD Strix Halo unifies 128 GB of LPDDR5X across 40 RDNA 3.5 CUs and an XDNA2 NPU.'
  );
  const [rankedResults, setRankedResults] = useState<
    { index: number; score: number; mode: 'reranker' | 'cosine'; text: string }[]
  >([]);
  const [embedSummary, setEmbedSummary] = useState<string>('');

  // OpenAI Batch API (/v1/files + /v1/batches)
  const [batchEndpoint, setBatchEndpoint] = useState<'/v1/chat/completions' | '/v1/embeddings'>('/v1/chat/completions');
  const [batchJsonl, setBatchJsonl] = useState(
    '{"custom_id":"q1","method":"POST","url":"/v1/chat/completions","body":{"model":"default","messages":[{"role":"user","content":"Name 3 planets in one short sentence."}],"max_tokens":64}}\n' +
      '{"custom_id":"q2","method":"POST","url":"/v1/chat/completions","body":{"model":"default","messages":[{"role":"user","content":"What is 17 * 23? Answer with just the number."}],"max_tokens":32}}'
  );
  const [batchList, setBatchList] = useState<Awaited<ReturnType<typeof heliosApi.listBatches>>['data']>([]);
  const [batchPreview, setBatchPreview] = useState<{ id: string; content: string } | null>(null);

  const refreshBatches = async () => {
    try {
      const res = await heliosApi.listBatches();
      setBatchList(res.data || []);
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    if (tab !== 'batches') return;
    void refreshBatches();
    const id = window.setInterval(() => void refreshBatches(), 2000);
    return () => window.clearInterval(id);
  }, [tab]);

  const submitBatchJob = async () => {
    setBusy(true);
    setError(null);
    try {
      const f = await heliosApi.uploadBatchFile(`batch_${Date.now()}.jsonl`, batchJsonl);
      await heliosApi.createBatch(f.id, batchEndpoint);
      await refreshBatches();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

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
    if (!rtModel && chatModels.length > 0) {
      const ready = chatModels.find((m) => m.state === 'ready');
      setRtModel((ready || chatModels[0]).id);
    }
  }, [chatModels, rtModel]);

  useEffect(() => {
    if (!hasTts) return;
    heliosApi
      .getVoices()
      .then((res) => {
        if (Array.isArray(res.voices) && res.voices.length > 0) {
          setVoices(res.voices);
          setTtsVoice(res.voices[0]);
          setRtVoice(res.voices[0]);
        } else if (Array.isArray(res.data) && res.data.length > 0) {
          const ids = res.data.map((v) => v.id);
          setVoices(ids);
          setTtsVoice(ids[0]);
          setRtVoice(ids[0]);
        }
      })
      .catch(() => {});
  }, [hasTts]);

  useEffect(() => {
    rtAudioOutRef.current = rtAudioOut;
  }, [rtAudioOut]);

  const buildRtSessionPayload = () => ({
    model: rtModel,
    voice: rtVoice,
    instructions: rtInstructions,
    modalities: rtAudioOut ? ['text', 'audio'] : ['text'],
    input_audio_sample_rate: 16000,
    turn_detection:
      rtVadMode === 'server_vad'
        ? {
            type: 'server_vad',
            threshold: rtVadThreshold,
            prefix_padding_ms: 300,
            silence_duration_ms: rtVadSilenceMs,
            create_response: true,
            interrupt_response: rtBargeIn,
          }
        : null,
  });

  const pushRtSessionUpdate = () => {
    const ws = rtWsRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    ws.send(JSON.stringify({ type: 'session.update', session: buildRtSessionPayload() }));
  };

  useEffect(() => {
    if (rtStatus === 'connected') {
      pushRtSessionUpdate();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [rtVoice, rtAudioOut, rtVadMode, rtVadThreshold, rtVadSilenceMs, rtBargeIn]);

  const clearAudioPlayback = () => {
    rtActiveSourcesRef.current.forEach((src) => {
      try { src.stop(); } catch { /* ignore */ }
    });
    rtActiveSourcesRef.current.clear();
    rtPlayNextTimeRef.current = 0;
  };

  const stopRtMic = () => {
    if (rtMicProcRef.current) {
      try { rtMicProcRef.current.disconnect(); } catch { /* ignore */ }
      rtMicProcRef.current = null;
    }
    if (rtMicStreamRef.current) {
      rtMicStreamRef.current.getTracks().forEach((t) => t.stop());
      rtMicStreamRef.current = null;
    }
    if (rtMicCtxRef.current) {
      rtMicCtxRef.current.close().catch(() => {});
      rtMicCtxRef.current = null;
    }
    setRtRecording(false);
    setRtMicLevel(0);
    setRtVadState('idle');
  };

  const disconnectRealtime = () => {
    stopRtMic();
    clearAudioPlayback();
    if (rtWsRef.current) {
      try { rtWsRef.current.close(); } catch { /* ignore */ }
      rtWsRef.current = null;
    }
    if (rtPlayCtxRef.current) {
      rtPlayCtxRef.current.close().catch(() => {});
      rtPlayCtxRef.current = null;
    }
    rtPlayNextTimeRef.current = 0;
    setRtStatus('disconnected');
    setRtSpeaking(false);
    setRtVadState('idle');
  };

  useEffect(() => {
    return () => disconnectRealtime();
  }, []);

  const schedulePcm16Playback = (b64: string, sampleRate: number) => {
    try {
      const bin = atob(b64);
      const nSamples = Math.floor(bin.length / 2);
      if (nSamples <= 0) return;
      if (!rtPlayCtxRef.current || rtPlayCtxRef.current.state === 'closed') {
        rtPlayCtxRef.current = new AudioContext();
        rtPlayNextTimeRef.current = 0;
      }
      const ctx = rtPlayCtxRef.current;
      if (ctx.state === 'suspended') ctx.resume().catch(() => {});
      const buf = ctx.createBuffer(1, nSamples, sampleRate || 24000);
      const ch = buf.getChannelData(0);
      for (let i = 0; i < nSamples; i++) {
        const lo = bin.charCodeAt(i * 2);
        const hi = bin.charCodeAt(i * 2 + 1);
        let s = (hi << 8) | lo;
        if (s >= 0x8000) s -= 0x10000;
        ch[i] = s / 32768;
      }
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.connect(ctx.destination);
      rtActiveSourcesRef.current.add(src);
      src.onended = () => {
        rtActiveSourcesRef.current.delete(src);
      };
      const now = ctx.currentTime;
      const startAt = Math.max(now + 0.02, rtPlayNextTimeRef.current);
      src.start(startAt);
      rtPlayNextTimeRef.current = startAt + buf.duration;
    } catch {
      // Ignore audio decode hiccups
    }
  };

  const interruptRealtime = () => {
    clearAudioPlayback();
    setRtSpeaking(false);
    setRtVadState('interrupted');
    const ws = rtWsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: 'response.cancel' }));
    }
  };

  const connectRealtime = () => {
    disconnectRealtime();
    setError(null);
    setRtStatus('connecting');
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const qs = rtModel ? `?model=${encodeURIComponent(rtModel)}` : '';
    const ws = new WebSocket(`${proto}//${window.location.host}/v1/realtime${qs}`);
    rtWsRef.current = ws;

    ws.onopen = () => {
      setRtStatus('connected');
      ws.send(
        JSON.stringify({
          type: 'session.update',
          session: buildRtSessionPayload(),
        })
      );
    };

    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(String(ev.data)) as Record<string, unknown>;
        const typ = String(msg.type || '');
        if (typ === 'input_audio_buffer.speech_started') {
          // Instant local barge-in: silence any queued assistant audio immediately!
          clearAudioPlayback();
          setRtVadState('speech');
        } else if (typ === 'input_audio_buffer.speech_stopped') {
          setRtVadState('listening');
        } else if (typ === 'response.cancelled') {
          clearAudioPlayback();
          setRtSpeaking(false);
          setRtVadState('interrupted');
        } else if (typ === 'conversation.item.input_audio_transcription.completed') {
          const t = String(msg.transcript || '').trim();
          const iid = String(msg.item_id || `u_${Date.now()}`);
          if (t) {
            setRtTurns((prev) => [...prev, { id: iid, role: 'user', text: t }]);
          }
        } else if (typ === 'response.created') {
          setRtSpeaking(true);
        } else if (typ === 'response.audio_transcript.delta') {
          const d = String(msg.delta || '');
          const rid = String(msg.response_id || 'resp');
          if (d) {
            setRtTurns((prev) => {
              const last = prev[prev.length - 1];
              if (last && last.id === rid && last.role === 'assistant') {
                return [...prev.slice(0, -1), { ...last, text: last.text + d }];
              }
              return [...prev, { id: rid, role: 'assistant', text: d }];
            });
          }
        } else if (typ === 'response.audio.delta') {
          const d = String(msg.delta || '');
          const sr = Number(msg.sample_rate || 24000);
          if (d && rtAudioOutRef.current) schedulePcm16Playback(d, sr);
        } else if (typ === 'response.done') {
          setRtSpeaking(false);
        } else if (typ === 'error') {
          const errObj = msg.error as { message?: string } | undefined;
          setError(errObj?.message || 'Realtime WebSocket error');
          setRtSpeaking(false);
        }
      } catch {
        // Ignore malformed frames
      }
    };

    ws.onerror = () => {
      setError('Realtime WebSocket connection failed');
      setRtStatus('disconnected');
    };
    ws.onclose = () => {
      stopRtMic();
      clearAudioPlayback();
      setRtStatus('disconnected');
      setRtSpeaking(false);
    };
  };

  const startRtVoiceCapture = async () => {
    const ws = rtWsRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN) {
      setError('Connect to /v1/realtime first');
      return;
    }
    setError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      const ctx = new AudioContext();
      const src = ctx.createMediaStreamSource(stream);
      const proc = ctx.createScriptProcessor(2048, 1, 1);
      const ratio = ctx.sampleRate / 16000;
      proc.onaudioprocess = (e) => {
        if (!rtWsRef.current || rtWsRef.current.readyState !== WebSocket.OPEN) return;
        const input = e.inputBuffer.getChannelData(0);
        const outLen = Math.max(1, Math.floor(input.length / ratio));
        const bytes = new Uint8Array(outLen * 2);
        let sumSq = 0;
        for (let i = 0; i < outLen; i++) {
          const s = Math.max(-1, Math.min(1, input[Math.min(input.length - 1, Math.floor(i * ratio))]));
          sumSq += s * s;
          const v = s < 0 ? Math.round(s * 0x8000) : Math.round(s * 0x7fff);
          bytes[i * 2] = v & 0xff;
          bytes[i * 2 + 1] = (v >> 8) & 0xff;
        }
        setRtMicLevel(Math.sqrt(sumSq / outLen));
        let bin = '';
        for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
        rtWsRef.current.send(JSON.stringify({ type: 'input_audio_buffer.append', audio: btoa(bin) }));
      };
      src.connect(proc);
      proc.connect(ctx.destination);
      rtMicStreamRef.current = stream;
      rtMicCtxRef.current = ctx;
      rtMicProcRef.current = proc;
      setRtRecording(true);
      setRtVadState('listening');
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Microphone permission denied');
    }
  };

  const finishRtVoiceCapture = () => {
    stopRtMic();
    const ws = rtWsRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    if (rtVadMode === 'ptt') {
      ws.send(JSON.stringify({ type: 'input_audio_buffer.commit' }));
      ws.send(JSON.stringify({ type: 'response.create' }));
    }
  };

  const sendRtTextTurn = () => {
    const text = rtTextInput.trim();
    const ws = rtWsRef.current;
    if (!text || !ws || ws.readyState !== WebSocket.OPEN) return;
    setRtTextInput('');
    setRtTurns((prev) => [...prev, { id: `u_${Date.now()}`, role: 'user', text }]);
    ws.send(
      JSON.stringify({
        type: 'conversation.item.create',
        item: { type: 'message', role: 'user', content: [{ type: 'input_text', text }] },
      })
    );
    ws.send(JSON.stringify({ type: 'response.create' }));
  };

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

  const runMirageDetection = async (
    dataUrl: string,
    opts?: {
      mode?: MirageMode;
      objects?: string[];
      filterWatch?: boolean;
      threshold?: number;
    }
  ) => {
    const mode = opts?.mode ?? visionMode;
    const objects = opts?.objects ?? visionObjects;
    const filterWatch = opts?.filterWatch ?? visionFilterWatch;
    const threshold = opts?.threshold ?? visionThreshold;

    setBusy(true);
    setError(null);
    try {
      const payload: Record<string, unknown> = {
        frame_base64: dataUrl,
        include_masks: true,
        include_ocr: true,
      };
      if (mode === 'search' && objects.length > 0) {
        payload.include_scene = false;
        payload.fast_names = true;
        payload.watch_list = objects.join(', ');
        payload.filter_watch = filterWatch;
        payload.watch_threshold = threshold;
      } else {
        payload.include_scene = true;
      }
      const res = await heliosApi.mirageInfer(payload);
      setVisionRes(res);
      drawMirageBoxes(dataUrl, res);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleVisionFile = (file: File) => {
    const reader = new FileReader();
    reader.onload = async () => {
      const dataUrl = reader.result as string;
      setVisionImgUrl(dataUrl);
      await runMirageDetection(dataUrl);
    };
    reader.readAsDataURL(file);
  };

  const addVisionObjectsFromInput = () => {
    const parts = visionObjectInput
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);
    if (parts.length === 0) return;
    const next = [...visionObjects];
    for (const p of parts) {
      if (!next.some((x) => x.toLowerCase() === p.toLowerCase())) {
        next.push(p);
      }
    }
    setVisionObjects(next);
    setVisionObjectInput('');
    if (visionMode !== 'search') setVisionMode('search');
    if (visionImgUrl) {
      void runMirageDetection(visionImgUrl, { mode: 'search', objects: next });
    }
  };

  const toggleVisionObject = (label: string) => {
    let next: string[];
    if (visionMode !== 'search') {
      // Clicking a preset from Default detection jumps straight to searching for that object
      next = [label];
      setVisionMode('search');
    } else {
      const exists = visionObjects.some((x) => x.toLowerCase() === label.toLowerCase());
      next = exists
        ? visionObjects.filter((x) => x.toLowerCase() !== label.toLowerCase())
        : [...visionObjects, label];
    }
    setVisionObjects(next);
    if (visionImgUrl && next.length > 0) {
      void runMirageDetection(visionImgUrl, { mode: 'search', objects: next });
    }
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
        label_score?: number;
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
        const pct =
          typeof d.label_score === 'number' && d.label_score > 0
            ? `${Math.round(d.label_score * 100)}%`
            : d.score
              ? `${Math.round(d.score * 100)}%`
              : '';
        const tag = `${d.name || d.label || 'obj'}${pct ? ` ${pct}` : ''}`;
        ctx.fillStyle = 'rgba(9,9,11,0.84)';
        const tw = ctx.measureText(tag).width + 10;
        ctx.fillRect(x1, Math.max(0, y1 - 22), tw, 22);
        ctx.fillStyle = color;
        ctx.fillText(tag, x1 + 5, Math.max(15, y1 - 6));
      });
      const texts = (visionObj.text || []) as Array<{ bbox?: number[]; text?: string; score?: number }>;
      texts.forEach((t) => {
        if (!t.bbox || t.bbox.length < 4) return;
        const [x1, y1, x2, y2] = scaleBox(t.bbox);
        ctx.strokeStyle = '#38bdf8';
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
        const txt = (t.text || '').trim();
        if (txt) {
          ctx.fillStyle = 'rgba(9,9,11,0.86)';
          const tw = ctx.measureText(txt).width + 10;
          ctx.fillRect(x1, Math.max(0, y1 - 22), tw, 22);
          ctx.fillStyle = '#38bdf8';
          ctx.fillText(txt, x1 + 5, Math.max(15, y1 - 6));
        }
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
              ['voice', 'Realtime Voice', Phone],
              ['vision', 'Mirage Vision', Eye],
              ['embed', 'Embed & Rank', Layers],
              ['batches', 'Batches', FileSpreadsheet],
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
      {tab === 'vision' && (() => {
        const visionObj = ((visionRes?.vision as Record<string, unknown>) || {}) as Record<string, unknown>;
        const detectedObjs = (visionObj.objects || visionRes?.objects || []) as Array<{
          name?: string;
          label?: string;
          score?: number;
          label_score?: number;
        }>;
        const detectedTexts = ((visionObj.text || []) as Array<{
          text?: string;
          score?: number;
          bbox?: number[];
        }>).filter((t) => (t.text || '').trim().length > 0);
        const joinedDetectedText =
          typeof visionObj.detected_text === 'string' && visionObj.detected_text.trim().length > 0
            ? visionObj.detected_text
            : detectedTexts.map((t) => (t.text || '').trim()).join('\n');
        const latencyMs = typeof visionRes?.latency_ms === 'number' ? visionRes.latency_ms : null;

        const formattedPayload = visionRes
          ? JSON.stringify(
              joinedDetectedText
                ? { detected_text: joinedDetectedText, ...visionRes }
                : visionRes,
              (key, val) =>
                key === 'mask_16x16' && Array.isArray(val) ? `[${val.length} mask values]` : val,
              2
            )
          : '';

        return (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
            <div className="lg:col-span-7 h-panel p-4 space-y-3.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <h2 className="text-[14px] font-semibold">Cactus Mirage 54.1M</h2>
                  <span
                    className="font-mono text-[12px]"
                    style={{ color: hasMirage ? 'var(--status-ok-text)' : 'var(--ink-muted)' }}
                  >
                    {hasMirage ? 'GPU ready' : 'Not mounted'}
                  </span>
                </div>
                <div className="flex items-center gap-2">
                  {visionImgUrl && (
                    <button
                      type="button"
                      disabled={busy || (visionMode === 'search' && visionObjects.length === 0)}
                      onClick={() => void runMirageDetection(visionImgUrl)}
                      className="h-btn h-btn-secondary px-3 py-1.5"
                    >
                      {busy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <RefreshCw className="h-3.5 w-3.5" />}
                      Detect
                    </button>
                  )}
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
              </div>

              {/* Detection Mode & Object Search Controls */}
              <div
                className="rounded-md border p-3 space-y-3"
                style={{ backgroundColor: 'var(--bg-elevated)', borderColor: 'var(--border-subtle)' }}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div
                    className="inline-flex rounded-md border p-0.5 text-[12px]"
                    style={{ backgroundColor: 'var(--bg-canvas)', borderColor: 'var(--border-subtle)' }}
                  >
                    <button
                      type="button"
                      onClick={() => {
                        setVisionMode('default');
                        if (visionImgUrl) void runMirageDetection(visionImgUrl, { mode: 'default' });
                      }}
                      className="inline-flex items-center gap-1.5 rounded px-2.5 py-1 font-medium cursor-pointer transition-colors"
                      style={{
                        backgroundColor: visionMode === 'default' ? 'var(--bg-elevated)' : 'transparent',
                        color: visionMode === 'default' ? 'var(--accent-text)' : 'var(--ink-secondary)',
                      }}
                    >
                      <Eye className="h-3.5 w-3.5" />
                      Default detection
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setVisionMode('search');
                        if (visionImgUrl && visionObjects.length > 0) {
                          void runMirageDetection(visionImgUrl, { mode: 'search' });
                        }
                      }}
                      className="inline-flex items-center gap-1.5 rounded px-2.5 py-1 font-medium cursor-pointer transition-colors"
                      style={{
                        backgroundColor: visionMode === 'search' ? 'var(--bg-elevated)' : 'transparent',
                        color: visionMode === 'search' ? 'var(--accent-text)' : 'var(--ink-secondary)',
                      }}
                    >
                      <Search className="h-3.5 w-3.5" />
                      Search objects
                    </button>
                  </div>

                  {visionMode === 'search' && (
                    <div className="flex flex-wrap items-center gap-3 text-[12px]">
                      <label className="inline-flex items-center gap-1.5 cursor-pointer" style={{ color: 'var(--ink-secondary)' }}>
                        <input
                          type="checkbox"
                          checked={visionFilterWatch}
                          onChange={(e) => {
                            const next = e.target.checked;
                            setVisionFilterWatch(next);
                            if (visionImgUrl && visionObjects.length > 0) {
                              void runMirageDetection(visionImgUrl, { mode: 'search', filterWatch: next });
                            }
                          }}
                          style={{ accentColor: 'var(--accent)' }}
                        />
                        Only matches
                      </label>
                      <label className="inline-flex items-center gap-1.5 font-mono" style={{ color: 'var(--ink-secondary)' }}>
                        <span>Min sim</span>
                        <input
                          type="range"
                          min="0.10"
                          max="0.60"
                          step="0.02"
                          value={visionThreshold}
                          onChange={(e) => setVisionThreshold(Number(e.target.value))}
                          onMouseUp={() => {
                            if (visionImgUrl && visionObjects.length > 0) {
                              void runMirageDetection(visionImgUrl, { mode: 'search', threshold: visionThreshold });
                            }
                          }}
                          className="w-20"
                          style={{ accentColor: 'var(--accent)' }}
                        />
                        <span className="tabular-nums" style={{ color: 'var(--accent-text)' }}>
                          {visionThreshold.toFixed(2)}
                        </span>
                      </label>
                    </div>
                  )}
                </div>

                {/* Custom Object Entry + Quick Default Preset Chips */}
                <div className="space-y-2">
                  <div className="flex gap-2">
                    <input
                      type="text"
                      value={visionObjectInput}
                      onChange={(e) => setVisionObjectInput(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') {
                          e.preventDefault();
                          addVisionObjectsFromInput();
                        }
                      }}
                      placeholder="Enter objects to search for (e.g. hot dog, pizza, backpack)..."
                      className="h-input flex-1 px-2.5 py-1.5 text-[12.5px]"
                    />
                    <button
                      type="button"
                      onClick={addVisionObjectsFromInput}
                      disabled={!visionObjectInput.trim()}
                      className="h-btn h-btn-primary px-3 py-1.5 text-[12px]"
                    >
                      <Plus className="h-3.5 w-3.5" /> Add
                    </button>
                  </div>

                  {/* Quick preset chips */}
                  <div className="flex flex-wrap items-center gap-1.5 text-[11.5px]">
                    <span className="font-mono" style={{ color: 'var(--ink-muted)' }}>
                      Quick:
                    </span>
                    {MIRAGE_PRESET_OBJECTS.map((preset) => {
                      const active =
                        visionMode === 'search' &&
                        visionObjects.some((x) => x.toLowerCase() === preset.toLowerCase());
                      return (
                        <button
                          key={preset}
                          type="button"
                          onClick={() => toggleVisionObject(preset)}
                          className="rounded border px-2 py-0.5 font-mono transition-colors cursor-pointer"
                          style={
                            active
                              ? {
                                  backgroundColor: 'var(--accent-soft)',
                                  borderColor: 'var(--accent-border)',
                                  color: 'var(--accent-text)',
                                }
                              : {
                                  backgroundColor: 'var(--bg-surface)',
                                  borderColor: 'var(--border-subtle)',
                                  color: 'var(--ink-secondary)',
                                }
                          }
                        >
                          {preset}
                        </button>
                      );
                    })}
                    {visionMode === 'search' && visionObjects.length > 0 && (
                      <button
                        type="button"
                        onClick={() => setVisionObjects([])}
                        className="ml-auto font-mono underline cursor-pointer"
                        style={{ color: 'var(--ink-muted)' }}
                      >
                        Clear
                      </button>
                    )}
                  </div>

                  {/* Active custom (non-preset) objects */}
                  {visionMode === 'search' &&
                    visionObjects.some(
                      (o) => !MIRAGE_PRESET_OBJECTS.some((p) => p.toLowerCase() === o.toLowerCase())
                    ) && (
                      <div className="flex flex-wrap items-center gap-1.5 text-[11.5px]">
                        <span className="font-mono" style={{ color: 'var(--ink-muted)' }}>
                          Custom:
                        </span>
                        {visionObjects
                          .filter((o) => !MIRAGE_PRESET_OBJECTS.some((p) => p.toLowerCase() === o.toLowerCase()))
                          .map((obj) => (
                            <span
                              key={obj}
                              className="inline-flex items-center gap-1 rounded border px-2 py-0.5 font-mono"
                              style={{
                                backgroundColor: 'var(--accent-soft)',
                                borderColor: 'var(--accent-border)',
                                color: 'var(--accent-text)',
                              }}
                            >
                              {obj}
                              <button
                                type="button"
                                onClick={() => toggleVisionObject(obj)}
                                aria-label={`Remove ${obj}`}
                                className="cursor-pointer hover:opacity-80"
                              >
                                <X className="h-3 w-3" />
                              </button>
                            </span>
                          ))}
                      </div>
                    )}
                </div>
              </div>

              <div
                className="flex min-h-[340px] items-center justify-center rounded-md border overflow-hidden p-2"
                style={{ backgroundColor: 'var(--code-bg)', borderColor: 'var(--border-subtle)' }}
              >
                {visionImgUrl ? (
                  <canvas ref={canvasRef} className="max-h-[460px] max-w-full rounded" />
                ) : (
                  <span className="text-[13px]" style={{ color: 'var(--ink-muted)' }}>
                    Select an image to run {visionMode === 'search' ? 'custom object search' : 'default object detection, masks, scene graph, and OCR'}.
                  </span>
                )}
              </div>
            </div>

            <div className="lg:col-span-5 h-panel p-4 space-y-3">
              <div className="flex items-center justify-between gap-2">
                <h2 className="text-[14px] font-semibold">Detection payload</h2>
                {latencyMs !== null && (
                  <span className="font-mono text-[12px] tabular-nums" style={{ color: 'var(--accent-text)' }}>
                    {latencyMs.toFixed(1)} ms
                  </span>
                )}
              </div>

              {visionRes && (
                <div className="flex flex-wrap gap-1.5">
                  {detectedObjs.length === 0 ? (
                    <span
                      className="rounded border px-2 py-1 font-mono text-[12px]"
                      style={{
                        backgroundColor: 'var(--bg-elevated)',
                        borderColor: 'var(--border-subtle)',
                        color: 'var(--ink-muted)',
                      }}
                    >
                      {visionMode === 'search' ? 'No matching objects found' : 'No objects detected'}
                    </span>
                  ) : (
                    detectedObjs.map((o, idx) => (
                      <span
                        key={idx}
                        className="rounded border px-2 py-0.5 font-mono text-[11.5px]"
                        style={{
                          backgroundColor: 'var(--accent-soft)',
                          borderColor: 'var(--accent-border)',
                          color: 'var(--accent-text)',
                        }}
                      >
                        {o.name || o.label || 'object'}{' '}
                        {typeof o.label_score === 'number' && o.label_score > 0
                          ? `${Math.round(o.label_score * 100)}%`
                          : o.score
                            ? `${Math.round(o.score * 100)}%`
                            : ''}
                      </span>
                    ))
                  )}
                </div>
              )}

              {detectedTexts.length > 0 && (
                <div
                  className="rounded-md border p-3 space-y-2"
                  style={{ backgroundColor: 'var(--bg-elevated)', borderColor: 'var(--border-subtle)' }}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="inline-flex items-center gap-1.5 text-[12px] font-semibold">
                      <Type className="h-3.5 w-3.5" style={{ color: '#38bdf8' }} />
                      Detected text ({detectedTexts.length})
                    </span>
                    <button
                      type="button"
                      onClick={() => {
                        navigator.clipboard.writeText(joinedDetectedText);
                        setCopiedVisionText(true);
                        window.setTimeout(() => setCopiedVisionText(false), 1500);
                      }}
                      className="h-btn h-btn-ghost px-2 py-0.5 text-[11.5px]"
                    >
                      {copiedVisionText ? <Check className="h-3 w-3" /> : <Copy className="h-3 w-3" />}
                      {copiedVisionText ? 'Copied' : 'Copy text'}
                    </button>
                  </div>
                  <div className="space-y-1 max-h-36 overflow-y-auto">
                    {detectedTexts.map((t, idx) => (
                      <div
                        key={idx}
                        className="flex items-baseline justify-between gap-2 rounded px-2 py-1 font-mono text-[12px]"
                        style={{ backgroundColor: 'var(--code-bg)' }}
                      >
                        <span className="break-words">{(t.text || '').trim()}</span>
                        {typeof t.score === 'number' && (
                          <span className="shrink-0 text-[11px] tabular-nums" style={{ color: 'var(--ink-muted)' }}>
                            {Math.round(t.score * 100)}%
                          </span>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              )}

              <pre
                className="h-[380px] overflow-auto rounded-md border p-3 font-mono text-[12px]"
                style={{
                  backgroundColor: 'var(--code-bg)',
                  borderColor: 'var(--border-subtle)',
                  color: 'var(--ink-secondary)',
                }}
              >
                {visionRes ? formattedPayload : 'Detections, OCR lines, and timings appear here.'}
              </pre>
            </div>
          </div>
        );
      })()}

      {/* REALTIME VOICE (/v1/realtime) */}
      {tab === 'voice' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          <div className="lg:col-span-4 h-panel p-4 space-y-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Phone className="h-4 w-4" style={{ color: 'var(--accent-text)' }} />
                <h2 className="text-[14px] font-semibold">Realtime Session</h2>
              </div>
              <span
                className="font-mono text-[11px] uppercase px-2 py-0.5 rounded"
                style={{
                  backgroundColor:
                    rtStatus === 'connected' ? 'var(--ok-soft)' : 'var(--bg-elevated)',
                  color: rtStatus === 'connected' ? 'var(--ok)' : 'var(--ink-muted)',
                }}
              >
                {rtStatus}
              </span>
            </div>

            <div>
              <label className="h-label">Chat Model</label>
              <select
                className="h-select"
                value={rtModel}
                onChange={(e) => setRtModel(e.target.value)}
                disabled={rtStatus === 'connected'}
              >
                {chatModels.length === 0 ? (
                  <option value="">Default loaded model</option>
                ) : (
                  chatModels.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.id} {m.state === 'ready' ? '(loaded)' : ''}
                    </option>
                  ))
                )}
              </select>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="h-label">TTS Voice</label>
                <select
                  className="h-select"
                  value={rtVoice}
                  onChange={(e) => setRtVoice(e.target.value)}
                >
                  {voices.map((v) => (
                    <option key={v} value={v}>
                      {v}
                    </option>
                  ))}
                </select>
              </div>
              <div className="flex flex-col justify-end">
                <label className="inline-flex items-center gap-2 text-[13px] cursor-pointer py-2">
                  <input
                    type="checkbox"
                    checked={rtAudioOut}
                    onChange={(e) => setRtAudioOut(e.target.checked)}
                  />
                  <span>Spoken audio</span>
                </label>
              </div>
            </div>

            <div>
              <label className="h-label">Turn Detection</label>
              <div
                className="grid grid-cols-2 rounded-md border p-0.5 text-[12px]"
                style={{ backgroundColor: 'var(--bg-canvas)', borderColor: 'var(--border-subtle)' }}
              >
                <button
                  type="button"
                  onClick={() => setRtVadMode('server_vad')}
                  className="rounded px-2 py-1.5 font-medium cursor-pointer"
                  style={{
                    backgroundColor: rtVadMode === 'server_vad' ? 'var(--bg-elevated)' : 'transparent',
                    color: rtVadMode === 'server_vad' ? 'var(--ink)' : 'var(--ink-secondary)',
                  }}
                >
                  Hands-Free VAD
                </button>
                <button
                  type="button"
                  onClick={() => setRtVadMode('ptt')}
                  className="rounded px-2 py-1.5 font-medium cursor-pointer"
                  style={{
                    backgroundColor: rtVadMode === 'ptt' ? 'var(--bg-elevated)' : 'transparent',
                    color: rtVadMode === 'ptt' ? 'var(--ink)' : 'var(--ink-secondary)',
                  }}
                >
                  Push-to-Talk
                </button>
              </div>
            </div>

            {rtVadMode === 'server_vad' && (
              <div
                className="rounded-md border p-3 space-y-2.5 text-[12px]"
                style={{ backgroundColor: 'var(--bg-elevated)', borderColor: 'var(--border-subtle)' }}
              >
                <div className="space-y-1">
                  <div className="flex justify-between">
                    <span style={{ color: 'var(--ink-secondary)' }}>VAD threshold (RMS)</span>
                    <span className="font-mono">{rtVadThreshold.toFixed(3)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.005}
                    max={0.08}
                    step={0.001}
                    value={rtVadThreshold}
                    onChange={(e) => setRtVadThreshold(Number(e.target.value))}
                    className="w-full"
                    style={{ accentColor: 'var(--accent)' }}
                  />
                </div>
                <div className="space-y-1">
                  <div className="flex justify-between">
                    <span style={{ color: 'var(--ink-secondary)' }}>Silence pause</span>
                    <span className="font-mono">{rtVadSilenceMs} ms</span>
                  </div>
                  <input
                    type="range"
                    min={300}
                    max={1500}
                    step={50}
                    value={rtVadSilenceMs}
                    onChange={(e) => setRtVadSilenceMs(Number(e.target.value))}
                    className="w-full"
                    style={{ accentColor: 'var(--accent)' }}
                  />
                </div>
                <label className="inline-flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={rtBargeIn}
                    onChange={(e) => setRtBargeIn(e.target.checked)}
                    style={{ accentColor: 'var(--accent)' }}
                  />
                  <span>Barge-in (interrupt assistant when speaking)</span>
                </label>
              </div>
            )}

            <div>
              <label className="h-label">System instructions</label>
              <textarea
                rows={3}
                className="h-input"
                value={rtInstructions}
                onChange={(e) => setRtInstructions(e.target.value)}
              />
            </div>

            {rtStatus === 'connected' ? (
              <button
                onClick={disconnectRealtime}
                className="h-btn h-btn-secondary w-full justify-center"
              >
                <PhoneOff className="h-3.5 w-3.5" />
                Disconnect
              </button>
            ) : (
              <button
                onClick={connectRealtime}
                disabled={rtStatus === 'connecting'}
                className="h-btn h-btn-primary w-full justify-center"
              >
                {rtStatus === 'connecting' ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Phone className="h-3.5 w-3.5" />
                )}
                Connect to /v1/realtime
              </button>
            )}

            <p className="text-[11.5px] leading-relaxed" style={{ color: 'var(--ink-muted)' }}>
              Bridges RFC 6455 WebSocket audio frames directly across NPU ASR, GPU LLM streaming, and
              sentence-level NPU TTS synthesis.
            </p>
          </div>

          <div className="lg:col-span-8 h-panel p-4 flex flex-col justify-between min-h-[420px] space-y-4">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2.5">
                <h2 className="text-[14px] font-semibold">Live Voice Transcript</h2>
                {rtRecording && (
                  <span
                    className="font-mono text-[11px] uppercase px-2 py-0.5 rounded"
                    style={{
                      backgroundColor:
                        rtVadState === 'speech'
                          ? 'var(--status-ok-soft)'
                          : rtVadState === 'interrupted'
                            ? 'var(--status-warn-soft, var(--bg-elevated))'
                            : 'var(--bg-elevated)',
                      color:
                        rtVadState === 'speech'
                          ? 'var(--status-ok-text)'
                          : 'var(--ink-secondary)',
                    }}
                  >
                    {rtVadState === 'speech'
                      ? 'Speech detected'
                      : rtVadState === 'interrupted'
                        ? 'Interrupted'
                        : 'Listening'}
                  </span>
                )}
              </div>
              <div className="flex items-center gap-2">
                {rtSpeaking && (
                  <>
                    <span className="inline-flex items-center gap-1.5 text-[12px]" style={{ color: 'var(--accent-text)' }}>
                      <Volume2 className="h-3.5 w-3.5 animate-pulse" />
                      Responding…
                    </span>
                    <button
                      onClick={interruptRealtime}
                      className="h-btn h-btn-danger px-2.5 py-1 text-[12px]"
                    >
                      Interrupt
                    </button>
                  </>
                )}
                {rtTurns.length > 0 && (
                  <button
                    onClick={() => setRtTurns([])}
                    className="h-btn h-btn-ghost text-[12px]"
                  >
                    Clear
                  </button>
                )}
              </div>
            </div>

            {rtRecording && (
              <div className="space-y-1">
                <div className="flex items-center justify-between text-[11px] font-mono" style={{ color: 'var(--ink-muted)' }}>
                  <span>Mic RMS: {rtMicLevel.toFixed(3)}</span>
                  {rtVadMode === 'server_vad' && <span>Threshold: {rtVadThreshold.toFixed(3)}</span>}
                </div>
                <div
                  className="relative h-2 w-full overflow-hidden rounded-full"
                  style={{ backgroundColor: 'var(--bg-canvas)' }}
                >
                  <div
                    className="h-full transition-all duration-75"
                    style={{
                      width: `${Math.min(100, (rtMicLevel / 0.12) * 100)}%`,
                      backgroundColor:
                        rtVadMode === 'server_vad' && rtMicLevel >= rtVadThreshold
                          ? 'var(--status-ok)'
                          : 'var(--accent)',
                    }}
                  />
                  {rtVadMode === 'server_vad' && (
                    <div
                      className="absolute top-0 bottom-0 w-0.5"
                      style={{
                        left: `${Math.min(100, (rtVadThreshold / 0.12) * 100)}%`,
                        backgroundColor: 'var(--ink)',
                      }}
                    />
                  )}
                </div>
              </div>
            )}

            <div
              className="flex-1 overflow-y-auto rounded-md border p-3 space-y-2.5 max-h-[360px]"
              style={{ backgroundColor: 'var(--bg-canvas)', borderColor: 'var(--border-subtle)' }}
            >
              {rtTurns.length === 0 ? (
                <div className="py-16 text-center text-[13px]" style={{ color: 'var(--ink-muted)' }}>
                  Connect to <span className="font-mono">/v1/realtime</span>, then hold Push-to-Talk or
                  send a text turn below.
                </div>
              ) : (
                rtTurns.map((t, idx) => (
                  <div
                    key={`${t.id}-${idx}`}
                    className={`rounded-md border px-3 py-2 text-[13.5px] leading-relaxed ${
                      t.role === 'user' ? 'ml-10' : 'mr-10'
                    }`}
                    style={{
                      backgroundColor: t.role === 'user' ? 'var(--bg-elevated)' : 'var(--bg-surface)',
                      borderColor: 'var(--border-subtle)',
                    }}
                  >
                    <div
                      className="text-[11px] font-mono uppercase mb-0.5"
                      style={{ color: t.role === 'user' ? 'var(--ink-muted)' : 'var(--accent-text)' }}
                    >
                      {t.role}
                    </div>
                    <p className="whitespace-pre-wrap">{t.text}</p>
                  </div>
                ))
              )}
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {rtRecording ? (
                <button
                  onClick={finishRtVoiceCapture}
                  className="h-btn h-btn-danger"
                >
                  <Square className="h-3.5 w-3.5" />
                  {rtVadMode === 'server_vad' ? 'Stop Hands-Free Mic' : 'Stop & Send Voice'}
                </button>
              ) : (
                <button
                  onClick={startRtVoiceCapture}
                  disabled={rtStatus !== 'connected' || (rtVadMode === 'ptt' && rtSpeaking)}
                  className="h-btn h-btn-primary"
                >
                  <Mic className="h-3.5 w-3.5" />
                  {rtVadMode === 'server_vad' ? 'Start Hands-Free Mic' : 'Speak (16kHz PCM)'}
                </button>
              )}

              <input
                type="text"
                className="h-input flex-1 min-w-[200px]"
                placeholder="Or type a turn over /v1/realtime…"
                value={rtTextInput}
                disabled={rtStatus !== 'connected'}
                onChange={(e) => setRtTextInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    sendRtTextTurn();
                  }
                }}
              />
              <button
                onClick={sendRtTextTurn}
                disabled={rtStatus !== 'connected' || !rtTextInput.trim()}
                className="h-btn h-btn-secondary"
              >
                <Send className="h-3.5 w-3.5" />
                Send
              </button>
            </div>
          </div>
        </div>
      )}

      {/* BATCHES (/v1/files + /v1/batches) */}
      {tab === 'batches' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          <div className="lg:col-span-6 h-panel p-4 space-y-3">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <FileSpreadsheet className="h-4 w-4" style={{ color: 'var(--accent-text)' }} />
                <h2 className="text-[14px] font-semibold">Idle-Priority Batch Job (/v1/batches)</h2>
              </div>
              <select
                value={batchEndpoint}
                onChange={(e) => setBatchEndpoint(e.target.value as '/v1/chat/completions' | '/v1/embeddings')}
                className="h-input px-2 py-1 text-[12px] font-mono"
              >
                <option value="/v1/chat/completions">/v1/chat/completions</option>
                <option value="/v1/embeddings">/v1/embeddings</option>
              </select>
            </div>
            <p className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>
              Each JSONL line runs asynchronously at <code>priority: "low"</code> so bulk evals or extraction never
              slow down interactive chat or voice.
            </p>
            <textarea
              rows={9}
              value={batchJsonl}
              onChange={(e) => setBatchJsonl(e.target.value)}
              className="h-input w-full p-2.5 font-mono text-[12px]"
            />
            <button onClick={submitBatchJob} disabled={busy || !batchJsonl.trim()} className="h-btn h-btn-primary w-full justify-center">
              {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Upload className="h-4 w-4" />}
              Upload JSONL &amp; Start Batch
            </button>
          </div>

          <div className="lg:col-span-6 h-panel p-4 space-y-3">
            <div className="flex items-center justify-between">
              <h2 className="text-[14px] font-semibold">Batch Jobs ({batchList.length})</h2>
              <button onClick={() => void refreshBatches()} className="h-btn h-btn-ghost px-2 py-1 text-[12px]">
                <RefreshCw className="h-3.5 w-3.5" />
                Refresh
              </button>
            </div>
            {batchList.length === 0 ? (
              <div className="py-12 text-center text-[13px]" style={{ color: 'var(--ink-muted)' }}>
                No batch jobs submitted yet.
              </div>
            ) : (
              <div className="space-y-2.5 max-h-[300px] overflow-y-auto">
                {batchList.map((b) => {
                  const pct =
                    b.request_counts.total > 0
                      ? ((b.request_counts.completed + b.request_counts.failed) / b.request_counts.total) * 100
                      : 0;
                  return (
                    <div
                      key={b.id}
                      className="rounded-md border p-3 space-y-2 text-[12.5px]"
                      style={{ backgroundColor: 'var(--bg-elevated)', borderColor: 'var(--border-subtle)' }}
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2 font-mono">
                        <span className="font-semibold">{b.id}</span>
                        <span className="text-[11.5px]" style={{ color: 'var(--ink-secondary)' }}>
                          {b.status} · {b.request_counts.completed}/{b.request_counts.total} ok
                          {b.request_counts.failed > 0 ? ` · ${b.request_counts.failed} err` : ''}
                        </span>
                      </div>
                      <div className="h-1.5 w-full overflow-hidden rounded-full" style={{ backgroundColor: 'var(--bg-canvas)' }}>
                        <div className="h-full" style={{ width: `${pct}%`, backgroundColor: 'var(--accent)' }} />
                      </div>
                      <div className="flex flex-wrap items-center gap-2">
                        {b.status === 'in_progress' && (
                          <button
                            onClick={() => void heliosApi.cancelBatch(b.id).then(refreshBatches)}
                            className="h-btn h-btn-danger px-2.5 py-1 text-[11.5px]"
                          >
                            Cancel
                          </button>
                        )}
                        {b.output_file_id && (
                          <button
                            onClick={async () => {
                              try {
                                const txt = await heliosApi.getFileContent(b.output_file_id!);
                                setBatchPreview({ id: b.output_file_id!, content: txt });
                              } catch (e) {
                                setError(e instanceof Error ? e.message : String(e));
                              }
                            }}
                            className="h-btn h-btn-secondary px-2.5 py-1 text-[11.5px]"
                          >
                            <Download className="h-3 w-3" />
                            View Output JSONL
                          </button>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}

            {batchPreview && (
              <div className="space-y-1.5 pt-2 border-t" style={{ borderColor: 'var(--border-subtle)' }}>
                <div className="flex items-center justify-between text-[12px] font-mono">
                  <span>{batchPreview.id}</span>
                  <button onClick={() => setBatchPreview(null)} className="underline cursor-pointer">
                    Close
                  </button>
                </div>
                <pre
                  className="max-h-48 overflow-auto rounded border p-2.5 font-mono text-[11.5px]"
                  style={{ backgroundColor: 'var(--code-bg)', borderColor: 'var(--border-subtle)' }}
                >
                  {batchPreview.content}
                </pre>
              </div>
            )}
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
