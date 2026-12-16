import React, { useEffect, useMemo, useRef, useState } from 'react';
import { marked } from 'marked';
import hljs from 'highlight.js/lib/core';
import javascript from 'highlight.js/lib/languages/javascript';
import typescript from 'highlight.js/lib/languages/typescript';
import python from 'highlight.js/lib/languages/python';
import cpp from 'highlight.js/lib/languages/cpp';
import bash from 'highlight.js/lib/languages/bash';
import json from 'highlight.js/lib/languages/json';
import sql from 'highlight.js/lib/languages/sql';
import xml from 'highlight.js/lib/languages/xml';
import yaml from 'highlight.js/lib/languages/yaml';
import {
  Brain,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  ImagePlus,
  Loader2,
  PanelLeft,
  PanelRight,
  Plus,
  RotateCcw,
  Send,
  SlidersHorizontal,
  Square,
  Trash2,
  X,
  Zap,
} from 'lucide-react';
import { heliosApi } from '../lib/api';
import {
  type ChatAttachment,
  type ChatMessageItem,
  type ChatSession,
  type ChatTurnStats,
  deleteChatSession,
  listChatSessions,
  saveChatSession,
} from '../lib/chatDb';
import type { ManagedModel } from '../types/helios';

hljs.registerLanguage('javascript', javascript);
hljs.registerLanguage('js', javascript);
hljs.registerLanguage('typescript', typescript);
hljs.registerLanguage('ts', typescript);
hljs.registerLanguage('python', python);
hljs.registerLanguage('py', python);
hljs.registerLanguage('cpp', cpp);
hljs.registerLanguage('c', cpp);
hljs.registerLanguage('bash', bash);
hljs.registerLanguage('sh', bash);
hljs.registerLanguage('json', json);
hljs.registerLanguage('sql', sql);
hljs.registerLanguage('html', xml);
hljs.registerLanguage('xml', xml);
hljs.registerLanguage('yaml', yaml);

const renderer = new marked.Renderer();
renderer.code = ({ text, lang }) => {
  const validLang = lang && hljs.getLanguage(lang) ? lang : null;
  const highlighted = validLang
    ? hljs.highlight(text, { language: validLang }).value
    : hljs.highlightAuto(text).value;
  return `<pre><code class="hljs language-${validLang || 'plaintext'}">${highlighted}</code></pre>`;
};
marked.setOptions({ renderer, breaks: true, gfm: true });

function renderMarkdown(md: string): string {
  try {
    return marked.parse(md) as string;
  } catch {
    return md;
  }
}

interface PlaygroundProps {
  models: ManagedModel[];
  initialModel?: string;
  onModelSelected?: (id: string) => void;
}

const EFFORTS = ['off', 'low', 'medium', 'high', 'xhigh'] as const;

export const Playground: React.FC<PlaygroundProps> = ({ models, initialModel, onModelSelected }) => {
  const chatModels = useMemo(
    () => models.filter((m) => m.runner !== 'npu' || m.capabilities.reasoning || m.id.includes('qwen3.5')),
    [models]
  );

  const [sessions, setSessions] = useState<ChatSession[]>([]);
  const [activeId, setActiveId] = useState<string>('');
  const [selectedModel, setSelectedModel] = useState<string>(initialModel || '');
  const [systemPrompt, setSystemPrompt] = useState('');
  const [messages, setMessages] = useState<ChatMessageItem[]>([]);
  const [input, setInput] = useState('');
  const [attachments, setAttachments] = useState<ChatAttachment[]>([]);

  // Generation parameters
  const [effort, setEffort] = useState<(typeof EFFORTS)[number]>('low');
  const [temperature, setTemperature] = useState(0.7);
  const [topP, setTopP] = useState(0.95);
  const [topK, setTopK] = useState(20);
  const [minP, setMinP] = useState(0.0);
  const [maxTokens, setMaxTokens] = useState(4096);
  const [responseFormat, setResponseFormat] = useState<'text' | 'json_object' | 'json_schema'>('text');
  const [jsonSchemaStr, setJsonSchemaStr] = useState(
    '{\n  "type": "object",\n  "properties": {\n    "answer": { "type": "string" }\n  },\n  "required": ["answer"]\n}'
  );
  const [toolsJsonStr, setToolsJsonStr] = useState('');
  const [loras, setLoras] = useState<{ id: string }[]>([]);
  const [selectedLora, setSelectedLora] = useState('');

  // UI toggles (default history closed on mobile, open on desktop lg+)
  const [showHistory, setShowHistory] = useState(() =>
    typeof window !== 'undefined' ? window.innerWidth >= 1024 : true
  );
  const [showParams, setShowParams] = useState(false);
  const [streaming, setStreaming] = useState(false);
  const [expandedThink, setExpandedThink] = useState<Record<string, boolean>>({});
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const endRef = useRef<HTMLDivElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (initialModel) setSelectedModel(initialModel);
  }, [initialModel]);

  useEffect(() => {
    if (!selectedModel && chatModels.length > 0) {
      const ready = chatModels.find((m) => m.state === 'ready');
      setSelectedModel(ready ? ready.id : chatModels[0].id);
    }
  }, [chatModels, selectedModel]);

  useEffect(() => {
    listChatSessions().then((list) => {
      setSessions(list);
      if (list.length > 0) {
        setActiveId(list[0].id);
        setMessages(list[0].messages);
        setSystemPrompt(list[0].systemPrompt || '');
        if (!initialModel && list[0].model) setSelectedModel(list[0].model);
      } else {
        createNewSession();
      }
    });
    heliosApi
      .getLoras()
      .then((r) => setLoras(r.data || []))
      .catch(() => {});
  }, []);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages.length, streaming]);

  const activeModelObj = models.find((m) => m.id === selectedModel);

  const createNewSession = () => {
    const id = `sess-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
    const s: ChatSession = {
      id,
      title: 'New Conversation',
      model: selectedModel || chatModels[0]?.id || 'helios',
      systemPrompt: '',
      messages: [],
      updatedAt: Date.now(),
    };
    setActiveId(id);
    setMessages([]);
    setSystemPrompt('');
    setSessions((prev) => [s, ...prev]);
    saveChatSession(s);
  };

  const openSession = (s: ChatSession) => {
    if (streaming) stopStreaming();
    setActiveId(s.id);
    setMessages(s.messages);
    setSystemPrompt(s.systemPrompt || '');
    if (s.model) setSelectedModel(s.model);
  };

  const removeSession = async (id: string) => {
    await deleteChatSession(id);
    setSessions((prev) => {
      const next = prev.filter((s) => s.id !== id);
      if (id === activeId) {
        if (next.length > 0) {
          setActiveId(next[0].id);
          setMessages(next[0].messages);
          setSystemPrompt(next[0].systemPrompt || '');
        } else {
          setActiveId('');
          setMessages([]);
        }
      }
      return next;
    });
  };

  const persistMessages = (nextMsgs: ChatMessageItem[], modelUsed: string) => {
    const firstUser = nextMsgs.find((m) => m.role === 'user');
    const title = firstUser ? firstUser.content.slice(0, 42) || 'Image prompt' : 'New Conversation';
    const sess: ChatSession = {
      id: activeId || `sess-${Date.now()}`,
      title,
      model: modelUsed,
      systemPrompt,
      messages: nextMsgs,
      updatedAt: Date.now(),
    };
    setActiveId(sess.id);
    setSessions((prev) => [sess, ...prev.filter((p) => p.id !== sess.id)]);
    saveChatSession(sess);
  };

  const addImageFiles = (files: FileList | File[]) => {
    Array.from(files).forEach((file) => {
      if (!file.type.startsWith('image/')) return;
      const reader = new FileReader();
      reader.onload = () => {
        if (typeof reader.result === 'string') {
          setAttachments((prev) => [
            ...prev,
            { id: `img-${Date.now()}-${Math.random()}`, name: file.name, dataUrl: reader.result as string },
          ]);
        }
      };
      reader.readAsDataURL(file);
    });
  };

  const stopStreaming = () => {
    abortRef.current?.abort();
    abortRef.current = null;
    setStreaming(false);
  };

  const runCompletion = async (convoBefore: ChatMessageItem[]) => {
    const modelId = selectedModel || chatModels[0]?.id || 'helios';
    setErrorMsg(null);

    const asstId = `m-${Date.now()}-a`;
    const asstMsg: ChatMessageItem = {
      id: asstId,
      role: 'assistant',
      content: '',
      reasoning: '',
      model: modelId,
      createdAt: Date.now(),
    };
    const withAsst = [...convoBefore, asstMsg];
    setMessages(withAsst);
    setStreaming(true);

    const apiMessages: Record<string, unknown>[] = [];
    if (systemPrompt.trim()) {
      apiMessages.push({ role: 'system', content: systemPrompt.trim() });
    }
    for (const m of convoBefore) {
      if (m.images && m.images.length > 0) {
        const parts: Record<string, unknown>[] = [];
        for (const im of m.images) {
          parts.push({ type: 'image_url', image_url: { url: im.dataUrl } });
        }
        if (m.content) parts.push({ type: 'text', text: m.content });
        apiMessages.push({ role: m.role, content: parts });
      } else {
        apiMessages.push({ role: m.role, content: m.content });
      }
    }

    const body: Record<string, unknown> = {
      model: modelId,
      messages: apiMessages,
      stream: true,
      temperature,
      top_p: topP,
      top_k: topK,
      min_p: minP,
      max_tokens: maxTokens,
      reasoning_effort: effort,
      chat_template_kwargs: { enable_thinking: effort !== 'off', reasoning_effort: effort },
    };
    if (responseFormat === 'json_object') {
      body.response_format = { type: 'json_object' };
    } else if (responseFormat === 'json_schema') {
      try {
        body.response_format = {
          type: 'json_schema',
          json_schema: { name: 'helios_schema', strict: true, schema: JSON.parse(jsonSchemaStr) },
        };
      } catch {
        setErrorMsg('Invalid JSON Schema syntax in Params drawer');
        setStreaming(false);
        return;
      }
    }
    if (toolsJsonStr.trim()) {
      try {
        const parsedTools = JSON.parse(toolsJsonStr);
        if (Array.isArray(parsedTools) && parsedTools.length > 0) body.tools = parsedTools;
      } catch {
        setErrorMsg('Invalid Tools JSON array in Params drawer');
        setStreaming(false);
        return;
      }
    }
    if (selectedLora) body.lora = selectedLora;

    const ac = new AbortController();
    abortRef.current = ac;
    const t0 = performance.now();
    let firstTokMs: number | undefined;
    let contentAcc = '';
    let reasonAcc = '';
    let finalStats: ChatTurnStats = {};
    let toolCalls: ChatMessageItem['tool_calls'];

    try {
      const res = await fetch('/v1/chat/completions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
        signal: ac.signal,
      });

      if (!res.ok || !res.body) {
        const errTxt = await res.text();
        throw new Error(errTxt || `HTTP ${res.status}`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buf = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const lines = buf.split('\n');
        buf = lines.pop() ?? '';

        for (const rawLine of lines) {
          const line = rawLine.trim();
          if (!line.startsWith('data:')) continue;
          const dataStr = line.slice(5).trim();
          if (!dataStr || dataStr === '[DONE]') continue;
          try {
            const ev = JSON.parse(dataStr);
            const delta = ev.choices?.[0]?.delta;
            if (delta?.reasoning_content) {
              if (firstTokMs === undefined) firstTokMs = performance.now() - t0;
              reasonAcc += delta.reasoning_content;
            }
            if (delta?.content) {
              if (firstTokMs === undefined) firstTokMs = performance.now() - t0;
              contentAcc += delta.content;
            }
            if (delta?.tool_calls) {
              toolCalls = delta.tool_calls;
            }
            if (ev.timings || ev.usage) {
              finalStats = {
                ttft_ms: firstTokMs,
                prompt_n: ev.usage?.prompt_tokens ?? ev.timings?.prompt_n,
                cached_n: ev.usage?.prompt_tokens_details?.cached_tokens ?? ev.timings?.cache_n,
                pred_n: ev.usage?.completion_tokens ?? ev.timings?.predicted_n,
                tg_tps: ev.timings?.predicted_per_second,
                pp_tps: ev.timings?.prompt_per_second,
                draft_n: ev.timings?.draft_n,
                draft_accepted: ev.timings?.draft_n_accepted,
                elapsed_ms: performance.now() - t0,
              };
            }
            setMessages((prev) =>
              prev.map((m) =>
                m.id === asstId
                  ? {
                      ...m,
                      content: contentAcc,
                      reasoning: reasonAcc,
                      tool_calls: toolCalls,
                      stats: { ...finalStats, ttft_ms: firstTokMs, elapsed_ms: performance.now() - t0 },
                    }
                  : m
              )
            );
          } catch {
            // partial JSON chunk
          }
        }
      }

      const finalArr = withAsst.map((m) =>
        m.id === asstId
          ? {
              ...m,
              content: contentAcc,
              reasoning: reasonAcc,
              tool_calls: toolCalls,
              stats: { ...finalStats, ttft_ms: firstTokMs, elapsed_ms: performance.now() - t0 },
            }
          : m
      );
      setMessages(finalArr);
      persistMessages(finalArr, modelId);
    } catch (e) {
      if ((e as Error).name !== 'AbortError') {
        setErrorMsg(e instanceof Error ? e.message : String(e));
      } else {
        persistMessages(
          withAsst.map((m) => (m.id === asstId ? { ...m, content: contentAcc, reasoning: reasonAcc } : m)),
          modelId
        );
      }
    } finally {
      setStreaming(false);
      abortRef.current = null;
    }
  };

  const sendMessage = async () => {
    const text = input.trim();
    if ((!text && attachments.length === 0) || streaming) return;
    const userMsg: ChatMessageItem = {
      id: `m-${Date.now()}-u`,
      role: 'user',
      content: text,
      images: attachments.length > 0 ? [...attachments] : undefined,
      createdAt: Date.now(),
    };
    setInput('');
    setAttachments([]);
    await runCompletion([...messages, userMsg]);
  };

  const regenerateLast = async () => {
    if (streaming || messages.length === 0) return;
    let cut = messages.length;
    while (cut > 0 && messages[cut - 1].role === 'assistant') cut--;
    if (cut === 0) return;
    await runCompletion(messages.slice(0, cut));
  };

  return (
    <div className="relative flex flex-1 min-h-0 w-full overflow-hidden">
      {/* Left History Drawer (slide-over on mobile, docked on lg+) */}
      {showHistory && (
        <>
          <div
            className="fixed inset-0 z-30 bg-black/60 backdrop-blur-xs lg:hidden"
            onClick={() => setShowHistory(false)}
          />
          <aside className="fixed inset-y-0 left-0 z-40 flex w-64 shrink-0 flex-col border-r border-white/[0.07] bg-[#0a0e16]/98 backdrop-blur-xl lg:static lg:z-auto">
            <div className="flex items-center justify-between px-3.5 py-3 border-b border-white/[0.06]">
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">Conversations</span>
              <div className="flex items-center gap-1.5">
                <button
                  onClick={() => {
                    createNewSession();
                    if (window.innerWidth < 1024) setShowHistory(false);
                  }}
                  className="inline-flex items-center gap-1 rounded-lg bg-sky-500/15 border border-sky-400/30 px-2 py-1 text-xs font-medium text-sky-300 hover:bg-sky-500/25"
                >
                  <Plus className="h-3.5 w-3.5" /> New
                </button>
                <button
                  onClick={() => setShowHistory(false)}
                  className="lg:hidden rounded-lg p-1 text-slate-400 hover:text-white"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
            </div>
            <div className="flex-1 overflow-y-auto p-2 space-y-1">
              {sessions.map((s) => (
                <div
                  key={s.id}
                  onClick={() => {
                    openSession(s);
                    if (window.innerWidth < 1024) setShowHistory(false);
                  }}
                  className={`group flex items-center justify-between rounded-xl px-3 py-2 cursor-pointer transition ${
                    s.id === activeId
                      ? 'bg-sky-500/15 border border-sky-400/25 text-white'
                      : 'border border-transparent text-slate-400 hover:bg-white/[0.04] hover:text-slate-200'
                  }`}
                >
                  <div className="min-w-0">
                    <div className="truncate text-xs font-medium">{s.title}</div>
                    <div className="truncate font-mono text-[10px] text-slate-500">{s.model}</div>
                  </div>
                  <button
                    onClick={(e) => {
                      e.stopPropagation();
                      removeSession(s.id);
                    }}
                    className="opacity-70 lg:opacity-0 group-hover:opacity-100 p-1 text-slate-500 hover:text-rose-400 transition"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              ))}
            </div>
          </aside>
        </>
      )}

      {/* Main Chat Pane */}
      <div
        className="flex flex-1 flex-col min-w-0 min-h-0 overflow-hidden"
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault();
          if (e.dataTransfer.files?.length) addImageFiles(e.dataTransfer.files);
        }}
      >
        {/* Top Toolbar */}
        <header className="shrink-0 flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.07] bg-[#0b0f18]/90 px-3 sm:px-4 py-2 backdrop-blur-md">
          <div className="flex items-center gap-2 min-w-0 max-w-full">
            <button
              onClick={() => setShowHistory((v) => !v)}
              className="inline-flex shrink-0 rounded-lg border border-white/[0.08] p-1.5 text-slate-400 hover:text-white"
              title="Toggle conversations"
            >
              <PanelLeft className="h-4 w-4" />
            </button>

            <div className="flex items-center gap-2 min-w-0 flex-1">
              <select
                value={selectedModel}
                onChange={(e) => {
                  setSelectedModel(e.target.value);
                  onModelSelected?.(e.target.value);
                }}
                className="min-w-0 max-w-[200px] sm:max-w-xs truncate rounded-xl border border-white/[0.1] bg-[#0f1523] px-2.5 sm:px-3 py-1.5 text-xs font-medium text-white outline-none focus:border-sky-400/50"
              >
                {chatModels.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.display_name || m.id} ({m.state})
                  </option>
                ))}
                {chatModels.length === 0 && <option value="helios">helios</option>}
              </select>

              {activeModelObj && (
                <span
                  className={`inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-[10px] font-mono uppercase ${
                    activeModelObj.state === 'ready'
                      ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
                      : activeModelObj.state === 'loading' || activeModelObj.state === 'evicting'
                        ? 'border-amber-500/30 bg-amber-500/10 text-amber-300'
                        : 'border-white/[0.1] bg-white/[0.04] text-slate-400'
                  }`}
                >
                  <span
                    className={`h-1.5 w-1.5 rounded-full ${
                      activeModelObj.state === 'ready'
                        ? 'bg-emerald-400'
                        : activeModelObj.state === 'loading'
                          ? 'bg-amber-400 animate-ping'
                          : 'bg-slate-500'
                    }`}
                  />
                  {activeModelObj.state === 'loading'
                    ? `Loading ${activeModelObj.load_pct}%`
                    : activeModelObj.state === 'unloaded'
                      ? 'Auto-swap on send'
                      : activeModelObj.state}
                </span>
              )}
            </div>
          </div>

          <div className="flex items-center gap-2">
            {/* Reasoning Effort Pill */}
            <div className="flex items-center gap-1 rounded-xl border border-white/[0.08] bg-black/30 p-0.5 text-[11px]">
              <Brain className="ml-1.5 h-3.5 w-3.5 text-violet-400" />
              {EFFORTS.map((ef) => (
                <button
                  key={ef}
                  onClick={() => setEffort(ef)}
                  className={`rounded-lg px-2 py-1 capitalize transition ${
                    effort === ef ? 'bg-violet-500/25 text-violet-200 font-medium' : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {ef}
                </button>
              ))}
            </div>

            <button
              onClick={() => setShowParams((v) => !v)}
              className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs transition ${
                showParams
                  ? 'border-sky-400/40 bg-sky-500/15 text-sky-200'
                  : 'border-white/[0.08] bg-white/[0.03] text-slate-300 hover:text-white'
              }`}
            >
              <SlidersHorizontal className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">Params</span>
            </button>
          </div>
        </header>

        {/* Inline Hot-Swap Load Progress Bar */}
        {activeModelObj && (activeModelObj.state === 'loading' || activeModelObj.state === 'evicting' || activeModelObj.state === 'compacting') && (
          <div className="border-b border-amber-500/20 bg-amber-500/[0.07] px-4 py-2 text-xs">
            <div className="flex items-center justify-between text-amber-200 mb-1">
              <span className="flex items-center gap-2">
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                Hot-swapping <strong>{activeModelObj.display_name || activeModelObj.id}</strong> — {activeModelObj.load_stage}
              </span>
              <span className="font-mono tabular-nums">{activeModelObj.load_pct}%</span>
            </div>
            <div className="h-1 w-full overflow-hidden rounded-full bg-white/10">
              <div
                className="h-full bg-gradient-to-r from-amber-400 to-sky-400 transition-all duration-300"
                style={{ width: `${Math.max(6, activeModelObj.load_pct)}%` }}
              />
            </div>
          </div>
        )}

        {/* Message List */}
        <div className="flex-1 overflow-y-auto px-4 sm:px-6 py-6">
          <div className="mx-auto max-w-3xl space-y-6">
            {messages.length === 0 && (
              <div className="py-16 text-center space-y-4">
                <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl border border-sky-400/25 bg-sky-500/10 shadow-[0_0_40px_rgba(56,189,248,0.18)]">
                  <Zap className="h-5 w-5 text-sky-400" />
                </div>
                <div>
                  <h2 className="text-lg font-semibold text-white">Helios Reasoning Playground</h2>
                  <p className="mt-1 text-xs text-slate-400">
                    Native streaming inference with live thinking tokens, Vision drag-and-drop, and per-turn tok/s & draft telemetry.
                  </p>
                </div>
                <div className="flex flex-wrap justify-center gap-2 pt-2">
                  {[
                    'Explain how Gated DeltaNet + sparse attention achieves 262K context on unified memory',
                    'Write a fast lock-free ring buffer in C++20 with unit tests',
                    'Compare Qwen4-35B-A3B and Qwen3.8-Flash-Next architectures',
                  ].map((prompt) => (
                    <button
                      key={prompt}
                      onClick={() => setInput(prompt)}
                      className="rounded-xl border border-white/[0.08] bg-white/[0.03] px-3 py-2 text-xs text-slate-300 hover:border-sky-400/35 hover:bg-sky-500/10 hover:text-white transition text-left max-w-xs"
                    >
                      {prompt}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {messages.map((m) => {
              const isUser = m.role === 'user';
              const thinkOpen = expandedThink[m.id] ?? (streaming && !m.content && !!m.reasoning);
              return (
                <div key={m.id} className={`flex flex-col ${isUser ? 'items-end' : 'items-start'}`}>
                  <div
                    className={`max-w-[92%] sm:max-w-[85%] rounded-2xl px-4 py-3 ${
                      isUser
                        ? 'bg-gradient-to-br from-sky-500/22 to-sky-600/15 border border-sky-400/30 text-slate-100'
                        : 'bg-[#0e131e]/95 border border-white/[0.08] text-slate-100 w-full'
                    }`}
                  >
                    {/* Vision thumbnails */}
                    {m.images && m.images.length > 0 && (
                      <div className="mb-2.5 flex flex-wrap gap-2">
                        {m.images.map((im) => (
                          <img
                            key={im.id}
                            src={im.dataUrl}
                            alt={im.name}
                            className="max-h-48 rounded-xl border border-white/10 object-contain"
                          />
                        ))}
                      </div>
                    )}

                    {/* Collapsible Thinking / Reasoning block */}
                    {!isUser && m.reasoning && (
                      <div className="mb-3 rounded-xl border border-violet-400/20 bg-violet-500/[0.06] overflow-hidden">
                        <button
                          onClick={() => setExpandedThink((prev) => ({ ...prev, [m.id]: !thinkOpen }))}
                          className="flex w-full items-center justify-between px-3 py-2 text-[11px] font-medium text-violet-300 hover:bg-violet-500/10 transition"
                        >
                          <span className="flex items-center gap-1.5">
                            <Brain className="h-3.5 w-3.5" />
                            Reasoning Trace ({m.reasoning.length} chars)
                            {streaming && !m.content && <Loader2 className="h-3 w-3 animate-spin ml-1" />}
                          </span>
                          {thinkOpen ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
                        </button>
                        {thinkOpen && (
                          <div className="border-t border-violet-400/15 px-3 py-2.5 text-xs text-violet-200/80 whitespace-pre-wrap font-mono leading-relaxed max-h-72 overflow-y-auto">
                            {m.reasoning}
                          </div>
                        )}
                      </div>
                    )}

                    {/* Main message body */}
                    {isUser ? (
                      <div className="whitespace-pre-wrap text-sm leading-relaxed">{m.content}</div>
                    ) : m.content ? (
                      <div
                        className="helios-prose"
                        dangerouslySetInnerHTML={{ __html: renderMarkdown(m.content) }}
                      />
                    ) : streaming ? (
                      <div className="flex items-center gap-2 text-xs text-slate-400">
                        <Loader2 className="h-3.5 w-3.5 animate-spin text-sky-400" />
                        Generating...
                      </div>
                    ) : null}

                    {/* Tool Calls Inspector */}
                    {m.tool_calls && m.tool_calls.length > 0 && (
                      <div className="mt-3 space-y-2">
                        {m.tool_calls.map((tc) => (
                          <div key={tc.id} className="rounded-xl border border-amber-400/25 bg-amber-500/[0.06] p-2.5 font-mono text-xs">
                            <div className="text-amber-300 font-semibold">tool_call: {tc.function.name}</div>
                            <pre className="mt-1 text-[11px] text-slate-300 overflow-x-auto">{tc.function.arguments}</pre>
                          </div>
                        ))}
                      </div>
                    )}

                    {/* Assistant Per-Turn Telemetry Strip */}
                    {!isUser && (m.content || m.stats) && (
                      <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-white/[0.06] pt-2 text-[10.5px] font-mono text-slate-500 tabular-nums">
                        <div className="flex flex-wrap items-center gap-3">
                          {m.model && <span className="text-slate-400">{m.model}</span>}
                          {m.stats?.tg_tps !== undefined && m.stats.tg_tps > 0 && (
                            <span className="text-sky-400 font-semibold">{m.stats.tg_tps.toFixed(1)} tok/s</span>
                          )}
                          {m.stats?.ttft_ms !== undefined && <span>TTFT {m.stats.ttft_ms.toFixed(0)}ms</span>}
                          {m.stats?.draft_n !== undefined && m.stats.draft_n > 0 && (
                            <span className="text-emerald-400">
                              draft {Math.round(((m.stats.draft_accepted || 0) / m.stats.draft_n) * 100)}%
                            </span>
                          )}
                          {m.stats?.cached_n !== undefined && m.stats.cached_n > 0 && (
                            <span className="text-amber-300">cached {m.stats.cached_n}t</span>
                          )}
                          {m.stats?.pred_n !== undefined && <span>{m.stats.pred_n} tok</span>}
                        </div>
                        <div className="flex items-center gap-3">
                          {!streaming && messages[messages.length - 1]?.id === m.id && (
                            <button
                              onClick={regenerateLast}
                              className="inline-flex items-center gap-1 text-slate-400 hover:text-sky-300 transition"
                              title="Regenerate response"
                            >
                              <RotateCcw className="h-3 w-3" />
                              Retry
                            </button>
                          )}
                          <button
                            onClick={() => {
                              navigator.clipboard.writeText(m.content);
                              setCopiedId(m.id);
                              setTimeout(() => setCopiedId(null), 1500);
                            }}
                            className="inline-flex items-center gap-1 text-slate-400 hover:text-white transition"
                          >
                            {copiedId === m.id ? <Check className="h-3 w-3 text-emerald-400" /> : <Copy className="h-3 w-3" />}
                            {copiedId === m.id ? 'Copied' : 'Copy'}
                          </button>
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              );
            })}

            {errorMsg && (
              <div className="rounded-xl border border-rose-500/35 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
                {errorMsg}
              </div>
            )}
            <div ref={endRef} />
          </div>
        </div>

        {/* Composer */}
        <div className="shrink-0 border-t border-white/[0.07] bg-[#0a0e17]/95 px-3 sm:px-4 pt-2.5 pb-[max(0.75rem,env(safe-area-inset-bottom))]">
          <div className="mx-auto max-w-3xl space-y-2">
            {attachments.length > 0 && (
              <div className="flex flex-wrap gap-2">
                {attachments.map((im) => (
                  <div key={im.id} className="relative group">
                    <img src={im.dataUrl} alt={im.name} className="h-14 w-14 rounded-lg border border-white/15 object-cover" />
                    <button
                      onClick={() => setAttachments((prev) => prev.filter((x) => x.id !== im.id))}
                      className="absolute -right-1.5 -top-1.5 rounded-full bg-rose-500 p-0.5 text-white shadow"
                    >
                      <X className="h-3 w-3" />
                    </button>
                  </div>
                ))}
              </div>
            )}

            <div className="flex items-end gap-2 rounded-2xl border border-white/[0.1] bg-[#0f1522] p-2 focus-within:border-sky-400/45 transition">
              <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                multiple
                className="hidden"
                onChange={(e) => e.target.files && addImageFiles(e.target.files)}
              />
              <button
                onClick={() => fileInputRef.current?.click()}
                title="Attach vision image (or paste / drag-drop)"
                className="rounded-xl p-2 text-slate-400 hover:bg-white/[0.06] hover:text-sky-300 transition"
              >
                <ImagePlus className="h-4 w-4" />
              </button>

              <textarea
                rows={1}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onPaste={(e) => {
                  const files = Array.from(e.clipboardData.files || []).filter((f) => f.type.startsWith('image/'));
                  if (files.length > 0) addImageFiles(files);
                }}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    sendMessage();
                  }
                }}
                placeholder="Ask anything... (Shift+Enter for newline, paste or drop images)"
                className="max-h-40 flex-1 resize-none bg-transparent py-1.5 text-sm text-white placeholder-slate-500 outline-none"
              />

              {streaming ? (
                <button
                  onClick={stopStreaming}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-rose-500/20 border border-rose-500/40 px-3 py-2 text-xs font-medium text-rose-200 hover:bg-rose-500/30 transition"
                >
                  <Square className="h-3.5 w-3.5 fill-current" /> Stop
                </button>
              ) : (
                <button
                  onClick={sendMessage}
                  disabled={!input.trim() && attachments.length === 0}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-sky-500 px-3.5 py-2 text-xs font-semibold text-slate-950 hover:bg-sky-400 disabled:opacity-40 transition"
                >
                  <Send className="h-3.5 w-3.5" /> Send
                </button>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* Right Parameters Drawer (slide-over on mobile, docked on lg+) */}
      {showParams && (
        <>
          <div
            className="fixed inset-0 z-30 bg-black/60 backdrop-blur-xs lg:hidden"
            onClick={() => setShowParams(false)}
          />
          <aside className="fixed inset-y-0 right-0 z-40 w-72 max-w-[85vw] shrink-0 border-l border-white/[0.07] bg-[#0a0e16]/98 backdrop-blur-xl p-4 overflow-y-auto space-y-4 text-xs lg:static lg:z-auto">
          <div className="flex items-center justify-between">
            <span className="font-semibold uppercase tracking-wider text-slate-300">Inference Controls</span>
            <button onClick={() => setShowParams(false)} className="text-slate-500 hover:text-white">
              <PanelRight className="h-4 w-4" />
            </button>
          </div>

          <label className="block space-y-1">
            <span className="text-slate-400">System Prompt</span>
            <textarea
              rows={4}
              value={systemPrompt}
              onChange={(e) => setSystemPrompt(e.target.value)}
              placeholder="You are a concise expert assistant..."
              className="w-full rounded-xl border border-white/[0.08] bg-black/30 p-2.5 text-slate-200 outline-none focus:border-sky-400/50"
            />
          </label>

          <label className="block space-y-1">
            <div className="flex justify-between">
              <span className="text-slate-400">Temperature</span>
              <span className="font-mono text-sky-300">{temperature.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min="0"
              max="1.5"
              step="0.05"
              value={temperature}
              onChange={(e) => setTemperature(Number(e.target.value))}
              className="w-full accent-sky-400"
            />
          </label>

          <label className="block space-y-1">
            <div className="flex justify-between">
              <span className="text-slate-400">Top-P</span>
              <span className="font-mono text-sky-300">{topP.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min="0.1"
              max="1"
              step="0.05"
              value={topP}
              onChange={(e) => setTopP(Number(e.target.value))}
              className="w-full accent-sky-400"
            />
          </label>

          <div className="grid grid-cols-2 gap-2">
            <label className="space-y-1">
              <span className="text-slate-400">Top-K</span>
              <input
                type="number"
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="w-full rounded-lg border border-white/[0.1] bg-black/30 px-2 py-1 font-mono text-slate-100"
              />
            </label>
            <label className="space-y-1">
              <span className="text-slate-400">Min-P</span>
              <input
                type="number"
                step="0.01"
                value={minP}
                onChange={(e) => setMinP(Number(e.target.value))}
                className="w-full rounded-lg border border-white/[0.1] bg-black/30 px-2 py-1 font-mono text-slate-100"
              />
            </label>
          </div>

          <label className="block space-y-1">
            <span className="text-slate-400">Max Tokens</span>
            <input
              type="number"
              step="256"
              value={maxTokens}
              onChange={(e) => setMaxTokens(Number(e.target.value))}
              className="w-full rounded-lg border border-white/[0.1] bg-black/30 px-2.5 py-1.5 font-mono text-slate-100"
            />
          </label>

          <label className="block space-y-1">
            <span className="text-slate-400">Response Format</span>
            <select
              value={responseFormat}
              onChange={(e) => setResponseFormat(e.target.value as 'text' | 'json_object' | 'json_schema')}
              className="w-full rounded-lg border border-white/[0.1] bg-[#0c111d] px-2.5 py-1.5 text-slate-100"
            >
              <option value="text">Text / Markdown</option>
              <option value="json_object">Strict JSON Object</option>
              <option value="json_schema">Custom JSON Schema</option>
            </select>
          </label>

          {responseFormat === 'json_schema' && (
            <label className="block space-y-1">
              <span className="text-slate-400">JSON Schema</span>
              <textarea
                rows={5}
                value={jsonSchemaStr}
                onChange={(e) => setJsonSchemaStr(e.target.value)}
                spellCheck={false}
                className="w-full rounded-xl border border-white/[0.08] bg-black/30 p-2 font-mono text-[11px] text-sky-200 outline-none focus:border-sky-400/50"
              />
            </label>
          )}

          <label className="block space-y-1">
            <span className="text-slate-400">Tools (OpenAI JSON array)</span>
            <textarea
              rows={4}
              value={toolsJsonStr}
              onChange={(e) => setToolsJsonStr(e.target.value)}
              placeholder='[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]'
              spellCheck={false}
              className="w-full rounded-xl border border-white/[0.08] bg-black/30 p-2 font-mono text-[11px] text-slate-200 outline-none focus:border-sky-400/50"
            />
          </label>

          {loras.length > 0 && (
            <label className="block space-y-1">
              <span className="text-slate-400">LoRA Adapter</span>
              <select
                value={selectedLora}
                onChange={(e) => setSelectedLora(e.target.value)}
                className="w-full rounded-lg border border-white/[0.1] bg-[#0c111d] px-2.5 py-1.5 text-slate-100"
              >
                <option value="">None (Base model)</option>
                {loras.map((l) => (
                  <option key={l.id} value={l.id}>
                    {l.id}
                  </option>
                ))}
              </select>
            </label>
          )}
          </aside>
        </>
      )}
    </div>
  );
};
