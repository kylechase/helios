import React, { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { ActionEvent } from '@openuidev/react-lang';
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
  BarChart3,
  Brain,
  Check,
  ChevronDown,
  ChevronRight,
  Code2,
  Columns2,
  Copy,
  Cpu,
  Database,
  FormInput,
  ImagePlus,
  LayoutGrid,
  Loader2,
  PanelLeft,
  PanelRight,
  Plus,
  RotateCcw,
  Send,
  SlidersHorizontal,
  Square,
  Table2,
  Trash2,
  X,
} from 'lucide-react';
import { getInferenceAuthHeaders, heliosApi } from '../lib/api';
import { splitModelDisplayName } from '../lib/modelFormat';
import {
  type ChatAttachment,
  type ChatMessageItem,
  type ChatSession,
  type ChatTurnStats,
  deleteChatSession,
  listChatSessions,
  saveChatSession,
} from '../lib/chatDb';
import {
  OPENUI_STARTER_PROMPTS,
  formatOpenUIActionMessage,
} from '../lib/openuiMeta';
import { ArenaCompare } from '../components/ArenaCompare';
import type { ManagedModel } from '../types/helios';

const LazyOpenUIMessage = lazy(() =>
  import('../components/OpenUIRenderer').then((m) => ({ default: m.OpenUIMessage }))
);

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

function isChatModel(m: ManagedModel): boolean {
  if (m.runner === 'proxy') return false;
  if (m.capabilities.image_gen || m.capabilities.audio || m.capabilities.embed) return false;
  if (m.id.includes('mirage') || m.id.includes('decider')) return false;
  return true;
}

function pickLoadedChatModel(chatModels: ManagedModel[]): ManagedModel | undefined {
  return (
    chatModels.find((m) => m.runner !== 'npu' && m.state === 'ready') ||
    chatModels.find((m) => m.runner !== 'npu' && m.state === 'loading') ||
    chatModels.find((m) => m.state === 'ready') ||
    chatModels.find((m) => m.runner !== 'npu') ||
    chatModels[0]
  );
}

function getDefaultOpenUIMode(): boolean {
  try {
    const saved = localStorage.getItem('helios_openui_mode');
    return saved === null ? true : saved === '1';
  } catch {
    return true;
  }
}

export const Playground: React.FC<PlaygroundProps> = ({ models, initialModel, onModelSelected }) => {
  const chatModels = useMemo(() => models.filter(isChatModel), [models]);
  const loadedChatModel = useMemo(() => pickLoadedChatModel(chatModels), [chatModels]);

  const [sessions, setSessions] = useState<ChatSession[]>([]);
  const [activeId, setActiveId] = useState<string>('');
  const [selectedModel, setSelectedModel] = useState<string>(
    () => initialModel || pickLoadedChatModel(models.filter(isChatModel))?.id || ''
  );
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
  const [arenaMode, setArenaMode] = useState(false);

  // Drawers (auto-collapse history until there are saved messages or multiple sessions)
  const [showHistory, setShowHistory] = useState(false);
  const [showParams, setShowParams] = useState(false);
  const [streaming, setStreaming] = useState(false);
  const [expandedThink, setExpandedThink] = useState<Record<string, boolean>>({});
  const [openuiMode, setOpenuiMode] = useState<boolean>(getDefaultOpenUIMode);
  const [showOpenUISource, setShowOpenUISource] = useState<Record<string, boolean>>({});
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const endRef = useRef<HTMLDivElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const composerRef = useRef<HTMLTextAreaElement | null>(null);
  const messagesRef = useRef<ChatMessageItem[]>(messages);
  messagesRef.current = messages;
  const streamingRef = useRef<boolean>(streaming);
  streamingRef.current = streaming;
  const userPickedModelRef = useRef<boolean>(Boolean(initialModel));

  useEffect(() => {
    if (initialModel) {
      userPickedModelRef.current = true;
      setSelectedModel(initialModel);
    }
  }, [initialModel]);

  // Default to the currently loaded model (and follow newly loaded models until the user manually picks one)
  useEffect(() => {
    if (!loadedChatModel) return;
    if (!selectedModel || !userPickedModelRef.current) {
      if (selectedModel !== loadedChatModel.id) {
        setSelectedModel(loadedChatModel.id);
      }
    }
  }, [loadedChatModel, selectedModel]);

  useEffect(() => {
    listChatSessions().then((list) => {
      setSessions(list);
      if (list.length > 0) {
        setActiveId(list[0].id);
        setMessages(list[0].messages);
        setSystemPrompt(list[0].systemPrompt || '');
        if (list.length > 1 || list[0].messages.length > 0) {
          if (typeof window !== 'undefined' && window.innerWidth >= 1024) {
            setShowHistory(true);
          }
        }
        if (list[0].messages.length > 0 && list[0].openuiMode !== undefined) {
          setOpenuiMode(list[0].openuiMode);
        } else {
          setOpenuiMode(getDefaultOpenUIMode());
        }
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

  // Auto-resize composer textarea cleanly
  useEffect(() => {
    const el = composerRef.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(160, Math.max(36, el.scrollHeight))}px`;
  }, [input]);

  const activeModelObj = models.find((m) => m.id === selectedModel);

  const createNewSession = () => {
    const id = `sess-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
    const defaultModel = loadedChatModel?.id || selectedModel || chatModels[0]?.id || 'qwen3.8-flash-next';
    const nextOpenUI = getDefaultOpenUIMode();
    userPickedModelRef.current = false;
    setSelectedModel(defaultModel);
    setOpenuiMode(nextOpenUI);
    const s: ChatSession = {
      id,
      title: 'New conversation',
      model: defaultModel,
      systemPrompt: '',
      openuiMode: nextOpenUI,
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
    setOpenuiMode(Boolean(s.openuiMode));
    if (!loadedChatModel && s.model) setSelectedModel(s.model);
  };

  const toggleOpenUIMode = () => {
    setOpenuiMode((prev) => {
      const next = !prev;
      try {
        localStorage.setItem('helios_openui_mode', next ? '1' : '0');
      } catch {
        // ignore storage errors
      }
      if (activeId) {
        setSessions((list) =>
          list.map((s) => {
            if (s.id !== activeId) return s;
            const updated: ChatSession = { ...s, openuiMode: next };
            saveChatSession(updated);
            return updated;
          })
        );
      }
      return next;
    });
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
          setOpenuiMode(Boolean(next[0].openuiMode));
        } else {
          setActiveId('');
          setMessages([]);
        }
      }
      return next;
    });
  };

  const persistMessages = (nextMsgs: ChatMessageItem[], modelUsed: string, openuiFlag = openuiMode) => {
    const firstUser = nextMsgs.find((m) => m.role === 'user');
    const title = firstUser ? firstUser.content.slice(0, 42) || 'Image prompt' : 'New conversation';
    const sess: ChatSession = {
      id: activeId || `sess-${Date.now()}`,
      title,
      model: modelUsed,
      systemPrompt,
      openuiMode: openuiFlag,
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

  const runCompletion = async (convoBefore: ChatMessageItem[], useOpenUI = openuiMode) => {
    const modelId = selectedModel || loadedChatModel?.id || chatModels[0]?.id || 'qwen3.8-flash-next';
    setErrorMsg(null);

    const asstId = `m-${Date.now()}-a`;
    const asstMsg: ChatMessageItem = {
      id: asstId,
      role: 'assistant',
      content: '',
      reasoning: '',
      model: modelId,
      format: useOpenUI ? 'openui' : 'markdown',
      createdAt: Date.now(),
    };
    const withAsst = [...convoBefore, asstMsg];
    setMessages(withAsst);
    setStreaming(true);

    const apiMessages: Record<string, unknown>[] = [];
    if (useOpenUI) {
      const { buildOpenUISystemPrompt } = await import('../lib/openui');
      apiMessages.push({
        role: 'system',
        content: buildOpenUISystemPrompt(systemPrompt, activeModelObj?.context_length),
      });
    } else if (systemPrompt.trim()) {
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
    if (!useOpenUI && responseFormat === 'json_object') {
      body.response_format = { type: 'json_object' };
    } else if (!useOpenUI && responseFormat === 'json_schema') {
      try {
        body.response_format = {
          type: 'json_schema',
          json_schema: { name: 'helios_schema', strict: true, schema: JSON.parse(jsonSchemaStr) },
        };
      } catch {
        setErrorMsg('Invalid JSON Schema syntax in Params drawer.');
        setStreaming(false);
        return;
      }
    }
    if (toolsJsonStr.trim()) {
      try {
        const parsedTools = JSON.parse(toolsJsonStr);
        if (Array.isArray(parsedTools) && parsedTools.length > 0) body.tools = parsedTools;
      } catch {
        setErrorMsg('Invalid Tools JSON array in Params drawer.');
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
        credentials: 'same-origin',
        headers: { 'Content-Type': 'application/json', ...getInferenceAuthHeaders() },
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
      persistMessages(finalArr, modelId, useOpenUI);
    } catch (e) {
      if ((e as Error).name !== 'AbortError') {
        setErrorMsg(e instanceof Error ? e.message : String(e));
      } else {
        persistMessages(
          withAsst.map((m) => (m.id === asstId ? { ...m, content: contentAcc, reasoning: reasonAcc } : m)),
          modelId,
          useOpenUI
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

  const handleOpenUIAction = useCallback(
    (event: ActionEvent) => {
      if (streamingRef.current) return;
      const promptText = formatOpenUIActionMessage(event);
      if (!promptText) return;
      const userMsg: ChatMessageItem = {
        id: `m-${Date.now()}-u`,
        role: 'user',
        content: promptText,
        createdAt: Date.now(),
      };
      void runCompletion([...messagesRef.current, userMsg], true);
    },
    [selectedModel, chatModels, systemPrompt, activeModelObj, temperature, topP, topK, minP, maxTokens, effort, toolsJsonStr, selectedLora, activeId]
  );

  const handleOpenUIStateUpdate = useCallback(
    (msgId: string, nextState: Record<string, unknown>) => {
      setMessages((prev) => {
        const updated = prev.map((m) => (m.id === msgId ? { ...m, openuiState: nextState } : m));
        if (activeId) {
          setSessions((list) =>
            list.map((s) => {
              if (s.id !== activeId) return s;
              const nextSess: ChatSession = { ...s, messages: updated };
              saveChatSession(nextSess);
              return nextSess;
            })
          );
        }
        return updated;
      });
    },
    [activeId]
  );

  const wideLayout = openuiMode || messages.some((m) => m.format === 'openui');
  const activeModelParts = useMemo(
    () => splitModelDisplayName(activeModelObj?.display_name, selectedModel || 'Start a conversation', { omitCtx: true }),
    [activeModelObj?.display_name, selectedModel]
  );
  const starterCards = openuiMode
    ? [
        { label: 'Table', icon: Table2, prompt: OPENUI_STARTER_PROMPTS[0] },
        { label: 'Dashboard', icon: BarChart3, prompt: OPENUI_STARTER_PROMPTS[1] },
        { label: 'Form', icon: FormInput, prompt: OPENUI_STARTER_PROMPTS[2] },
      ]
    : [
        { label: 'Systems', icon: Code2, prompt: 'Write a lock-free ring buffer in C++20 with unit tests' },
        { label: 'Architecture', icon: Cpu, prompt: 'Explain Gated DeltaNet vs full attention memory scaling at 262K ctx' },
        { label: 'Database', icon: Database, prompt: 'Review a SQL query for index usage and locking bottlenecks' },
      ];

  return (
    <div className="relative flex flex-1 min-h-0 w-full overflow-hidden">
      {/* Left History Drawer */}
      {showHistory && (
        <>
          <div
            className="fixed inset-0 z-30 bg-black/55 backdrop-blur-xs lg:hidden"
            onClick={() => setShowHistory(false)}
          />
          <aside
            aria-label="Conversation history"
            className="fixed inset-y-0 left-0 z-40 flex w-60 shrink-0 flex-col border-r lg:static lg:z-auto"
            style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-subtle)' }}
          >
            <div
              className="flex items-center justify-between px-3.5 py-2.5 border-b"
              style={{ borderColor: 'var(--border-subtle)' }}
            >
              <span className="text-[13px] font-semibold">History</span>
              <div className="flex items-center gap-1.5">
                <button
                  onClick={() => {
                    createNewSession();
                    if (window.innerWidth < 1024) setShowHistory(false);
                  }}
                  className="h-btn h-btn-secondary px-2 py-1 text-[12px]"
                >
                  <Plus className="h-3.5 w-3.5" /> New
                </button>
                <button
                  onClick={() => setShowHistory(false)}
                  aria-label="Close history"
                  className="lg:hidden h-btn h-btn-ghost p-1"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
            </div>

            <div className="flex-1 overflow-y-auto p-2 space-y-0.5">
              {sessions.map((s) => {
                const active = s.id === activeId;
                return (
                  <div
                    key={s.id}
                    onClick={() => {
                      openSession(s);
                      if (window.innerWidth < 1024) setShowHistory(false);
                    }}
                    className="group flex items-center justify-between rounded-md px-2.5 py-2 cursor-pointer transition-colors"
                    style={{
                      backgroundColor: active ? 'var(--bg-elevated)' : 'transparent',
                      color: active ? 'var(--ink)' : 'var(--ink-secondary)',
                    }}
                  >
                    <div className="min-w-0">
                      <div className="truncate text-[13px] font-medium">{s.title}</div>
                      <div className="flex items-center gap-1.5 min-w-0">
                        <span className="truncate font-mono text-[12px]" style={{ color: 'var(--ink-muted)' }}>
                          {s.model}
                        </span>
                        {s.openuiMode && (
                          <span
                            className="shrink-0 rounded px-1.5 py-0.5 font-mono text-[12px] font-medium"
                            style={{
                              backgroundColor: 'var(--accent-soft)',
                              color: 'var(--accent-text)',
                            }}
                          >
                            UI
                          </span>
                        )}
                      </div>
                    </div>
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        removeSession(s.id);
                      }}
                      aria-label={`Delete conversation ${s.title}`}
                      className="opacity-70 lg:opacity-0 group-hover:opacity-100 h-btn h-btn-ghost p-1"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                );
              })}
            </div>
          </aside>
        </>
      )}

      {/* Main Chat Column */}
      <div
        className="flex flex-1 flex-col min-w-0 min-h-0 overflow-hidden"
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault();
          if (e.dataTransfer.files?.length) addImageFiles(e.dataTransfer.files);
        }}
      >
        {/* Compact Single-Row Toolbar */}
        <header
          className="shrink-0 flex items-center justify-between gap-2 border-b px-3 sm:px-4 py-2"
          style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-subtle)' }}
        >
          <div className="flex items-center gap-2 min-w-0 flex-1">
            <button
              onClick={() => setShowHistory((v) => !v)}
              aria-label="Toggle conversation history"
              title="Conversations"
              className="h-btn h-btn-secondary p-1.5 shrink-0"
            >
              <PanelLeft className="h-4 w-4" />
            </button>

            {!arenaMode ? (
              <div className="flex items-center gap-2 min-w-0 flex-1">
                <select
                  value={selectedModel}
                  aria-label="Select chat model"
                  onChange={(e) => {
                    userPickedModelRef.current = true;
                    setSelectedModel(e.target.value);
                    onModelSelected?.(e.target.value);
                  }}
                  className="h-input min-w-0 max-w-[230px] sm:max-w-sm truncate px-2.5 py-1.5 font-medium"
                >
                  {chatModels.map((m) => (
                    <option key={m.id} value={m.id}>
                      {splitModelDisplayName(m.display_name, m.id).title}
                    </option>
                  ))}
                  {chatModels.length === 0 && <option value="qwen3.8-flash-next">qwen3.8-flash-next</option>}
                </select>

                {activeModelObj && (
                  <span
                    className="hidden sm:inline-flex items-center gap-1.5 font-mono text-[12px] shrink-0"
                    style={{
                      color:
                        activeModelObj.state === 'ready'
                          ? 'var(--status-ok-text)'
                          : activeModelObj.state === 'loading' || activeModelObj.state === 'evicting'
                            ? 'var(--accent-text)'
                            : 'var(--ink-muted)',
                    }}
                  >
                    <span
                      className="h-2 w-2 rounded-full"
                      style={{
                        backgroundColor:
                          activeModelObj.state === 'ready'
                            ? 'var(--status-ok)'
                            : activeModelObj.state === 'loading' || activeModelObj.state === 'evicting'
                              ? 'var(--accent)'
                              : 'var(--ink-muted)',
                      }}
                    />
                    {activeModelObj.state === 'loading'
                      ? `${activeModelObj.load_pct}%`
                      : activeModelObj.state === 'unloaded'
                        ? 'Auto-swap'
                        : 'Ready'}
                  </span>
                )}
              </div>
            ) : (
              <span className="text-[14px] font-semibold tracking-tight">Model Arena</span>
            )}
          </div>

          <div className="flex items-center gap-2 shrink-0">
            {/* Clean Chat | Arena segmented switch */}
            <div
              className="inline-flex items-center rounded-md border p-0.5 text-[12.5px]"
              style={{ borderColor: 'var(--border-subtle)', backgroundColor: 'var(--bg-canvas)' }}
              role="group"
              aria-label="Workspace mode"
            >
              <button
                type="button"
                onClick={() => setArenaMode(false)}
                className="rounded px-2.5 py-1 transition-colors cursor-pointer"
                style={{
                  backgroundColor: !arenaMode ? 'var(--bg-elevated)' : 'transparent',
                  color: !arenaMode ? 'var(--ink)' : 'var(--ink-muted)',
                  fontWeight: !arenaMode ? 600 : 400,
                }}
              >
                Chat
              </button>
              <button
                type="button"
                onClick={() => setArenaMode(true)}
                className="inline-flex items-center gap-1.5 rounded px-2.5 py-1 transition-colors cursor-pointer"
                style={{
                  backgroundColor: arenaMode ? 'var(--bg-elevated)' : 'transparent',
                  color: arenaMode ? 'var(--accent-text)' : 'var(--ink-muted)',
                  fontWeight: arenaMode ? 600 : 400,
                }}
                title="Side-by-side Model Arena (Sequential VRAM-safe or Parallel A/B compare)"
              >
                <Columns2 className="h-3.5 w-3.5" />
                Arena
              </button>
            </div>

            <button
              onClick={() => setShowParams((v) => !v)}
              aria-label="Toggle inference parameters"
              className="h-btn h-btn-secondary px-2.5 py-1.5 text-[12.5px]"
              style={
                showParams
                  ? {
                      backgroundColor: 'var(--accent-soft)',
                      borderColor: 'var(--accent-border)',
                      color: 'var(--accent-text)',
                    }
                  : undefined
              }
            >
              <SlidersHorizontal className="h-3.5 w-3.5" />
              <span className="hidden md:inline">Params</span>
            </button>
          </div>
        </header>

        {/* Inline Hot-Swap Progress */}
        {activeModelObj &&
          (activeModelObj.state === 'loading' ||
            activeModelObj.state === 'evicting' ||
            activeModelObj.state === 'compacting') && (
            <div
              className="border-b px-4 py-2 text-[12px]"
              style={{
                backgroundColor: 'var(--accent-soft)',
                borderColor: 'var(--accent-border)',
                color: 'var(--accent-text)',
              }}
            >
              <div className="flex items-center justify-between mb-1">
                <span className="flex items-center gap-2">
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  Loading <strong>{activeModelObj.display_name || activeModelObj.id}</strong> — {activeModelObj.load_stage}
                </span>
                <span className="font-mono tabular-nums">{activeModelObj.load_pct}%</span>
              </div>
              <div className="h-1 w-full overflow-hidden rounded-full" style={{ backgroundColor: 'var(--bg-elevated)' }}>
                <div
                  className="h-full transition-all duration-300"
                  style={{ width: `${Math.max(6, activeModelObj.load_pct)}%`, backgroundColor: 'var(--accent)' }}
                />
              </div>
            </div>
          )}

        {/* Arena Compare Mode vs Standard Chat */}
        {arenaMode ? (
          <ArenaCompare
            models={models}
            initialModelA={selectedModel}
            temperature={temperature}
            maxTokens={maxTokens}
            systemPrompt={systemPrompt}
          />
        ) : (
          <>
        {/* Messages */}
        <div className="flex-1 overflow-y-auto px-4 sm:px-6 py-6 flex flex-col">
          <div className={`mx-auto w-full ${wideLayout ? 'max-w-[920px]' : 'max-w-[720px]'} ${messages.length === 0 ? 'my-auto' : ''} space-y-5 transition-[max-width] duration-200`}>
            {messages.length === 0 && (
              <div className="py-6 sm:py-8 space-y-5">
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <h2 className="text-[20px] font-semibold tracking-tight">
                      {activeModelParts.title}
                    </h2>
                    {openuiMode && (
                      <span
                        className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 font-mono text-[12px] font-medium border shrink-0"
                        style={{
                          backgroundColor: 'var(--accent-soft)',
                          borderColor: 'var(--accent-border)',
                          color: 'var(--accent-text)',
                        }}
                      >
                        <LayoutGrid className="h-3 w-3" />
                        OpenUI
                      </span>
                    )}
                  </div>
                  <p className="mt-1 text-[13px] font-mono" style={{ color: 'var(--ink-muted)' }}>
                    {activeModelObj
                      ? [
                          activeModelObj.id,
                          ...activeModelParts.specs,
                          `${Math.round(activeModelObj.context_length / 1024)}K ctx`,
                          `reasoning ${effort}`,
                          openuiMode ? 'generative UI' : '',
                        ]
                          .filter(Boolean)
                          .join(' · ')
                      : openuiMode
                        ? 'OpenUI streaming generative UI chat'
                        : 'Local OpenAI-compatible streaming chat'}
                  </p>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
                  {starterCards.map(({ label, icon: Icon, prompt }) => (
                    <button
                      key={prompt}
                      onClick={() => setInput(prompt)}
                      className="h-panel p-3.5 text-left transition-colors hover:border-[var(--border-strong)] hover:bg-[var(--bg-elevated)] cursor-pointer space-y-2"
                    >
                      <div
                        className="inline-flex items-center gap-1.5 font-mono text-[12px] font-medium"
                        style={{ color: 'var(--accent-text)' }}
                      >
                        <Icon className="h-3.5 w-3.5 shrink-0" />
                        {label}
                      </div>
                      <div className="text-[13px] leading-snug" style={{ color: 'var(--ink-secondary)' }}>
                        {prompt}
                      </div>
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
                    className={`rounded-[10px] border px-4 py-3 ${
                      isUser ? 'max-w-[88%] sm:max-w-[78%]' : 'w-full'
                    }`}
                    style={
                      isUser
                        ? {
                            backgroundColor: 'var(--bg-elevated)',
                            borderColor: 'var(--border-strong)',
                          }
                        : {
                            backgroundColor: 'var(--bg-surface)',
                            borderColor: 'var(--border-subtle)',
                          }
                    }
                  >
                    {/* Vision thumbnails */}
                    {m.images && m.images.length > 0 && (
                      <div className="mb-2.5 flex flex-wrap gap-2">
                        {m.images.map((im) => (
                          <img
                            key={im.id}
                            src={im.dataUrl}
                            alt={im.name}
                            className="max-h-48 rounded-md border object-contain"
                            style={{ borderColor: 'var(--border-subtle)' }}
                          />
                        ))}
                      </div>
                    )}

                    {/* Reasoning Trace */}
                    {!isUser && m.reasoning && (
                      <div
                        className="mb-3 rounded-md border overflow-hidden"
                        style={{
                          backgroundColor: 'var(--bg-elevated)',
                          borderColor: 'var(--border-subtle)',
                        }}
                      >
                        <button
                          onClick={() => setExpandedThink((prev) => ({ ...prev, [m.id]: !thinkOpen }))}
                          className="flex w-full items-center justify-between px-3 py-1.5 text-[12px] font-medium cursor-pointer"
                          style={{ color: 'var(--ink-secondary)' }}
                        >
                          <span className="flex items-center gap-1.5">
                            <Brain className="h-3.5 w-3.5" style={{ color: 'var(--accent-text)' }} />
                            Reasoning ({m.reasoning.length} chars)
                            {streaming && !m.content && <Loader2 className="h-3 w-3 animate-spin ml-1" />}
                          </span>
                          {thinkOpen ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
                        </button>
                        {thinkOpen && (
                          <div
                            className="border-t px-3 py-2.5 text-[12.5px] whitespace-pre-wrap font-mono leading-relaxed max-h-72 overflow-y-auto"
                            style={{
                              borderColor: 'var(--border-subtle)',
                              color: 'var(--ink-secondary)',
                            }}
                          >
                            {m.reasoning}
                          </div>
                        )}
                      </div>
                    )}

                    {/* Body */}
                    {isUser ? (
                      <div className="whitespace-pre-wrap text-[14.5px] leading-relaxed">{m.content}</div>
                    ) : m.content ? (
                      m.format === 'openui' ? (
                        <Suspense
                          fallback={
                            <div className="flex items-center gap-2 text-[13px]" style={{ color: 'var(--ink-muted)' }}>
                              <Loader2 className="h-3.5 w-3.5 animate-spin" style={{ color: 'var(--accent-text)' }} />
                              Loading OpenUI runtime...
                            </div>
                          }
                        >
                          <LazyOpenUIMessage
                            content={m.content}
                            isStreaming={streaming && messages[messages.length - 1]?.id === m.id}
                            showSource={Boolean(showOpenUISource[m.id])}
                            initialState={m.openuiState}
                            onStateUpdate={(st) => handleOpenUIStateUpdate(m.id, st)}
                            onAction={handleOpenUIAction}
                            renderFallbackMarkdown={(md) => (
                              <div
                                className="helios-prose"
                                dangerouslySetInnerHTML={{ __html: renderMarkdown(md) }}
                              />
                            )}
                          />
                        </Suspense>
                      ) : (
                        <div
                          className="helios-prose"
                          dangerouslySetInnerHTML={{ __html: renderMarkdown(m.content) }}
                        />
                      )
                    ) : streaming ? (
                      <div className="flex items-center gap-2 text-[13px]" style={{ color: 'var(--ink-muted)' }}>
                        <Loader2 className="h-3.5 w-3.5 animate-spin" style={{ color: 'var(--accent-text)' }} />
                        {m.format === 'openui' ? 'Generating OpenUI...' : 'Generating...'}
                      </div>
                    ) : null}

                    {/* Tool Calls */}
                    {m.tool_calls && m.tool_calls.length > 0 && (
                      <div className="mt-3 space-y-2">
                        {m.tool_calls.map((tc) => (
                          <div
                            key={tc.id}
                            className="rounded-md border p-2.5 font-mono text-[12px]"
                            style={{
                              backgroundColor: 'var(--bg-elevated)',
                              borderColor: 'var(--accent-border)',
                            }}
                          >
                            <div className="font-semibold" style={{ color: 'var(--accent-text)' }}>
                              tool_call: {tc.function.name}
                            </div>
                            <pre className="mt-1 overflow-x-auto" style={{ color: 'var(--ink-secondary)' }}>
                              {tc.function.arguments}
                            </pre>
                          </div>
                        ))}
                      </div>
                    )}

                    {/* Per-turn telemetry footer */}
                    {!isUser && (m.content || m.stats) && (
                      <div
                        className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t pt-2 text-[12px] font-mono tabular-nums"
                        style={{ borderColor: 'var(--border-subtle)', color: 'var(--ink-muted)' }}
                      >
                        <div className="flex flex-wrap items-center gap-3">
                          {m.model && <span style={{ color: 'var(--ink-secondary)' }}>{m.model}</span>}
                          {m.stats?.tg_tps !== undefined && m.stats.tg_tps > 0 && (
                            <span className="font-semibold" style={{ color: 'var(--accent-text)' }}>
                              {m.stats.tg_tps.toFixed(1)} tok/s
                            </span>
                          )}
                          {m.stats?.ttft_ms !== undefined && <span>TTFT {m.stats.ttft_ms.toFixed(0)} ms</span>}
                          {m.stats?.draft_n !== undefined && m.stats.draft_n > 0 && (
                            <span style={{ color: 'var(--status-ok-text)' }}>
                              draft {Math.round(((m.stats.draft_accepted || 0) / m.stats.draft_n) * 100)}%
                            </span>
                          )}
                          {m.stats?.cached_n !== undefined && m.stats.cached_n > 0 && (
                            <span>cached {m.stats.cached_n}t</span>
                          )}
                          {m.stats?.pred_n !== undefined && <span>{m.stats.pred_n} tok</span>}
                        </div>

                        <div className="flex items-center gap-3">
                          {m.format === 'openui' && m.content && (
                            <button
                              type="button"
                              onClick={() =>
                                setShowOpenUISource((prev) => ({ ...prev, [m.id]: !prev[m.id] }))
                              }
                              className="inline-flex items-center gap-1 hover:text-[var(--ink)] transition-colors cursor-pointer"
                              title={showOpenUISource[m.id] ? 'Show rendered OpenUI' : 'Inspect raw openui-lang source'}
                            >
                              {showOpenUISource[m.id] ? (
                                <>
                                  <LayoutGrid className="h-3.5 w-3.5" style={{ color: 'var(--accent-text)' }} />
                                  UI
                                </>
                              ) : (
                                <>
                                  <Code2 className="h-3.5 w-3.5" />
                                  Source
                                </>
                              )}
                            </button>
                          )}
                          {!streaming && messages[messages.length - 1]?.id === m.id && (
                            <button
                              onClick={regenerateLast}
                              className="inline-flex items-center gap-1 hover:text-[var(--ink)] transition-colors cursor-pointer"
                              title="Regenerate response"
                            >
                              <RotateCcw className="h-3.5 w-3.5" />
                              Retry
                            </button>
                          )}
                          <button
                            onClick={() => {
                              navigator.clipboard.writeText(m.content);
                              setCopiedId(m.id);
                              setTimeout(() => setCopiedId(null), 1500);
                            }}
                            className="inline-flex items-center gap-1 hover:text-[var(--ink)] transition-colors cursor-pointer"
                          >
                            {copiedId === m.id ? (
                              <Check className="h-3.5 w-3.5" style={{ color: 'var(--status-ok-text)' }} />
                            ) : (
                              <Copy className="h-3.5 w-3.5" />
                            )}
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
              <div
                role="alert"
                className="rounded-[10px] border px-4 py-3 text-[13px]"
                style={{
                  backgroundColor: 'var(--status-err-soft)',
                  borderColor: 'var(--status-err-border)',
                  color: 'var(--status-err-text)',
                }}
              >
                {errorMsg}
              </div>
            )}
            <div ref={endRef} />
          </div>
        </div>

        {/* Composer */}
        <div
          className="shrink-0 border-t px-3 sm:px-4 pt-2.5 pb-2.5 md:pb-[max(0.75rem,env(safe-area-inset-bottom))]"
          style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-subtle)' }}
        >
          <div className={`mx-auto ${wideLayout ? 'max-w-[920px]' : 'max-w-[720px]'} space-y-2 transition-[max-width] duration-200`}>
            {attachments.length > 0 && (
              <div className="flex flex-wrap gap-2">
                {attachments.map((im) => (
                  <div key={im.id} className="relative">
                    <img
                      src={im.dataUrl}
                      alt={im.name}
                      className="h-14 w-14 rounded-md border object-cover"
                      style={{ borderColor: 'var(--border-strong)' }}
                    />
                    <button
                      onClick={() => setAttachments((prev) => prev.filter((x) => x.id !== im.id))}
                      aria-label={`Remove ${im.name}`}
                      className="absolute -right-1.5 -top-1.5 rounded-full p-0.5 text-white cursor-pointer"
                      style={{ backgroundColor: 'var(--status-err)' }}
                    >
                      <X className="h-3 w-3" />
                    </button>
                  </div>
                ))}
              </div>
            )}

            <div
              className="rounded-[10px] border p-2.5 space-y-2 transition-colors focus-within:border-[var(--accent)]"
              style={{ backgroundColor: 'var(--bg-input)', borderColor: 'var(--border-strong)' }}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                multiple
                className="hidden"
                onChange={(e) => e.target.files && addImageFiles(e.target.files)}
              />

              <textarea
                ref={composerRef}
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
                aria-label="Message input"
                placeholder={
                  openuiMode
                    ? 'Ask for charts, tables, forms, or interactive cards... (Shift+Enter for newline)'
                    : 'Message... (Shift+Enter for newline, paste or drop images)'
                }
                className="w-full max-h-40 resize-none bg-transparent px-1 py-1 text-[14px] outline-none"
                style={{ color: 'var(--ink)' }}
              />

              <div className="flex items-center justify-between gap-2 pt-1">
                <div className="flex items-center gap-1 sm:gap-1.5 min-w-0">
                  <button
                    onClick={() => fileInputRef.current?.click()}
                    aria-label="Attach image"
                    title="Attach image (or paste / drag-drop)"
                    className="h-btn h-btn-ghost p-1.5 shrink-0"
                  >
                    <ImagePlus className="h-4 w-4" />
                  </button>

                  <label className="inline-flex items-center gap-1 rounded-md border px-1.5 sm:px-2 py-1 text-[12px] shrink-0" style={{ borderColor: 'var(--border-subtle)', backgroundColor: 'var(--bg-surface)', color: 'var(--ink-secondary)' }}>
                    <Brain className="h-3.5 w-3.5 shrink-0" style={{ color: 'var(--ink-muted)' }} />
                    <select
                      value={effort}
                      aria-label="Reasoning effort"
                      onChange={(e) => setEffort(e.target.value as (typeof EFFORTS)[number])}
                      className="bg-transparent font-mono text-[12px] capitalize outline-none cursor-pointer"
                      style={{ color: 'var(--ink)' }}
                    >
                      {EFFORTS.map((ef) => (
                        <option key={ef} value={ef} style={{ backgroundColor: 'var(--bg-surface)', color: 'var(--ink)' }}>
                          Think: {ef}
                        </option>
                      ))}
                    </select>
                  </label>

                  <button
                    type="button"
                    onClick={toggleOpenUIMode}
                    aria-pressed={openuiMode}
                    aria-label="Toggle OpenUI generative UI mode"
                    title={
                      openuiMode
                        ? 'OpenUI generative UI active — click to switch back to Markdown'
                        : 'Enable OpenUI generative UI (interactive cards, charts, tables & forms)'
                    }
                    className="h-btn h-btn-ghost px-1.5 sm:px-2 py-1 text-[12px] shrink-0"
                    style={
                      openuiMode
                        ? {
                            backgroundColor: 'var(--accent-soft)',
                            color: 'var(--accent-text)',
                          }
                        : { color: 'var(--ink-muted)' }
                    }
                  >
                    <LayoutGrid className="h-3.5 w-3.5" />
                    OpenUI
                  </button>
                </div>

                {streaming ? (
                  <button onClick={stopStreaming} className="h-btn h-btn-danger px-2.5 sm:px-3 py-1.5 shrink-0">
                    <Square className="h-3.5 w-3.5 fill-current" /> Stop
                  </button>
                ) : (
                  <button
                    onClick={sendMessage}
                    disabled={!input.trim() && attachments.length === 0}
                    className="h-btn h-btn-primary px-3 sm:px-3.5 py-1.5 shrink-0"
                  >
                    <Send className="h-3.5 w-3.5" /> Send
                  </button>
                )}
              </div>
            </div>
          </div>
        </div>
          </>
        )}
      </div>

      {/* Right Parameters Drawer */}
      {showParams && (
        <>
          <div
            className="fixed inset-0 z-30 bg-black/55 backdrop-blur-xs lg:hidden"
            onClick={() => setShowParams(false)}
          />
          <aside
            aria-label="Inference parameters"
            className="fixed inset-y-0 right-0 z-40 w-72 max-w-[86vw] shrink-0 border-l p-4 overflow-y-auto space-y-4 text-[13px] lg:static lg:z-auto"
            style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-subtle)' }}
          >
            <div className="flex items-center justify-between">
              <span className="font-semibold">Parameters</span>
              <button
                onClick={() => setShowParams(false)}
                aria-label="Close parameters"
                className="h-btn h-btn-ghost p-1"
              >
                <PanelRight className="h-4 w-4" />
              </button>
            </div>

            <div
              className="rounded-md border p-2.5 space-y-1.5"
              style={{
                backgroundColor: openuiMode ? 'var(--accent-soft)' : 'var(--bg-elevated)',
                borderColor: openuiMode ? 'var(--accent-border)' : 'var(--border-subtle)',
              }}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="flex items-center gap-1.5 text-[12.5px] font-medium">
                  <LayoutGrid
                    className="h-3.5 w-3.5"
                    style={{ color: openuiMode ? 'var(--accent-text)' : 'var(--ink-muted)' }}
                  />
                  OpenUI Generative UI
                </span>
                <button
                  type="button"
                  onClick={toggleOpenUIMode}
                  aria-pressed={openuiMode}
                  className="h-btn px-2 py-1 text-[12px]"
                  style={
                    openuiMode
                      ? {
                          backgroundColor: 'var(--accent)',
                          color: 'var(--accent-ink)',
                          fontWeight: 600,
                        }
                      : {
                          backgroundColor: 'var(--bg-surface)',
                          color: 'var(--ink-secondary)',
                          border: '1px solid var(--border-subtle)',
                        }
                  }
                >
                  {openuiMode ? 'On' : 'Off'}
                </button>
              </div>
              <p className="text-[12px] leading-snug" style={{ color: 'var(--ink-secondary)' }}>
                {openuiMode
                  ? 'Injects the openuiChatLibrary prompt so the model streams interactive cards, charts, tables, and forms. JSON response_format is bypassed while active.'
                  : 'Switch on to let the model respond with live interactive OpenUI components instead of plain Markdown.'}
              </p>
            </div>

            <label className="block space-y-1">
              <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>
                {openuiMode ? 'Additional system prompt' : 'System prompt'}
              </span>
              <textarea
                rows={4}
                value={systemPrompt}
                onChange={(e) => setSystemPrompt(e.target.value)}
                placeholder={
                  openuiMode
                    ? 'Optional extra instructions appended after the OpenUI schema...'
                    : 'Optional system instructions...'
                }
                className="h-input w-full p-2"
              />
            </label>

            <label className="block space-y-1">
              <div className="flex justify-between text-[12px]">
                <span style={{ color: 'var(--ink-secondary)' }}>Temperature</span>
                <span className="font-mono tabular-nums" style={{ color: 'var(--accent-text)' }}>
                  {temperature.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min="0"
                max="1.5"
                step="0.05"
                value={temperature}
                onChange={(e) => setTemperature(Number(e.target.value))}
                className="w-full"
                style={{ accentColor: 'var(--accent)' }}
              />
            </label>

            <label className="block space-y-1">
              <div className="flex justify-between text-[12px]">
                <span style={{ color: 'var(--ink-secondary)' }}>Top-P</span>
                <span className="font-mono tabular-nums" style={{ color: 'var(--accent-text)' }}>
                  {topP.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min="0.1"
                max="1"
                step="0.05"
                value={topP}
                onChange={(e) => setTopP(Number(e.target.value))}
                className="w-full"
                style={{ accentColor: 'var(--accent)' }}
              />
            </label>

            <div className="grid grid-cols-2 gap-2">
              <label className="space-y-1">
                <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Top-K</span>
                <input
                  type="number"
                  value={topK}
                  onChange={(e) => setTopK(Number(e.target.value))}
                  className="h-input w-full px-2 py-1.5 font-mono tabular-nums"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Min-P</span>
                <input
                  type="number"
                  step="0.01"
                  value={minP}
                  onChange={(e) => setMinP(Number(e.target.value))}
                  className="h-input w-full px-2 py-1.5 font-mono tabular-nums"
                />
              </label>
            </div>

            <label className="block space-y-1">
              <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Max tokens</span>
              <input
                type="number"
                step="256"
                value={maxTokens}
                onChange={(e) => setMaxTokens(Number(e.target.value))}
                className="h-input w-full px-2.5 py-1.5 font-mono tabular-nums"
              />
            </label>

            <label className="block space-y-1">
              <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Response format</span>
              <select
                value={responseFormat}
                onChange={(e) => setResponseFormat(e.target.value as 'text' | 'json_object' | 'json_schema')}
                className="h-input w-full px-2.5 py-1.5"
              >
                <option value="text">Text / Markdown</option>
                <option value="json_object">Strict JSON object</option>
                <option value="json_schema">Custom JSON Schema</option>
              </select>
            </label>

            {responseFormat === 'json_schema' && (
              <label className="block space-y-1">
                <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>JSON Schema</span>
                <textarea
                  rows={5}
                  value={jsonSchemaStr}
                  onChange={(e) => setJsonSchemaStr(e.target.value)}
                  spellCheck={false}
                  className="h-input w-full p-2 font-mono text-[12px]"
                />
              </label>
            )}

            <label className="block space-y-1">
              <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>Tools (JSON array)</span>
              <textarea
                rows={4}
                value={toolsJsonStr}
                onChange={(e) => setToolsJsonStr(e.target.value)}
                placeholder='[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]'
                spellCheck={false}
                className="h-input w-full p-2 font-mono text-[12px]"
              />
            </label>

            {loras.length > 0 && (
              <label className="block space-y-1">
                <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>LoRA adapter</span>
                <select
                  value={selectedLora}
                  onChange={(e) => setSelectedLora(e.target.value)}
                  className="h-input w-full px-2.5 py-1.5"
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
