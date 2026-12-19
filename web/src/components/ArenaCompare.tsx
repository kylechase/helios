import React, { useMemo, useRef, useState } from 'react';
import { marked } from 'marked';
import {
  Check,
  Columns2,
  Loader2,
  RotateCcw,
  Send,
  ShieldCheck,
  Square,
  Trophy,
  Zap,
} from 'lucide-react';
import { getInferenceAuthHeaders } from '../lib/api';
import type { ManagedModel } from '../types/helios';

interface ArenaSideResult {
  model: string;
  status: 'idle' | 'queued' | 'streaming' | 'done' | 'error';
  content: string;
  reasoning: string;
  error?: string;
  ttftMs?: number;
  totalMs?: number;
  tps?: number;
  promptTokens?: number;
  completionTokens?: number;
}

interface ArenaTurn {
  id: string;
  prompt: string;
  a: ArenaSideResult;
  b: ArenaSideResult;
}

interface ArenaCompareProps {
  models: ManagedModel[];
  initialModelA?: string;
  temperature: number;
  maxTokens: number;
  systemPrompt: string;
}

function isArenaCandidate(m: ManagedModel): boolean {
  if (m.capabilities.image_gen || m.capabilities.audio || m.capabilities.embed) return false;
  if (m.id.includes('mirage') || m.id.includes('decider')) return false;
  return true;
}

function renderMd(md: string): string {
  try {
    return marked.parse(md) as string;
  } catch {
    return md;
  }
}

export const ArenaCompare: React.FC<ArenaCompareProps> = ({
  models,
  initialModelA,
  temperature,
  maxTokens,
  systemPrompt,
}) => {
  const candidates = useMemo(() => models.filter(isArenaCandidate), [models]);
  const [modelA, setModelA] = useState<string>(
    () => initialModelA || candidates.find((m) => m.state === 'ready')?.id || candidates[0]?.id || ''
  );
  const [modelB, setModelB] = useState<string>(
    () => candidates.find((m) => m.id !== (initialModelA || candidates[0]?.id))?.id || candidates[0]?.id || ''
  );
  // Default to Sequential (VRAM-safe) so two local GPU models never thrash VRAM on single-host setups
  const [execMode, setExecMode] = useState<'sequential' | 'parallel'>('sequential');
  const [turns, setTurns] = useState<ArenaTurn[]>([]);
  const [prompt, setPrompt] = useState('');
  const [running, setRunning] = useState(false);
  const abortRef = useRef<AbortController | null>(null);

  const objA = useMemo(() => candidates.find((m) => m.id === modelA), [candidates, modelA]);
  const objB = useMemo(() => candidates.find((m) => m.id === modelB), [candidates, modelB]);
  const bothLocalGpu =
    !!objA &&
    !!objB &&
    objA.runner !== 'proxy' &&
    objB.runner !== 'proxy' &&
    objA.runner !== 'npu' &&
    objB.runner !== 'npu' &&
    objA.id !== objB.id;

  const streamOneSide = async (
    turnId: string,
    side: 'a' | 'b',
    targetModel: string,
    historyMsgs: { role: string; content: string }[],
    signal: AbortSignal
  ): Promise<void> => {
    const updateSide = (patch: Partial<ArenaSideResult>) => {
      setTurns((prev) =>
        prev.map((t) => (t.id === turnId ? { ...t, [side]: { ...t[side], ...patch } } : t))
      );
    };

    updateSide({ status: 'streaming', content: '', reasoning: '', error: undefined });
    const t0 = performance.now();
    let firstTokAt: number | null = null;
    let contentAcc = '';
    let reasonAcc = '';
    let estToks = 0;
    let usagePrompt: number | undefined;
    let usageComp: number | undefined;

    try {
      const payload: Record<string, unknown> = {
        model: targetModel,
        messages: historyMsgs,
        stream: true,
        stream_options: { include_usage: true },
        temperature,
        max_tokens: maxTokens,
      };
      const res = await fetch('/v1/chat/completions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...getInferenceAuthHeaders() },
        credentials: 'same-origin',
        body: JSON.stringify(payload),
        signal,
      });
      if (!res.ok || !res.body) {
        const txt = await res.text().catch(() => '');
        throw new Error(`HTTP ${res.status}${txt ? `: ${txt.slice(0, 180)}` : ''}`);
      }

      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buf = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let nl: number;
        while ((nl = buf.indexOf('\n')) !== -1) {
          const line = buf.slice(0, nl).trim();
          buf = buf.slice(nl + 1);
          if (!line.startsWith('data:')) continue;
          const data = line.slice(5).trim();
          if (!data || data === '[DONE]') continue;
          try {
            const parsed = JSON.parse(data);
            if (parsed.usage) {
              if (typeof parsed.usage.prompt_tokens === 'number') usagePrompt = parsed.usage.prompt_tokens;
              if (typeof parsed.usage.completion_tokens === 'number') usageComp = parsed.usage.completion_tokens;
            }
            const delta = parsed.choices?.[0]?.delta;
            if (!delta) continue;
            const c = typeof delta.content === 'string' ? delta.content : '';
            const r =
              typeof delta.reasoning_content === 'string'
                ? delta.reasoning_content
                : typeof delta.reasoning === 'string'
                  ? delta.reasoning
                  : '';
            if ((c || r) && firstTokAt === null) {
              firstTokAt = performance.now();
            }
            if (c) {
              contentAcc += c;
              estToks++;
            }
            if (r) {
              reasonAcc += r;
              estToks++;
            }
            const now = performance.now();
            const genSec = Math.max(0.01, (now - (firstTokAt ?? t0)) / 1000);
            updateSide({
              content: contentAcc,
              reasoning: reasonAcc,
              ttftMs: firstTokAt !== null ? Math.round(firstTokAt - t0) : undefined,
              tps: Math.round(((usageComp ?? estToks) / genSec) * 10) / 10,
            });
          } catch {
            // ignore partial JSON frame
          }
        }
      }

      const totalMs = Math.round(performance.now() - t0);
      const finalComp = usageComp ?? estToks;
      const genSec = Math.max(0.01, (performance.now() - (firstTokAt ?? t0)) / 1000);
      updateSide({
        status: 'done',
        content: contentAcc,
        reasoning: reasonAcc,
        ttftMs: firstTokAt !== null ? Math.round(firstTokAt - t0) : totalMs,
        totalMs,
        tps: Math.round((finalComp / genSec) * 10) / 10,
        promptTokens: usagePrompt,
        completionTokens: finalComp,
      });
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : String(e);
      updateSide({
        status: signal.aborted ? 'done' : 'error',
        error: signal.aborted ? undefined : msg,
        totalMs: Math.round(performance.now() - t0),
      });
    }
  };

  const buildHistory = (side: 'a' | 'b', nextPrompt: string) => {
    const msgs: { role: string; content: string }[] = [];
    if (systemPrompt.trim()) msgs.push({ role: 'system', content: systemPrompt.trim() });
    for (const t of turns) {
      msgs.push({ role: 'user', content: t.prompt });
      const ans = side === 'a' ? t.a.content : t.b.content;
      if (ans) msgs.push({ role: 'assistant', content: ans });
    }
    msgs.push({ role: 'user', content: nextPrompt });
    return msgs;
  };

  const handleSend = async () => {
    const q = prompt.trim();
    if (!q || !modelA || !modelB || running) return;
    setPrompt('');
    const turnId = `arena_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
    const histA = buildHistory('a', q);
    const histB = buildHistory('b', q);

    const newTurn: ArenaTurn = {
      id: turnId,
      prompt: q,
      a: { model: modelA, status: 'streaming', content: '', reasoning: '' },
      b: {
        model: modelB,
        status: execMode === 'sequential' ? 'queued' : 'streaming',
        content: '',
        reasoning: '',
      },
    };
    setTurns((prev) => [...prev, newTurn]);
    setRunning(true);
    const ac = new AbortController();
    abortRef.current = ac;

    try {
      if (execMode === 'sequential') {
        await streamOneSide(turnId, 'a', modelA, histA, ac.signal);
        if (!ac.signal.aborted) {
          await streamOneSide(turnId, 'b', modelB, histB, ac.signal);
        }
      } else {
        await Promise.all([
          streamOneSide(turnId, 'a', modelA, histA, ac.signal),
          streamOneSide(turnId, 'b', modelB, histB, ac.signal),
        ]);
      }
    } finally {
      abortRef.current = null;
      setRunning(false);
    }
  };

  const stop = () => {
    abortRef.current?.abort();
  };

  return (
    <div className="flex flex-1 flex-col min-h-0">
      {/* Arena Controls Bar */}
      <div
        className="flex flex-wrap items-center justify-between gap-3 border-b px-4 py-2.5 text-[12.5px]"
        style={{ borderColor: 'var(--border-subtle)', backgroundColor: 'var(--bg-surface)' }}
      >
        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1.5 font-medium" style={{ color: 'var(--ink)' }}>
            <Columns2 className="h-3.5 w-3.5" style={{ color: 'var(--accent-text)' }} />
            Model A
          </span>
          <select
            value={modelA}
            onChange={(e) => setModelA(e.target.value)}
            disabled={running}
            className="h-input py-1 text-[12px] font-mono max-w-[220px]"
          >
            {candidates.map((m) => (
              <option key={m.id} value={m.id}>
                {m.display_name || m.id} {m.runner === 'proxy' ? '(remote)' : m.state === 'ready' ? '●' : ''}
              </option>
            ))}
          </select>

          <span className="text-[11px] font-mono" style={{ color: 'var(--ink-muted)' }}>
            vs
          </span>

          <span className="font-medium" style={{ color: 'var(--ink)' }}>
            Model B
          </span>
          <select
            value={modelB}
            onChange={(e) => setModelB(e.target.value)}
            disabled={running}
            className="h-input py-1 text-[12px] font-mono max-w-[220px]"
          >
            {candidates.map((m) => (
              <option key={m.id} value={m.id}>
                {m.display_name || m.id} {m.runner === 'proxy' ? '(remote)' : m.state === 'ready' ? '●' : ''}
              </option>
            ))}
          </select>
        </div>

        <div className="flex items-center gap-2">
          <div
            className="inline-flex items-center rounded-md border p-0.5 text-[11.5px]"
            style={{ borderColor: 'var(--border-subtle)', backgroundColor: 'var(--bg-subtle)' }}
          >
            <button
              type="button"
              onClick={() => setExecMode('sequential')}
              disabled={running}
              className="flex items-center gap-1 rounded px-2 py-0.5 transition-colors"
              style={
                execMode === 'sequential'
                  ? { backgroundColor: 'var(--bg-elevated)', color: 'var(--ink)', fontWeight: 500 }
                  : { color: 'var(--ink-muted)' }
              }
              title="Runs Model A then Model B sequentially — prevents GPU VRAM thrashing on single-host setups"
            >
              <ShieldCheck className="h-3 w-3" />
              Sequential (VRAM-safe)
            </button>
            <button
              type="button"
              onClick={() => setExecMode('parallel')}
              disabled={running}
              className="flex items-center gap-1 rounded px-2 py-0.5 transition-colors"
              style={
                execMode === 'parallel'
                  ? { backgroundColor: 'var(--bg-elevated)', color: 'var(--ink)', fontWeight: 500 }
                  : { color: 'var(--ink-muted)' }
              }
              title="Runs both models concurrently — best when comparing Local vs Remote node or two non-exclusive models"
            >
              <Zap className="h-3 w-3" />
              Parallel
            </button>
          </div>

          {turns.length > 0 && (
            <button
              type="button"
              onClick={() => setTurns([])}
              disabled={running}
              className="h-btn h-btn-secondary px-2 py-1 text-[12px]"
              title="Clear Arena conversation"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Reset
            </button>
          )}
        </div>
      </div>

      {execMode === 'parallel' && bothLocalGpu && (
        <div
          className="border-b px-4 py-1.5 text-[11.5px]"
          style={{
            borderColor: 'var(--border-subtle)',
            backgroundColor: 'rgba(245, 158, 11, 0.08)',
            color: 'var(--warn)',
          }}
        >
          Both models are local GPU profiles — Parallel mode may swap models or share bandwidth; Sequential (VRAM-safe) gives cleaner per-model benchmarks.
        </div>
      )}

      {/* Turns Area */}
      <div className="flex-1 overflow-y-auto px-4 sm:px-6 py-5 space-y-6">
        {turns.length === 0 && (
          <div className="mx-auto max-w-[760px] py-12 text-center space-y-3">
            <h2 className="text-[18px] font-semibold tracking-tight">Model Arena — Side-by-Side Compare</h2>
            <p className="text-[13px]" style={{ color: 'var(--ink-muted)' }}>
              Send one prompt to compare response quality, TTFT, and decode tok/s across two models or quantizations.
              {execMode === 'sequential'
                ? ' Sequential mode runs Model A first, then seamlessly swaps to Model B so VRAM stays safe.'
                : ' Parallel mode streams both models simultaneously.'}
            </p>
            <div className="flex flex-wrap justify-center gap-2 pt-2">
              {[
                'Explain lock-free ring buffers in C++20 with a minimal working example.',
                'Compare Q4_K_M vs Q8_0 quantization trade-offs in a concise markdown table.',
                'Write a Python async rate limiter using a token bucket in under 35 lines.',
              ].map((s) => (
                <button
                  key={s}
                  type="button"
                  onClick={() => setPrompt(s)}
                  className="h-panel px-3 py-2 text-left text-[12.5px] max-w-[240px] hover:border-[var(--border-strong)] cursor-pointer"
                  style={{ color: 'var(--ink-secondary)' }}
                >
                  {s}
                </button>
              ))}
            </div>
          </div>
        )}

        {turns.map((turn) => {
          const bothDone = turn.a.status === 'done' && turn.b.status === 'done';
          const fasterTps: 'a' | 'b' | null =
            bothDone && turn.a.tps && turn.b.tps
              ? turn.a.tps > turn.b.tps
                ? 'a'
                : turn.b.tps > turn.a.tps
                  ? 'b'
                  : null
              : null;
          const fasterTtft: 'a' | 'b' | null =
            bothDone && turn.a.ttftMs !== undefined && turn.b.ttftMs !== undefined
              ? turn.a.ttftMs < turn.b.ttftMs
                ? 'a'
                : turn.b.ttftMs < turn.a.ttftMs
                  ? 'b'
                  : null
              : null;

          return (
            <div key={turn.id} className="space-y-3">
              {/* User Prompt Banner */}
              <div className="flex justify-end">
                <div
                  className="max-w-[85%] rounded-[10px] border px-4 py-2.5 text-[13.5px] whitespace-pre-wrap"
                  style={{ backgroundColor: 'var(--bg-elevated)', borderColor: 'var(--border-strong)' }}
                >
                  {turn.prompt}
                </div>
              </div>

              {/* Side-by-Side Model Cards */}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
                {(['a', 'b'] as const).map((side) => {
                  const res = turn[side];
                  const isTpsWin = fasterTps === side;
                  const isTtftWin = fasterTtft === side;
                  return (
                    <div
                      key={side}
                      className="rounded-[10px] border flex flex-col overflow-hidden"
                      style={{
                        backgroundColor: 'var(--bg-surface)',
                        borderColor: isTpsWin ? 'var(--accent-border)' : 'var(--border-subtle)',
                      }}
                    >
                      <div
                        className="flex flex-wrap items-center justify-between gap-2 border-b px-3.5 py-2 text-[12px]"
                        style={{ borderColor: 'var(--border-subtle)', backgroundColor: 'var(--bg-subtle)' }}
                      >
                        <div className="flex items-center gap-2 min-w-0">
                          <span
                            className="rounded px-1.5 py-0.5 font-mono text-[10.5px] font-semibold"
                            style={{ backgroundColor: 'var(--bg-elevated)', color: 'var(--ink)' }}
                          >
                            {side === 'a' ? 'A' : 'B'}
                          </span>
                          <span className="font-mono font-medium truncate">{res.model}</span>
                        </div>

                        <div className="flex items-center gap-2 font-mono text-[11px] tabular-nums">
                          {res.status === 'queued' && (
                            <span style={{ color: 'var(--ink-muted)' }}>Waiting for Model A…</span>
                          )}
                          {res.status === 'streaming' && (
                            <span className="inline-flex items-center gap-1" style={{ color: 'var(--accent-text)' }}>
                              <Loader2 className="h-3 w-3 animate-spin" />
                              {res.tps ? `${res.tps} tok/s` : 'Streaming…'}
                            </span>
                          )}
                          {res.status === 'done' && (
                            <>
                              {res.ttftMs !== undefined && (
                                <span
                                  className="inline-flex items-center gap-0.5"
                                  style={{ color: isTtftWin ? 'var(--ok)' : 'var(--ink-muted)' }}
                                >
                                  {isTtftWin && <Trophy className="h-3 w-3" />}
                                  TTFT {res.ttftMs}ms
                                </span>
                              )}
                              {res.tps !== undefined && (
                                <span
                                  className="inline-flex items-center gap-0.5 font-medium"
                                  style={{ color: isTpsWin ? 'var(--ok)' : 'var(--ink-secondary)' }}
                                >
                                  {isTpsWin && <Check className="h-3 w-3" />}
                                  {res.tps} tok/s
                                </span>
                              )}
                              {res.completionTokens !== undefined && (
                                <span style={{ color: 'var(--ink-muted)' }}>{res.completionTokens} tok</span>
                              )}
                            </>
                          )}
                          {res.status === 'error' && (
                            <span style={{ color: 'var(--danger)' }}>Error</span>
                          )}
                        </div>
                      </div>

                      <div className="p-3.5 text-[13.5px] leading-relaxed flex-1">
                        {res.error && (
                          <div className="text-[12.5px] font-mono" style={{ color: 'var(--danger)' }}>
                            {res.error}
                          </div>
                        )}
                        {res.reasoning && (
                          <details className="mb-2.5 rounded border px-2.5 py-1.5 text-[12px]" style={{ borderColor: 'var(--border-subtle)', backgroundColor: 'var(--bg-subtle)' }}>
                            <summary className="cursor-pointer font-mono text-[11px]" style={{ color: 'var(--ink-muted)' }}>
                              Reasoning ({res.reasoning.length} chars)
                            </summary>
                            <div className="mt-1.5 whitespace-pre-wrap font-mono text-[11.5px]" style={{ color: 'var(--ink-secondary)' }}>
                              {res.reasoning}
                            </div>
                          </details>
                        )}
                        {res.content ? (
                          <div
                            className="h-prose"
                            dangerouslySetInnerHTML={{ __html: renderMd(res.content) }}
                          />
                        ) : res.status === 'queued' ? (
                          <div className="text-[12.5px] italic" style={{ color: 'var(--ink-muted)' }}>
                            Queued (VRAM-safe sequential) — starts automatically once Model A completes.
                          </div>
                        ) : res.status === 'streaming' ? (
                          <div className="inline-flex items-center gap-2 text-[12.5px]" style={{ color: 'var(--ink-muted)' }}>
                            <Loader2 className="h-3.5 w-3.5 animate-spin" />
                            Generating…
                          </div>
                        ) : null}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          );
        })}
      </div>

      {/* Composer */}
      <div
        className="border-t px-4 py-3"
        style={{ borderColor: 'var(--border-subtle)', backgroundColor: 'var(--bg-surface)' }}
      >
        <div className="mx-auto max-w-[960px] flex items-end gap-2">
          <textarea
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                void handleSend();
              }
            }}
            rows={2}
            placeholder="Compare Model A vs Model B on the same prompt… (Enter to send, Shift+Enter for newline)"
            className="h-input flex-1 resize-none py-2 text-[13.5px]"
          />
          {running ? (
            <button
              type="button"
              onClick={stop}
              className="h-btn h-btn-secondary px-3.5 py-2 text-[13px]"
              style={{ color: 'var(--danger)' }}
            >
              <Square className="h-3.5 w-3.5" />
              Stop
            </button>
          ) : (
            <button
              type="button"
              onClick={() => void handleSend()}
              disabled={!prompt.trim() || !modelA || !modelB}
              className="h-btn h-btn-primary px-4 py-2 text-[13px]"
            >
              <Send className="h-3.5 w-3.5" />
              Compare
            </button>
          )}
        </div>
      </div>
    </div>
  );
};
