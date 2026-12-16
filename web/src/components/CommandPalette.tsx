import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Cpu,
  Layers,
  MessageSquare,
  Play,
  Power,
  Search,
  Sliders,
  Sparkles,
  Terminal,
  Trash2,
} from 'lucide-react';
import type { ManagedModel, WorkspaceTab } from '../types/helios';

interface CommandPaletteProps {
  open: boolean;
  onClose: () => void;
  models: ManagedModel[];
  hubMode: boolean;
  onNavigate: (tab: WorkspaceTab) => void;
  onLoadModel: (id: string) => void;
  onUnloadModel: (id: string) => void;
  onChatWithModel: (id: string) => void;
  onUnloadAll: () => void;
  onCompact: () => void;
}

interface PaletteAction {
  id: string;
  group: string;
  label: string;
  hint?: string;
  icon: React.ComponentType<{ className?: string }>;
  run: () => void;
}

export const CommandPalette: React.FC<CommandPaletteProps> = ({
  open,
  onClose,
  models,
  hubMode,
  onNavigate,
  onLoadModel,
  onUnloadModel,
  onChatWithModel,
  onUnloadAll,
  onCompact,
}) => {
  const [query, setQuery] = useState('');
  const [sel, setSel] = useState(0);
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (open) {
      setQuery('');
      setSel(0);
      setTimeout(() => inputRef.current?.focus(), 10);
    }
  }, [open]);

  const actions = useMemo<PaletteAction[]>(() => {
    const list: PaletteAction[] = [
      { id: 'nav-models', group: 'Navigate', label: 'Models', hint: 'Fleet & Hot-Swap Manager', icon: Layers, run: () => onNavigate('models') },
      { id: 'nav-chat', group: 'Navigate', label: 'Chat & Reasoning Playground', hint: 'Stream, Think & Vision', icon: MessageSquare, run: () => onNavigate('playground') },
      { id: 'nav-studio', group: 'Navigate', label: 'Multimodal & NPU Studio', hint: 'Flux2, ASR, TTS, Mirage', icon: Sparkles, run: () => onNavigate('studio') },
      { id: 'nav-reg', group: 'Navigate', label: 'Registry & Config', hint: 'Scanner & YAML import', icon: Sliders, run: () => onNavigate('registry') },
      { id: 'nav-diag', group: 'Navigate', label: 'Console & Diagnostics', hint: 'Telemetry, Logs & System', icon: Terminal, run: () => onNavigate('diagnostics') },
    ];

    for (const m of models) {
      if (m.runner !== 'npu' || m.capabilities.reasoning) {
        list.push({
          id: `chat-${m.id}`,
          group: 'Chat',
          label: `Chat with ${m.display_name || m.id}`,
          hint: m.state === 'ready' ? 'Ready' : `Auto-swap (${m.estimated_ram_gb.toFixed(0)} GiB)`,
          icon: MessageSquare,
          run: () => onChatWithModel(m.id),
        });
      }
      if (hubMode && m.runner !== 'npu') {
        if (m.state === 'unloaded' || m.state === 'error') {
          list.push({
            id: `load-${m.id}`,
            group: 'Hot-Swap',
            label: `Load ${m.display_name || m.id}`,
            hint: `${m.tier} · ~${m.estimated_ram_gb.toFixed(0)} GiB`,
            icon: Play,
            run: () => onLoadModel(m.id),
          });
        } else if (m.state === 'ready') {
          list.push({
            id: `unload-${m.id}`,
            group: 'Hot-Swap',
            label: `Unload ${m.display_name || m.id}`,
            hint: `Free ~${(m.rss_gb || m.estimated_ram_gb).toFixed(1)} GiB`,
            icon: Power,
            run: () => onUnloadModel(m.id),
          });
        }
      }
    }

    if (hubMode) {
      list.push(
        { id: 'sys-compact', group: 'System', label: 'Compact Unified Host Memory', hint: '/run/halogen-compact', icon: Cpu, run: onCompact },
        { id: 'sys-unload-all', group: 'System', label: 'Unload All Non-Pinned Models', hint: 'Reclaim GPU GTT/VRAM', icon: Trash2, run: onUnloadAll }
      );
    }
    return list;
  }, [models, hubMode, onNavigate, onLoadModel, onUnloadModel, onChatWithModel, onUnloadAll, onCompact]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return actions;
    return actions.filter(
      (a) =>
        a.label.toLowerCase().includes(q) ||
        a.group.toLowerCase().includes(q) ||
        (a.hint && a.hint.toLowerCase().includes(q))
    );
  }, [actions, query]);

  useEffect(() => {
    if (sel >= filtered.length) setSel(0);
  }, [filtered.length, sel]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center bg-black/70 backdrop-blur-sm pt-[12vh] px-4"
      onClick={onClose}
    >
      <div
        className="w-full max-w-xl overflow-hidden rounded-2xl border border-white/[0.12] bg-[#0e131e] shadow-[0_24px_80px_rgba(0,0,0,0.75)]"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center gap-3 border-b border-white/[0.08] px-4 py-3.5">
          <Search className="h-4 w-4 text-sky-400" />
          <input
            ref={inputRef}
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setSel(0);
            }}
            onKeyDown={(e) => {
              if (e.key === 'Escape') onClose();
              else if (e.key === 'ArrowDown') {
                e.preventDefault();
                setSel((s) => (s + 1) % Math.max(1, filtered.length));
              } else if (e.key === 'ArrowUp') {
                e.preventDefault();
                setSel((s) => (s - 1 + Math.max(1, filtered.length)) % Math.max(1, filtered.length));
              } else if (e.key === 'Enter' && filtered[sel]) {
                e.preventDefault();
                filtered[sel].run();
                onClose();
              }
            }}
            placeholder="Jump to workspace, load/unload model, or run action..."
            className="w-full bg-transparent text-sm text-white placeholder-slate-500 outline-none"
          />
          <kbd className="rounded bg-white/[0.07] px-1.5 py-0.5 font-mono text-[10px] text-slate-400">
            ESC
          </kbd>
        </div>

        <div className="max-h-[55vh] overflow-y-auto p-2">
          {filtered.length === 0 ? (
            <div className="py-10 text-center text-sm text-slate-500">No matching commands</div>
          ) : (
            filtered.map((item, idx) => {
              const Icon = item.icon;
              const active = idx === sel;
              return (
                <button
                  key={item.id}
                  onMouseEnter={() => setSel(idx)}
                  onClick={() => {
                    item.run();
                    onClose();
                  }}
                  className={`flex w-full items-center justify-between rounded-xl px-3 py-2.5 text-left transition ${
                    active ? 'bg-sky-500/18 text-white' : 'text-slate-300 hover:bg-white/[0.04]'
                  }`}
                >
                  <div className="flex items-center gap-3 min-w-0">
                    <Icon className={`h-4 w-4 shrink-0 ${active ? 'text-sky-400' : 'text-slate-500'}`} />
                    <span className="truncate text-sm font-medium">{item.label}</span>
                  </div>
                  <div className="flex items-center gap-2 shrink-0 ml-3">
                    {item.hint && <span className="text-xs text-slate-500">{item.hint}</span>}
                    <span className="rounded bg-white/[0.06] px-1.5 py-0.5 text-[10px] uppercase tracking-wider text-slate-400">
                      {item.group}
                    </span>
                  </div>
                </button>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
};
