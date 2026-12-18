import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Cpu,
  Layers,
  MessageSquare,
  Play,
  Power,
  Search,
  ShieldCheck,
  Sliders,
  Sparkles,
  Terminal,
  Trash2,
  UserCircle,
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
  icon: React.ComponentType<{ className?: string; style?: React.CSSProperties }>;
  run: () => void;
}

function isChatModel(m: ManagedModel): boolean {
  if (m.runner === 'proxy') return false;
  if (m.capabilities.image_gen || m.capabilities.audio || m.capabilities.embed) return false;
  if (m.id.includes('mirage') || m.id.includes('decider')) return false;
  return true;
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
      { id: 'nav-models', group: 'Navigate', label: 'Models', hint: 'Fleet & memory budget', icon: Layers, run: () => onNavigate('models') },
      { id: 'nav-chat', group: 'Navigate', label: 'Chat', hint: 'Streaming & reasoning', icon: MessageSquare, run: () => onNavigate('playground') },
      { id: 'nav-studio', group: 'Navigate', label: 'Studio', hint: 'Images, audio, vision & rank', icon: Sparkles, run: () => onNavigate('studio') },
      { id: 'nav-account', group: 'Navigate', label: 'Account & API Tokens', hint: 'Profile, password & personal keys', icon: UserCircle, run: () => onNavigate('account') },
      { id: 'nav-access', group: 'Navigate', label: 'Access & Review', hint: 'Prompt logs, user directory & policy', icon: ShieldCheck, run: () => onNavigate('access') },
      { id: 'nav-reg', group: 'Navigate', label: 'Registry', hint: 'Profiles, scanner & YAML', icon: Sliders, run: () => onNavigate('registry') },
      { id: 'nav-diag', group: 'Navigate', label: 'Diagnostics', hint: 'Telemetry & console logs', icon: Terminal, run: () => onNavigate('diagnostics') },
    ];

    for (const m of models) {
      if (isChatModel(m)) {
        list.push({
          id: `chat-${m.id}`,
          group: 'Chat',
          label: `Chat with ${m.display_name || m.id}`,
          hint: m.state === 'ready' ? 'Ready' : `~${m.estimated_ram_gb.toFixed(0)} GiB`,
          icon: MessageSquare,
          run: () => onChatWithModel(m.id),
        });
      }
      if (hubMode && m.runner !== 'npu') {
        if (m.state === 'unloaded' || m.state === 'error') {
          list.push({
            id: `load-${m.id}`,
            group: 'Hot-swap',
            label: `Load ${m.display_name || m.id}`,
            hint: `~${m.estimated_ram_gb.toFixed(0)} GiB`,
            icon: Play,
            run: () => onLoadModel(m.id),
          });
        } else if (m.state === 'ready') {
          list.push({
            id: `unload-${m.id}`,
            group: 'Hot-swap',
            label: `Unload ${m.display_name || m.id}`,
            hint: `Free ${(m.rss_gb || m.estimated_ram_gb).toFixed(1)} GiB`,
            icon: Power,
            run: () => onUnloadModel(m.id),
          });
        }
      }
    }

    if (hubMode) {
      list.push(
        { id: 'sys-compact', group: 'System', label: 'Compact host memory', hint: '/run/halogen-compact', icon: Cpu, run: onCompact },
        { id: 'sys-unload-all', group: 'System', label: 'Unload non-pinned models', hint: 'Reclaim GPU GTT', icon: Trash2, run: onUnloadAll }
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
      role="dialog"
      aria-modal="true"
      aria-label="Command palette"
      className="fixed inset-0 z-50 flex items-start justify-center bg-black/60 backdrop-blur-xs pt-[12vh] px-4"
      onClick={onClose}
    >
      <div
        className="w-full max-w-xl overflow-hidden rounded-[10px] border"
        style={{
          backgroundColor: 'var(--bg-surface)',
          borderColor: 'var(--border-strong)',
          boxShadow: 'var(--shadow-overlay)',
        }}
        onClick={(e) => e.stopPropagation()}
      >
        <div
          className="flex items-center gap-3 border-b px-4 py-3"
          style={{ borderColor: 'var(--border-subtle)' }}
        >
          <Search className="h-4 w-4 shrink-0" style={{ color: 'var(--accent-text)' }} />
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
            placeholder="Jump to view, load or unload a model, or run a system action..."
            className="w-full bg-transparent text-[14px] outline-none"
            style={{ color: 'var(--ink)' }}
          />
          <kbd
            className="rounded px-1.5 py-0.5 font-mono text-[11px]"
            style={{ backgroundColor: 'var(--bg-elevated)', color: 'var(--ink-muted)' }}
          >
            Esc
          </kbd>
        </div>

        <div className="max-h-[55vh] overflow-y-auto p-1.5">
          {filtered.length === 0 ? (
            <div className="py-10 text-center text-[13px]" style={{ color: 'var(--ink-muted)' }}>
              No matching commands
            </div>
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
                  className="flex w-full items-center justify-between rounded-md px-3 py-2 text-left transition-colors cursor-pointer"
                  style={{
                    backgroundColor: active ? 'var(--bg-elevated)' : 'transparent',
                    color: active ? 'var(--ink)' : 'var(--ink-secondary)',
                  }}
                >
                  <div className="flex items-center gap-2.5 min-w-0">
                    <Icon
                      className="h-4 w-4 shrink-0"
                      style={{ color: active ? 'var(--accent-text)' : 'var(--ink-muted)' }}
                    />
                    <span className="truncate text-[13.5px] font-medium">{item.label}</span>
                  </div>
                  <div className="flex items-center gap-2.5 shrink-0 ml-3">
                    {item.hint && (
                      <span className="text-[12px] font-mono" style={{ color: 'var(--ink-muted)' }}>
                        {item.hint}
                      </span>
                    )}
                    <span
                      className="rounded px-1.5 py-0.5 text-[11px]"
                      style={{ backgroundColor: 'var(--bg-canvas)', color: 'var(--ink-muted)' }}
                    >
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
