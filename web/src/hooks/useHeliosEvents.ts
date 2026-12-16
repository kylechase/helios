import { useEffect, useRef, useState } from 'react';
import { heliosApi } from '../lib/api';
import type { LogEntry, ManagedModel, SystemTelemetry } from '../types/helios';

export interface TelemetryPoint {
  ts: number;
  ramUsedGb: number;
  gpuBusy: number;
  cpuPct: number;
  gpuTemp: number;
}

export interface HeliosLiveState {
  connected: boolean;
  system: SystemTelemetry | null;
  models: ManagedModel[];
  logs: LogEntry[];
  history: TelemetryPoint[];
  refreshNow: () => Promise<void>;
  clearLogsLocal: () => void;
}

export function useHeliosEvents(): HeliosLiveState {
  const [connected, setConnected] = useState(false);
  const [system, setSystem] = useState<SystemTelemetry | null>(null);
  const [models, setModels] = useState<ManagedModel[]>([]);
  const [logs, setLogs] = useState<LogEntry[]>([]);
  const [history, setHistory] = useState<TelemetryPoint[]>([]);
  const esRef = useRef<EventSource | null>(null);

  const refreshNow = async () => {
    try {
      const [sys, mods] = await Promise.all([heliosApi.getSystem(), heliosApi.getModels()]);
      setSystem(sys);
      setModels(mods.models || []);
    } catch {
      // handled by SSE reconnect
    }
  };

  useEffect(() => {
    let alive = true;
    let retryTimer: number | null = null;
    let backoffMs = 800;

    // Fetch initial logs + snapshot immediately
    heliosApi
      .getLogs('', 250)
      .then((res) => {
        if (alive && Array.isArray(res.entries)) setLogs(res.entries);
      })
      .catch(() => {});

    const connect = () => {
      if (!alive) return;
      const es = new EventSource('/api/events');
      esRef.current = es;

      es.onopen = () => {
        if (!alive) return;
        setConnected(true);
        backoffMs = 800;
      };

      es.addEventListener('system', (ev) => {
        if (!alive) return;
        try {
          const data = JSON.parse((ev as MessageEvent).data) as SystemTelemetry;
          setSystem(data);
          setHistory((prev) => {
            const pt: TelemetryPoint = {
              ts: data.ts_ms || Date.now(),
              ramUsedGb: data.memory?.used_gb ?? 0,
              gpuBusy: Math.max(0, data.gpu?.busy_pct ?? 0),
              cpuPct: data.cpu?.percent ?? 0,
              gpuTemp: Math.max(0, data.gpu?.temp_c ?? 0),
            };
            const next = [...prev, pt];
            return next.length > 90 ? next.slice(next.length - 90) : next;
          });
        } catch {
          // ignore parse glitches
        }
      });

      es.addEventListener('models', (ev) => {
        if (!alive) return;
        try {
          const data = JSON.parse((ev as MessageEvent).data) as { models?: ManagedModel[] };
          if (Array.isArray(data.models)) setModels(data.models);
        } catch {
          // ignore
        }
      });

      es.addEventListener('log', (ev) => {
        if (!alive) return;
        try {
          const entry = JSON.parse((ev as MessageEvent).data) as LogEntry;
          setLogs((prev) => {
            if (prev.length > 0 && prev[prev.length - 1].seq === entry.seq) return prev;
            const next = [...prev, entry];
            return next.length > 600 ? next.slice(next.length - 600) : next;
          });
        } catch {
          // ignore
        }
      });

      es.onerror = () => {
        if (!alive) return;
        setConnected(false);
        es.close();
        esRef.current = null;
        retryTimer = window.setTimeout(() => {
          backoffMs = Math.min(backoffMs * 1.6, 6000);
          connect();
        }, backoffMs);
      };
    };

    connect();
    return () => {
      alive = false;
      if (retryTimer !== null) window.clearTimeout(retryTimer);
      esRef.current?.close();
    };
  }, []);

  return {
    connected,
    system,
    models,
    logs,
    history,
    refreshNow,
    clearLogsLocal: () => setLogs([]),
  };
}
