import React, { useEffect, useState } from 'react';
import { Download, FileSpreadsheet, Loader2, RefreshCw, Upload } from 'lucide-react';
import { heliosApi } from '../lib/api';

export const BatchesPanel: React.FC = () => {
  const [batchEndpoint, setBatchEndpoint] = useState<'/v1/chat/completions' | '/v1/embeddings'>('/v1/chat/completions');
  const [batchJsonl, setBatchJsonl] = useState(
    '{"custom_id":"q1","method":"POST","url":"/v1/chat/completions","body":{"model":"default","messages":[{"role":"user","content":"Name 3 planets in one short sentence."}],"max_tokens":64}}\n' +
      '{"custom_id":"q2","method":"POST","url":"/v1/chat/completions","body":{"model":"default","messages":[{"role":"user","content":"What is 17 * 23? Answer with just the number."}],"max_tokens":32}}'
  );
  const [batchList, setBatchList] = useState<Awaited<ReturnType<typeof heliosApi.listBatches>>['data']>([]);
  const [batchPreview, setBatchPreview] = useState<{ id: string; content: string } | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refreshBatches = async () => {
    try {
      const res = await heliosApi.listBatches();
      setBatchList(res.data || []);
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    void refreshBatches();
    const id = window.setInterval(() => void refreshBatches(), 2500);
    return () => window.clearInterval(id);
  }, []);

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

  return (
    <div className="space-y-4">
      {error && (
        <div
          role="alert"
          className="rounded-lg border px-4 py-2.5 text-[13px]"
          style={{
            backgroundColor: 'var(--status-err-soft)',
            borderColor: 'var(--status-err-border)',
            color: 'var(--status-err-text)',
          }}
        >
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-6 h-panel p-5 space-y-3.5">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <FileSpreadsheet className="h-4 w-4" style={{ color: 'var(--accent-text)' }} />
              <h2 className="text-[14px] font-semibold">Submit Idle-Priority Batch</h2>
            </div>
            <select
              value={batchEndpoint}
              onChange={(e) => setBatchEndpoint(e.target.value as '/v1/chat/completions' | '/v1/embeddings')}
              className="h-input px-2.5 py-1 text-[12px] font-mono"
            >
              <option value="/v1/chat/completions">/v1/chat/completions</option>
              <option value="/v1/embeddings">/v1/embeddings</option>
            </select>
          </div>
          <p className="text-[12.5px]" style={{ color: 'var(--ink-secondary)' }}>
            Each JSONL line runs asynchronously at <code>priority: "low"</code> so bulk evals or extraction never slow down interactive chat or voice.
          </p>
          <textarea
            rows={10}
            value={batchJsonl}
            onChange={(e) => setBatchJsonl(e.target.value)}
            className="h-input w-full p-3 font-mono text-[12px]"
          />
          <button
            onClick={submitBatchJob}
            disabled={busy || !batchJsonl.trim()}
            className="h-btn h-btn-primary w-full justify-center py-2"
          >
            {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Upload className="h-4 w-4" />}
            Upload JSONL &amp; Start Batch
          </button>
        </div>

        <div className="lg:col-span-6 h-panel overflow-hidden flex flex-col">
          <div
            className="flex items-center justify-between px-4 py-3 border-b"
            style={{ borderColor: 'var(--border-subtle)', backgroundColor: 'var(--bg-elevated)' }}
          >
            <h2 className="text-[14px] font-semibold">Batch Jobs ({batchList.length})</h2>
            <button onClick={() => void refreshBatches()} className="h-btn h-btn-ghost px-2 py-1 text-[12px]">
              <RefreshCw className="h-3.5 w-3.5" />
              Refresh
            </button>
          </div>

          {batchList.length === 0 ? (
            <div className="py-16 text-center text-[13px]" style={{ color: 'var(--ink-muted)' }}>
              No batch jobs submitted yet.
            </div>
          ) : (
            <div className="divide-y max-h-[380px] overflow-y-auto" style={{ borderColor: 'var(--border-subtle)' }}>
              {batchList.map((b) => {
                const pct =
                  b.request_counts.total > 0
                    ? ((b.request_counts.completed + b.request_counts.failed) / b.request_counts.total) * 100
                    : 0;
                return (
                  <div key={b.id} className="px-4 py-3 space-y-2 text-[12.5px]">
                    <div className="flex flex-wrap items-center justify-between gap-2 font-mono">
                      <span className="font-semibold">{b.id}</span>
                      <span className="text-[12px]" style={{ color: 'var(--ink-secondary)' }}>
                        {b.status} · {b.request_counts.completed}/{b.request_counts.total} ok
                        {b.request_counts.failed > 0 ? ` · ${b.request_counts.failed} err` : ''}
                      </span>
                    </div>
                    <div className="h-1.5 w-full overflow-hidden rounded-full" style={{ backgroundColor: 'var(--bg-elevated)' }}>
                      <div className="h-full" style={{ width: `${pct}%`, backgroundColor: 'var(--accent)' }} />
                    </div>
                    <div className="flex flex-wrap items-center gap-2">
                      {b.status === 'in_progress' && (
                        <button
                          onClick={() => void heliosApi.cancelBatch(b.id).then(refreshBatches)}
                          className="h-btn h-btn-danger px-2.5 py-1 text-[12px]"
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
                          className="h-btn h-btn-secondary px-2.5 py-1 text-[12px]"
                        >
                          <Download className="h-3.5 w-3.5" />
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
            <div className="p-4 space-y-2 border-t" style={{ borderColor: 'var(--border-subtle)' }}>
              <div className="flex items-center justify-between text-[12px] font-mono">
                <span>{batchPreview.id}</span>
                <button onClick={() => setBatchPreview(null)} className="underline cursor-pointer">
                  Close
                </button>
              </div>
              <pre
                className="max-h-52 overflow-auto rounded border p-3 font-mono text-[12px]"
                style={{ backgroundColor: 'var(--code-bg)', borderColor: 'var(--border-subtle)' }}
              >
                {batchPreview.content}
              </pre>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
