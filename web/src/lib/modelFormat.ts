/**
 * Splits verbose parenthetical model display names like
 * "Mistral 5 Nano 95B-A7B (Helios HIP · MXFP4 · MTP · 131K)"
 * into a concise scannable title and structured spec tags.
 */
export interface SplitModelName {
  title: string;
  specs: string[];
}

const CTX_TOKEN_RE = /^\d+(?:\.\d+)?[km](?:\s*ctx)?$/i;

export function splitModelDisplayName(
  displayName?: string | null,
  fallbackId = '',
  options?: { omitCtx?: boolean }
): SplitModelName {
  const raw = (displayName || fallbackId || '').trim();
  if (!raw) return { title: fallbackId, specs: [] };

  const match = raw.match(/^(.*?)\s*\(([^()]+)\)\s*$/);
  if (!match) {
    return { title: raw, specs: [] };
  }

  const title = match[1].trim() || raw;
  const parts = match[2]
    .split(/[·•|]/)
    .map((s) => s.trim())
    .filter(Boolean)
    .filter((s) => !(options?.omitCtx && CTX_TOKEN_RE.test(s)));

  return { title, specs: parts };
}
