import type { ActionEvent } from '@openuidev/react-lang';

function summarizeFormState(formState: Record<string, unknown>, formName?: string): string {
  const target =
    formName && typeof formState[formName] === 'object' && formState[formName] !== null
      ? (formState[formName] as Record<string, unknown>)
      : formState;

  const entries: string[] = [];
  for (const [key, raw] of Object.entries(target)) {
    if (key.startsWith('$')) continue;
    const val =
      raw && typeof raw === 'object' && 'value' in raw
        ? (raw as { value: unknown }).value
        : raw;
    if (val === undefined || val === null || val === '') continue;
    const formatted =
      typeof val === 'string' || typeof val === 'number' || typeof val === 'boolean'
        ? String(val)
        : JSON.stringify(val);
    entries.push(`${key}: ${formatted}`);
  }
  return entries.join(', ');
}

/**
 * Convert an OpenUI interactive ActionEvent (button click, follow-up chip,
 * list selection, or form submission) into a chat turn prompt.
 */
export function formatOpenUIActionMessage(event: ActionEvent): string {
  const base = event.humanFriendlyMessage?.trim();
  const formSummary = event.formState ? summarizeFormState(event.formState, event.formName) : '';

  if (base && formSummary) {
    return `${base}\n\nSubmitted details: ${formSummary}`;
  }
  if (base) return base;
  if (formSummary) return `Submitted form (${event.formName || 'form'}): ${formSummary}`;

  const paramKeys = Object.keys(event.params || {});
  if (paramKeys.length > 0) {
    return `Action "${event.type}": ${JSON.stringify(event.params)}`;
  }
  return `Triggered action: ${event.type}`;
}

export const OPENUI_STARTER_PROMPTS = [
  'Compare ROCm HIP, Intel SYCL, and Vulkan compute backends in an interactive table with pros, cons, and follow-ups',
  'Create an interactive benchmark dashboard charting prefill vs decode tok/s across 8B, 32B, and 70B models',
  'Build an interactive quantization advisor form to pick between Q4_K_M, Q6_K, Q8_0, and FP16 for my hardware',
];
