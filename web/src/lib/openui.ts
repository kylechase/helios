import { createTheme } from '@openuidev/react-ui';
import {
  openuiChatAdditionalRules,
  openuiChatExamples,
  openuiChatLibrary,
  openuiChatPromptOptions,
} from '@openuidev/react-ui/genui-lib';

export { openuiChatLibrary };
export { OPENUI_STARTER_PROMPTS, formatOpenUIActionMessage } from './openuiMeta';

type PromptTier = 'full' | 'medium' | 'compact';
const promptCache: Partial<Record<PromptTier, string>> = {};

function getBaseOpenUIPrompt(tier: PromptTier): string {
  const cached = promptCache[tier];
  if (cached) return cached;

  let generated: string;
  if (tier === 'full') {
    generated = openuiChatLibrary.prompt(openuiChatPromptOptions);
  } else if (tier === 'medium') {
    generated = openuiChatLibrary.prompt({
      additionalRules: openuiChatAdditionalRules,
      examples: openuiChatExamples.slice(0, 2),
    });
  } else {
    generated = openuiChatLibrary.prompt({
      additionalRules: openuiChatAdditionalRules,
    });
  }

  promptCache[tier] = generated;
  return generated;
}

/**
 * Build the system prompt for OpenUI Chat mode, adapting example verbosity to
 * the active model's context length so smaller local models do not overflow.
 */
export function buildOpenUISystemPrompt(userSystemPrompt?: string, contextLength?: number): string {
  let tier: PromptTier = 'full';
  if (contextLength && contextLength > 0) {
    if (contextLength < 12288) {
      tier = 'compact';
    } else if (contextLength < 24576) {
      tier = 'medium';
    }
  }

  const base = getBaseOpenUIPrompt(tier);
  const custom = userSystemPrompt?.trim();
  if (!custom) return base;

  return `${base}\n\n## Additional User Instructions\n${custom}\n\nRemember: follow the additional instructions above while still emitting your entire response in valid openui-lang.`;
}

const HELIOS_SANS = '"Geist", "Inter", ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
const HELIOS_MONO = '"JetBrains Mono", "Geist Mono", ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace';

export const heliosOpenUIDarkTheme = createTheme({
  background: '#09090b',
  foreground: '#111114',
  popoverBackground: '#18181c',
  textBrand: '#f5b942',
  textAccentPrimary: '#09090b',
  textAccentSecondary: 'rgba(9, 9, 11, 0.7)',
  interactiveAccentDefault: '#e5a00d',
  interactiveAccentHover: '#f0b429',
  interactiveAccentPressed: '#d4920a',
  interactiveAccentDisabled: 'rgba(229, 160, 13, 0.4)',
  borderAccent: 'rgba(229, 160, 13, 0.24)',
  borderAccentEmphasis: 'rgba(229, 160, 13, 0.45)',
  fontBody: HELIOS_SANS,
  fontHeading: HELIOS_SANS,
  fontLabel: HELIOS_SANS,
  fontNumbers: HELIOS_SANS,
  fontCode: HELIOS_MONO,
});

export const heliosOpenUILightTheme = createTheme({
  background: '#fafafa',
  foreground: '#ffffff',
  popoverBackground: '#ffffff',
  textBrand: '#92400e',
  textAccentPrimary: '#ffffff',
  textAccentSecondary: 'rgba(255, 255, 255, 0.8)',
  interactiveAccentDefault: '#b45309',
  interactiveAccentHover: '#92400e',
  interactiveAccentPressed: '#78350f',
  interactiveAccentDisabled: 'rgba(180, 83, 9, 0.4)',
  borderAccent: 'rgba(180, 83, 9, 0.16)',
  borderAccentEmphasis: 'rgba(180, 83, 9, 0.35)',
  fontBody: HELIOS_SANS,
  fontHeading: HELIOS_SANS,
  fontLabel: HELIOS_SANS,
  fontNumbers: HELIOS_SANS,
  fontCode: HELIOS_MONO,
});
