import React, { Component, useCallback, useEffect, useRef, useState } from 'react';
import {
  type ActionEvent,
  BuiltinActionType,
  type OpenUIError,
  type ParseResult,
  Renderer,
} from '@openuidev/react-lang';
import { ThemeProvider } from '@openuidev/react-ui';
import { AlertTriangle, Loader2 } from 'lucide-react';
import {
  heliosOpenUIDarkTheme,
  heliosOpenUILightTheme,
  openuiChatLibrary,
} from '../lib/openui';

function readDocumentThemeMode(): 'light' | 'dark' {
  if (typeof document === 'undefined') return 'dark';
  return document.documentElement.classList.contains('light') ? 'light' : 'dark';
}

/**
 * Keeps OpenUI's ThemeProvider synchronized with Helios's light/dark toggle on
 * `<html>` so all generative UI cards, charts, tables, and popovers match.
 */
export const OpenUIThemeBridge: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [mode, setMode] = useState<'light' | 'dark'>(readDocumentThemeMode);

  useEffect(() => {
    const sync = () => {
      const next = readDocumentThemeMode();
      setMode(next);
      document.documentElement.setAttribute('data-openui-theme', next);
    };
    sync();

    const observer = new MutationObserver(sync);
    observer.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ['class'],
    });
    return () => observer.disconnect();
  }, []);

  return (
    <ThemeProvider
      mode={mode}
      lightTheme={heliosOpenUILightTheme}
      darkTheme={heliosOpenUIDarkTheme}
      cssSelector=".helios-openui-surface"
    >
      {children}
    </ThemeProvider>
  );
};

interface ErrorBoundaryProps {
  resetKey: string;
  fallback: (error: Error) => React.ReactNode;
  children: React.ReactNode;
}

interface ErrorBoundaryState {
  error: Error | null;
}

class OpenUIErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = { error: null };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { error };
  }

  componentDidUpdate(prevProps: ErrorBoundaryProps) {
    if (prevProps.resetKey !== this.props.resetKey && this.state.error) {
      this.setState({ error: null });
    }
  }

  render() {
    if (this.state.error) {
      return this.props.fallback(this.state.error);
    }
    return this.props.children;
  }
}

export interface OpenUIMessageProps {
  content: string;
  isStreaming: boolean;
  showSource: boolean;
  initialState?: Record<string, unknown>;
  onStateUpdate?: (state: Record<string, unknown>) => void;
  onAction: (event: ActionEvent) => void;
  renderFallbackMarkdown: (content: string) => React.ReactNode;
}

export const OpenUIMessage: React.FC<OpenUIMessageProps> = ({
  content,
  isStreaming,
  showSource,
  initialState,
  onStateUpdate,
  onAction,
  renderFallbackMarkdown,
}) => {
  const [hasRoot, setHasRoot] = useState(false);
  const [hasParsed, setHasParsed] = useState(false);
  const [parseWarnings, setParseWarnings] = useState<OpenUIError[]>([]);

  const onActionRef = useRef(onAction);
  onActionRef.current = onAction;
  const onStateUpdateRef = useRef(onStateUpdate);
  onStateUpdateRef.current = onStateUpdate;

  const handleParseResult = useCallback((result: ParseResult | null) => {
    setHasParsed(true);
    setHasRoot(Boolean(result?.root));
  }, []);

  const handleError = useCallback((errors: OpenUIError[]) => {
    setParseWarnings(errors.filter((e) => e.severity !== 'warning'));
  }, []);

  const handleStateUpdate = useCallback((state: Record<string, unknown>) => {
    onStateUpdateRef.current?.(state);
  }, []);

  const handleAction = useCallback((event: ActionEvent) => {
    if (event.type === BuiltinActionType.OpenUrl) {
      const url = typeof event.params?.url === 'string' ? event.params.url : '';
      if (url && /^https?:\/\//i.test(url)) {
        window.open(url, '_blank', 'noopener,noreferrer');
        return;
      }
    }
    onActionRef.current(event);
  }, []);

  if (showSource) {
    return (
      <pre
        className="overflow-x-auto rounded-md border p-3 font-mono text-[12.5px] leading-relaxed"
        style={{
          backgroundColor: 'var(--code-bg)',
          borderColor: 'var(--border-subtle)',
          color: 'var(--ink)',
        }}
      >
        <code>{content}</code>
      </pre>
    );
  }

  return (
    <OpenUIThemeBridge>
      <div className="helios-openui-surface w-full min-w-0">
        <OpenUIErrorBoundary
          resetKey={content}
          fallback={(err) => (
            <div className="space-y-3">
              <div
                className="flex items-center gap-2 rounded-md border px-3 py-2 text-[12px]"
                style={{
                  backgroundColor: 'var(--status-err-soft)',
                  borderColor: 'var(--status-err-border)',
                  color: 'var(--status-err-text)',
                }}
              >
                <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                <span>OpenUI render fallback ({err.message})</span>
              </div>
              {renderFallbackMarkdown(content)}
            </div>
          )}
        >
          <Renderer
            library={openuiChatLibrary}
            response={content}
            isStreaming={isStreaming}
            initialState={initialState}
            onStateUpdate={handleStateUpdate}
            onAction={handleAction}
            onParseResult={handleParseResult}
            onError={handleError}
          />
        </OpenUIErrorBoundary>

        {isStreaming && !hasRoot && (
          <div className="flex items-center gap-2 text-[13px]" style={{ color: 'var(--ink-muted)' }}>
            <Loader2 className="h-3.5 w-3.5 animate-spin" style={{ color: 'var(--accent-text)' }} />
            Streaming OpenUI layout...
          </div>
        )}

        {!isStreaming && hasParsed && !hasRoot && content.trim().length > 0 && (
          <div className="space-y-2">
            {parseWarnings.length > 0 && (
              <div
                className="flex items-center gap-1.5 text-[11.5px] font-mono"
                style={{ color: 'var(--ink-muted)' }}
              >
                <AlertTriangle className="h-3 w-3 shrink-0" />
                <span>Model responded without OpenUI root — displaying Markdown fallback</span>
              </div>
            )}
            {renderFallbackMarkdown(content)}
          </div>
        )}
      </div>
    </OpenUIThemeBridge>
  );
};
