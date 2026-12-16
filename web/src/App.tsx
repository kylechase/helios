import React, { useEffect, useState } from 'react';
import { AppShell } from './components/AppShell';
import { CommandPalette } from './components/CommandPalette';
import { useHeliosEvents } from './hooks/useHeliosEvents';
import { heliosApi } from './lib/api';
import { Diagnostics } from './pages/Diagnostics';
import { ModelsPage } from './pages/ModelsPage';
import { Playground } from './pages/Playground';
import { Registry } from './pages/Registry';
import { Studio } from './pages/Studio';
import type { ManagedModel, WorkspaceTab } from './types/helios';

export const App: React.FC = () => {
  const { connected, system, models, logs, history, refreshNow, clearLogsLocal } = useHeliosEvents();
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('models');
  const [chatModel, setChatModel] = useState<string>('');
  const [paletteOpen, setPaletteOpen] = useState(false);

  // Global Cmd/Ctrl+K shortcut for Command Palette
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setPaletteOpen((v) => !v);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  const handleLoad = async (id: string) => {
    await heliosApi.loadModel(id, false);
  };
  const handleUnload = async (id: string) => {
    await heliosApi.unloadModel(id, false);
  };
  const handleTogglePin = async (m: ManagedModel) => {
    await heliosApi.pinModel(m.id, { pinned: !m.pinned });
  };
  const handleChatWith = (id: string) => {
    setChatModel(id);
    setActiveTab('playground');
  };
  const handleUnloadAll = async () => {
    await heliosApi.unloadAll(false);
  };
  const handleCompact = async () => {
    await heliosApi.compactMemory();
  };

  return (
    <AppShell
      activeTab={activeTab}
      onSelectTab={setActiveTab}
      onOpenPalette={() => setPaletteOpen(true)}
      connected={connected}
      system={system}
      models={models}
    >
      {activeTab === 'models' && (
        <ModelsPage
          system={system}
          models={models}
          onLoadModel={handleLoad}
          onUnloadModel={handleUnload}
          onTogglePin={handleTogglePin}
          onChatWithModel={handleChatWith}
          onUnloadAll={handleUnloadAll}
          onRefresh={refreshNow}
        />
      )}
      {activeTab === 'playground' && (
        <Playground
          models={models}
          initialModel={chatModel}
          onModelSelected={setChatModel}
        />
      )}
      {activeTab === 'studio' && <Studio models={models} />}
      {activeTab === 'registry' && (
        <Registry hubMode={!!system?.hub_mode} onConfigSaved={refreshNow} />
      )}
      {activeTab === 'diagnostics' && (
        <Diagnostics
          system={system}
          models={models}
          logs={logs}
          history={history}
          onUnloadAll={handleUnloadAll}
          onCompact={handleCompact}
          onRefresh={refreshNow}
          onClearLogs={clearLogsLocal}
        />
      )}

      <CommandPalette
        open={paletteOpen}
        onClose={() => setPaletteOpen(false)}
        models={models}
        hubMode={!!system?.hub_mode}
        onNavigate={setActiveTab}
        onLoadModel={handleLoad}
        onUnloadModel={handleUnload}
        onChatWithModel={handleChatWith}
        onUnloadAll={handleUnloadAll}
        onCompact={handleCompact}
      />
    </AppShell>
  );
};

export default App;
