export interface ChatAttachment {
  id: string;
  name: string;
  dataUrl: string;
}

export interface ChatTurnStats {
  ttft_ms?: number;
  prompt_n?: number;
  cached_n?: number;
  pred_n?: number;
  tg_tps?: number;
  pp_tps?: number;
  draft_n?: number;
  draft_accepted?: number;
  elapsed_ms?: number;
}

export interface ChatMessageItem {
  id: string;
  role: 'user' | 'assistant' | 'system';
  content: string;
  reasoning?: string;
  images?: ChatAttachment[];
  tool_calls?: { id: string; function: { name: string; arguments: string } }[];
  model?: string;
  format?: 'markdown' | 'openui';
  openuiState?: Record<string, unknown>;
  stats?: ChatTurnStats;
  createdAt: number;
}

export interface ChatSession {
  id: string;
  title: string;
  model: string;
  systemPrompt: string;
  openuiMode?: boolean;
  messages: ChatMessageItem[];
  updatedAt: number;
}

const DB_NAME = 'helios_chat_v1';
const STORE = 'sessions';

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE)) {
        db.createObjectStore(STORE, { keyPath: 'id' });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

export async function listChatSessions(): Promise<ChatSession[]> {
  try {
    const db = await openDb();
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE, 'readonly');
      const req = tx.objectStore(STORE).getAll();
      req.onsuccess = () => {
        const items = (req.result as ChatSession[]).sort((a, b) => b.updatedAt - a.updatedAt);
        resolve(items);
      };
      req.onerror = () => reject(req.error);
    });
  } catch {
    return [];
  }
}

export async function saveChatSession(session: ChatSession): Promise<void> {
  try {
    const db = await openDb();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE, 'readwrite');
      tx.objectStore(STORE).put(session);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  } catch {
    // Ignore private browsing IndexedDB failures gracefully
  }
}

export async function deleteChatSession(id: string): Promise<void> {
  try {
    const db = await openDb();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE, 'readwrite');
      tx.objectStore(STORE).delete(id);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  } catch {
    // noop
  }
}
