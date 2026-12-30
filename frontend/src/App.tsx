import React, { useEffect, useRef, useState } from 'react';

interface DocumentItem {
  id: string;
  title: string;
  filename: string;
  language: string;
  page_count: number;
  chunk_count: number;
  created_at: string;
}

interface Citation {
  document_id: string;
  document_title: string;
  filename: string;
  page_number: number;
  quote: string;
  score: number;
}

interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  text: string;
  grounded?: boolean;
  refused?: boolean;
  mode?: string;
  confidence?: number;
  citations?: Citation[];
}

const API_BASE = (import.meta.env.VITE_API_URL as string | undefined) || '';

const COPY = {
  en: {
    brandSub: 'Grounded Bilingual Document RAG',
    langBtn: 'العربية',
    docsTitle: 'Indexed Documents',
    allDocs: 'All Documents',
    uploadBtn: '+ Upload PDF / TXT / MD',
    uploading: 'Indexing…',
    noDocs: 'No documents indexed yet.',
    pages: 'pg',
    chunks: 'chunks',
    placeholder: 'Ask in Arabic or English — strictly grounded in your docs…',
    send: 'Ask',
    verified: '✓ Verified Sources',
    refused: 'ℹ Out of Scope',
    sourcesLabel: 'Citations',
    welcome:
      'Upload a PDF, TXT, or Markdown policy file (or ask about the preloaded Arabic & English banking/network samples). Every answer cites exact page numbers and refuses to guess.',
    chips: [
      'شو إجراءات النسخ الاحتياطي عبر RMAN؟',
      'Which native VLAN is mandatory on trunks?',
      'ما هي سياسة قفل الحساب في Active Directory؟',
      'شو مكونات طبخة المقلوبة؟',
    ],
    engineLocal: 'Local Grounded Mode',
    engineGroq: 'Groq LLM + Citations',
  },
  ar: {
    brandSub: 'مساعد مستندات عربي/إنجليزي موثّق بالمصادر',
    langBtn: 'English',
    docsTitle: 'المستندات المفهرسة',
    allDocs: 'جميع المستندات',
    uploadBtn: '+ رفع PDF / TXT / MD',
    uploading: 'جاري الفهرسة…',
    noDocs: 'لا توجد مستندات مفهرسة بعد.',
    pages: 'صفحة',
    chunks: 'مقطع',
    placeholder: 'اسألي بالعربية أو الإنجليزية — الإجابة فقط من المستندات…',
    send: 'إرسال',
    verified: '✓ إجابة موثّقة بالمصدر',
    refused: 'ℹ خارج نطاق المستندات',
    sourcesLabel: 'المصادر المقتبسة',
    welcome:
      'ارفعي ملف PDF أو TXT أو Markdown (أو جرّبي السؤال عن السياسات العربية والإنجليزية المحمّلة مسبقاً). كل إجابة تُرفق برقم الصفحة والاقتباس الدقيق، وترفض التخمين.',
    chips: [
      'شو إجراءات النسخ الاحتياطي عبر RMAN؟',
      'Which native VLAN is mandatory on trunks?',
      'ما هي سياسة قفل الحساب في Active Directory؟',
      'شو مكونات طبخة المقلوبة؟',
    ],
    engineLocal: 'وضع الاسترجاع المحلي الموثّق',
    engineGroq: 'Groq LLM + توثيق المصادر',
  },
};

export default function App() {
  const [lang, setLang] = useState<'en' | 'ar'>('en');
  const [docs, setDocs] = useState<DocumentItem[]>([]);
  const [selectedDocId, setSelectedDocId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [engine, setEngine] = useState<string>('extractive-local');
  const [activeCitation, setActiveCitation] = useState<Citation | null>(null);
  const [error, setError] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const t = COPY[lang];

  useEffect(() => {
    document.documentElement.lang = lang;
    document.documentElement.dir = lang === 'ar' ? 'rtl' : 'ltr';
  }, [lang]);

  async function refreshDocs() {
    try {
      const [docsRes, healthRes] = await Promise.all([
        fetch(`${API_BASE}/api/documents`),
        fetch(`${API_BASE}/health`),
      ]);
      if (docsRes.ok) {
        const data = await docsRes.json();
        setDocs(data.documents || []);
      }
      if (healthRes.ok) {
        const h = await healthRes.json();
        setEngine(h.engine || 'extractive-local');
      }
    } catch {
      setError(
        lang === 'ar'
          ? 'تعذّر الاتصال بخادم FastAPI (تأكدي من تشغيله على المنفذ 8000).'
          : 'Could not reach the FastAPI backend (ensure it is running on port 8000).'
      );
    }
  }

  useEffect(() => {
    refreshDocs();
  }, []);

  async function handleUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setError(null);
    setUploading(true);
    try {
      const fd = new FormData();
      fd.append('file', file);
      const res = await fetch(`${API_BASE}/api/documents/upload`, { method: 'POST', body: fd });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || 'Upload failed');
      }
      await refreshDocs();
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Upload failed');
    } finally {
      setUploading(false);
      if (fileRef.current) fileRef.current.value = '';
    }
  }

  async function handleDelete(id: string) {
    setError(null);
    const res = await fetch(`${API_BASE}/api/documents/${id}`, { method: 'DELETE' });
    if (res.ok) {
      if (selectedDocId === id) setSelectedDocId(null);
      await refreshDocs();
    }
  }

  async function sendQuery(text?: string) {
    const q = (text ?? input).trim();
    if (!q || loading) return;
    setError(null);
    setInput('');
    const userMsg: ChatMessage = { id: `u-${Date.now()}`, role: 'user', text: q };
    setMessages((prev) => [...prev, userMsg]);
    setLoading(true);
    try {
      const res = await fetch(`${API_BASE}/api/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: q, document_id: selectedDocId, top_k: 4 }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || 'Query failed');
      }
      const data = await res.json();
      const botMsg: ChatMessage = {
        id: `a-${Date.now()}`,
        role: 'assistant',
        text: data.answer,
        grounded: data.grounded,
        refused: data.refused,
        mode: data.mode,
        confidence: data.confidence,
        citations: data.citations || [],
      };
      setMessages((prev) => [...prev, botMsg]);
      if (data.citations && data.citations.length > 0) {
        setActiveCitation(data.citations[0]);
      }
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Query failed');
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <span className="dot" />
          <div>
            <strong>ArabicRAG Docs</strong>
            <span className="brand-sub">{t.brandSub}</span>
          </div>
        </div>
        <div className="topbar-actions">
          <span className="engine-pill">
            {engine === 'llm-groq' ? t.engineGroq : t.engineLocal}
          </span>
          <button className="ghost-btn" onClick={() => setLang(lang === 'en' ? 'ar' : 'en')}>
            {t.langBtn}
          </button>
        </div>
      </header>

      <div className="workspace">
        <aside className="sidebar">
          <div className="sidebar-header">
            <h3>{t.docsTitle}</h3>
            <input
              ref={fileRef}
              type="file"
              accept=".pdf,.txt,.md"
              hidden
              onChange={handleUpload}
            />
            <button
              className="primary-btn full"
              disabled={uploading}
              onClick={() => fileRef.current?.click()}
            >
              {uploading ? t.uploading : t.uploadBtn}
            </button>
          </div>

          <button
            className={`doc-item ${selectedDocId === null ? 'active' : ''}`}
            onClick={() => setSelectedDocId(null)}
          >
            <span>📚 {t.allDocs}</span>
            <span className="badge">{docs.length}</span>
          </button>

          <div className="doc-list">
            {docs.length === 0 ? (
              <p className="muted">{t.noDocs}</p>
            ) : (
              docs.map((doc) => (
                <div
                  key={doc.id}
                  className={`doc-item ${selectedDocId === doc.id ? 'active' : ''}`}
                  onClick={() => setSelectedDocId(doc.id)}
                >
                  <div className="doc-meta">
                    <div className="doc-title">{doc.title}</div>
                    <div className="doc-sub">
                      {doc.language.toUpperCase()} · {doc.page_count} {t.pages} · {doc.chunk_count} {t.chunks}
                    </div>
                  </div>
                  <button
                    className="delete-btn"
                    title="Delete"
                    onClick={(e) => {
                      e.stopPropagation();
                      handleDelete(doc.id);
                    }}
                  >
                    ✕
                  </button>
                </div>
              ))
            )}
          </div>

          {activeCitation && (
            <div className="citation-drawer">
              <div className="citation-drawer-head">
                <strong>
                  {activeCitation.document_title} · p.{activeCitation.page_number}
                </strong>
                <button className="delete-btn" onClick={() => setActiveCitation(null)}>
                  ✕
                </button>
              </div>
              <p className="citation-quote" dir="auto">
                “{activeCitation.quote}”
              </p>
              <div className="doc-sub">score: {activeCitation.score.toFixed(3)}</div>
            </div>
          )}
        </aside>

        <main className="chat-pane">
          {error && <div className="error-banner">{error}</div>}

          <div className="messages">
            {messages.length === 0 ? (
              <div className="empty-state">
                <p>{t.welcome}</p>
                <div className="chips">
                  {t.chips.map((c) => (
                    <button key={c} className="chip" onClick={() => sendQuery(c)}>
                      {c}
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              messages.map((m) => (
                <div key={m.id} className={`msg ${m.role}`}>
                  {m.role === 'assistant' && (
                    <div className="msg-meta">
                      <span className={m.refused ? 'pill-refused' : 'pill-verified'}>
                        {m.refused ? t.refused : t.verified}
                      </span>
                      {typeof m.confidence === 'number' && (
                        <span className="muted-sm">conf {(m.confidence * 100).toFixed(0)}%</span>
                      )}
                    </div>
                  )}
                  <p dir="auto">{m.text}</p>
                  {m.citations && m.citations.length > 0 && (
                    <div className="citations-row">
                      <span className="muted-sm">{t.sourcesLabel}:</span>
                      {m.citations.map((c, idx) => (
                        <button
                          key={`${m.id}-c-${idx}`}
                          className="cite-pill"
                          onClick={() => setActiveCitation(c)}
                        >
                          {c.document_title} · p.{c.page_number}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              ))
            )}
            {loading && <div className="msg assistant muted">…</div>}
          </div>

          <form
            className="composer"
            onSubmit={(e) => {
              e.preventDefault();
              sendQuery();
            }}
          >
            <input
              type="text"
              dir="auto"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder={t.placeholder}
            />
            <button type="submit" className="primary-btn" disabled={loading || !input.trim()}>
              {t.send}
            </button>
          </form>
        </main>
      </div>
    </div>
  );
}
