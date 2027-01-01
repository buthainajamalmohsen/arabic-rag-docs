import React, { useEffect, useMemo, useRef, useState } from 'react';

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
  timestamp?: string;
}

const API_BASE = (import.meta.env.VITE_API_URL as string | undefined) || '';

const COPY = {
  en: {
    brandSub: 'Enterprise Bilingual Document RAG',
    langBtn: 'العربية',
    themeLight: 'Light',
    themeDark: 'Dark',
    docsTitle: 'Knowledge Base',
    searchDocs: 'Filter documents…',
    allDocs: 'All Documents',
    dropTitle: 'Drop PDF, TXT, or MD here',
    dropSub: 'or click to browse · max 15 MB',
    uploading: 'Indexing pages & articles…',
    noDocs: 'No documents indexed yet.',
    noMatches: 'No matching documents.',
    pages: 'pages',
    chunks: 'chunks',
    statDocs: 'Docs',
    statPages: 'Pages',
    statChunks: 'Chunks',
    heroBadge: 'ZERO-HALLUCINATION · ARTICLE-AWARE RAG',
    heroTitle: 'Ask Your Arabic & English Documents With Proof.',
    heroSub:
      'Every response is strictly grounded in your uploaded files, linked to its exact page number and verbatim quote, and explicitly refuses to guess when a fact is missing.',
    featurePills: [
      'Article-Aware Chunking',
      'Hybrid BM25 + IDF',
      'Arabic PDF NFKC Fix',
      '100% groundguard Eval',
    ],
    startersLabel: 'Try a verified query',
    chips: [
      { tag: 'ORACLE · RMAN', q: 'شو إجراءات النسخ الاحتياطي عبر RMAN؟' },
      { tag: 'CISCO · VLAN', q: 'Which native VLAN is mandatory on trunks?' },
      { tag: 'ACTIVE DIRECTORY', q: 'ما هي سياسة قفل الحساب في Active Directory؟' },
      { tag: 'REFUSAL TEST', q: 'شو مكونات طبخة المقلوبة؟' },
    ],
    placeholder: 'Ask in Arabic or English — strictly grounded in your documents…',
    send: 'Ask',
    clearChat: 'New Chat',
    verified: 'Verified Sources',
    refused: 'Out of Scope',
    sourcesLabel: 'Citations',
    inspectorTitle: 'Source Inspector',
    pagePrefix: 'Page',
    scoreLabel: 'Relevance',
    copy: 'Copy',
    copied: 'Copied!',
    engineLocal: 'Local Grounded',
    engineGroq: 'Groq LLM',
    thinking: 'Searching indexed pages…',
  },
  ar: {
    brandSub: 'نظام استرجاع مستندات عربي/إنجليزي موثّق',
    langBtn: 'English',
    themeLight: 'فاتح',
    themeDark: 'داكن',
    docsTitle: 'قاعدة المعرفة',
    searchDocs: 'ابحثي في المستندات…',
    allDocs: 'جميع المستندات',
    dropTitle: 'اسحبي ملف PDF أو TXT أو MD هنا',
    dropSub: 'أو اضغطي للاختيار · حد أقصى 15 MB',
    uploading: 'جاري فهرسة الصفحات والمواد…',
    noDocs: 'لا توجد مستندات مفهرسة بعد.',
    noMatches: 'لا توجد نتائج مطابقة.',
    pages: 'صفحة',
    chunks: 'مقطع',
    statDocs: 'مستندات',
    statPages: 'صفحات',
    statChunks: 'مقاطع',
    heroBadge: 'بدون هلوسة · تقطيع ذكي حسب المواد',
    heroTitle: 'اسألي مستنداتكِ العربية والإنجليزية بدليل قاطع.',
    heroSub:
      'كل إجابة مستخرجة حصرياً من ملفاتكِ المرفوعة ومربوطة برقم الصفحة والنص المقتبس حرفياً، مع رفض صريح لأي سؤال خارج نطاق المستندات.',
    featurePills: [
      'تقطيع حسب المواد',
      'استرجاع BM25 + IDF',
      'إصلاح PDF العربي',
      'تقييم groundguard 100%',
    ],
    startersLabel: 'جرّبي أحد الأسئلة الموثّقة',
    chips: [
      { tag: 'ORACLE · RMAN', q: 'شو إجراءات النسخ الاحتياطي عبر RMAN؟' },
      { tag: 'CISCO · VLAN', q: 'Which native VLAN is mandatory on trunks?' },
      { tag: 'ACTIVE DIRECTORY', q: 'ما هي سياسة قفل الحساب في Active Directory؟' },
      { tag: 'اختبار الرفض', q: 'شو مكونات طبخة المقلوبة؟' },
    ],
    placeholder: 'اسألي بالعربية أو الإنجليزية — الإجابة فقط من المستندات…',
    send: 'إرسال',
    clearChat: 'محادثة جديدة',
    verified: 'مصادر موثّقة',
    refused: 'خارج النطاق',
    sourcesLabel: 'المصادر',
    inspectorTitle: 'عارض المصدر المقتبس',
    pagePrefix: 'صفحة',
    scoreLabel: 'درجة المطابقة',
    copy: 'نسخ',
    copied: 'تم النسخ!',
    engineLocal: 'استرجاع محلي موثّق',
    engineGroq: 'Groq LLM',
    thinking: 'جاري البحث في الصفحات المفهرسة…',
  },
};

export default function App() {
  const [lang, setLang] = useState<'en' | 'ar'>('en');
  const [theme, setTheme] = useState<'dark' | 'light'>(() => {
    try {
      return localStorage.getItem('arabic_rag_theme') === 'light' ? 'light' : 'dark';
    } catch {
      return 'dark';
    }
  });
  const [docs, setDocs] = useState<DocumentItem[]>([]);
  const [docSearch, setDocSearch] = useState('');
  const [selectedDocId, setSelectedDocId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [dragActive, setDragActive] = useState(false);
  const [engine, setEngine] = useState<string>('extractive-local');
  const [activeCitation, setActiveCitation] = useState<Citation | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const bottomRef = useRef<HTMLDivElement>(null);
  const t = COPY[lang];

  useEffect(() => {
    document.documentElement.lang = lang;
    document.documentElement.dir = lang === 'ar' ? 'rtl' : 'ltr';
  }, [lang]);

  useEffect(() => {
    if (theme === 'light') {
      document.documentElement.setAttribute('data-theme', 'light');
    } else {
      document.documentElement.removeAttribute('data-theme');
    }
    try {
      localStorage.setItem('arabic_rag_theme', theme);
    } catch {
      // ignore storage errors
    }
  }, [theme]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, loading]);

  const totals = useMemo(() => {
    return {
      docs: docs.length,
      pages: docs.reduce((acc, d) => acc + d.page_count, 0),
      chunks: docs.reduce((acc, d) => acc + d.chunk_count, 0),
    };
  }, [docs]);

  const filteredDocs = useMemo(() => {
    const q = docSearch.trim().toLowerCase();
    if (!q) return docs;
    return docs.filter(
      (d) =>
        d.title.toLowerCase().includes(q) ||
        d.filename.toLowerCase().includes(q) ||
        d.language.toLowerCase().includes(q)
    );
  }, [docs, docSearch]);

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

  async function uploadFile(file: File) {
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
      const created = await res.json();
      await refreshDocs();
      if (created?.document?.id) {
        setSelectedDocId(created.document.id);
      }
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Upload failed');
    } finally {
      setUploading(false);
      if (fileRef.current) fileRef.current.value = '';
    }
  }

  async function handleUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (file) await uploadFile(file);
  }

  async function handleDrop(e: React.DragEvent<HTMLDivElement>) {
    e.preventDefault();
    setDragActive(false);
    const file = e.dataTransfer.files?.[0];
    if (file) await uploadFile(file);
  }

  async function handleDelete(id: string) {
    setError(null);
    const res = await fetch(`${API_BASE}/api/documents/${id}`, { method: 'DELETE' });
    if (res.ok) {
      if (selectedDocId === id) setSelectedDocId(null);
      if (activeCitation?.document_id === id) setActiveCitation(null);
      await refreshDocs();
    }
  }

  async function handleCopy(id: string, text: string) {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId((prev) => (prev === id ? null : prev)), 1800);
    } catch {
      // ignore clipboard restrictions
    }
  }

  async function sendQuery(text?: string) {
    const q = (text ?? input).trim();
    if (!q || loading) return;
    setError(null);
    setInput('');
    const nowLabel = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    const userMsg: ChatMessage = { id: `u-${Date.now()}`, role: 'user', text: q, timestamp: nowLabel };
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
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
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

  const selectedDocName = selectedDocId
    ? docs.find((d) => d.id === selectedDocId)?.title || t.allDocs
    : t.allDocs;

  return (
    <div className="app-shell">
      <div className="ambient-glow" aria-hidden="true" />
      <div className="bg-grid" aria-hidden="true" />

      <header className="topbar">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">
            <span className="brand-mark-dot" />
          </div>
          <div>
            <div className="brand-title-row">
              <strong>ArabicRAG Docs</strong>
              <span className="version-tag">v0.2</span>
            </div>
            <span className="brand-sub">{t.brandSub}</span>
          </div>
        </div>

        <div className="topbar-stats">
          <div className="stat-chip">
            <span className="stat-val">{totals.docs}</span>
            <span className="stat-lbl">{t.statDocs}</span>
          </div>
          <div className="stat-chip">
            <span className="stat-val">{totals.pages}</span>
            <span className="stat-lbl">{t.statPages}</span>
          </div>
          <div className="stat-chip">
            <span className="stat-val">{totals.chunks}</span>
            <span className="stat-lbl">{t.statChunks}</span>
          </div>
        </div>

        <div className="topbar-actions">
          <span className="engine-pill">
            <span className={`status-dot ${engine === 'llm-groq' ? 'cloud' : 'local'}`} />
            {engine === 'llm-groq' ? t.engineGroq : t.engineLocal}
          </span>
          <button
            className="ghost-btn icon-btn"
            onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}
            title={theme === 'dark' ? t.themeLight : t.themeDark}
            aria-label="Toggle color theme"
          >
            {theme === 'dark' ? '☀️' : '🌙'}
          </button>
          <button className="ghost-btn" onClick={() => setLang(lang === 'en' ? 'ar' : 'en')}>
            {t.langBtn}
          </button>
        </div>
      </header>

      <div className="workspace">
        <aside className="sidebar">
          <div className="sidebar-section">
            <div className="section-head">
              <h3>{t.docsTitle}</h3>
              <span className="count-pill">{docs.length}</span>
            </div>

            <input
              ref={fileRef}
              type="file"
              accept=".pdf,.txt,.md"
              hidden
              onChange={handleUpload}
            />

            <div
              className={`dropzone ${dragActive ? 'drag-active' : ''} ${uploading ? 'is-uploading' : ''}`}
              role="button"
              tabIndex={0}
              onClick={() => !uploading && fileRef.current?.click()}
              onKeyDown={(e) => {
                if ((e.key === 'Enter' || e.key === ' ') && !uploading) {
                  e.preventDefault();
                  fileRef.current?.click();
                }
              }}
              onDragOver={(e) => {
                e.preventDefault();
                setDragActive(true);
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={handleDrop}
            >
              <div className="dropzone-icon">{uploading ? '⏳' : '📄'}</div>
              <div className="dropzone-title">{uploading ? t.uploading : t.dropTitle}</div>
              {!uploading && <div className="dropzone-sub">{t.dropSub}</div>}
            </div>

            {docs.length > 2 && (
              <input
                type="search"
                className="doc-search"
                dir="auto"
                value={docSearch}
                onChange={(e) => setDocSearch(e.target.value)}
                placeholder={t.searchDocs}
              />
            )}
          </div>

          <button
            className={`doc-item ${selectedDocId === null ? 'active' : ''}`}
            onClick={() => setSelectedDocId(null)}
          >
            <div className="doc-meta">
              <div className="doc-title">📚 {t.allDocs}</div>
              <div className="doc-sub">
                {totals.pages} {t.pages} · {totals.chunks} {t.chunks}
              </div>
            </div>
            <span className="badge">{docs.length}</span>
          </button>

          <div className="doc-list">
            {docs.length === 0 ? (
              <p className="muted empty-docs">{t.noDocs}</p>
            ) : filteredDocs.length === 0 ? (
              <p className="muted empty-docs">{t.noMatches}</p>
            ) : (
              filteredDocs.map((doc) => (
                <div
                  key={doc.id}
                  className={`doc-item ${selectedDocId === doc.id ? 'active' : ''}`}
                  onClick={() => setSelectedDocId(doc.id)}
                >
                  <div className="doc-meta">
                    <div className="doc-title-row">
                      <span className={`lang-badge ${doc.language === 'ar' ? 'ar' : 'en'}`}>
                        {doc.language.toUpperCase()}
                      </span>
                      <span className="doc-title" dir="auto">{doc.title}</span>
                    </div>
                    <div className="doc-sub">
                      {doc.page_count} {t.pages} · {doc.chunk_count} {t.chunks}
                    </div>
                  </div>
                  <button
                    className="delete-btn"
                    title="Delete"
                    aria-label={`Delete ${doc.title}`}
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
                <div className="citation-drawer-title">
                  <span className="inspector-label">{t.inspectorTitle}</span>
                  <strong>
                    {activeCitation.document_title} · {t.pagePrefix} {activeCitation.page_number}
                  </strong>
                </div>
                <button className="delete-btn" onClick={() => setActiveCitation(null)} aria-label="Close citation">
                  ✕
                </button>
              </div>
              <p className="citation-quote" dir="auto">
                “{activeCitation.quote}”
              </p>
              <div className="meter-row">
                <span className="doc-sub">
                  {t.scoreLabel}: <strong>{(activeCitation.score * 100).toFixed(0)}%</strong>
                </span>
                <button
                  className="mini-copy-btn"
                  onClick={() => handleCopy('cite', activeCitation.quote)}
                >
                  {copiedId === 'cite' ? t.copied : t.copy}
                </button>
              </div>
              <div className="meter-track">
                <div
                  className="meter-fill"
                  style={{ width: `${Math.min(100, Math.max(8, activeCitation.score * 100))}%` }}
                />
              </div>
            </div>
          )}
        </aside>

        <main className="chat-pane">
          {error && (
            <div className="error-banner" role="alert">
              <span>⚠ {error}</span>
              <button className="delete-btn" onClick={() => setError(null)}>✕</button>
            </div>
          )}

          <div className="chat-subheader">
            <span className="scope-pill">
              <span className="scope-dot" />
              {selectedDocName}
            </span>
            {messages.length > 0 && (
              <button
                className="ghost-btn sm"
                onClick={() => {
                  setMessages([]);
                  setActiveCitation(null);
                }}
              >
                ↺ {t.clearChat}
              </button>
            )}
          </div>

          <div className="messages">
            {messages.length === 0 ? (
              <div className="hero-empty">
                <div className="hero-badge">{t.heroBadge}</div>
                <h1 className="hero-title">{t.heroTitle}</h1>
                <p className="hero-sub">{t.heroSub}</p>

                <div className="feature-pills">
                  {t.featurePills.map((fp) => (
                    <span key={fp} className="feature-pill">
                      ✦ {fp}
                    </span>
                  ))}
                </div>

                <div className="starters-label">{t.startersLabel}</div>
                <div className="starter-grid">
                  {t.chips.map((c) => (
                    <button key={c.q} className="starter-card" onClick={() => sendQuery(c.q)}>
                      <span className="starter-tag">{c.tag}</span>
                      <span className="starter-q" dir="auto">{c.q}</span>
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              messages.map((m) => (
                <div key={m.id} className={`msg-wrap ${m.role}`}>
                  <div className={`msg ${m.role}`}>
                    {m.role === 'assistant' && (
                      <div className="msg-meta">
                        <div className="msg-meta-left">
                          <span className={m.refused ? 'pill-refused' : 'pill-verified'}>
                            {m.refused ? 'ℹ ' + t.refused : '✓ ' + t.verified}
                          </span>
                          {typeof m.confidence === 'number' && !m.refused && (
                            <span className="conf-wrap">
                              <span className="conf-bar">
                                <span
                                  className="conf-fill"
                                  style={{ width: `${Math.min(100, Math.round(m.confidence * 100))}%` }}
                                />
                              </span>
                              <span className="mono-sm">{(m.confidence * 100).toFixed(0)}%</span>
                            </span>
                          )}
                        </div>
                        <button
                          className="mini-copy-btn"
                          onClick={() => handleCopy(m.id, m.text)}
                        >
                          {copiedId === m.id ? t.copied : t.copy}
                        </button>
                      </div>
                    )}
                    <p className="msg-body" dir="auto">{m.text}</p>
                    {m.citations && m.citations.length > 0 && (
                      <div className="citations-row">
                        <span className="muted-sm">{t.sourcesLabel}:</span>
                        {m.citations.map((c, idx) => (
                          <button
                            key={`${m.id}-c-${idx}`}
                            className={`cite-pill ${
                              activeCitation?.document_id === c.document_id &&
                              activeCitation?.page_number === c.page_number
                                ? 'active'
                                : ''
                            }`}
                            onClick={() => setActiveCitation(c)}
                          >
                            {c.document_title} · p.{c.page_number}
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                  {m.timestamp && <span className="msg-time">{m.timestamp}</span>}
                </div>
              ))
            )}
            {loading && (
              <div className="msg-wrap assistant">
                <div className="msg assistant typing-card">
                  <span className="typing-dots">
                    <i /><i /><i />
                  </span>
                  <span className="muted-sm">{t.thinking}</span>
                </div>
              </div>
            )}
            <div ref={bottomRef} />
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
              maxLength={600}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder={t.placeholder}
            />
            {input.length > 0 && <span className="char-count">{input.length}/600</span>}
            <button type="submit" className="primary-btn" disabled={loading || !input.trim()}>
              {t.send} ↵
            </button>
          </form>
        </main>
      </div>
    </div>
  );
}
