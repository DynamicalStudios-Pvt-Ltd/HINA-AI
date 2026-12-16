"use client";

import { useEffect, useRef, useState } from "react";
import {
  Sparkles,
  Volume2,
  VolumeX,
  PanelRight,
  ArrowUp,
  ChevronDown,
  Plus,
  Copy,
  Mic,
  MicOff,
  History,
  LogIn,
  LogOut,
  X,
  BookOpen,
  Settings,
} from "lucide-react";
import { WorkspaceDrawer } from "@/components/WorkspaceDrawer";
import { LibraryView } from "@/components/LibraryView";
import { SettingsView } from "@/components/SettingsView";

type ModelItem = {
  id: string;
  name: string;
  group: string;
  provider: string;
  badge?: string;
  configured?: boolean;
};

type Msg = {
  role: "user" | "assistant";
  text: string;
  model?: string;
  images?: { url: string; prompt?: string }[];
  docs?: { url: string; filename: string }[];
};

export default function StudioPage() {
  const [view, setView] = useState<"chat" | "library" | "settings">("chat");
  const [welcomeBanner, setWelcomeBanner] = useState("Welcome back, Dynamical Studios.");
  const [ctxMenu, setCtxMenu] = useState<{ x: number; y: number; text: string } | null>(null);
  const [speaking, setSpeaking] = useState(false);
  const [listening, setListening] = useState(false);
  const [voiceOn, setVoiceOn] = useState(false);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [drawerTab, setDrawerTab] = useState<"browser" | "coder" | "scale">("browser");

  const [models, setModels] = useState<ModelItem[]>([]);
  const [activeModel, setActiveModel] = useState("openrouter/free");
  const [modelMenuOpen, setModelMenuOpen] = useState(false);

  const [messages, setMessages] = useState<Msg[]>([]);
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);

  const [user, setUser] = useState<{ id: string; name?: string; email?: string; plan?: string } | null>(null);
  const [authOpen, setAuthOpen] = useState(false);
  const [authEmail, setAuthEmail] = useState("");
  const [authPass, setAuthPass] = useState("");
  const [authName, setAuthName] = useState("");
  const [authErr, setAuthErr] = useState("");
  const [chats, setChats] = useState<{ id: string; title: string }[]>([]);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [activeChatId, setActiveChatId] = useState<string | null>(null);

  const audioRef = useRef<HTMLAudioElement | null>(null);
  const endRef = useRef<HTMLDivElement | null>(null);

  const refreshMe = async () => {
    try {
      const r = await fetch("/api/auth/me");
      const d = await r.json();
      setUser(d.user || null);
      if (d.user) {
        const cr = await fetch("/api/chats");
        const cd = await cr.json();
        setChats(cd.chats || []);
      } else {
        setChats([]);
      }
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    refreshMe();
    fetch("/api/welcome")
      .then((r) => r.json())
      .then((d) => {
        if (d.greeting) setWelcomeBanner(String(d.greeting));
      })
      .catch(() => {});
    fetch("/api/models")
      .then((r) => r.json())
      .then((d) => {
        const list: ModelItem[] = d.models || [];
        setModels(list);
        if (list.length && !list.some((m) => m.id === activeModel)) {
          setActiveModel(list[0].id);
        }
      })
      .catch(() => {});
  }, [activeModel]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, sending]);

  const speakKokoro = async (text: string) => {
    if (!voiceOn || !text.trim()) return;
    const chunks = text
      .slice(0, 600)
      .split(/(?<=[.!?])\s+/)
      .map((s) => s.trim())
      .filter(Boolean);
    if (!chunks.length) return;

    const fetchAudio = async (chunk: string) => {
      const r = await fetch("/api/tts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: chunk, preset: "Anime Soft (H.I.N.A)" }),
      });
      if (!r.ok) return null;
      return URL.createObjectURL(await r.blob());
    };

    try {
      setSpeaking(true);
      let nextPromise: Promise<string | null> | null = fetchAudio(chunks[0]);
      for (let i = 0; i < chunks.length; i++) {
        const url = await nextPromise;
        nextPromise = i + 1 < chunks.length ? fetchAudio(chunks[i + 1]) : null;
        if (!url) continue;
        await new Promise<void>((resolve) => {
          if (audioRef.current) audioRef.current.pause();
          const a = new Audio(url);
          audioRef.current = a;
          a.onended = () => { URL.revokeObjectURL(url); resolve(); };
          a.onerror = () => { URL.revokeObjectURL(url); resolve(); };
          a.play().catch(() => resolve());
        });
      }
    } catch {
      // ignore audio autoplay block
    } finally {
      setSpeaking(false);
    }
  };

  const sendMessage = async (overrideText?: string) => {
    const prompt = (overrideText ?? input).trim();
    if (!prompt || sending) return;
    if (!overrideText) setInput("");
    setView("chat");
    setMessages((prev) => [...prev, { role: "user", text: prompt }]);
    setSending(true);
    const isMediaCmd = /^\/(imagine|image|agent|team|research)\b/i.test(prompt);
    try {
      if (!isMediaCmd) {
        const sr = await fetch("/api/chat/stream", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ prompt, model: activeModel, private: false, chat_id: activeChatId }),
        });
        const ct = sr.headers.get("content-type") || "";
        if (sr.ok && sr.body && ct.includes("text/event-stream")) {
          setMessages((prev) => [...prev, { role: "assistant", text: "Thinking...", model: activeModel }]);
          const reader = sr.body.getReader();
          const dec = new TextDecoder();
          let buf = "";
          let acc = "";
          let finalModel = activeModel;
          let streamDone = false;
          while (!streamDone) {
            const { value, done } = await reader.read();
            if (done) break;
            buf += dec.decode(value, { stream: true });
            const parts = buf.split("\n\n");
            buf = parts.pop() || "";
            for (const part of parts) {
              const line = part.split("\n").find((l) => l.startsWith("data: "));
              if (!line) continue;
              try {
                const evt = JSON.parse(line.slice(6));
                if (evt.type === "delta" && evt.text) {
                  acc += evt.text;
                  setMessages((prev) => {
                    const copy = [...prev];
                    copy[copy.length - 1] = { role: "assistant", text: acc, model: finalModel };
                    return copy;
                  });
                } else if (evt.type === "done") {
                  if (evt.reply) acc = String(evt.reply);
                  if (evt.model) finalModel = String(evt.model);
                  setMessages((prev) => {
                    const copy = [...prev];
                    copy[copy.length - 1] = { role: "assistant", text: acc || "No response.", model: finalModel };
                    return copy;
                  });
                  streamDone = true;
                  break;
                } else if (evt.type === "error") {
                  acc = String(evt.error || "Stream error");
                  setMessages((prev) => {
                    const copy = [...prev];
                    copy[copy.length - 1] = { role: "assistant", text: acc, model: finalModel };
                    return copy;
                  });
                  streamDone = true;
                  break;
                }
              } catch {
                // ignore partial JSON
              }
            }
          }
          reader.cancel().catch(() => {});
          if (acc) speakKokoro(acc);
          return;
        }
      }
      const r = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt, model: activeModel, private: false, chat_id: activeChatId }),
      });
      const raw = await r.text();
      let d: { reply?: string; error?: string; model?: string; chat_id?: string; images?: { url: string; prompt?: string }[]; docs?: { url: string; filename: string }[] } = {};
      try {
        d = JSON.parse(raw);
      } catch {
        d = { error: raw || `HTTP ${r.status}` };
      }
      if (d.chat_id) setActiveChatId(d.chat_id);
      const reply = String(d.reply || d.error || "No response.");
      setMessages((prev) => [
        ...prev,
        { role: "assistant", text: reply, model: d.model || activeModel, images: d.images || [], docs: d.docs || [] },
      ]);
      speakKokoro(reply);
    } catch (e) {
      setMessages((prev) => [...prev, { role: "assistant", text: `Connection error: ${String(e)}` }]);
    } finally {
      setSending(false);
    }
  };

  const activeModelObj = models.find((m) => m.id === activeModel);

  return (
    <div
      onClick={() => ctxMenu && setCtxMenu(null)}
      className="h-screen w-screen flex bg-[#050508] text-zinc-100 relative overflow-hidden"
    >
      <div className="pointer-events-none fixed inset-0 bg-[radial-gradient(ellipse_at_top,_rgba(255,255,255,0.045),_transparent_55%),radial-gradient(ellipse_at_bottom_right,_rgba(56,189,248,0.04),_transparent_50%)]" />

      {/* Minimal Monochrome Left Rail */}
      <aside className="w-[62px] shrink-0 border-r border-white/[0.07] bg-[#060608]/95 backdrop-blur-xl z-20 flex flex-col items-center py-3.5 gap-2.5">
        <button
          onClick={() => {
            setMessages([]);
            setActiveChatId(null);
            setView("chat");
          }}
          title="New Chat"
          className="w-10 h-10 rounded-xl bg-white/[0.06] border border-white/15 flex items-center justify-center hover:bg-white/15 transition mb-1"
        >
          <Plus className="w-4 h-4 text-white" />
        </button>

        <button
          onClick={() => setHistoryOpen((o) => !o)}
          title="Saved Chats"
          className={`w-10 h-10 rounded-xl flex items-center justify-center transition ${
            historyOpen ? "bg-white/12 text-white border border-white/20" : "text-zinc-500 hover:text-zinc-100 hover:bg-white/5"
          }`}
        >
          <History className="w-4 h-4" />
        </button>

        <div className="w-6 h-px bg-white/[0.08] my-0.5" />

        {[
          { id: "chat", icon: Sparkles, label: "Studio" },
          { id: "library", icon: BookOpen, label: "Library" },
          { id: "settings", icon: Settings, label: "Settings" },
        ].map((item) => {
          const Icon = item.icon;
          const on = view === item.id;
          return (
            <button
              key={item.id}
              onClick={() => setView(item.id as typeof view)}
              title={item.label}
              className={`w-10 h-10 rounded-xl flex items-center justify-center transition ${
                on
                  ? "bg-white text-zinc-950 shadow-[0_0_20px_rgba(255,255,255,0.16)]"
                  : "text-zinc-500 hover:text-zinc-100 hover:bg-white/5"
              }`}
            >
              <Icon className="w-4 h-4" />
            </button>
          );
        })}

        <div className="mt-auto">
          {user ? (
            <button
              onClick={async () => {
                await fetch("/api/auth/logout", { method: "POST" });
                refreshMe();
              }}
              title={`Signed in as ${user.name || user.email} (Sign out)`}
              className="w-10 h-10 rounded-xl bg-sky-500/15 border border-sky-400/30 flex items-center justify-center text-sky-200 hover:bg-sky-500/25 transition"
            >
              <LogOut className="w-4 h-4" />
            </button>
          ) : (
            <button
              onClick={() => setAuthOpen(true)}
              title="Sign In / Account"
              className="w-10 h-10 rounded-xl flex items-center justify-center text-zinc-400 hover:text-white hover:bg-white/5 transition"
            >
              <LogIn className="w-4 h-4" />
            </button>
          )}
        </div>
      </aside>

      {historyOpen && (
        <div className="fixed left-[62px] top-12 bottom-0 w-64 z-30 border-r border-white/10 bg-[#080a10]/95 backdrop-blur-xl p-3 flex flex-col gap-2">
          <div className="flex items-center justify-between text-xs font-semibold text-zinc-300 px-1">
            <span>Chat History</span>
            <button onClick={() => setHistoryOpen(false)} className="text-zinc-500 hover:text-white">
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
          <div className="flex-1 overflow-y-auto space-y-1">
            {chats.length === 0 ? (
              <div className="text-[11px] text-zinc-500 px-1 py-2">
                {user ? "No saved chats yet." : "Sign in to save & load chat history."}
              </div>
            ) : (
              chats.map((c) => (
                <button
                  key={c.id}
                  onClick={async () => {
                    const r = await fetch(`/api/chats?id=${encodeURIComponent(c.id)}`);
                    const d = await r.json();
                    const msgs = (d.chat?.messages || []).map((m: { role: string; text: string }) => ({
                      role: m.role === "user" ? "user" : "assistant",
                      text: m.text,
                    }));
                    setActiveChatId(c.id);
                    setMessages(msgs);
                    setView("chat");
                    setHistoryOpen(false);
                  }}
                  className="w-full text-left px-2.5 py-2 rounded-lg text-xs text-zinc-300 hover:bg-white/5 truncate"
                >
                  {c.title || "Untitled"}
                </button>
              ))
            )}
          </div>
        </div>
      )}

      {authOpen && (
        <div className="fixed inset-0 z-50 bg-black/70 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="w-full max-w-sm rounded-2xl border border-white/15 bg-[#0c0e17] p-5 space-y-3 shadow-2xl">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold">Sign in to H.I.N.A</h3>
              <button onClick={() => setAuthOpen(false)} className="text-zinc-400 hover:text-white">
                <X className="w-4 h-4" />
              </button>
            </div>
            <a
              href="/api/auth/google/start"
              className="block w-full text-center py-2 rounded-xl bg-white text-zinc-950 text-xs font-semibold hover:bg-zinc-200"
            >
              Continue with Google
            </a>
            <div className="text-center text-[10.5px] text-zinc-500">or with email</div>
            <input
              value={authName}
              onChange={(e) => setAuthName(e.target.value)}
              placeholder="Name (for signup)"
              className="w-full bg-white/5 border border-white/10 rounded-xl px-3 py-2 text-xs outline-none"
            />
            <input
              value={authEmail}
              onChange={(e) => setAuthEmail(e.target.value)}
              placeholder="Email"
              className="w-full bg-white/5 border border-white/10 rounded-xl px-3 py-2 text-xs outline-none"
            />
            <input
              type="password"
              value={authPass}
              onChange={(e) => setAuthPass(e.target.value)}
              placeholder="Password"
              className="w-full bg-white/5 border border-white/10 rounded-xl px-3 py-2 text-xs outline-none"
            />
            {authErr && <div className="text-[11px] text-rose-400">{authErr}</div>}
            <div className="flex gap-2">
              <button
                onClick={async () => {
                  setAuthErr("");
                  const r = await fetch("/api/auth/login", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ email: authEmail, password: authPass }),
                  });
                  const d = await r.json();
                  if (!r.ok) { setAuthErr(d.error || "Login failed"); return; }
                  setAuthOpen(false);
                  refreshMe();
                }}
                className="flex-1 py-2 rounded-xl bg-sky-500 text-zinc-950 text-xs font-semibold hover:bg-sky-400"
              >
                Sign In
              </button>
              <button
                onClick={async () => {
                  setAuthErr("");
                  const r = await fetch("/api/auth/signup", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ email: authEmail, password: authPass, name: authName || "User" }),
                  });
                  const d = await r.json();
                  if (!r.ok) { setAuthErr(d.error || "Signup failed"); return; }
                  setAuthOpen(false);
                  refreshMe();
                }}
                className="flex-1 py-2 rounded-xl bg-white/10 text-white text-xs font-medium hover:bg-white/15"
              >
                Sign Up
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Main Content */}
      <main className="flex-1 flex flex-col min-w-0 relative z-10">
        {/* Hairline Topbar */}
        <header className="h-12 px-5 border-b border-white/[0.06] flex items-center justify-between bg-[#050508]/60 backdrop-blur-md">
          <div className="flex items-center gap-2.5">
            <span className="w-2 h-2 rounded-full bg-gradient-to-tr from-sky-400 to-violet-500 shadow-[0_0_12px_rgba(56,189,248,0.8)]" />
            <span className="text-sm font-semibold tracking-tight">H.I.N.A</span>
            <span className="text-[11px] text-zinc-500 font-mono">Neural Studio</span>
          </div>
          <div className="flex items-center gap-2">
            <button
              onClick={() => setVoiceOn((v) => !v)}
              className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs border transition ${
                voiceOn ? "border-sky-400/30 bg-sky-500/10 text-sky-200" : "border-white/10 text-zinc-400"
              }`}
            >
              {voiceOn ? <Volume2 className="w-3.5 h-3.5" /> : <VolumeX className="w-3.5 h-3.5" />}
              Voice
            </button>
            <button
              onClick={() => setDrawerOpen((o) => !o)}
              className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs border border-white/10 bg-white/[0.04] hover:bg-white/10 text-zinc-200 transition"
            >
              <PanelRight className="w-3.5 h-3.5" /> Workspace
            </button>
          </div>
        </header>

        {/* Active View */}
        <div className="flex-1 min-h-0 flex flex-col">
          {view === "library" && <LibraryView />}
          {view === "settings" && <SettingsView models={models} />}
          {view === "chat" && (
            <>
              <div className="flex-1 overflow-y-auto px-4 py-6">
                {messages.length === 0 ? (
                  <div className="h-full flex flex-col items-center justify-center text-center max-w-2xl mx-auto px-4">
                    <h1 className="text-3xl sm:text-4xl font-semibold tracking-tight bg-gradient-to-b from-white via-zinc-200 to-zinc-500 bg-clip-text text-transparent">
                      {welcomeBanner}
                    </h1>
                  </div>
                ) : (
                  <div className="max-w-3xl mx-auto space-y-5">
                    {messages.map((m, idx) => (
                      <div key={idx} className={`flex ${m.role === "user" ? "justify-end" : "justify-start"}`}>
                        <div
                          onContextMenu={(e) => {
                            e.preventDefault();
                            setCtxMenu({ x: e.clientX, y: e.clientY, text: m.text });
                          }}
                          className={`max-w-[82%] rounded-2xl px-4 py-3 text-sm leading-relaxed ${
                            m.role === "user"
                              ? "bg-white/10 text-white border border-white/10"
                              : "bg-[#0c0e17]/80 backdrop-blur-md border border-white/[0.08] text-zinc-200"
                          }`}
                        >
                          <div className="whitespace-pre-wrap">{m.text}</div>
                          {m.images && m.images.length > 0 && (
                            <div className="mt-3 grid gap-2">
                              {m.images.map((img, i) => (
                                <img
                                  key={i}
                                  src={img.url}
                                  alt={img.prompt || "Generated image"}
                                  className="rounded-xl border border-white/10 max-w-sm w-full object-cover"
                                />
                              ))}
                            </div>
                          )}
                          {m.docs && m.docs.length > 0 && (
                            <div className="mt-2 flex flex-wrap gap-2">
                              {m.docs.map((doc, i) => (
                                <a
                                  key={i}
                                  href={doc.url}
                                  target="_blank"
                                  rel="noreferrer"
                                  className="px-2.5 py-1 rounded-lg bg-sky-500/15 border border-sky-400/30 text-xs text-sky-200 hover:bg-sky-500/25"
                                >
                                  {doc.filename}
                                </a>
                              ))}
                            </div>
                          )}
                        </div>
                      </div>
                    ))}
                    {sending && (
                      <div className="text-xs text-sky-300/80 animate-pulse px-2">H.I.N.A is thinking...</div>
                    )}
                    <div ref={endRef} />
                  </div>
                )}
              </div>

              {/* Floating Minimal Command Dock */}
              <div className="px-4 pb-5 pt-2">
                <div className="max-w-3xl mx-auto relative rounded-2xl border border-white/12 bg-[#0c0e17]/85 backdrop-blur-2xl shadow-2xl p-2 flex items-end gap-2">
                  <textarea
                    rows={1}
                    value={input}
                    onChange={(e) => setInput(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" && !e.shiftKey) {
                        e.preventDefault();
                        sendMessage();
                      }
                    }}
                    placeholder="Ask H.I.N.A anything..."
                    className="flex-1 bg-transparent px-3 py-2 text-sm text-zinc-100 placeholder:text-zinc-500 outline-none resize-none max-h-36"
                  />

                  <div className="relative">
                    <button
                      onClick={() => setModelMenuOpen((o) => !o)}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-white/[0.05] hover:bg-white/10 border border-white/10 text-xs text-zinc-200 transition"
                    >
                      <span className="max-w-[140px] truncate">{activeModelObj?.name || activeModel}</span>
                      <ChevronDown className="w-3.5 h-3.5 text-zinc-400" />
                    </button>

                    {modelMenuOpen && (
                      <div className="absolute bottom-11 right-0 w-72 rounded-2xl border border-white/12 bg-[#0b0d15]/95 backdrop-blur-2xl shadow-2xl p-1.5 z-50">
                        {models.map((m) => (
                          <button
                            key={m.id}
                            onClick={() => {
                              setActiveModel(m.id);
                              setModelMenuOpen(false);
                            }}
                            className={`w-full flex items-center justify-between px-3 py-2 rounded-xl text-left transition ${
                              m.id === activeModel ? "bg-white/10" : "hover:bg-white/5"
                            }`}
                          >
                            <div className="min-w-0">
                              <div className="text-xs font-medium text-zinc-100 truncate">{m.name}</div>
                              <div className="text-[10px] text-emerald-400/90">{m.provider} · Connected</div>
                            </div>
                            <span className="text-[10px] px-2 py-0.5 rounded-full bg-white/[0.06] text-zinc-300 shrink-0">
                              {m.badge || "Ready"}
                            </span>
                          </button>
                        ))}
                      </div>
                    )}
                  </div>

                  <button
                    onClick={() => {
                      const SR = (window as unknown as { SpeechRecognition?: new () => unknown; webkitSpeechRecognition?: new () => unknown }).SpeechRecognition
                        || (window as unknown as { webkitSpeechRecognition?: new () => unknown }).webkitSpeechRecognition;
                      if (!SR) return;
                      if (audioRef.current) { audioRef.current.pause(); setSpeaking(false); }
                      const rec = new SR() as { lang: string; onresult: (e: { results: ArrayLike<ArrayLike<{ transcript: string }>> }) => void; onend: () => void; start: () => void };
                      rec.lang = "en-US";
                      setListening(true);
                      rec.onresult = (ev) => {
                        const txt = ev.results?.[0]?.[0]?.transcript || "";
                        if (txt) { setVoiceOn(true); sendMessage(txt); }
                      };
                      rec.onend = () => setListening(false);
                      rec.start();
                    }}
                    title="Speak to H.I.N.A"
                    className={`w-9 h-9 rounded-xl flex items-center justify-center border transition shrink-0 ${
                      listening ? "bg-rose-500/20 border-rose-400/40 text-rose-300" : "bg-white/[0.04] border-white/10 text-zinc-300 hover:text-white"
                    }`}
                  >
                    {listening ? <MicOff className="w-4 h-4" /> : <Mic className="w-4 h-4" />}
                  </button>
                  <button
                    onClick={() => sendMessage()}
                    disabled={!input.trim() || sending}
                    className="w-9 h-9 rounded-xl bg-zinc-100 text-zinc-950 flex items-center justify-center hover:bg-white disabled:opacity-40 transition shrink-0"
                  >
                    <ArrowUp className="w-4 h-4" />
                  </button>
                </div>
              </div>
            </>
          )}
        </div>
      </main>

      {ctxMenu && (
        <div
          style={{ top: ctxMenu.y, left: ctxMenu.x }}
          className="fixed z-50 w-40 rounded-xl border border-white/15 bg-[#0c0e17]/95 backdrop-blur-xl p-1 shadow-2xl text-xs"
        >
          <button
            onClick={() => {
              navigator.clipboard.writeText(ctxMenu.text);
              setCtxMenu(null);
            }}
            className="w-full text-left px-3 py-1.5 rounded-lg hover:bg-white/10 text-zinc-200 flex items-center gap-2"
          >
            <Copy className="w-3.5 h-3.5" /> Copy
          </button>
          <button
            onClick={() => {
              setInput(ctxMenu.text);
              setCtxMenu(null);
            }}
            className="w-full text-left px-3 py-1.5 rounded-lg hover:bg-white/10 text-zinc-200"
          >
            Edit in prompt
          </button>
        </div>
      )}

      <WorkspaceDrawer
        open={drawerOpen}
        tab={drawerTab}
        onTabChange={setDrawerTab}
        onClose={() => setDrawerOpen(false)}
        onSendToChat={(txt) => {
          setDrawerOpen(false);
          sendMessage(txt);
        }}
      />
    </div>
  );
}
