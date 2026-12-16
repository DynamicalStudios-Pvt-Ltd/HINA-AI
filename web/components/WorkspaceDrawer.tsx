"use client";

import { useEffect, useState } from "react";
import { Globe, Code2, Gauge, X, Camera, MessageSquare, Save, RefreshCw } from "lucide-react";

type Tab = "browser" | "coder" | "scale";

export function WorkspaceDrawer({
  open,
  tab,
  onTabChange,
  onClose,
  onSendToChat,
}: {
  open: boolean;
  tab: Tab;
  onTabChange: (t: Tab) => void;
  onClose: () => void;
  onSendToChat: (text: string) => void;
}) {
  const [url, setUrl] = useState("https://example.com");
  const [browserOut, setBrowserOut] = useState("Enter a public URL and click Go to browse inside H.I.N.A.");
  const [browserShot, setBrowserShot] = useState("");
  const [browserBusy, setBrowserBusy] = useState(false);

  const [files, setFiles] = useState<{ path: string; size: number }[]>([]);
  const [activePath, setActivePath] = useState("");
  const [code, setCode] = useState("");
  const [saveNote, setSaveNote] = useState("");

  const [scale, setScale] = useState<Record<string, unknown> | null>(null);

  const runBrowser = async (action: "goto" | "screenshot") => {
    setBrowserBusy(true);
    try {
      const r = await fetch("/api/browser/action", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action, url }),
      });
      const d = await r.json();
      if (d.screenshot?.url) setBrowserShot(`${d.screenshot.url}?t=${Date.now()}`);
      if (d.output && typeof d.output === "object") {
        setBrowserOut(`Title: ${d.output.title || ""}\nURL: ${d.output.url || url}\n\n${d.output.text || ""}`);
      } else {
        setBrowserOut(String(d.output || d.error || "Done"));
      }
    } catch (e) {
      setBrowserOut(String(e));
    } finally {
      setBrowserBusy(false);
    }
  };

  const loadFiles = async () => {
    const r = await fetch("/api/workspace/files");
    const d = await r.json();
    setFiles(d.files || []);
  };

  const openFile = async (p: string) => {
    const r = await fetch(`/api/workspace/read?path=${encodeURIComponent(p)}`);
    const d = await r.json();
    setActivePath(d.path || p);
    setCode(d.content || "");
    setSaveNote("");
  };

  const saveFile = async () => {
    if (!activePath) return;
    const r = await fetch("/api/workspace/write", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: activePath, content: code }),
    });
    if (r.ok) setSaveNote("Saved");
  };

  const loadScale = async () => {
    const r = await fetch("/api/enterprise/status");
    setScale(await r.json());
  };

  useEffect(() => {
    if (!open) return;
    if (tab === "coder" && files.length === 0) loadFiles();
    if (tab === "scale") loadScale();
  }, [open, tab, files.length]);

  if (!open) return null;

  return (
    <aside className="fixed top-12 right-0 bottom-0 w-full max-w-[540px] z-40 border-l border-white/10 bg-[#090b12]/90 backdrop-blur-2xl flex flex-col shadow-2xl">
      <div className="flex items-center justify-between px-4 py-2.5 border-b border-white/10">
        <div className="flex items-center gap-1.5">
          {(
            [
              ["browser", "Browser", Globe],
              ["coder", "Coder", Code2],
              ["scale", "Scale", Gauge],
            ] as const
          ).map(([id, label, Icon]) => (
            <button
              key={id}
              onClick={() => onTabChange(id)}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition ${
                tab === id ? "bg-white/10 text-white" : "text-zinc-400 hover:text-zinc-200 hover:bg-white/5"
              }`}
            >
              <Icon className="w-3.5 h-3.5" />
              {label}
            </button>
          ))}
        </div>
        <button onClick={onClose} className="p-1.5 rounded-lg text-zinc-400 hover:text-white hover:bg-white/10">
          <X className="w-4 h-4" />
        </button>
      </div>

      {tab === "browser" && (
        <div className="flex-1 flex flex-col p-3 gap-2.5 min-h-0">
          <div className="flex gap-1.5">
            <input
              value={url}
              onChange={(e) => setUrl(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && runBrowser("goto")}
              placeholder="https://example.com"
              className="flex-1 bg-white/5 border border-white/10 rounded-lg px-3 py-1.5 text-xs text-zinc-100 outline-none focus:border-sky-400/60"
            />
            <button
              onClick={() => runBrowser("goto")}
              disabled={browserBusy}
              className="px-3 py-1.5 rounded-lg bg-zinc-100 text-zinc-950 text-xs font-semibold hover:bg-white disabled:opacity-50"
            >
              {browserBusy ? "..." : "Go"}
            </button>
            <button
              onClick={() => runBrowser("screenshot")}
              className="p-2 rounded-lg bg-white/5 border border-white/10 text-zinc-300 hover:text-white"
              title="Screenshot"
            >
              <Camera className="w-3.5 h-3.5" />
            </button>
            <button
              onClick={() => onSendToChat(`Analyze this page:\n\n${browserOut.slice(0, 1800)}`)}
              className="p-2 rounded-lg bg-white/5 border border-white/10 text-zinc-300 hover:text-white"
              title="Send to H.I.N.A"
            >
              <MessageSquare className="w-3.5 h-3.5" />
            </button>
          </div>
          {browserShot && (
            <img src={browserShot} alt="Browser preview" className="max-h-52 w-full object-contain rounded-lg border border-white/10 bg-black" />
          )}
          <pre className="flex-1 overflow-auto p-3 rounded-lg bg-black/40 border border-white/10 text-[11.5px] font-mono text-zinc-300 whitespace-pre-wrap">
            {browserOut}
          </pre>
        </div>
      )}

      {tab === "coder" && (
        <div className="flex-1 flex flex-col min-h-0">
          <div className="flex items-center justify-between px-3 py-2 border-b border-white/10 gap-2">
            <span className="text-xs font-mono text-sky-300 truncate">
              {activePath || "Select a workspace file"} {saveNote && `· ${saveNote}`}
            </span>
            <div className="flex items-center gap-1.5">
              <button onClick={loadFiles} className="p-1.5 rounded-lg bg-white/5 text-zinc-300 hover:text-white">
                <RefreshCw className="w-3.5 h-3.5" />
              </button>
              <button onClick={saveFile} className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-white/10 text-xs text-white hover:bg-white/15">
                <Save className="w-3 h-3" /> Save
              </button>
              <button
                onClick={() => onSendToChat(`Review ${activePath || "this code"}:\n\`\`\`\n${code.slice(0, 2000)}\n\`\`\``)}
                className="px-2.5 py-1 rounded-lg bg-zinc-100 text-zinc-950 text-xs font-semibold hover:bg-white"
              >
                Ask H.I.N.A
              </button>
            </div>
          </div>
          <div className="flex-1 grid grid-cols-[165px_1fr] min-h-0">
            <div className="border-r border-white/10 overflow-auto p-1.5 space-y-0.5">
              {files.map((f) => (
                <button
                  key={f.path}
                  onClick={() => openFile(f.path)}
                  className={`w-full text-left px-2 py-1.5 rounded-md text-[11px] font-mono truncate ${
                    activePath === f.path ? "bg-sky-500/15 text-sky-300" : "text-zinc-400 hover:text-zinc-200 hover:bg-white/5"
                  }`}
                >
                  {f.path}
                </button>
              ))}
            </div>
            <textarea
              value={code}
              onChange={(e) => setCode(e.target.value)}
              placeholder="Select a file to inspect or edit..."
              className="w-full h-full bg-transparent p-3 text-xs font-mono text-zinc-200 outline-none resize-none"
            />
          </div>
        </div>
      )}

      {tab === "scale" && (
        <div className="flex-1 overflow-auto p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold">Enterprise Telemetry</h3>
            <button onClick={loadScale} className="text-xs px-2.5 py-1 rounded-lg bg-white/5 hover:bg-white/10 text-zinc-300">
              Refresh
            </button>
          </div>
          {scale ? (
            <div className="grid gap-2.5 text-xs">
              <div className="p-3.5 rounded-xl bg-white/[0.03] border border-white/10 space-y-1">
                <div className="text-zinc-400">Active Plan</div>
                <div className="text-base font-semibold text-white uppercase">{String(scale.plan || "free")}</div>
                <div className="text-zinc-400">
                  DB: <span className="text-zinc-200">{String(scale.db_backend)}</span> · Limiter:{" "}
                  <span className="text-zinc-200">{String(scale.cache_backend)}</span>
                </div>
              </div>
              <div className="p-3.5 rounded-xl bg-white/[0.03] border border-white/10 space-y-1">
                <div className="text-zinc-400">Monthly Quota &amp; Neural Voice</div>
                <div className="text-zinc-200">
                  {String(scale.monthly_tokens_used)} / {String(scale.monthly_token_limit)} tokens · {String(scale.rpm_limit)} RPM
                </div>
                <div className={scale.neural_tts_ready ? "text-emerald-400" : "text-amber-400"}>
                  Kokoro Anime Voice: {scale.neural_tts_ready ? "Ready (ONNX)" : "Fallback"}
                </div>
              </div>
            </div>
          ) : (
            <div className="text-xs text-zinc-500">Loading telemetry...</div>
          )}
        </div>
      )}
    </aside>
  );
}
