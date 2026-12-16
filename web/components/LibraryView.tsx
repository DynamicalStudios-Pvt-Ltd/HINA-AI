"use client";

import { useCallback, useEffect, useState } from "react";
import { BookOpen, FileCode2, Image as ImageIcon, RefreshCw } from "lucide-react";

type LibItem = { id: string; url: string; prompt?: string };
type WsFile = { path: string; size: number };

export function LibraryView() {
  const [items, setItems] = useState<LibItem[]>([]);
  const [files, setFiles] = useState<WsFile[]>([]);
  const [loading, setLoading] = useState(true);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const [lr, fr] = await Promise.all([fetch("/api/library"), fetch("/api/workspace/files")]);
      if (lr.ok) {
        const ld = await lr.json();
        setItems(ld.items || []);
      }
      if (fr.ok) {
        const fd = await fr.json();
        setFiles((fd.files || []).slice(0, 24));
      }
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  return (
    <div className="flex-1 overflow-y-auto px-6 py-7 max-w-5xl w-full mx-auto space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-lg font-semibold tracking-tight text-zinc-100 flex items-center gap-2">
            <BookOpen className="w-4 h-4 text-zinc-200" /> Library &amp; Artifacts
          </h2>
          <p className="text-xs text-zinc-400">Generated visuals, saved studio outputs, and workspace assets.</p>
        </div>
        <button
          onClick={load}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs border border-white/10 bg-white/[0.04] hover:bg-white/10 text-zinc-200 transition"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} /> Refresh
        </button>
      </div>

      {/* Generated Images / Visuals */}
      <div className="space-y-3">
        <div className="text-xs font-medium text-zinc-300 flex items-center gap-1.5">
          <ImageIcon className="w-3.5 h-3.5 text-sky-300" /> Studio Gallery ({items.length})
        </div>
        {items.length === 0 ? (
          <div className="rounded-2xl border border-white/[0.08] bg-[#0b0c10]/80 p-6 text-xs text-zinc-500">
            No generated images saved yet. Try <code className="text-sky-300">/imagine</code> in Studio chat.
          </div>
        ) : (
          <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-3">
            {items.map((it) => (
              <a
                key={it.id}
                href={it.url}
                target="_blank"
                rel="noreferrer"
                className="group rounded-2xl overflow-hidden border border-white/10 hover:border-white/30 bg-[#0b0c10] transition"
              >
                <img src={it.url} alt={it.prompt || it.id} className="w-full h-36 object-cover group-hover:scale-[1.03] transition" />
                <div className="p-2 text-[11px] text-zinc-300 truncate">{it.prompt || it.id}</div>
              </a>
            ))}
          </div>
        )}
      </div>

      {/* Workspace Files */}
      <div className="space-y-3">
        <div className="text-xs font-medium text-zinc-300 flex items-center gap-1.5">
          <FileCode2 className="w-3.5 h-3.5 text-cyan-300" /> Recent Workspace Files ({files.length})
        </div>
        <div className="grid sm:grid-cols-2 md:grid-cols-3 gap-2">
          {files.map((f) => (
            <div
              key={f.path}
              className="rounded-xl border border-white/[0.07] bg-[#0b0c12]/80 px-3 py-2 flex items-center justify-between text-xs"
            >
              <span className="text-zinc-200 truncate">{f.path}</span>
              <span className="text-[10.5px] text-zinc-500 ml-2 shrink-0">{Math.max(1, Math.round(f.size / 1024))} KB</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
