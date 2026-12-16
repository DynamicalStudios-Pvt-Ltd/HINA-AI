"use client";

import { useEffect, useState } from "react";
import { Blocks, Server, Play, Plus, Trash2, Search } from "lucide-react";

type PluginItem = { id: string; name: string; cat?: string; desc?: string; connected?: boolean };
type McpServer = { name: string; url?: string; transport?: string; status?: string };

export function PluginsMcpView() {
  const [plugins, setPlugins] = useState<PluginItem[]>([]);
  const [total, setTotal] = useState(0);
  const [query, setQuery] = useState("");
  const [pluginOut, setPluginOut] = useState("");

  const [mcpList, setMcpList] = useState<McpServer[]>([]);
  const [mcpName, setMcpName] = useState("");
  const [mcpUrl, setMcpUrl] = useState("");

  const loadAll = async () => {
    try {
      const [pRes, mRes] = await Promise.all([fetch("/api/plugins"), fetch("/api/mcp")]);
      const pData = await pRes.json();
      const mData = await mRes.json();
      setPlugins(pData.plugins || []);
      setTotal(pData.total_catalog || (pData.plugins || []).length);
      setMcpList(mData.servers || []);
    } catch {
      // ignore initial load error
    }
  };

  useEffect(() => {
    loadAll();
  }, []);

  const runPlugin = async (id: string) => {
    const q = window.prompt(`Query for ${id}:`, "latest") ?? "";
    if (!q.trim()) return;
    setPluginOut(`Running ${id}...`);
    const r = await fetch("/api/plugins/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id, query: q }),
    });
    const d = await r.json();
    setPluginOut(String(d.output || d.error || "Done"));
  };

  const addMcp = async () => {
    if (!mcpName.trim() || !mcpUrl.trim()) return;
    await fetch("/api/mcp", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: mcpName.trim(), url: mcpUrl.trim(), transport: "http" }),
    });
    setMcpName("");
    setMcpUrl("");
    loadAll();
  };

  const removeMcp = async (name: string) => {
    await fetch(`/api/mcp?name=${encodeURIComponent(name)}`, { method: "DELETE" });
    loadAll();
  };

  const filtered = plugins.filter((p) => {
    const q = query.trim().toLowerCase();
    if (!q) return true;
    return (
      p.id.toLowerCase().includes(q) ||
      p.name.toLowerCase().includes(q) ||
      (p.desc || "").toLowerCase().includes(q)
    );
  });

  return (
    <div className="max-w-6xl mx-auto px-6 py-8 space-y-6 overflow-y-auto h-full">
      <div className="flex items-center justify-between flex-wrap gap-3">
        <div>
          <h2 className="text-xl font-semibold tracking-tight flex items-center gap-2">
            <Blocks className="w-5 h-5 text-sky-400" /> Plugins &amp; MCP Servers
          </h2>
          <p className="text-xs text-zinc-400">
            {total} built-in plugins + JSON-RPC Model Context Protocol (MCP) connectors.
          </p>
        </div>
        <div className="relative w-64">
          <Search className="w-3.5 h-3.5 text-zinc-500 absolute left-3 top-2.5" />
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter plugins..."
            className="w-full bg-white/5 border border-white/10 rounded-xl pl-8 pr-3 py-1.5 text-xs text-zinc-100 outline-none focus:border-sky-400/50"
          />
        </div>
      </div>

      {/* MCP Servers Card */}
      <div className="p-4 rounded-2xl bg-white/[0.03] border border-white/10 space-y-3">
        <div className="flex items-center gap-2 text-sm font-medium">
          <Server className="w-4 h-4 text-violet-400" /> MCP Servers
        </div>
        <div className="flex flex-wrap gap-2">
          <input
            value={mcpName}
            onChange={(e) => setMcpName(e.target.value)}
            placeholder="Server name (e.g. github-mcp)"
            className="bg-black/40 border border-white/10 rounded-xl px-3 py-1.5 text-xs text-zinc-100 outline-none w-48"
          />
          <input
            value={mcpUrl}
            onChange={(e) => setMcpUrl(e.target.value)}
            placeholder="https://mcp.example.com/rpc"
            className="flex-1 min-w-[200px] bg-black/40 border border-white/10 rounded-xl px-3 py-1.5 text-xs text-zinc-100 outline-none"
          />
          <button
            onClick={addMcp}
            className="inline-flex items-center gap-1 px-3 py-1.5 rounded-xl bg-zinc-100 text-zinc-950 text-xs font-semibold hover:bg-white"
          >
            <Plus className="w-3.5 h-3.5" /> Add MCP
          </button>
        </div>
        {mcpList.length > 0 ? (
          <div className="grid sm:grid-cols-2 gap-2">
            {mcpList.map((s) => (
              <div
                key={s.name}
                className="flex items-center justify-between px-3 py-2 rounded-xl bg-black/40 border border-white/10 text-xs"
              >
                <div className="min-w-0">
                  <div className="font-medium text-zinc-100 truncate">{s.name}</div>
                  <div className="text-[11px] text-zinc-400 truncate">{s.url || s.transport}</div>
                </div>
                <button onClick={() => removeMcp(s.name)} className="p-1 text-zinc-400 hover:text-rose-400">
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
            ))}
          </div>
        ) : (
          <div className="text-xs text-zinc-500">No MCP servers registered yet. Add an HTTPS MCP endpoint above.</div>
        )}
      </div>

      {pluginOut && (
        <pre className="p-3 rounded-xl bg-black/50 border border-sky-400/20 text-xs text-zinc-200 whitespace-pre-wrap max-h-44 overflow-auto">
          {pluginOut}
        </pre>
      )}

      {/* Plugins Grid */}
      <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-3">
        {filtered.slice(0, 36).map((p) => (
          <div
            key={p.id}
            className="p-3.5 rounded-2xl bg-white/[0.02] border border-white/10 hover:border-white/20 transition flex flex-col justify-between gap-2.5"
          >
            <div>
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-semibold text-zinc-100 truncate">{p.name}</span>
                {p.cat && (
                  <span className="text-[10px] px-2 py-0.5 rounded-full bg-white/[0.06] text-zinc-400 shrink-0">
                    {p.cat}
                  </span>
                )}
              </div>
              <p className="text-[11px] text-zinc-400 mt-1 line-clamp-2">{p.desc || p.id}</p>
            </div>
            <div className="flex justify-end">
              <button
                onClick={() => runPlugin(p.id)}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-white/5 hover:bg-white/10 text-[11px] text-zinc-200"
              >
                <Play className="w-3 h-3" /> Test
              </button>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
