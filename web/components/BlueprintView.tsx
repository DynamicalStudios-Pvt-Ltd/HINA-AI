"use client";

import { useEffect, useState } from "react";
import { ArrowLeft, ArrowRight, Play, RotateCcw, Save } from "lucide-react";

type BpNode = { id: string; name: string; enabled: boolean; model: string; title: string };
type ModelOpt = { id: string; name: string };

export function BlueprintView({ models }: { models: ModelOpt[] }) {
  const [nodes, setNodes] = useState<BpNode[]>([]);
  const [goal, setGoal] = useState("");
  const [missionOut, setMissionOut] = useState("");
  const [running, setRunning] = useState(false);
  const [savedMsg, setSavedMsg] = useState("");

  const load = async () => {
    const r = await fetch("/api/agents/blueprint");
    const d = await r.json();
    setNodes(d.nodes || []);
  };

  useEffect(() => {
    load();
  }, []);

  const move = (idx: number, dir: -1 | 1) => {
    const j = idx + dir;
    if (j < 0 || j >= nodes.length) return;
    const copy = [...nodes];
    [copy[idx], copy[j]] = [copy[j], copy[idx]];
    setNodes(copy);
  };

  const save = async (custom?: BpNode[]) => {
    const payload = custom || nodes;
    const r = await fetch("/api/agents/blueprint", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ nodes: payload }),
    });
    const d = await r.json();
    setNodes(d.nodes || payload);
    setSavedMsg("Blueprint saved");
    setTimeout(() => setSavedMsg(""), 2200);
  };

  const runMission = async () => {
    if (!goal.trim()) return;
    setRunning(true);
    setMissionOut("Running H.I.N.A. ReAct + Blueprint pipeline...");
    try {
      const r = await fetch("/api/agents/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ goal }),
      });
      const d = await r.json();
      setMissionOut(d.run?.final_reply || d.error || "Completed.");
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="max-w-5xl mx-auto px-6 py-8 space-y-6 overflow-y-auto h-full">
      <div className="flex items-center justify-between flex-wrap gap-3">
        <div>
          <h2 className="text-xl font-semibold tracking-tight">Agent Blueprint &amp; Routing</h2>
          <p className="text-xs text-zinc-400">Reorder stages, toggle agents, and assign a model per node.</p>
        </div>
        <div className="flex items-center gap-2">
          {savedMsg && <span className="text-xs text-emerald-400">{savedMsg}</span>}
          <button
            onClick={() =>
              save([
                { id: "planner", name: "Planner", enabled: true, model: "", title: "" },
                { id: "researcher", name: "Researcher", enabled: true, model: "", title: "" },
                { id: "coder", name: "Coder", enabled: true, model: "", title: "" },
                { id: "docs", name: "DocBuilder", enabled: true, model: "", title: "" },
                { id: "reviewer", name: "Reviewer", enabled: true, model: "", title: "" },
              ])
            }
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-white/5 border border-white/10 text-xs text-zinc-300 hover:text-white"
          >
            <RotateCcw className="w-3.5 h-3.5" /> Reset
          </button>
          <button
            onClick={() => save()}
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-zinc-100 text-zinc-950 text-xs font-semibold hover:bg-white"
          >
            <Save className="w-3.5 h-3.5" /> Save Blueprint
          </button>
        </div>
      </div>

      <div className="flex gap-3 overflow-x-auto pb-2">
        {nodes.map((n, i) => (
          <div
            key={n.id}
            className={`min-w-[190px] p-3.5 rounded-2xl border transition flex flex-col gap-2.5 ${
              n.enabled ? "bg-white/[0.04] border-sky-400/30" : "bg-white/[0.015] border-white/10 opacity-55"
            }`}
          >
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-white">
                {i + 1}. {n.name}
              </span>
              <input
                type="checkbox"
                checked={n.enabled}
                onChange={(e) => setNodes(nodes.map((x, idx) => (idx === i ? { ...x, enabled: e.target.checked } : x)))}
                className="accent-sky-400"
              />
            </div>
            <select
              value={n.model || ""}
              onChange={(e) => setNodes(nodes.map((x, idx) => (idx === i ? { ...x, model: e.target.value } : x)))}
              className="bg-black/40 border border-white/10 rounded-lg px-2 py-1 text-[11px] text-zinc-200 outline-none"
            >
              <option value="">Default Model</option>
              {models
                .filter((m) => m.id !== "hina-agents")
                .map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name}
                  </option>
                ))}
            </select>
            <div className="flex justify-between pt-1">
              <button
                onClick={() => move(i, -1)}
                disabled={i === 0}
                className="p-1 rounded bg-white/5 text-zinc-300 disabled:opacity-30"
              >
                <ArrowLeft className="w-3.5 h-3.5" />
              </button>
              <button
                onClick={() => move(i, 1)}
                disabled={i === nodes.length - 1}
                className="p-1 rounded bg-white/5 text-zinc-300 disabled:opacity-30"
              >
                <ArrowRight className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        ))}
      </div>

      <div className="p-4 rounded-2xl bg-white/[0.03] border border-white/10 space-y-3">
        <div className="text-sm font-medium">Run Multi-Agent Mission</div>
        <div className="flex gap-2">
          <input
            value={goal}
            onChange={(e) => setGoal(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && runMission()}
            placeholder="Describe a mission for your blueprint pipeline..."
            className="flex-1 bg-black/40 border border-white/10 rounded-xl px-3.5 py-2 text-xs text-zinc-100 outline-none focus:border-sky-400/50"
          />
          <button
            onClick={runMission}
            disabled={running}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-zinc-100 text-zinc-950 text-xs font-semibold hover:bg-white disabled:opacity-50"
          >
            <Play className="w-3.5 h-3.5" /> {running ? "Running..." : "Run"}
          </button>
        </div>
        {missionOut && <pre className="p-3 rounded-xl bg-black/40 border border-white/10 text-xs text-zinc-300 whitespace-pre-wrap">{missionOut}</pre>}
      </div>
    </div>
  );
}
