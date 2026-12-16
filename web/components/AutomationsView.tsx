"use client";

import { useCallback, useEffect, useState } from "react";
import { Activity, Bot, CalendarClock, Play, RefreshCw, ShieldCheck, Trash2, Zap } from "lucide-react";

type Diag = {
  ok?: boolean;
  neural_tts_ready?: boolean;
  db_backend?: string;
  cache_backend?: string;
  active_runs?: number;
  automations_count?: number;
  skills_count?: number;
  plans_count?: number;
  telegram_daemons?: { gateway_id: string; running: boolean; processed_total: number; last_error?: string }[];
};

type Job = {
  id: string;
  name: string;
  prompt: string;
  interval_sec: number;
  last_status: string;
  run_count: number;
};

export function AutomationsView() {
  const [diag, setDiag] = useState<Diag | null>(null);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [jobName, setJobName] = useState("");
  const [jobPrompt, setJobPrompt] = useState("");
  const [jobMins, setJobMins] = useState("60");
  const [swarmGoals, setSwarmGoals] = useState("");
  const [swarmOut, setSwarmOut] = useState("");
  const [healGoal, setHealGoal] = useState("");
  const [healCmd, setHealCmd] = useState("");
  const [healOut, setHealOut] = useState("");
  const [busy, setBusy] = useState(false);

  const loadAll = useCallback(async () => {
    try {
      const [dr, jr] = await Promise.all([fetch("/api/system/diagnostics"), fetch("/api/automations")]);
      if (dr.ok) setDiag(await dr.json());
      if (jr.ok) {
        const jd = await jr.json();
        setJobs(jd.jobs || []);
      }
    } catch {
      // ignore transient errors
    }
  }, []);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  const addJob = async () => {
    if (!jobPrompt.trim()) return;
    setBusy(true);
    try {
      const r = await fetch("/api/automations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: jobName || "Scheduled Task", prompt: jobPrompt, interval_minutes: Number(jobMins) || 60 }),
      });
      if (r.ok) {
        const d = await r.json();
        setJobs(d.jobs || []);
        setJobName("");
        setJobPrompt("");
      }
    } finally {
      setBusy(false);
    }
  };

  const deleteJob = async (id: string) => {
    const r = await fetch("/api/automations", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "delete", id }),
    });
    if (r.ok) {
      const d = await r.json();
      setJobs(d.jobs || []);
    }
  };

  const runSwarm = async () => {
    const goals = swarmGoals
      .split("\n")
      .map((s) => s.trim())
      .filter(Boolean);
    if (!goals.length) return;
    setBusy(true);
    setSwarmOut("Running parallel swarm...");
    try {
      const r = await fetch("/api/agents/swarm", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ goals }),
      });
      const d = await r.json();
      setSwarmOut(d.merged_reply || d.error || JSON.stringify(d));
    } finally {
      setBusy(false);
    }
  };

  const runSelfHeal = async () => {
    if (!healGoal.trim()) return;
    setBusy(true);
    setHealOut("Running self-healing verification loop...");
    try {
      const r = await fetch("/api/agents/self-heal", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ goal: healGoal, test_cmd: healCmd || undefined, max_retries: 3 }),
      });
      const d = await r.json();
      setHealOut(`Status: ${d.status} (attempts: ${d.attempts || 0})\n\n${d.final_reply || d.error || ""}`);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="flex-1 overflow-y-auto px-6 py-6 max-w-5xl w-full mx-auto space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-lg font-semibold tracking-tight">Automations, Swarm &amp; Diagnostics</h2>
          <p className="text-xs text-zinc-400">Parallel subagent execution, self-healing verification, and autonomous background jobs.</p>
        </div>
        <button
          onClick={loadAll}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs border border-white/10 bg-white/[0.04] hover:bg-white/10"
        >
          <RefreshCw className="w-3.5 h-3.5" /> Refresh
        </button>
      </div>

      {/* System Diagnostics */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
        {[
          { label: "Neural TTS", val: diag?.neural_tts_ready ? "Kokoro Ready" : "Fallback", icon: Activity },
          { label: "Storage", val: `${diag?.db_backend || "sqlite"} / ${diag?.cache_backend || "memory"}`, icon: ShieldCheck },
          { label: "Distilled Skills", val: String(diag?.skills_count ?? 0), icon: Zap },
          { label: "Telegram Daemons", val: String(diag?.telegram_daemons?.filter((d) => d.running).length ?? 0), icon: Bot },
        ].map((c) => {
          const Icon = c.icon;
          return (
            <div key={c.label} className="rounded-2xl border border-white/10 bg-white/[0.03] p-3.5">
              <div className="flex items-center justify-between text-[11px] text-zinc-400">
                <span>{c.label}</span>
                <Icon className="w-3.5 h-3.5 text-sky-400" />
              </div>
              <div className="mt-1.5 text-sm font-semibold text-zinc-100">{c.val}</div>
            </div>
          );
        })}
      </div>

      {/* Parallel Swarm + Self-Healing */}
      <div className="grid md:grid-cols-2 gap-4">
        <div className="rounded-2xl border border-white/10 bg-white/[0.03] p-4 space-y-3">
          <div className="flex items-center gap-2 text-xs font-semibold">
            <Zap className="w-4 h-4 text-sky-400" /> Parallel Subagent Swarm
          </div>
          <textarea
            value={swarmGoals}
            onChange={(e) => setSwarmGoals(e.target.value)}
            rows={3}
            placeholder={"One goal per line...\nAudit auth endpoints\nSummarize Stripe webhook flow"}
            className="w-full rounded-xl bg-black/40 border border-white/10 px-3 py-2 text-xs text-zinc-100 outline-none"
          />
          <button
            disabled={busy}
            onClick={runSwarm}
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl bg-sky-500 text-zinc-950 text-xs font-semibold hover:bg-sky-400 disabled:opacity-50"
          >
            <Play className="w-3.5 h-3.5" /> Launch Swarm
          </button>
          {swarmOut && <pre className="text-[11px] text-zinc-300 bg-black/40 rounded-xl p-2.5 max-h-40 overflow-y-auto whitespace-pre-wrap">{swarmOut}</pre>}
        </div>

        <div className="rounded-2xl border border-white/10 bg-white/[0.03] p-4 space-y-3">
          <div className="flex items-center gap-2 text-xs font-semibold">
            <ShieldCheck className="w-4 h-4 text-emerald-400" /> Self-Healing Code Loop
          </div>
          <input
            value={healGoal}
            onChange={(e) => setHealGoal(e.target.value)}
            placeholder="Coding goal (e.g. Fix parser edge case)"
            className="w-full rounded-xl bg-black/40 border border-white/10 px-3 py-2 text-xs text-zinc-100 outline-none"
          />
          <input
            value={healCmd}
            onChange={(e) => setHealCmd(e.target.value)}
            placeholder="Optional verify command (e.g. python -m unittest)"
            className="w-full rounded-xl bg-black/40 border border-white/10 px-3 py-2 text-xs text-zinc-100 outline-none"
          />
          <button
            disabled={busy}
            onClick={runSelfHeal}
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl bg-emerald-500 text-zinc-950 text-xs font-semibold hover:bg-emerald-400 disabled:opacity-50"
          >
            <Play className="w-3.5 h-3.5" /> Run &amp; Verify
          </button>
          {healOut && <pre className="text-[11px] text-zinc-300 bg-black/40 rounded-xl p-2.5 max-h-40 overflow-y-auto whitespace-pre-wrap">{healOut}</pre>}
        </div>
      </div>

      {/* Autonomous Scheduler */}
      <div className="rounded-2xl border border-white/10 bg-white/[0.03] p-4 space-y-3">
        <div className="flex items-center gap-2 text-xs font-semibold">
          <CalendarClock className="w-4 h-4 text-violet-400" /> Autonomous Background Scheduler
        </div>
        <div className="grid sm:grid-cols-4 gap-2">
          <input
            value={jobName}
            onChange={(e) => setJobName(e.target.value)}
            placeholder="Job name"
            className="rounded-xl bg-black/40 border border-white/10 px-3 py-2 text-xs outline-none"
          />
          <input
            value={jobPrompt}
            onChange={(e) => setJobPrompt(e.target.value)}
            placeholder="Autonomous prompt..."
            className="sm:col-span-2 rounded-xl bg-black/40 border border-white/10 px-3 py-2 text-xs outline-none"
          />
          <div className="flex gap-2">
            <input
              value={jobMins}
              onChange={(e) => setJobMins(e.target.value)}
              placeholder="Mins"
              className="w-20 rounded-xl bg-black/40 border border-white/10 px-3 py-2 text-xs outline-none"
            />
            <button
              disabled={busy}
              onClick={addJob}
              className="flex-1 rounded-xl bg-white text-zinc-950 text-xs font-semibold hover:bg-zinc-200 disabled:opacity-50"
            >
              Add
            </button>
          </div>
        </div>
        <div className="space-y-1.5">
          {jobs.length === 0 ? (
            <div className="text-xs text-zinc-500">No scheduled jobs yet.</div>
          ) : (
            jobs.map((j) => (
              <div key={j.id} className="flex items-center justify-between rounded-xl border border-white/10 bg-black/30 px-3 py-2 text-xs">
                <div className="min-w-0">
                  <div className="font-medium text-zinc-200 truncate">{j.name}</div>
                  <div className="text-[11px] text-zinc-400 truncate">
                    Every {Math.round(j.interval_sec / 60)}m · Runs: {j.run_count} · {j.prompt}
                  </div>
                </div>
                <button onClick={() => deleteJob(j.id)} className="text-zinc-500 hover:text-rose-400 p-1">
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
