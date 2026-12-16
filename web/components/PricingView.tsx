"use client";

import { Check } from "lucide-react";

export function PricingView() {
  return (
    <div className="max-w-6xl mx-auto px-6 py-8 space-y-8 overflow-y-auto h-full">
      <div className="text-center space-y-2">
        <h2 className="text-2xl font-semibold tracking-tight">Simple, Transparent Pricing</h2>
        <p className="text-xs text-zinc-400">Platform plans ($0, $20, $100, $200/mo) + separate pay-as-you-go API credits or BYOK.</p>
      </div>

      <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="p-5 rounded-2xl bg-white/[0.02] border border-white/10 space-y-4">
          <div className="text-xs text-zinc-400">Free Studio</div>
          <div className="text-3xl font-semibold">$0 <span className="text-xs font-normal text-zinc-400">/ mo</span></div>
          <p className="text-xs text-zinc-400">Local GPU inference + Bring Your Own Key (BYOK).</p>
          <ul className="space-y-2 text-xs text-zinc-300">
            <li className="flex items-center gap-2"><Check className="w-3.5 h-3.5 text-zinc-400" /> Local RTX GPU + Free Router</li>
            <li className="flex items-center gap-2"><Check className="w-3.5 h-3.5 text-zinc-400" /> Isolated Memory &amp; Chat</li>
            <li className="flex items-center gap-2"><Check className="w-3.5 h-3.5 text-zinc-400" /> API usage via your own key</li>
          </ul>
        </div>

        <div className="p-5 rounded-2xl bg-white/[0.03] border border-white/15 space-y-4">
          <div className="text-xs font-medium text-zinc-200">Plus</div>
          <div className="text-3xl font-semibold">$20 <span className="text-xs font-normal text-zinc-400">/ mo</span></div>
          <p className="text-xs text-zinc-400">Managed platform access; API billed pay-as-you-go via credits.</p>
          <ul className="space-y-2 text-xs text-zinc-300">
            <li className="flex items-center gap-2"><Check className="w-3.5 h-3.5 text-sky-400" /> Browser + Coder Workspace</li>
            <li className="flex items-center gap-2"><Check className="w-3.5 h-3.5 text-sky-400" /> Agent Blueprints · 60 RPM</li>
            <li className="flex items-center gap-2"><Check className="w-3.5 h-3.5 text-sky-400" /> Pay-as-you-go API Credits / BYOK</li>
          </ul>
        </div>

        <div className="p-5 rounded-2xl bg-gradient-to-b from-sky-500/10 to-violet-500/5 border border-sky-400/40 space-y-4">
          <div className="text-xs font-medium text-sky-300">Pro</div>
          <div className="text-3xl font-semibold">$100 <span className="text-xs font-normal text-zinc-400">/ mo</span></div>
          <p className="text-xs text-zinc-300">Full cloud studio, neural voice &amp; automations; pay-as-you-go credits.</p>
          <ul className="space-y-2 text-xs text-zinc-200">
            <li className="flex items-center gap-2"><Check className="w-3.5 h-3.5 text-sky-400" /> Neural Voice + Live VC · 240 RPM</li>
            <li className="flex items-center gap-2"><Check className="w-3.5 h-3.5 text-sky-400" /> Scheduled Cron + Gateways</li>
            <li className="flex items-center gap-2"><Check className="w-3.5 h-3.5 text-sky-400" /> Pay-as-you-go API Credit Top-Ups</li>
          </ul>
        </div>

        <div className="p-5 rounded-2xl bg-white/[0.02] border border-white/10 space-y-4">
          <div className="text-xs text-zinc-400">Ultra / Enterprise</div>
          <div className="text-3xl font-semibold">$200 <span className="text-xs font-normal text-zinc-400">/ mo</span></div>
          <p className="text-xs text-zinc-400">Dedicated Postgres + Redis, custom QLoRA, SSO/RBAC &amp; SLA.</p>
          <ul className="space-y-2 text-xs text-zinc-300">
            <li className="flex items-center gap-2"><Check className="w-3.5 h-3.5 text-zinc-400" /> 1,000 RPM · Dedicated Infra</li>
            <li className="flex items-center gap-2"><Check className="w-3.5 h-3.5 text-zinc-400" /> Private VPC / On-Prem License</li>
            <li className="flex items-center gap-2"><Check className="w-3.5 h-3.5 text-zinc-400" /> Separate Pay-As-You-Go API Pool</li>
          </ul>
        </div>
      </div>
    </div>
  );
}
