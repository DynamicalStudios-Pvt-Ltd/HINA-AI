"use client";

import { useState } from "react";
import { Blocks, CreditCard, Settings, Workflow, Zap } from "lucide-react";
import { BlueprintView } from "@/components/BlueprintView";
import { PluginsMcpView } from "@/components/PluginsMcpView";
import { AutomationsView } from "@/components/AutomationsView";
import { PricingView } from "@/components/PricingView";

type ModelItem = {
  id: string;
  name: string;
  group: string;
  provider: string;
  badge?: string;
  configured?: boolean;
};

type SettingsTab = "blueprints" | "plugins" | "automations" | "billing";

export function SettingsView({ models }: { models: ModelItem[] }) {
  const [tab, setTab] = useState<SettingsTab>("blueprints");

  return (
    <div className="flex-1 min-h-0 flex flex-col">
      {/* Sleek Monochrome Control Header */}
      <div className="px-6 pt-5 pb-3 border-b border-white/[0.07] bg-[#060608]/80 backdrop-blur-xl">
        <div className="max-w-5xl mx-auto flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Settings className="w-4 h-4 text-zinc-200" />
            <h2 className="text-sm font-semibold tracking-wide text-zinc-100">System &amp; Studio Settings</h2>
          </div>
          <div className="flex flex-wrap items-center gap-1 p-1 rounded-2xl border border-white/[0.08] bg-white/[0.02]">
            {[
              { id: "blueprints", label: "Blueprints", icon: Workflow },
              { id: "plugins", label: "Plugins & MCP", icon: Blocks },
              { id: "automations", label: "Automations", icon: Zap },
              { id: "billing", label: "Plans & Billing", icon: CreditCard },
            ].map((item) => {
              const Icon = item.icon;
              const active = tab === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => setTab(item.id as SettingsTab)}
                  className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs transition ${
                    active
                      ? "bg-white text-zinc-950 font-medium shadow-sm"
                      : "text-zinc-400 hover:text-zinc-100"
                  }`}
                >
                  <Icon className="w-3.5 h-3.5" />
                  {item.label}
                </button>
              );
            })}
          </div>
        </div>
      </div>

      {/* Active Settings Pane */}
      <div className="flex-1 min-h-0 flex flex-col overflow-y-auto">
        {tab === "blueprints" && <BlueprintView models={models} />}
        {tab === "plugins" && <PluginsMcpView />}
        {tab === "automations" && <AutomationsView />}
        {tab === "billing" && <PricingView />}
      </div>
    </div>
  );
}
