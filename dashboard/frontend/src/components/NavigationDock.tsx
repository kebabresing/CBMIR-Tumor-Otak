import type { HealthResponse, TabId } from "@/types/api";
import { AdaptiveGlassTabs } from "@/components/AdaptiveGlass";
import { BrandMark } from "@/components/WelcomeView";

interface NavigationDockProps {
  activeTab: TabId;
  onTabChange: (tab: TabId) => void;
  onGoHome: () => void;
  health: HealthResponse | null;
}

const DESKTOP_TABS = [
  { value: "retrieval" as const, label: "Pencarian & Rocchio RF" },
  { value: "analytics" as const, label: "Evaluasi & Error Analysis" },
  { value: "about" as const, label: "Tentang Proyek" },
];

const MOBILE_TABS = [
  { value: "retrieval" as const, label: "Pencarian", "aria-label": "Pencarian & Rocchio RF" },
  { value: "analytics" as const, label: "Evaluasi", "aria-label": "Evaluasi & Error Analysis" },
  { value: "about" as const, label: "Tentang", "aria-label": "Tentang Proyek" },
];

export function NavigationDock({ activeTab, onTabChange, onGoHome, health }: NavigationDockProps) {
  return (
    <>
      {/* Top Floating Dock */}
      <header className="sticky top-0 z-30 shrink-0 px-3 pt-3 sm:px-5 sm:pt-4">
        <div className="glass-dock mx-auto flex w-full max-w-[1600px] items-center justify-between gap-3 rounded-[22px] px-3.5 py-2 sm:px-4">
          <button
            type="button"
            onClick={onGoHome}
            aria-label="Kembali ke halaman sambutan NeuroRetrieve"
            className="flex cursor-pointer items-center gap-2.5 rounded-xl px-1.5 py-1 text-left transition-colors hover:bg-white/[0.06]"
          >
            <BrandMark />
            <div className="leading-tight">
              <span className="block text-sm font-semibold tracking-tight text-white">NeuroRetrieve</span>
              <span className="hidden text-[11px] text-zinc-400 sm:block">CE-MRI CBMIR</span>
            </div>
          </button>

          <nav aria-label="Navigasi utama" className="hidden md:block">
            <AdaptiveGlassTabs
              aria-label="Tab Navigasi Utama"
              size="md"
              value={activeTab}
              onValueChange={onTabChange}
              options={DESKTOP_TABS}
            />
          </nav>

          <div className="flex items-center gap-2 text-xs text-zinc-300">
            <span
              className={`size-2 rounded-full ${health?.ready ? "bg-emerald-400" : "bg-amber-400"}`}
              aria-hidden="true"
            />
            <span className="tabular-nums">
              {health
                ? `${health.device === "cuda" ? health.device_name.replace("NVIDIA GeForce ", "") : health.device === "wasm/js" ? "Static Web" : "CPU"} · ${health.model_count} Model`
                : "Memuat..."}
            </span>
          </div>
        </div>
      </header>

      {/* Mobile Bottom Floating Tab Dock */}
      <nav
        aria-label="Navigasi seluler"
        className="fixed inset-x-0 bottom-3 z-40 flex justify-center px-3 md:hidden"
      >
        <div className="glass-dock rounded-full p-1">
          <AdaptiveGlassTabs
            aria-label="Tab Navigasi Seluler"
            size="sm"
            value={activeTab}
            onValueChange={onTabChange}
            options={MOBILE_TABS}
          />
        </div>
      </nav>
    </>
  );
}
