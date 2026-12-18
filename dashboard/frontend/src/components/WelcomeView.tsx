import type { AnalyticsResponse, HealthResponse, TabId } from "@/types/api";
import { AdaptiveGlassActionButton, AdaptiveGlassButton, AdaptiveGlassCounter } from "@/components/AdaptiveGlass";

interface WelcomeViewProps {
  health: HealthResponse | null;
  analytics: AnalyticsResponse | null;
  onEnterWorkspace: (tab: TabId) => void;
  onVerifyReady: () => Promise<void>;
}

const SWEEP_BLUE = ["#1d4ed8", "#3b82f6", "#38bdf8", "#e0f2fe"] as const;
const SWEEP_TUNE = { gather: 520, snap: 320, run: 1150, release: 650 };

const MARQUEE_TEXT =
  "Final Project Temu Kembali Citra · CBMIR Tumor Otak CE-MRI · Akhmad Zamri Ardani (202310370311406) & Muchammad Rifqi Dzaki Arrafi (202310370311441) · Informatika UMM";

export function BrandMark() {
  return (
    <img
      src={`${import.meta.env.BASE_URL}logo.webp`}
      alt=""
      width={32}
      height={32}
      className="size-8 shrink-0 rounded-[8px] object-contain"
      aria-hidden="true"
    />
  );
}

export function WelcomeView({ health, analytics, onEnterWorkspace, onVerifyReady }: WelcomeViewProps) {
  const kpis = analytics?.kpis;
  const isReady = Boolean(health?.ready);

  return (
    <div className="welcome-grid-bg relative flex min-h-dvh w-full flex-col justify-between overflow-x-clip px-4 py-5 sm:px-8 sm:py-7">
      {/* Top Bar */}
      <header
        data-sweep-above
        className="welcome-stagger relative z-10 mx-auto flex w-full max-w-6xl items-center justify-between gap-4"
        style={{ animationDelay: "0ms" }}
      >
        <div className="flex items-center gap-3">
          <BrandMark />
          <div className="leading-tight">
            <span className="block text-sm font-semibold tracking-tight text-white">NeuroRetrieve</span>
            <span className="block text-xs text-zinc-400">CE-MRI Brain Tumor CBMIR</span>
          </div>
        </div>

        <div
          role="status"
          aria-live="polite"
          className="inline-flex items-center gap-2 rounded-full border border-white/10 bg-[#111113]/90 px-3.5 py-1.5 text-xs font-medium text-zinc-200"
        >
          <span
            className={`size-2 rounded-full ${isReady ? "bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.7)]" : "bg-amber-400"}`}
            aria-hidden="true"
          />
          <span className="tabular-nums">
            {health
              ? `${health.model_count} Model · ${health.device === "cuda" ? health.device_name.replace("NVIDIA GeForce ", "") : health.device === "wasm/js" ? "Static Web" : "CPU"}`
              : "Menghubungkan backend..."}
          </span>
        </div>
      </header>

      {/* Center Hero Stage */}
      <main className="relative z-10 mx-auto my-auto flex w-full max-w-4xl flex-col items-center py-8 text-center">
        {/* Running Marquee Pill */}
        <div
          data-sweep-above
          className="welcome-stagger marquee-wrapper marquee-mask mb-6 w-[min(420px,calc(100vw-2.5rem))] overflow-hidden rounded-full border border-blue-500/30 bg-blue-500/10 py-1.5"
          style={{ animationDelay: "70ms" }}
          aria-label={MARQUEE_TEXT}
        >
          <div className="marquee-track text-xs font-medium tracking-wide text-blue-300">
            <span className="px-4 whitespace-nowrap">{MARQUEE_TEXT}</span>
            <span className="px-4 whitespace-nowrap" aria-hidden="true">
              {MARQUEE_TEXT}
            </span>
          </div>
        </div>

        {/* Display Title */}
        <h1
          className="welcome-stagger text-[42px] font-bold tracking-[-0.035em] text-white sm:text-[56px] lg:text-[64px] lg:leading-[1.04]"
          style={{ animationDelay: "130ms" }}
        >
          NeuroRetrieve
        </h1>

        <p
          className="welcome-stagger mt-4 max-w-2xl text-[15px] leading-relaxed text-zinc-300 sm:text-base"
          style={{ animationDelay: "190ms" }}
        >
          Brain Tumor CE-MRI Retrieval &amp; Rocchio Relevance Feedback. Temu kembali citra MRI otak berbasis vektor
          fitur CNN terlatih, cosine similarity, dan pemeringkatan ulang interaktif berbasis umpan balik relevan.
        </p>

        {/* Primary & Secondary Actions */}
        <div
          className="welcome-stagger mt-8 flex flex-wrap items-center justify-center gap-3"
          style={{ animationDelay: "250ms" }}
        >
          <AdaptiveGlassActionButton
            material="tinted"
            size="lg"
            className="bg-white font-semibold text-neutral-950"
            pendingLabel="Memuat Workspace"
            successLabel="Siap"
            onAction={onVerifyReady}
            sweep={{
              from: "center",
              colors: SWEEP_BLUE,
              tune: SWEEP_TUNE,
              change: () => onEnterWorkspace("retrieval"),
            }}
          >
            Mulai Pengujian
          </AdaptiveGlassActionButton>

          <AdaptiveGlassButton material="clear" size="lg" tint={0.2} onClick={() => onEnterWorkspace("analytics")}>
            Lihat Analisis
          </AdaptiveGlassButton>
        </div>

        {/* 3 Real-Data Summary Cards */}
        <section
          aria-label="Ringkasan performa evaluasi"
          className="welcome-stagger mt-10 grid w-full grid-cols-1 gap-3.5 sm:grid-cols-3"
          style={{ animationDelay: "310ms" }}
        >
          <div className="glass-surface flex flex-col items-start p-5 text-left">
            <span className="text-xs font-medium text-zinc-400">mAP Terbaik (Tanpa RF)</span>
            <div className="mt-2 text-2xl font-bold tracking-tight text-blue-400 tabular-nums sm:text-[28px]">
              {kpis ? (
                <AdaptiveGlassCounter value={kpis.best_map} format={{ minimumFractionDigits: 2, maximumFractionDigits: 2 }} suffix="%" />
              ) : (
                <span className="inline-block h-8 w-24 animate-pulse rounded-lg bg-white/10" />
              )}
            </div>
            <span className="mt-1.5 text-xs text-zinc-400">
              {kpis ? `${kpis.best_map_label} · 5-Fold CV` : "Memuat data evaluasi..."}
            </span>
          </div>

          <div className="glass-surface flex flex-col items-start p-5 text-left">
            <span className="text-xs font-medium text-zinc-400">mAP + Rocchio RF Tertinggi</span>
            <div className="mt-2 text-2xl font-bold tracking-tight text-sky-300 tabular-nums sm:text-[28px]">
              {kpis ? (
                <AdaptiveGlassCounter
                  value={kpis.best_map_rf}
                  format={{ minimumFractionDigits: 2, maximumFractionDigits: 2 }}
                  suffix="%"
                />
              ) : (
                <span className="inline-block h-8 w-24 animate-pulse rounded-lg bg-white/10" />
              )}
            </div>
            <span className="mt-1.5 text-xs text-zinc-400">
              {kpis ? `${kpis.best_map_rf_label} · P@10 ${kpis.best_p10}%` : "Memuat data evaluasi..."}
            </span>
          </div>

          <div className="glass-surface flex flex-col items-start p-5 text-left">
            <span className="text-xs font-medium text-zinc-400">Dataset Figshare CE-MRI</span>
            <div className="mt-2 text-2xl font-bold tracking-tight text-white tabular-nums sm:text-[28px]">
              {kpis ? (
                <AdaptiveGlassCounter value={kpis.total_slices} />
              ) : (
                <span className="inline-block h-8 w-24 animate-pulse rounded-lg bg-white/10" />
              )}
            </div>
            <span className="mt-1.5 text-xs text-zinc-400">
              {kpis ? `Slice dari ${kpis.total_patients} pasien · 0 kebocoran` : "Memuat indeks dataset..."}
            </span>
          </div>
        </section>
      </main>

      {/* Footer Target Class Strip */}
      <footer
        className="welcome-stagger relative z-10 mx-auto flex w-full max-w-6xl flex-wrap items-center justify-between gap-3 border-t border-white/[0.06] pt-4 text-xs text-zinc-400"
        style={{ animationDelay: "370ms" }}
      >
        <span>3 Kelas Target Tumor Otak T1-weighted CE-MRI:</span>
        <div className="flex flex-wrap items-center gap-2">
          <span className="rounded-full border border-blue-500/30 bg-blue-500/10 px-3 py-1 font-medium text-blue-300">
            Meningioma
          </span>
          <span className="rounded-full border border-white/10 bg-[#161618] px-3 py-1 font-medium text-zinc-200">
            Glioma
          </span>
          <span className="rounded-full border border-white/10 bg-[#161618] px-3 py-1 font-medium text-zinc-200">
            Pituitary
          </span>
        </div>
      </footer>
    </div>
  );
}
