import { useState } from "react";
import type { AnalyticsResponse, ChartInfo } from "@/types/api";
import { AdaptiveGlassButton, AdaptiveGlassCounter, AdaptiveGlassTabs } from "@/components/AdaptiveGlass";
import type { DetailModalTarget } from "@/components/DetailDialog";

interface AnalyticsViewProps {
  analytics: AnalyticsResponse | null;
  onInspectChart: (target: DetailModalTarget) => void;
}

type AnalyticsSubTab = "tables" | "dataset" | "charts";

const SUBTAB_OPTIONS = [
  { value: "tables" as const, label: "Tabel & Ringkasan" },
  { value: "dataset" as const, label: "Detail Dataset" },
  { value: "charts" as const, label: "Grafik Evaluasi" },
];

export function AnalyticsView({ analytics, onInspectChart }: AnalyticsViewProps) {
  const [subTab, setSubTab] = useState<AnalyticsSubTab>("tables");

  if (!analytics) {
    return (
      <div className="mx-auto w-full max-w-[1600px] px-4 py-6 sm:px-6">
        <div className="glass-surface grid grid-cols-1 gap-4 p-6 sm:grid-cols-4">
          {Array.from({ length: 4 }, (_, i) => (
            <div key={i} className="h-24 animate-pulse rounded-2xl bg-white/[0.06]" />
          ))}
        </div>
      </div>
    );
  }

  const { kpis, table3, table4, table5, folds, summary, dataset_breakdown, charts } = analytics;
  const classes = ["Meningioma", "Glioma", "Pituitary"] as const;

  return (
    <div className="desktop-scroll-pane no-scrollbar mx-auto flex h-full min-h-0 w-full max-w-[1600px] flex-col gap-4 px-3 pb-24 sm:px-5 md:pb-6">
      {/* Top KPI Strip */}
      <section aria-label="Metrik utama evaluasi" className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <div className="glass-surface p-4 sm:p-5">
          <span className="text-xs font-medium text-zinc-400">mAP Terbaik (Base)</span>
          <div className="mt-1.5 text-2xl font-bold text-blue-400 tabular-nums sm:text-[28px]">
            <AdaptiveGlassCounter value={kpis.best_map} format={{ minimumFractionDigits: 2, maximumFractionDigits: 2 }} suffix="%" />
          </div>
          <p className="mt-1 text-xs text-zinc-400">{kpis.best_map_label}</p>
        </div>

        <div className="glass-surface p-4 sm:p-5">
          <span className="text-xs font-medium text-zinc-400">mAP + Rocchio RF</span>
          <div className="mt-1.5 text-2xl font-bold text-sky-300 tabular-nums sm:text-[28px]">
            <AdaptiveGlassCounter
              value={kpis.best_map_rf}
              format={{ minimumFractionDigits: 2, maximumFractionDigits: 2 }}
              suffix="%"
            />
          </div>
          <p className="mt-1 text-xs text-zinc-400">{kpis.best_map_rf_label}</p>
        </div>

        <div className="glass-surface p-4 sm:p-5">
          <span className="text-xs font-medium text-zinc-400">Precision@10 Terbaik</span>
          <div className="mt-1.5 text-2xl font-bold text-white tabular-nums sm:text-[28px]">
            <AdaptiveGlassCounter value={kpis.best_p10} format={{ minimumFractionDigits: 2, maximumFractionDigits: 2 }} suffix="%" />
          </div>
          <p className="mt-1 text-xs text-zinc-400">{kpis.best_p10_label}</p>
        </div>

        <div className="glass-surface p-4 sm:p-5">
          <span className="text-xs font-medium text-zinc-400">Akurasi Classifier Head</span>
          <div className="mt-1.5 text-2xl font-bold text-emerald-300 tabular-nums sm:text-[28px]">
            <AdaptiveGlassCounter value={kpis.cls_acc} format={{ minimumFractionDigits: 2, maximumFractionDigits: 2 }} suffix="%" />
          </div>
          <p className="mt-1 text-xs text-zinc-400 tabular-nums">
            {kpis.total_slices.toLocaleString("id-ID")} slice · {kpis.total_patients} pasien
          </p>
        </div>
      </section>

      {/* Sub-navigation */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold tracking-tight text-white">Evaluasi &amp; Error Analysis</h1>
          <p className="text-xs text-zinc-400">
            Seluruh angka bersumber langsung dari keluaran Google Colab H100 &amp; kapsul Code Ocean (folder results/).
          </p>
        </div>
        <AdaptiveGlassTabs
          aria-label="Sub-halaman evaluasi"
          size="md"
          value={subTab}
          onValueChange={setSubTab}
          options={SUBTAB_OPTIONS}
        />
      </div>

      {/* Sub-tab 1: Tables & Summary */}
      {subTab === "tables" && (
        <div className="grid grid-cols-1 gap-4 pb-2 xl:grid-cols-12">
          {/* Table 3: Main 9 Experiments */}
          <section className="glass-surface min-w-0 p-4 sm:p-5 xl:col-span-12">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-[15.5px] font-semibold text-white">
                Tabel 3 — Perbandingan Performa Retrieval 9 Kombinasi Eksperimen (5-Fold CV)
              </h2>
              <span className="rounded-full border border-blue-500/30 bg-blue-500/10 px-2.5 py-0.5 text-xs font-medium text-blue-300">
                Terbaik Base mAP: Augmentation + ResNet50 (90.11%)
              </span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[760px] border-collapse text-left text-[13px]">
                <thead>
                  <tr className="border-b border-white/10 text-xs font-medium text-zinc-400">
                    <th className="py-2.5 pr-3">Skenario</th>
                    <th className="px-3 py-2.5">Arsitektur</th>
                    <th className="px-3 py-2.5 text-right">Dim</th>
                    <th className="px-3 py-2.5 text-right">P@5 (%)</th>
                    <th className="px-3 py-2.5 text-right">P@10 (%)</th>
                    <th className="px-3 py-2.5 text-right">P@20 (%)</th>
                    <th className="px-3 py-2.5 text-right">mAP (%)</th>
                    <th className="px-3 py-2.5 text-right">mAP+RF (%)</th>
                    <th className="py-2.5 pl-3 text-right">Waktu (ms)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.06] tabular-nums">
                  {table3.map((row) => {
                    const isBestBase = row.Scenario === "Augmentation" && row.Model === "ResNet50";
                    const isBestRf = row.Scenario === "Original" && row.Model === "EfficientNet-B0";
                    return (
                      <tr
                        key={`${row.Scenario}-${row.Model}`}
                        className={isBestBase ? "bg-blue-500/[0.08]" : "hover:bg-white/[0.03]"}
                      >
                        <td className="py-2.5 pr-3 font-medium text-zinc-100">{row.Scenario}</td>
                        <td className="px-3 py-2.5 text-zinc-200">{row.Model}</td>
                        <td className="px-3 py-2.5 text-right text-zinc-300">{row.Embed_Dim}</td>
                        <td className="px-3 py-2.5 text-right text-zinc-200">{row["P@5"]}</td>
                        <td className="px-3 py-2.5 text-right font-medium text-zinc-100">{row["P@10"]}</td>
                        <td className="px-3 py-2.5 text-right text-zinc-300">{row["P@20"]}</td>
                        <td
                          className={`px-3 py-2.5 text-right font-semibold ${
                            isBestBase ? "text-blue-400" : "text-zinc-100"
                          }`}
                        >
                          {row.mAP}
                        </td>
                        <td
                          className={`px-3 py-2.5 text-right font-semibold ${
                            isBestRf ? "text-sky-300" : "text-zinc-100"
                          }`}
                        >
                          {row["mAP+RF"]}
                        </td>
                        <td className="py-2.5 pl-3 text-right text-zinc-400">{row.Time_ms.toFixed(3)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>

          {/* Table 4: Per-class */}
          <section className="glass-surface min-w-0 p-4 sm:p-5 xl:col-span-6">
            <h2 className="mb-3 text-[15.5px] font-semibold text-white">
              Tabel 4 — Performa Per Kelas (Augmentation + ResNet50)
            </h2>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[460px] border-collapse text-left text-[13px]">
                <thead>
                  <tr className="border-b border-white/10 text-xs font-medium text-zinc-400">
                    <th className="py-2 pr-3">Kelas</th>
                    <th className="px-3 py-2 text-right">P@10 (%)</th>
                    <th className="px-3 py-2 text-right">R@10 (%)</th>
                    <th className="px-3 py-2 text-right">F1@10 (%)</th>
                    <th className="py-2 pl-3 text-right">AP (%)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.06] tabular-nums">
                  {table4.map((r) => (
                    <tr key={r.Kelas} className={r.Kelas === "Macro Avg" ? "bg-white/[0.04] font-semibold" : ""}>
                      <td className="py-2.5 pr-3 font-medium text-zinc-100">{r.Kelas}</td>
                      <td className="px-3 py-2.5 text-right text-zinc-200">{r["P@10 (%)"]}</td>
                      <td className="px-3 py-2.5 text-right text-zinc-300">{r["R@10 (%)"]}</td>
                      <td className="px-3 py-2.5 text-right text-zinc-300">{r["F1@10 (%)"]}</td>
                      <td className="py-2.5 pl-3 text-right font-semibold text-blue-400">{r["AP (%)"]}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          {/* Table 5: SOTA */}
          <section className="glass-surface min-w-0 p-4 sm:p-5 xl:col-span-6">
            <h2 className="mb-3 text-[15.5px] font-semibold text-white">
              Tabel 5 — Perbandingan dengan Penelitian Terdahulu (Figshare CE-MRI)
            </h2>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[400px] border-collapse text-left text-[13px]">
                <thead>
                  <tr className="border-b border-white/10 text-xs font-medium text-zinc-400">
                    <th className="py-2 pr-3">Metode</th>
                    <th className="px-3 py-2 text-right">mAP (%)</th>
                    <th className="py-2 pl-3 text-right">P@10 (%)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.06] tabular-nums">
                  {table5.map((r) => {
                    const isOurs = r.Metode.startsWith("Ours");
                    return (
                      <tr key={r.Metode} className={isOurs ? "bg-blue-500/[0.08] font-semibold" : ""}>
                        <td className={`py-2.5 pr-3 ${isOurs ? "text-blue-300" : "text-zinc-200"}`}>{r.Metode}</td>
                        <td className="px-3 py-2.5 text-right text-white">{Number(r["mAP (%)"]).toFixed(2)}</td>
                        <td className="py-2.5 pl-3 text-right text-zinc-300">{r["P@10 (%)"]}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>

          {/* Fold Summary */}
          <section className="glass-surface min-w-0 p-4 sm:p-5 xl:col-span-12">
            <h2 className="mb-3 text-[15.5px] font-semibold text-white">
              Detail 5-Fold Patient-Level Cross-Validation (Augmentation + ResNet50)
            </h2>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[680px] border-collapse text-left text-[13px]">
                <thead>
                  <tr className="border-b border-white/10 text-xs font-medium text-zinc-400">
                    <th className="py-2 pr-3">Fold</th>
                    <th className="px-3 py-2 text-right">Query</th>
                    <th className="px-3 py-2 text-right">Galeri</th>
                    <th className="px-3 py-2 text-right">Epoch</th>
                    <th className="px-3 py-2 text-right">mAP (%)</th>
                    <th className="px-3 py-2 text-right">P@10 (%)</th>
                    <th className="px-3 py-2 text-right">mAP+RF (%)</th>
                    <th className="py-2 pl-3 text-right">Cls Acc (%)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.06] tabular-nums">
                  {folds.map((f) => (
                    <tr key={f.fold} className="hover:bg-white/[0.03]">
                      <td className="py-2.5 pr-3 font-medium text-white">Fold {f.fold}</td>
                      <td className="px-3 py-2.5 text-right text-zinc-300">{f.n_query}</td>
                      <td className="px-3 py-2.5 text-right text-zinc-300">{f.n_gallery}</td>
                      <td className="px-3 py-2.5 text-right text-zinc-400">{f.epochs}</td>
                      <td className="px-3 py-2.5 text-right font-semibold text-blue-400">
                        {(f.mAP * 100).toFixed(2)}
                      </td>
                      <td className="px-3 py-2.5 text-right text-zinc-200">{(f["P@10"] * 100).toFixed(2)}</td>
                      <td className="px-3 py-2.5 text-right font-semibold text-sky-300">
                        {(f.mAP_RF * 100).toFixed(2)}
                      </td>
                      <td className="py-2.5 pl-3 text-right text-zinc-200">{(f.cls_acc * 100).toFixed(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </div>
      )}

      {/* Sub-tab 2: Dataset & Confusion Matrix */}
      {subTab === "dataset" && (
        <div className="grid grid-cols-1 gap-4 pb-2 lg:grid-cols-12">
          <section className="glass-surface p-5 lg:col-span-5">
            <h2 className="text-[15.5px] font-semibold text-white">Distribusi &amp; Deduplikasi Dataset</h2>
            <p className="mt-1 text-xs text-zinc-400">
              Audit perceptual hash (pHash): {summary.dedup.n_loaded} slice dimuat, {summary.dedup.n_shared_hash}{" "}
              duplikat lintas-pasien, {summary.dedup.n_clean} slice bersih ({kpis.total_patients} pasien unik).
            </p>

            <div className="mt-4 flex flex-col gap-3">
              {dataset_breakdown.map((d) => (
                <div key={d.class_name} className="glass-tile rounded-xl p-3.5">
                  <div className="flex items-center justify-between text-sm">
                    <span className="font-semibold text-white">{d.class_name}</span>
                    <span className="text-zinc-300 tabular-nums">
                      {d.slices.toLocaleString("id-ID")} slice · {d.patients} pasien ({d.share_pct}%)
                    </span>
                  </div>
                  <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-white/[0.08]">
                    <div className="h-full rounded-full bg-blue-500" style={{ width: `${d.share_pct}%` }} />
                  </div>
                </div>
              ))}
            </div>
          </section>

          <section className="glass-surface p-5 lg:col-span-7">
            <h2 className="text-[15.5px] font-semibold text-white">
              Confusion Matrix Top-10 Retrieval (%) &amp; Dampak Ukuran Tumor
            </h2>
            <p className="mt-1 text-xs text-zinc-400">
              Persentase kelas kandidat pada Top-10 retrieval (Augmentation + ResNet50) berdasarkan query ground truth.
            </p>
            <div className="mt-4 overflow-x-auto">
              <table className="w-full min-w-[420px] border-collapse text-left text-[13px] tabular-nums">
                <thead>
                  <tr className="border-b border-white/10 text-xs text-zinc-400">
                    <th className="py-2 pr-3">Query ↓ / Top-10 →</th>
                    {classes.map((c) => (
                      <th key={c} className="px-3 py-2 text-right">
                        {c} (%)
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.06]">
                  {classes.map((rowCls) => (
                    <tr key={rowCls}>
                      <td className="py-2.5 pr-3 font-semibold text-white">{rowCls}</td>
                      {classes.map((colCls) => {
                        const val = summary.topk_confusion_pct[rowCls]?.[colCls] ?? 0;
                        const diag = rowCls === colCls;
                        return (
                          <td
                            key={colCls}
                            className={`px-3 py-2.5 text-right ${
                              diag ? "font-semibold text-blue-400" : "text-zinc-300"
                            }`}
                          >
                            {val.toFixed(2)}%
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="mt-5 grid grid-cols-1 gap-3 sm:grid-cols-3">
              {classes.map((cls) => {
                const pc = summary.per_class[cls];
                return (
                  <div key={cls} className="glass-tile rounded-xl p-3 text-xs tabular-nums">
                    <div className="font-semibold text-white">{cls}</div>
                    <div className="mt-1.5 text-zinc-300">
                      AP Kecil: <span className="text-white">{(pc.ap_by_size.Kecil * 100).toFixed(1)}%</span>
                    </div>
                    <div className="text-zinc-300">
                      AP Sedang: <span className="text-white">{(pc.ap_by_size.Sedang * 100).toFixed(1)}%</span>
                    </div>
                    <div className="text-zinc-300">
                      AP Besar: <span className="text-blue-300">{(pc.ap_by_size.Besar * 100).toFixed(1)}%</span>
                    </div>
                  </div>
                );
              })}
            </div>
          </section>
        </div>
      )}

      {/* Sub-tab 3: Charts */}
      {subTab === "charts" && (
        <div className="grid grid-cols-1 gap-4 pb-2 md:grid-cols-2 xl:grid-cols-3">
          {charts.map((chart: ChartInfo) => (
            <article key={chart.id} className="glass-surface flex min-w-0 flex-col gap-3 p-4">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <span className="inline-block rounded-full border border-blue-500/30 bg-blue-500/10 px-2.5 py-0.5 text-[11px] font-medium text-blue-300">
                    {chart.category}
                  </span>
                  <h2 className="mt-1.5 text-sm font-semibold text-white">{chart.title}</h2>
                </div>
                <AdaptiveGlassButton
                  material="clear"
                  size="sm"
                  tint={0.2}
                  onClick={() => onInspectChart({ kind: "chart", chart })}
                >
                  Perbesar
                </AdaptiveGlassButton>
              </div>

              <div className="relative min-h-[175px] flex-1 overflow-hidden rounded-xl border border-white/10 bg-[#09090b] p-2">
                <img
                  src={chart.url}
                  alt={chart.title}
                  width={chart.width}
                  height={chart.height}
                  loading="lazy"
                  className="h-full max-h-[240px] w-full object-contain"
                />
              </div>

              <p className="text-xs leading-relaxed text-zinc-400">{chart.description}</p>
            </article>
          ))}
        </div>
      )}
    </div>
  );
}
