import { Suspense, lazy, memo, useCallback, useEffect, useMemo, useRef, useState, type ChangeEvent, type DragEvent } from "react";
import type {
  ModelName,
  RerankResponse,
  RetrievalItem,
  SampleItem,
  ScenarioName,
  SearchResponse,
} from "@/types/api";
import { IS_STATIC_MODE, rerankRocchio, searchBySample, searchByUpload } from "@/lib/api";
import {
  AdaptiveGlassActionButton,
  AdaptiveGlassButton,
  AdaptiveGlassCounter,
  AdaptiveGlassTabs,
  AdaptiveRangeSlider,
} from "@/components/AdaptiveGlass";

const LazyDetailDialog = lazy(() =>
  import("@/components/DetailDialog").then((m) => ({ default: m.DetailDialog })),
);

interface RetrievalWorkspaceProps {
  samples: SampleItem[];
  loadingSamples: boolean;
  scenario: ScenarioName;
  onScenarioChange: (v: ScenarioName) => void;
  model: ModelName;
  onModelChange: (v: ModelName) => void;
  fold: number;
  onFoldChange: (v: number) => void;
  topK: number;
  onTopKChange: (v: number) => void;
}

const SCENARIO_OPTIONS = [
  { value: "Original" as const, label: "S1 · Original" },
  { value: "Augmentation" as const, label: "S2 · Augmentation" },
  { value: "Preprocess+Aug" as const, label: "S3 · Preprocess+Aug" },
];

const MODEL_OPTIONS = [
  { value: "ResNet50" as const, label: "ResNet50" },
  { value: "EfficientNet-B0" as const, label: "EfficientNet-B0" },
  { value: "DenseNet121" as const, label: "DenseNet121" },
];

const FOLD_OPTIONS = [
  { value: "1", label: "F1" },
  { value: "2", label: "F2" },
  { value: "3", label: "F3" },
  { value: "4", label: "F4" },
  { value: "5", label: "F5" },
];

const RetrievalResultCard = memo(function RetrievalResultCard({
  item,
  isRelevant,
  isNonRelevant,
  onToggleRelevant,
  onToggleNonRelevant,
  onInspect,
}: {
  item: RetrievalItem;
  isRelevant: boolean;
  isNonRelevant: boolean;
  onToggleRelevant: (idx: number) => void;
  onToggleNonRelevant: (idx: number) => void;
  onInspect: (item: RetrievalItem) => void;
}) {
  const cardBorder = isRelevant
    ? "border-emerald-500/75 ring-1 ring-emerald-500/30"
    : isNonRelevant
      ? "border-rose-500/75 ring-1 ring-rose-500/30"
      : "border-white/[0.08]";

  const deltaLabel =
    item.rank_delta === null
      ? null
      : item.rank_delta > 0
        ? `+${item.rank_delta}`
        : item.rank_delta < 0
          ? `${item.rank_delta}`
          : "Tetap";

  const deltaColor =
    item.rank_delta !== null && item.rank_delta > 0
      ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
      : item.rank_delta !== null && item.rank_delta < 0
        ? "border-rose-500/40 bg-rose-500/15 text-rose-300"
        : "border-white/15 bg-black/55 text-zinc-300";

  return (
    <article
      className={`glass-tile flex min-w-0 flex-col overflow-hidden rounded-[18px] border transition-colors ${cardBorder}`}
    >
      <div className="relative aspect-square w-full bg-[#09090b]">
        <img
          src={item.thumbnail_url}
          alt={`Rank ${item.rank} ${item.class_name} PID ${item.pid}`}
          width={192}
          height={192}
          loading="lazy"
          className="h-full w-full object-cover"
        />
        <span className="absolute top-2 left-2 rounded-full border border-white/15 bg-black/75 px-2 py-0.5 text-[11px] font-semibold text-white tabular-nums">
          #{item.rank}
        </span>

        {deltaLabel ? (
          <span
            className={`absolute top-2 right-2 rounded-full border px-2 py-0.5 text-[11px] font-semibold tabular-nums ${deltaColor}`}
          >
            {deltaLabel}
          </span>
        ) : item.is_match !== null ? (
          <span
            className={`absolute top-2 right-2 rounded-full border px-2 py-0.5 text-[11px] font-semibold ${
              item.is_match
                ? "border-emerald-500/40 bg-emerald-950/80 text-emerald-300"
                : "border-amber-500/40 bg-amber-950/80 text-amber-300"
            }`}
          >
            {item.is_match ? "Cocok" : "Beda"}
          </span>
        ) : null}
      </div>

      <div className="flex flex-1 flex-col gap-2.5 p-3">
        <div className="flex items-center justify-between gap-2">
          <span className="truncate rounded-full border border-blue-500/30 bg-blue-500/10 px-2.5 py-0.5 text-xs font-medium text-blue-300">
            {item.class_name}
          </span>
          <span className="text-xs font-semibold text-zinc-100 tabular-nums">{item.similarity.toFixed(4)}</span>
        </div>

        <div className="flex items-center justify-between text-[11.5px] text-zinc-400 tabular-nums">
          <span>PID {item.pid}</span>
          <span>Area {item.tumor_area_pct.toFixed(1)}%</span>
        </div>

        <div className="mt-auto grid grid-cols-[1fr_1fr_auto] gap-1.5 pt-1">
          <button
            type="button"
            aria-pressed={isRelevant}
            onClick={() => onToggleRelevant(item.gallery_idx)}
            className={`h-8 cursor-pointer rounded-lg border text-xs font-medium transition-colors ${
              isRelevant
                ? "border-emerald-500/70 bg-emerald-500/20 text-emerald-200"
                : "border-white/10 bg-white/[0.04] text-zinc-300 hover:bg-white/[0.09]"
            }`}
          >
            Relevan
          </button>
          <button
            type="button"
            aria-pressed={isNonRelevant}
            onClick={() => onToggleNonRelevant(item.gallery_idx)}
            className={`h-8 cursor-pointer rounded-lg border text-xs font-medium transition-colors ${
              isNonRelevant
                ? "border-rose-500/70 bg-rose-500/20 text-rose-200"
                : "border-white/10 bg-white/[0.04] text-zinc-300 hover:bg-white/[0.09]"
            }`}
          >
            Tidak
          </button>
          <button
            type="button"
            onClick={() => onInspect(item)}
            aria-label={`Lihat detail peringkat ${item.rank}`}
            className="h-8 cursor-pointer rounded-lg border border-white/10 bg-white/[0.04] px-2.5 text-xs font-medium text-zinc-200 transition-colors hover:bg-white/[0.1]"
          >
            Detail
          </button>
        </div>
      </div>
    </article>
  );
});

export function RetrievalWorkspace({
  samples,
  loadingSamples,
  scenario,
  onScenarioChange,
  model,
  onModelChange,
  fold,
  onFoldChange,
  topK,
  onTopKChange,
}: RetrievalWorkspaceProps) {
  const [selectedSampleIdx, setSelectedSampleIdx] = useState<number | null>(null);
  const [uploadedFile, setUploadedFile] = useState<File | null>(null);
  const [uploadPreviewUrl, setUploadPreviewUrl] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const [searchResult, setSearchResult] = useState<SearchResponse | null>(null);
  const [rerankResult, setRerankResult] = useState<RerankResponse | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [isReranking, setIsReranking] = useState(false);

  const [relevantIds, setRelevantIds] = useState<number[]>([]);
  const [nonRelevantIds, setNonRelevantIds] = useState<number[]>([]);
  const [showRfParams, setShowRfParams] = useState(false);
  const [alpha, setAlpha] = useState(1.0);
  const [beta, setBeta] = useState(1.0);
  const [gamma, setGamma] = useState(0.25);
  const [inspectedItem, setInspectedItem] = useState<RetrievalItem | null>(null);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const searchAbortRef = useRef<AbortController | null>(null);
  const rerankAbortRef = useRef<AbortController | null>(null);

  // Select first sample automatically when fold samples load and nothing is chosen yet
  useEffect(() => {
    if (uploadedFile) return;
    if (samples.length > 0 && (selectedSampleIdx === null || !samples.some((s) => s.idx === selectedSampleIdx))) {
      setSelectedSampleIdx(samples[0].idx);
    }
  }, [samples, selectedSampleIdx, uploadedFile]);

  // Revoke object URL on unmount / change
  useEffect(() => {
    return () => {
      if (uploadPreviewUrl) URL.revokeObjectURL(uploadPreviewUrl);
    };
  }, [uploadPreviewUrl]);

  useEffect(() => {
    return () => {
      searchAbortRef.current?.abort();
      rerankAbortRef.current?.abort();
    };
  }, []);

  const activeSample = useMemo(
    () => samples.find((s) => s.idx === selectedSampleIdx) ?? null,
    [samples, selectedSampleIdx],
  );

  const relevantSet = useMemo(() => new Set(relevantIds), [relevantIds]);
  const nonRelevantSet = useMemo(() => new Set(nonRelevantIds), [nonRelevantIds]);

  const handleSelectFile = useCallback(
    (file: File | null) => {
      if (!file) return;
      if (uploadPreviewUrl) URL.revokeObjectURL(uploadPreviewUrl);
      setUploadedFile(file);
      setSelectedSampleIdx(null);
      setErrorMsg(null);
      if (/\.(png|jpe?g|webp)$/i.test(file.name)) {
        setUploadPreviewUrl(URL.createObjectURL(file));
      } else {
        setUploadPreviewUrl(null);
      }
    },
    [uploadPreviewUrl],
  );

  const handleFileInput = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0] ?? null;
    handleSelectFile(file);
    e.target.value = "";
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0] ?? null;
    handleSelectFile(file);
  };

  const clearUpload = () => {
    if (uploadPreviewUrl) URL.revokeObjectURL(uploadPreviewUrl);
    setUploadedFile(null);
    setUploadPreviewUrl(null);
    if (samples.length > 0) setSelectedSampleIdx(samples[0].idx);
  };

  const handleRunSearch = useCallback(async () => {
    setErrorMsg(null);
    searchAbortRef.current?.abort();
    const ctrl = new AbortController();
    searchAbortRef.current = ctrl;

    let res: SearchResponse;
    if (uploadedFile) {
      res = await searchByUpload(
        { file: uploadedFile, scenario, model, fold, top_k: topK },
        ctrl.signal,
      );
    } else if (selectedSampleIdx !== null) {
      res = await searchBySample(
        { sample_idx: selectedSampleIdx, scenario, model, fold, top_k: topK },
        ctrl.signal,
      );
    } else {
      throw new Error("Pilih sampel uji atau unggah citra MRI terlebih dahulu.");
    }

    setSearchResult(res);
    setRerankResult(null);
    setRelevantIds([]);
    setNonRelevantIds([]);
  }, [uploadedFile, selectedSampleIdx, scenario, model, fold, topK]);

  const toggleRelevant = useCallback((idx: number) => {
    setRelevantIds((prev) => (prev.includes(idx) ? prev.filter((x) => x !== idx) : [...prev, idx]));
    setNonRelevantIds((prev) => prev.filter((x) => x !== idx));
  }, []);

  const toggleNonRelevant = useCallback((idx: number) => {
    setNonRelevantIds((prev) => (prev.includes(idx) ? prev.filter((x) => x !== idx) : [...prev, idx]));
    setRelevantIds((prev) => prev.filter((x) => x !== idx));
  }, []);

  const handleRerank = async () => {
    if (!searchResult || (relevantIds.length === 0 && nonRelevantIds.length === 0)) return;
    setErrorMsg(null);
    setIsReranking(true);
    rerankAbortRef.current?.abort();
    const ctrl = new AbortController();
    rerankAbortRef.current = ctrl;
    try {
      const res = await rerankRocchio(
        {
          query_id: searchResult.query_id,
          relevant_ids: relevantIds,
          non_relevant_ids: nonRelevantIds,
          alpha,
          beta,
          gamma,
          top_k: topK,
        },
        ctrl.signal,
      );
      setRerankResult(res);
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        setErrorMsg(err instanceof Error ? err.message : "Gagal melakukan Re-rank Rocchio RF.");
      }
    } finally {
      setIsReranking(false);
    }
  };

  const handleResetFeedback = () => {
    setRelevantIds([]);
    setNonRelevantIds([]);
    setRerankResult(null);
    setAlpha(1.0);
    setBeta(1.0);
    setGamma(0.25);
  };

  const resetActionKey = `${uploadedFile?.name ?? selectedSampleIdx ?? "none"}-${scenario}-${model}-${fold}-${topK}`;
  const displayedItems = rerankResult?.results ?? searchResult?.results ?? [];
  const displayedConsensus = rerankResult?.consensus ?? searchResult?.consensus ?? null;
  const activeQueryPreview =
    searchResult?.query_info.preview_url ??
    uploadPreviewUrl ??
    activeSample?.full_url ??
    null;

  return (
    <div className="mx-auto grid h-full min-h-0 w-full max-w-[1600px] grid-cols-1 gap-4 px-3 pb-20 sm:px-5 md:pb-5 lg:grid-cols-[320px_minmax(0,1fr)] xl:grid-cols-[376px_minmax(0,1fr)] 2xl:grid-cols-[396px_minmax(0,1fr)]">
      {/* Left Sidebar Panel */}
      <aside className="glass-surface desktop-scroll-pane no-scrollbar flex min-w-0 flex-col gap-2.5 p-3.5 sm:p-4">
        <div className="flex items-center justify-between gap-2">
          <h1 className="text-[16px] font-semibold tracking-tight text-white">Query MRI</h1>
          <span className="rounded-full border border-white/10 bg-[#161618] px-2.5 py-0.5 text-[11px] font-medium text-zinc-300 tabular-nums">
            224×224 · Cosine
          </span>
        </div>

        {/* Upload / Active Query Dropzone */}
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={handleDrop}
          className={`glass-tile relative flex flex-col gap-3 rounded-2xl p-3 transition-colors ${
            isDragging ? "border-blue-500/85 bg-blue-500/10" : ""
          }`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".png,.jpg,.jpeg,.webp,.mat"
            onChange={handleFileInput}
            className="sr-only"
            aria-label="Unggah citra MRI otak (.png, .jpg, .mat)"
          />

          {activeQueryPreview || uploadedFile ? (
            <div className="flex items-center gap-3">
              <div className="size-13 shrink-0 overflow-hidden rounded-xl border border-white/10 bg-[#09090b]">
                {activeQueryPreview ? (
                  <img
                    src={activeQueryPreview}
                    alt={uploadedFile?.name ?? activeSample?.class_name ?? "Preview query MRI"}
                    width={52}
                    height={52}
                    className="h-full w-full object-cover"
                  />
                ) : (
                  <div className="flex h-full w-full items-center justify-center text-[11px] font-semibold text-blue-300">
                    .MAT
                  </div>
                )}
              </div>

              <div className="min-w-0 flex-1">
                <p className="truncate text-sm font-medium text-white">
                  {uploadedFile ? uploadedFile.name : `${activeSample?.class_name} (${activeSample?.filename})`}
                </p>
                <p className="mt-0.5 text-xs text-zinc-400 tabular-nums">
                  {uploadedFile
                    ? `${(uploadedFile.size / 1024).toFixed(0)} KB · Upload Lokal`
                    : `PID ${activeSample?.pid} · Area ${activeSample?.tumor_area_pct.toFixed(1)}%`}
                </p>
                <div className="mt-2 flex items-center gap-2">
                  {IS_STATIC_MODE ? (
                    <span className="rounded-full border border-blue-500/30 bg-blue-500/10 px-2.5 py-0.5 text-[11px] font-medium text-blue-300">
                      Static Demo · 30 Sampel Uji (5 Fold)
                    </span>
                  ) : (
                    <>
                      <AdaptiveGlassButton
                        material="clear"
                        size="sm"
                        tint={0.2}
                        onClick={() => fileInputRef.current?.click()}
                      >
                        Ganti
                      </AdaptiveGlassButton>
                      {uploadedFile && (
                        <button
                          type="button"
                          onClick={clearUpload}
                          className="cursor-pointer text-xs text-zinc-400 hover:text-zinc-200"
                        >
                          Pakai Sampel
                        </button>
                      )}
                    </>
                  )}
                </div>
              </div>
            </div>
          ) : (
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="flex cursor-pointer flex-col items-center justify-center gap-2 rounded-xl border border-dashed border-white/15 px-3 py-5 text-center transition-colors hover:border-blue-500/60"
            >
              <svg
                width="24"
                height="24"
                viewBox="0 0 24 24"
                fill="none"
                aria-hidden="true"
                className="text-zinc-300"
              >
                <path
                  d="M12 16V4m0 0l-4 4m4-4l4 4M4 17v1a2 2 0 002 2h12a2 2 0 002-2v-1"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
              <span className="text-xs font-medium text-zinc-200">Klik atau seret citra MRI (.png, .jpg, .mat)</span>
            </button>
          )}
        </div>

        {/* Quick Test Samples */}
        <div className="flex flex-col gap-1.5">
          <div className="flex items-center justify-between text-xs">
            <span className="font-medium text-zinc-200">Sampel Uji Fold {fold}</span>
            <span className="text-zinc-400 tabular-nums">6 irisan test-split</span>
          </div>

          <div className="min-h-[156px]">
            {loadingSamples ? (
              <div className="grid grid-cols-2 gap-1.5">
                {Array.from({ length: 6 }, (_, i) => (
                  <div key={i} className="h-[48px] animate-pulse rounded-xl bg-white/[0.06]" />
                ))}
              </div>
            ) : (
              <div className="no-scrollbar flex snap-x gap-1.5 overflow-x-auto pb-1 sm:grid sm:grid-cols-2 sm:overflow-visible sm:pb-0">
                {samples.map((s) => {
                  const active = !uploadedFile && selectedSampleIdx === s.idx;
                  return (
                    <button
                      key={s.idx}
                      type="button"
                      onClick={() => {
                        if (uploadPreviewUrl) URL.revokeObjectURL(uploadPreviewUrl);
                        setUploadPreviewUrl(null);
                        setUploadedFile(null);
                        setSelectedSampleIdx(s.idx);
                        setErrorMsg(null);
                      }}
                      className={`glass-tile flex min-w-[144px] shrink-0 snap-start cursor-pointer items-center gap-2 rounded-xl p-1 text-left transition-all sm:min-w-0 ${
                        active
                          ? "border-blue-500/85 ring-1 ring-blue-500/28 bg-blue-500/10!"
                          : "hover:border-white/20"
                      }`}
                    >
                      <img
                        src={s.thumbnail_url}
                        alt={`${s.class_name} PID ${s.pid}`}
                        width={192}
                        height={192}
                        className="size-9 shrink-0 rounded-lg bg-[#09090b] object-cover"
                      />
                      <div className="min-w-0 flex-1">
                        <span className="block truncate text-xs font-semibold text-zinc-100">{s.class_name}</span>
                        <span className="block truncate text-[11px] text-zinc-400 tabular-nums">{s.filename}</span>
                      </div>
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        </div>

        {/* Scenario Selector */}
        <div className="flex flex-col gap-1.5">
          <span className="text-xs font-medium text-zinc-200">Skenario Preprocessing</span>
          <AdaptiveGlassTabs
            aria-label="Skenario Preprocessing"
            orientation="vertical"
            size="sm"
            value={scenario}
            onValueChange={onScenarioChange}
            options={SCENARIO_OPTIONS}
            className="w-full"
          />
        </div>

        {/* Model Selector */}
        <div className="flex flex-col gap-1.5">
          <span className="text-xs font-medium text-zinc-200">Arsitektur CNN</span>
          <AdaptiveGlassTabs
            aria-label="Arsitektur CNN"
            orientation="horizontal"
            size="sm"
            value={model}
            onValueChange={onModelChange}
            options={MODEL_OPTIONS}
            className="w-full justify-between"
          />
        </div>

        {/* Fold Selector */}
        <div className="flex flex-col gap-1.5">
          <span className="text-xs font-medium text-zinc-200">Fold Cross-Validation</span>
          <AdaptiveGlassTabs
            aria-label="Fold Cross-Validation"
            orientation="horizontal"
            size="sm"
            value={String(fold)}
            onValueChange={(v) => onFoldChange(Number(v))}
            options={FOLD_OPTIONS}
            className="w-full justify-between"
          />
        </div>

        {/* Top-K Slider */}
        <div className="pt-0.5">
          <AdaptiveRangeSlider
            label="Jumlah Top-K Retrieval"
            value={topK}
            onChange={onTopKChange}
            min={5}
            max={20}
            step={1}
            size="sm"
          />
        </div>

        {errorMsg && (
          <div
            role="alert"
            className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200"
          >
            {errorMsg}
          </div>
        )}

        {/* Primary White Action Button pinned at bottom (NO sweep here — sweep belongs only to Welcome Page) */}
        <div className="mt-auto flex justify-center pt-1">
          <AdaptiveGlassActionButton
            resetKey={resetActionKey}
            material="tinted"
            size="md"
            className="bg-white font-semibold text-neutral-950"
            pendingLabel="Mencari"
            successLabel="Selesai"
            errorLabel="Coba Lagi"
            onAction={handleRunSearch}
            onActionError={(err) =>
              setErrorMsg(err instanceof Error ? err.message : "Terjadi kesalahan saat pencarian.")
            }
          >
            Jalankan Pencarian
          </AdaptiveGlassActionButton>
        </div>
      </aside>

      {/* Right Result Canvas */}
      <section className="glass-surface desktop-scroll-pane no-scrollbar flex min-w-0 flex-col overflow-hidden">
        {/* Top Bar inside Right Panel */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.08] px-5 py-3.5">
          <div className="flex items-center gap-3">
            <h2 className="text-[15.5px] font-semibold text-white">
              {searchResult ? "Hasil Retrieval & Klasifikasi" : "Preview"}
            </h2>
            {searchResult && (
              <span className="rounded-full border border-white/10 bg-[#161618] px-2.5 py-0.5 text-xs text-zinc-300 tabular-nums">
                {rerankResult ? `${rerankResult.latency_ms} ms RF` : `${searchResult.latency_ms} ms`} · Galeri{" "}
                {searchResult.gallery_size.toLocaleString("id-ID")}
              </span>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-1.5 text-xs">
            <span className="rounded-full border border-white/10 bg-[#161618] px-2.5 py-1 text-zinc-200">
              {scenario}
            </span>
            <span className="rounded-full border border-blue-500/30 bg-blue-500/10 px-2.5 py-1 font-medium text-blue-300">
              {model} · Fold {fold}
            </span>
          </div>
        </div>

        {!searchResult ? (
          <div className="sweep-grid-canvas flex flex-1 flex-col items-center justify-center p-8 text-center">
            {activeQueryPreview ? (
              <div className="mb-5 overflow-hidden rounded-2xl border border-white/10 bg-[#09090b] shadow-xl">
                <img
                  src={activeQueryPreview}
                  alt="Preview citra query siap diuji"
                  width={220}
                  height={220}
                  className="size-48 object-contain sm:size-56"
                />
              </div>
            ) : null}
            <p className="max-w-md text-sm leading-relaxed text-zinc-300">
              Citra query dan konfigurasi <span className="font-semibold text-white">{scenario}</span> +{" "}
              <span className="font-semibold text-blue-300">{model}</span> (Fold {fold}) siap dijalankan. Tekan{" "}
              <span className="font-semibold text-white">Jalankan Pencarian</span> untuk mengekstrak embedding dan
              menghitung peringkat cosine similarity.
            </p>
          </div>
        ) : (
          <div className="flex flex-1 flex-col gap-4 p-4 sm:p-5">
            {/* Consensus & Classifier Summary Banner */}
            <div className="glass-tile grid grid-cols-1 gap-4 rounded-2xl p-4 xl:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)]">
              <div className="flex items-start gap-4">
                <img
                  src={searchResult.query_info.preview_url}
                  alt={`Query ${searchResult.query_info.filename}`}
                  width={112}
                  height={112}
                  className="size-20 shrink-0 rounded-xl border border-white/10 bg-[#09090b] object-contain sm:size-24"
                />
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full border border-blue-500/35 bg-blue-500/15 px-3 py-0.5 text-xs font-semibold text-blue-300">
                      Prediksi: {searchResult.classification.predicted_class}
                    </span>
                    <span className="text-sm font-semibold text-white tabular-nums">
                      <AdaptiveGlassCounter
                        value={searchResult.classification.confidence * 100}
                        format={{ minimumFractionDigits: 1, maximumFractionDigits: 1 }}
                        suffix="%"
                      />
                    </span>
                    {searchResult.query_info.class_name && (
                      <span className="text-xs text-zinc-400">
                        Ground Truth:{" "}
                        <strong className="font-medium text-zinc-200">{searchResult.query_info.class_name}</strong>
                      </span>
                    )}
                  </div>

                  {/* Probabilities */}
                  <div className="mt-3 grid grid-cols-1 gap-1.5 sm:grid-cols-3">
                    {searchResult.classification.probabilities.map((p) => (
                      <div key={p.label} className="flex flex-col gap-1">
                        <div className="flex items-center justify-between text-[11.5px]">
                          <span className="text-zinc-300">{p.class_name}</span>
                          <span className="font-medium text-zinc-100 tabular-nums">
                            {(p.probability * 100).toFixed(1)}%
                          </span>
                        </div>
                        <div className="h-1.5 w-full overflow-hidden rounded-full bg-white/[0.08]">
                          <div
                            className="h-full rounded-full bg-blue-500 transition-all duration-300"
                            style={{ width: `${Math.max(2, p.probability * 100)}%` }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>

              {/* Consensus & Precision@K */}
              <div className="grid grid-cols-2 gap-3 border-t border-white/[0.08] pt-3 xl:border-t-0 xl:border-l xl:pt-0 xl:pl-4">
                <div className="rounded-xl bg-[#111113] p-3">
                  <span className="block text-[11.5px] text-zinc-400">Konsensus Top-{searchResult.top_k}</span>
                  <span className="mt-1 block text-base font-semibold text-white">
                    {displayedConsensus?.top_class}
                  </span>
                  <span className="mt-0.5 block text-xs text-blue-400 tabular-nums">
                    {displayedConsensus?.count}/{displayedConsensus?.total} kandidat sepakat
                  </span>
                </div>

                <div className="rounded-xl bg-[#111113] p-3">
                  <span className="block text-[11.5px] text-zinc-400">Precision@{searchResult.top_k}</span>
                  <span className="mt-1 block text-base font-semibold text-sky-300 tabular-nums">
                    {displayedConsensus?.precision_at_k !== null && displayedConsensus?.precision_at_k !== undefined
                      ? `${(displayedConsensus.precision_at_k * 100).toFixed(1)}%`
                      : "Upload Bebas"}
                  </span>
                  {rerankResult && rerankResult.precision_delta !== null ? (
                    <span
                      className={`mt-0.5 block text-xs font-medium tabular-nums ${
                        rerankResult.precision_delta >= 0 ? "text-emerald-400" : "text-rose-400"
                      }`}
                    >
                      RF {rerankResult.precision_delta >= 0 ? "+" : ""}
                      {(rerankResult.precision_delta * 100).toFixed(1)} poin
                    </span>
                  ) : (
                    <span className="mt-0.5 block text-xs text-zinc-400 tabular-nums">
                      Dim {searchResult.embed_dim}
                    </span>
                  )}
                </div>
              </div>
            </div>

            {/* Interactive Rocchio Relevance Feedback Toolbar */}
            <div className="glass-tile flex flex-col gap-3 rounded-2xl p-3.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2 text-xs">
                  <span className="font-semibold text-white">Rocchio Relevance Feedback</span>
                  <span className="rounded-full border border-emerald-500/35 bg-emerald-500/10 px-2.5 py-0.5 text-emerald-300 tabular-nums">
                    Relevan: {relevantIds.length}
                  </span>
                  <span className="rounded-full border border-rose-500/35 bg-rose-500/10 px-2.5 py-0.5 text-rose-300 tabular-nums">
                    Tidak Relevan: {nonRelevantIds.length}
                  </span>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <AdaptiveGlassButton
                    material="clear"
                    size="sm"
                    tint={0.2}
                    onClick={() => setShowRfParams((prev) => !prev)}
                  >
                    {showRfParams ? "Tutup Parameter RF" : "Parameter RF"}
                  </AdaptiveGlassButton>

                  <AdaptiveGlassButton material="clear" size="sm" tint={0.2} onClick={handleResetFeedback}>
                    Reset
                  </AdaptiveGlassButton>

                  <button
                    type="button"
                    disabled={isReranking || (relevantIds.length === 0 && nonRelevantIds.length === 0)}
                    onClick={handleRerank}
                    className="inline-flex h-8 cursor-pointer items-center justify-center rounded-full bg-[#2563eb] px-4 text-xs font-semibold text-white transition-colors hover:bg-[#1d4ed8] disabled:cursor-not-allowed disabled:opacity-45"
                  >
                    {isReranking ? "Memproses RF..." : "Re-rank (Rocchio RF)"}
                  </button>
                </div>
              </div>

              {showRfParams && (
                <div className="grid grid-cols-1 gap-4 border-t border-white/[0.08] pt-3 sm:grid-cols-3">
                  <AdaptiveRangeSlider
                    label="Bobot Query (α)"
                    value={alpha}
                    onChange={setAlpha}
                    min={0}
                    max={2}
                    step={0.05}
                    size="sm"
                  />
                  <AdaptiveRangeSlider
                    label="Bobot Relevan (β)"
                    value={beta}
                    onChange={setBeta}
                    min={0}
                    max={2}
                    step={0.05}
                    size="sm"
                  />
                  <AdaptiveRangeSlider
                    label="Bobot Negatif (γ)"
                    value={gamma}
                    onChange={setGamma}
                    min={0}
                    max={1}
                    step={0.05}
                    size="sm"
                  />
                </div>
              )}
            </div>

            {/* Top-K Grid */}
            <div className="grid min-w-0 grid-cols-2 gap-3 sm:grid-cols-3 xl:grid-cols-4 2xl:grid-cols-5">
              {displayedItems.map((item) => (
                <RetrievalResultCard
                  key={item.gallery_idx}
                  item={item}
                  isRelevant={relevantSet.has(item.gallery_idx)}
                  isNonRelevant={nonRelevantSet.has(item.gallery_idx)}
                  onToggleRelevant={toggleRelevant}
                  onToggleNonRelevant={toggleNonRelevant}
                  onInspect={(it) => setInspectedItem(it)}
                />
              ))}
            </div>
          </div>
        )}
      </section>

      {inspectedItem && (
        <Suspense fallback={null}>
          <LazyDetailDialog
            target={{ kind: "item", item: inspectedItem }}
            onClose={() => setInspectedItem(null)}
            relevantSet={relevantSet}
            nonRelevantSet={nonRelevantSet}
            onToggleRelevant={toggleRelevant}
            onToggleNonRelevant={toggleNonRelevant}
          />
        </Suspense>
      )}
    </div>
  );
}
