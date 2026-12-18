import type { ChartInfo, RetrievalItem } from "@/types/api";
import { AdaptiveGlassButton, AdaptiveGlassDialog } from "@/components/AdaptiveGlass";

export type DetailModalTarget =
  | { kind: "item"; item: RetrievalItem }
  | { kind: "chart"; chart: ChartInfo }
  | null;

interface DetailDialogProps {
  target: DetailModalTarget;
  onClose: () => void;
  relevantSet: Set<number>;
  nonRelevantSet: Set<number>;
  onToggleRelevant: (galleryIdx: number) => void;
  onToggleNonRelevant: (galleryIdx: number) => void;
}

export function DetailDialog({
  target,
  onClose,
  relevantSet,
  nonRelevantSet,
  onToggleRelevant,
  onToggleNonRelevant,
}: DetailDialogProps) {
  if (!target) {
    return (
      <AdaptiveGlassDialog open={false} onOpenChange={() => {}} title="">
        <div />
      </AdaptiveGlassDialog>
    );
  }

  if (target.kind === "chart") {
    const { chart } = target;
    return (
      <AdaptiveGlassDialog
        open
        onOpenChange={(open) => {
          if (!open) onClose();
        }}
        title={chart.title}
        description={chart.description}
        maxWidthClass="w-[min(64rem,calc(100%-2rem))]"
      >
        <div className="mt-4 overflow-hidden rounded-2xl border border-white/10 bg-[#09090b] p-3">
          <img
            src={chart.url}
            alt={chart.title}
            width={chart.width}
            height={chart.height}
            className="mx-auto max-h-[70dvh] w-auto object-contain"
          />
        </div>
        <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs text-zinc-400">
          <span>Kategori: {chart.category}</span>
          <span className="tabular-nums">
            Resolusi asli: {chart.width} × {chart.height} px
          </span>
        </div>
      </AdaptiveGlassDialog>
    );
  }

  const { item } = target;
  const isRel = relevantSet.has(item.gallery_idx);
  const isNonRel = nonRelevantSet.has(item.gallery_idx);

  return (
    <AdaptiveGlassDialog
      open
      onOpenChange={(open) => {
        if (!open) onClose();
      }}
      title={`Peringkat #${item.rank} — ${item.class_name}`}
      description={`File ${item.filename} · Pasien PID ${item.pid}`}
      maxWidthClass="w-[min(46rem,calc(100%-2rem))]"
    >
      <div className="mt-4 grid grid-cols-1 gap-5 sm:grid-cols-[260px_minmax(0,1fr)]">
        <div className="overflow-hidden rounded-2xl border border-white/10 bg-[#09090b]">
          <img
            src={item.full_url}
            alt={`Citra MRI ${item.class_name} PID ${item.pid}`}
            width={512}
            height={512}
            className="aspect-square w-full object-contain"
          />
        </div>

        <div className="flex flex-col justify-between gap-4">
          <dl className="grid grid-cols-2 gap-3 text-sm">
            <div className="glass-tile rounded-xl p-3">
              <dt className="text-xs text-zinc-400">Cosine Similarity</dt>
              <dd className="mt-1 text-lg font-semibold text-blue-400 tabular-nums">{item.similarity.toFixed(4)}</dd>
            </div>
            <div className="glass-tile rounded-xl p-3">
              <dt className="text-xs text-zinc-400">Kelas Tumor</dt>
              <dd className="mt-1 text-lg font-semibold text-white">{item.class_name}</dd>
            </div>
            <div className="glass-tile rounded-xl p-3">
              <dt className="text-xs text-zinc-400">Luas Area Tumor</dt>
              <dd className="mt-1 font-semibold text-zinc-100 tabular-nums">{item.tumor_area_pct.toFixed(2)}%</dd>
            </div>
            <div className="glass-tile rounded-xl p-3">
              <dt className="text-xs text-zinc-400">Status Ground Truth</dt>
              <dd className="mt-1 font-semibold text-zinc-100">
                {item.is_match === null ? "Upload Bebas" : item.is_match ? "Sesuai Kelas Query" : "Berbeda Kelas"}
              </dd>
            </div>
          </dl>

          {item.rank_delta !== null && (
            <div className="rounded-xl border border-blue-500/25 bg-blue-500/10 px-3.5 py-2.5 text-xs text-blue-200 tabular-nums">
              Perubahan Rocchio RF: Peringkat #{item.previous_rank} → #{item.rank} (
              {item.rank_delta > 0 ? `+${item.rank_delta}` : item.rank_delta === 0 ? "Tetap" : item.rank_delta}),
              Similarity {item.similarity_delta !== null && item.similarity_delta >= 0 ? "+" : ""}
              {item.similarity_delta?.toFixed(4)}
            </div>
          )}

          <div className="flex flex-wrap items-center gap-2">
            <AdaptiveGlassButton
              material="clear"
              size="sm"
              tint={0.2}
              onClick={() => onToggleRelevant(item.gallery_idx)}
              className={isRel ? "border-emerald-500/70! bg-emerald-500/20! text-emerald-200!" : ""}
            >
              {isRel ? "Ditandai Relevan" : "Tandai Relevan"}
            </AdaptiveGlassButton>
            <AdaptiveGlassButton
              material="clear"
              size="sm"
              tint={0.2}
              onClick={() => onToggleNonRelevant(item.gallery_idx)}
              className={isNonRel ? "border-rose-500/70! bg-rose-500/20! text-rose-200!" : ""}
            >
              {isNonRel ? "Ditandai Tidak Relevan" : "Tandai Tidak Relevan"}
            </AdaptiveGlassButton>
          </div>
        </div>
      </div>
    </AdaptiveGlassDialog>
  );
}
