import type {
  AnalyticsResponse,
  ClassProbability,
  HealthResponse,
  ModelName,
  RerankResponse,
  RetrievalItem,
  SampleItem,
  ScenarioName,
  SearchResponse,
} from "@/types/api";

const SCENARIO_SLUG: Record<ScenarioName, string> = {
  Original: "Skenario1_Original",
  Augmentation: "Skenario2_Augmentation",
  "Preprocess+Aug": "Skenario3_PreprocessAug",
};

interface ComboCandidateMeta {
  vec_idx: number;
  scale: number;
  gallery_idx: number;
  filename: string;
  label: number;
  class_name: string;
  pid: string;
  tumor_area_pct: number;
}

interface ComboQueryMeta {
  vec_idx: number;
  scale: number;
  predicted_class: string;
  confidence: number;
  probabilities: ClassProbability[];
}

interface ComboMeta {
  scenario: ScenarioName;
  model: ModelName;
  fold: number;
  embed_dim: number;
  gallery_size: number;
  bin_file: string;
  queries: Record<string, ComboQueryMeta>;
  candidates: ComboCandidateMeta[];
}

interface LoadedCombo {
  meta: ComboMeta;
  vectors: Float32Array; // [n_vecs * embed_dim], dequantized L2-normalized rows
  posByGalleryIdx: Map<number, number>;
}

interface StaticQuerySession {
  comboKey: string;
  qVec: Float32Array;
  queryLabel: number | null;
  initialRanks: Map<number, number>;
  initialSims: Map<number, number>;
  initialPrecisionAtK: number | null;
}

const BASE = import.meta.env.BASE_URL || "./";
let samplesCache: Record<string, SampleItem[]> | null = null;
let analyticsCache: AnalyticsResponse | null = null;
let healthCache: HealthResponse | null = null;
const comboCache = new Map<string, LoadedCombo>();
const sessionCache = new Map<string, StaticQuerySession>();

function normalizeAssetUrl(u: string): string {
  if (u.startsWith("./") || u.startsWith("http") || u.startsWith("data:")) return u;
  return `${BASE}${u.replace(/^\//, "")}`;
}

async function fetchJson<T>(relPath: string, signal?: AbortSignal): Promise<T> {
  const res = await fetch(normalizeAssetUrl(relPath), { signal });
  if (!res.ok) throw new Error(`Gagal memuat data statis (${res.status}): ${relPath}`);
  return res.json() as Promise<T>;
}

export async function staticFetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  if (healthCache) return healthCache;
  healthCache = await fetchJson<HealthResponse>("./static-data/meta.json", signal);
  return healthCache;
}

export async function staticFetchAnalytics(signal?: AbortSignal): Promise<AnalyticsResponse> {
  if (analyticsCache) return analyticsCache;
  analyticsCache = await fetchJson<AnalyticsResponse>("./static-data/analytics.json", signal);
  return analyticsCache;
}

export async function staticFetchSamples(
  fold: number,
  signal?: AbortSignal,
): Promise<{ fold: number; samples: SampleItem[] }> {
  if (!samplesCache) {
    samplesCache = await fetchJson<Record<string, SampleItem[]>>("./static-data/samples.json", signal);
  }
  const samples = samplesCache[String(fold)] ?? [];
  return { fold, samples };
}

async function loadCombo(
  scenario: ScenarioName,
  model: ModelName,
  fold: number,
  signal?: AbortSignal,
): Promise<{ key: string; combo: LoadedCombo }> {
  const slug = SCENARIO_SLUG[scenario];
  const key = `${slug}_${model}_fold${fold}`;
  const existing = comboCache.get(key);
  if (existing) return { key, combo: existing };

  const meta = await fetchJson<ComboMeta>(`./static-data/combos/${key}.json`, signal);
  const binRes = await fetch(normalizeAssetUrl(meta.bin_file), { signal });
  if (!binRes.ok) throw new Error(`Gagal memuat embedding (${binRes.status}): ${meta.bin_file}`);
  const rawInt8 = new Int8Array(await binRes.arrayBuffer());

  const dim = meta.embed_dim;
  const totalVecs = Object.keys(meta.queries).length + meta.candidates.length;
  const vectors = new Float32Array(totalVecs * dim);

  const fillRow = (vecIdx: number, scale: number) => {
    const start = vecIdx * dim;
    let normSq = 0;
    for (let d = 0; d < dim; d++) {
      const val = rawInt8[start + d] * scale;
      vectors[start + d] = val;
      normSq += val * val;
    }
    const invNorm = normSq > 1e-12 ? 1 / Math.sqrt(normSq) : 1;
    for (let d = 0; d < dim; d++) {
      vectors[start + d] *= invNorm;
    }
  };

  for (const qm of Object.values(meta.queries)) {
    fillRow(qm.vec_idx, qm.scale);
  }
  const posByGalleryIdx = new Map<number, number>();
  meta.candidates.forEach((c, idx) => {
    fillRow(c.vec_idx, c.scale);
    posByGalleryIdx.set(c.gallery_idx, idx);
  });

  const combo: LoadedCombo = { meta, vectors, posByGalleryIdx };
  comboCache.set(key, combo);
  return { key, combo };
}

function dotRow(vectors: Float32Array, vecIdx: number, qVec: Float32Array, dim: number): number {
  const offset = vecIdx * dim;
  let sum = 0;
  for (let d = 0; d < dim; d++) {
    sum += vectors[offset + d] * qVec[d];
  }
  return sum;
}

function rankPool(
  qVec: Float32Array,
  combo: LoadedCombo,
  topK: number,
  queryLabel: number | null,
  prevRanks?: Map<number, number>,
  prevSims?: Map<number, number>,
): {
  results: RetrievalItem[];
  consensus: SearchResponse["consensus"];
  allRanks: Map<number, number>;
  allSims: Map<number, number>;
} {
  const { meta, vectors } = combo;
  const dim = meta.embed_dim;

  const scored = meta.candidates.map((cand) => ({
    cand,
    sim: dotRow(vectors, cand.vec_idx, qVec, dim),
  }));
  scored.sort((a, b) => b.sim - a.sim);

  const allRanks = new Map<number, number>();
  const allSims = new Map<number, number>();
  scored.forEach((entry, i) => {
    allRanks.set(entry.cand.gallery_idx, i + 1);
    allSims.set(entry.cand.gallery_idx, entry.sim);
  });

  const sliced = scored.slice(0, Math.max(1, Math.min(topK, scored.length)));
  const classCounts: Record<string, number> = { Meningioma: 0, Glioma: 0, Pituitary: 0 };
  let matches = 0;

  const results: RetrievalItem[] = sliced.map(({ cand, sim }, idx) => {
    const rank = idx + 1;
    classCounts[cand.class_name] = (classCounts[cand.class_name] ?? 0) + 1;
    const isMatch = queryLabel !== null ? cand.label === queryLabel : null;
    if (isMatch) matches += 1;

    const prevRank = prevRanks?.get(cand.gallery_idx) ?? null;
    const prevSim = prevSims?.get(cand.gallery_idx) ?? null;
    const rankDelta = prevRank !== null ? prevRank - rank : null;
    const simDelta = prevSim !== null ? Number((sim - prevSim).toFixed(4)) : null;

    return {
      rank,
      gallery_idx: cand.gallery_idx,
      filename: cand.filename,
      similarity: Number(sim.toFixed(4)),
      label: cand.label,
      class_name: cand.class_name,
      pid: cand.pid,
      tumor_area_pct: cand.tumor_area_pct,
      thumbnail_url: `${BASE}static-data/thumbs/${cand.gallery_idx}.webp`,
      full_url: `${BASE}static-data/thumbs/${cand.gallery_idx}.webp`,
      is_match: isMatch,
      previous_rank: prevRank,
      rank_delta: rankDelta,
      similarity_delta: simDelta,
    };
  });

  const topClass = Object.entries(classCounts).sort((a, b) => b[1] - a[1])[0]?.[0] ?? "Meningioma";
  const precisionAtK =
    queryLabel !== null && results.length > 0 ? Number((matches / results.length).toFixed(4)) : null;

  return {
    results,
    consensus: {
      top_class: topClass,
      count: classCounts[topClass] ?? 0,
      total: results.length,
      class_counts: classCounts,
      precision_at_k: precisionAtK,
    },
    allRanks,
    allSims,
  };
}

export async function staticSearchBySample(
  params: {
    sample_idx: number;
    scenario: ScenarioName;
    model: ModelName;
    fold: number;
    top_k: number;
  },
  signal?: AbortSignal,
): Promise<SearchResponse> {
  const t0 = performance.now();
  const [{ samples }, { key, combo }] = await Promise.all([
    staticFetchSamples(params.fold, signal),
    loadCombo(params.scenario, params.model, params.fold, signal),
  ]);

  const sample = samples.find((s) => s.idx === params.sample_idx);
  const qMeta = combo.meta.queries[String(params.sample_idx)];
  if (!sample || !qMeta) {
    throw new Error(`Sampel ${params.sample_idx} tidak tersedia pada Fold ${params.fold}.`);
  }

  const dim = combo.meta.embed_dim;
  const qVec = combo.vectors.slice(qMeta.vec_idx * dim, (qMeta.vec_idx + 1) * dim);
  const { results, consensus, allRanks, allSims } = rankPool(qVec, combo, params.top_k, sample.label);

  const queryId = `static_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
  sessionCache.set(queryId, {
    comboKey: key,
    qVec,
    queryLabel: sample.label,
    initialRanks: allRanks,
    initialSims: allSims,
    initialPrecisionAtK: consensus.precision_at_k,
  });

  return {
    query_id: queryId,
    latency_ms: Number((performance.now() - t0).toFixed(2)),
    scenario: params.scenario,
    model: params.model,
    embed_dim: dim,
    fold: params.fold,
    top_k: params.top_k,
    gallery_size: combo.meta.gallery_size,
    query_info: {
      source: "sample",
      idx: sample.idx,
      filename: sample.filename,
      pid: sample.pid,
      label: sample.label,
      class_name: sample.class_name,
      tumor_area_pct: sample.tumor_area_pct,
      preview_url: `${BASE}static-data/thumbs/${sample.idx}.webp`,
      is_test_split: true,
    },
    classification: {
      predicted_class: qMeta.predicted_class,
      confidence: qMeta.confidence,
      probabilities: qMeta.probabilities,
    },
    consensus,
    results,
  };
}

export async function staticRerankRocchio(params: {
  query_id: string;
  relevant_ids: number[];
  non_relevant_ids: number[];
  alpha: number;
  beta: number;
  gamma: number;
  top_k: number;
}): Promise<RerankResponse> {
  const t0 = performance.now();
  const sess = sessionCache.get(params.query_id);
  const combo = sess ? comboCache.get(sess.comboKey) : undefined;
  if (!sess || !combo) {
    throw new Error("Sesi query tidak ditemukan. Jalankan pencarian ulang.");
  }

  const { meta, vectors, posByGalleryIdx } = combo;
  const dim = meta.embed_dim;
  const qNew = new Float32Array(dim);
  for (let d = 0; d < dim; d++) {
    qNew[d] = params.alpha * sess.qVec[d];
  }

  const relPos = params.relevant_ids
    .map((id) => posByGalleryIdx.get(id))
    .filter((p): p is number => p !== undefined);
  if (relPos.length > 0) {
    const scale = params.beta / relPos.length;
    for (const p of relPos) {
      const start = meta.candidates[p].vec_idx * dim;
      for (let d = 0; d < dim; d++) {
        qNew[d] += scale * vectors[start + d];
      }
    }
  }

  const nonRelPos = params.non_relevant_ids
    .map((id) => posByGalleryIdx.get(id))
    .filter((p): p is number => p !== undefined);
  if (nonRelPos.length > 0) {
    const scale = params.gamma / nonRelPos.length;
    for (const p of nonRelPos) {
      const start = meta.candidates[p].vec_idx * dim;
      for (let d = 0; d < dim; d++) {
        qNew[d] -= scale * vectors[start + d];
      }
    }
  }

  let normSq = 0;
  for (let d = 0; d < dim; d++) normSq += qNew[d] * qNew[d];
  const invNorm = normSq > 1e-12 ? 1 / Math.sqrt(normSq) : 1;
  for (let d = 0; d < dim; d++) qNew[d] *= invNorm;

  const { results, consensus } = rankPool(
    qNew,
    combo,
    params.top_k,
    sess.queryLabel,
    sess.initialRanks,
    sess.initialSims,
  );

  const initP = sess.initialPrecisionAtK;
  const newP = consensus.precision_at_k;
  const pDelta = initP !== null && newP !== null ? Number((newP - initP).toFixed(4)) : null;

  return {
    query_id: params.query_id,
    latency_ms: Number((performance.now() - t0).toFixed(2)),
    rf_params: { alpha: params.alpha, beta: params.beta, gamma: params.gamma },
    n_relevant: relPos.length,
    n_non_relevant: nonRelPos.length,
    initial_precision_at_k: initP,
    precision_delta: pDelta,
    consensus,
    results,
  };
}
