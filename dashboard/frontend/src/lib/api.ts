import type {
  AnalyticsResponse,
  HealthResponse,
  ModelName,
  RerankResponse,
  SampleItem,
  ScenarioName,
  SearchResponse,
} from "@/types/api";
import {
  staticFetchAnalytics,
  staticFetchHealth,
  staticFetchSamples,
  staticRerankRocchio,
  staticSearchBySample,
} from "@/lib/staticEngine";

export const IS_STATIC_MODE = import.meta.env.VITE_STATIC_MODE === "true";

async function parseJsonOrThrow<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let message = `Permintaan gagal (${res.status})`;
    try {
      const payload = (await res.json()) as { detail?: string };
      if (payload?.detail) message = payload.detail;
    } catch {
      // ignore non-json error body
    }
    throw new Error(message);
  }
  return res.json() as Promise<T>;
}

export async function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  if (IS_STATIC_MODE) return staticFetchHealth(signal);
  const res = await fetch("/api/health", { signal });
  return parseJsonOrThrow<HealthResponse>(res);
}

export async function fetchAnalytics(signal?: AbortSignal): Promise<AnalyticsResponse> {
  if (IS_STATIC_MODE) return staticFetchAnalytics(signal);
  const res = await fetch("/api/analytics", { signal });
  return parseJsonOrThrow<AnalyticsResponse>(res);
}

export async function fetchSamples(fold: number, signal?: AbortSignal): Promise<{ fold: number; samples: SampleItem[] }> {
  if (IS_STATIC_MODE) return staticFetchSamples(fold, signal);
  const res = await fetch(`/api/samples?fold=${encodeURIComponent(fold)}`, { signal });
  return parseJsonOrThrow<{ fold: number; samples: SampleItem[] }>(res);
}

export async function searchBySample(
  params: {
    sample_idx: number;
    scenario: ScenarioName;
    model: ModelName;
    fold: number;
    top_k: number;
  },
  signal?: AbortSignal,
): Promise<SearchResponse> {
  if (IS_STATIC_MODE) return staticSearchBySample(params, signal);
  const res = await fetch("/api/search/sample", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
    signal,
  });
  return parseJsonOrThrow<SearchResponse>(res);
}

export async function searchByUpload(
  params: {
    file: File;
    scenario: ScenarioName;
    model: ModelName;
    fold: number;
    top_k: number;
  },
  signal?: AbortSignal,
): Promise<SearchResponse> {
  if (IS_STATIC_MODE) {
    throw new Error("Mode Hugging Face Static Demo menggunakan 30 sampel uji terindeks. Jalankan versi FastAPI lokal untuk upload gambar bebas.");
  }
  const form = new FormData();
  form.append("file", params.file);
  form.append("scenario", params.scenario);
  form.append("model", params.model);
  form.append("fold", String(params.fold));
  form.append("top_k", String(params.top_k));
  const res = await fetch("/api/search/upload", {
    method: "POST",
    body: form,
    signal,
  });
  return parseJsonOrThrow<SearchResponse>(res);
}

export async function rerankRocchio(
  params: {
    query_id: string;
    relevant_ids: number[];
    non_relevant_ids: number[];
    alpha: number;
    beta: number;
    gamma: number;
    top_k: number;
  },
  signal?: AbortSignal,
): Promise<RerankResponse> {
  if (IS_STATIC_MODE) return staticRerankRocchio(params);
  const res = await fetch("/api/rerank", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
    signal,
  });
  return parseJsonOrThrow<RerankResponse>(res);
}
