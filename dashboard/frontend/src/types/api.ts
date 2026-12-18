export type ScenarioName = "Original" | "Augmentation" | "Preprocess+Aug";
export type ModelName = "ResNet50" | "EfficientNet-B0" | "DenseNet121";
export type TabId = "retrieval" | "analytics" | "about";

export interface HealthResponse {
  status: string;
  ready: boolean;
  device: string;
  device_name: string;
  model_count: number;
  dataset_slices: number;
  dataset_patients: number;
  default_config: {
    scenario: ScenarioName;
    model: ModelName;
    fold: number;
    top_k: number;
    alpha: number;
    beta: number;
    gamma: number;
  };
  prewarm_done: boolean;
  prewarm_error: string | null;
}

export interface SampleItem {
  idx: number;
  filename: string;
  pid: string;
  label: number;
  class_name: string;
  tumor_area_pct: number;
  fold: number;
  thumbnail_url: string;
  full_url: string;
}

export interface ClassProbability {
  label: number;
  class_name: string;
  probability: number;
}

export interface RetrievalItem {
  rank: number;
  gallery_idx: number;
  filename: string;
  similarity: number;
  label: number;
  class_name: string;
  pid: string;
  tumor_area_pct: number;
  thumbnail_url: string;
  full_url: string;
  is_match: boolean | null;
  previous_rank: number | null;
  rank_delta: number | null;
  similarity_delta: number | null;
}

export interface ConsensusSummary {
  top_class: string;
  count: number;
  total: number;
  class_counts: Record<string, number>;
  precision_at_k: number | null;
}

export interface SearchResponse {
  query_id: string;
  latency_ms: number;
  scenario: ScenarioName;
  model: ModelName;
  embed_dim: number;
  fold: number;
  top_k: number;
  gallery_size: number;
  query_info: {
    source: "sample" | "upload";
    idx: number | null;
    filename: string;
    pid: string | null;
    label: number | null;
    class_name: string | null;
    tumor_area_pct: number | null;
    preview_url: string;
    is_test_split: boolean | null;
  };
  classification: {
    predicted_class: string;
    confidence: number;
    probabilities: ClassProbability[];
  };
  consensus: ConsensusSummary;
  results: RetrievalItem[];
}

export interface RerankResponse {
  query_id: string;
  latency_ms: number;
  rf_params: {
    alpha: number;
    beta: number;
    gamma: number;
  };
  n_relevant: number;
  n_non_relevant: number;
  initial_precision_at_k: number | null;
  precision_delta: number | null;
  consensus: ConsensusSummary;
  results: RetrievalItem[];
}

export interface Table3Row {
  Scenario: string;
  Model: string;
  Embed_Dim: number;
  "P@5": string;
  "P@10": string;
  "P@20": string;
  "R@10": string;
  "F1@10": string;
  mAP: string;
  "mAP+RF": string;
  Time_ms: number;
}

export interface Table4Row {
  Kelas: string;
  "P@10 (%)": string;
  "R@10 (%)": string;
  "F1@10 (%)": string;
  "AP (%)": string;
}

export interface Table5Row {
  Metode: string;
  "mAP (%)": number;
  "P@10 (%)": string;
}

export interface FoldRow {
  fold: number;
  n_query: number;
  n_gallery: number;
  epochs: number;
  mAP: number;
  "P@10": number;
  mAP_RF: number;
  cls_acc: number;
  rf_params: string;
}

export interface ChartInfo {
  id: string;
  title: string;
  category: string;
  description: string;
  url: string;
  width: number;
  height: number;
}

export interface AnalyticsResponse {
  kpis: {
    best_map: number;
    best_map_str: string;
    best_map_label: string;
    best_map_rf: number;
    best_map_rf_str: string;
    best_map_rf_label: string;
    best_p10: number;
    best_p10_str: string;
    best_p10_label: string;
    cls_acc: number;
    total_slices: number;
    total_patients: number;
    total_models: number;
  };
  table3: Table3Row[];
  table4: Table4Row[];
  table5: Table5Row[];
  folds: FoldRow[];
  summary: {
    dedup: {
      n_loaded: number;
      n_shared_hash: number;
      n_removed: number;
      n_clean: number;
    };
    overall: Record<string, number>;
    topk_confusion_pct: Record<string, Record<string, number>>;
    cls_confusion: Record<string, Record<string, number>>;
    size_bin_edges_pct: number[];
    per_class: Record<
      string,
      {
        n_query: number;
        n_patients: number;
        mean_ap: number;
        mean_ap_rf: number;
        mean_p10: number;
        mean_p10_rf: number;
        median_ap: number;
        pct_query_p10_lt_50: number;
        pct_query_p10_eq_100: number;
        pct_patients_meanap_lt_70: number;
        median_tumor_area_pct: number;
        ap_by_size: Record<string, number>;
        cls_recall: number;
        cls_precision: number;
      }
    >;
  };
  dataset_breakdown: Array<{
    class_name: string;
    slices: number;
    patients: number;
    share_pct: number;
  }>;
  charts: ChartInfo[];
}
