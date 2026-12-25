import type { AnalyticsResponse, HealthResponse } from "@/types/api";
import { AdaptiveGlassButton } from "@/components/AdaptiveGlass";

interface AboutViewProps {
  health: HealthResponse | null;
  analytics: AnalyticsResponse | null;
}

export function AboutView({ health, analytics }: AboutViewProps) {
  return (
    <div className="desktop-scroll-pane no-scrollbar mx-auto flex h-full min-h-0 w-full max-w-[1600px] flex-col gap-4 px-3 pb-24 sm:px-5 md:pb-6">
      {/* Header Bento */}
      <section className="glass-surface p-5 sm:p-6">
        <span className="inline-block rounded-full border border-blue-500/30 bg-blue-500/10 px-3 py-1 text-xs font-medium text-blue-300">
          Final Project · Mata Kuliah Temu Kembali Citra
        </span>
        <h1 className="mt-3 text-2xl font-bold tracking-tight text-white sm:text-3xl">
          NeuroRetrieve — Content-Based Medical Image Retrieval (CBMIR) Tumor Otak CE-MRI
        </h1>
        <p className="mt-2 max-w-3xl text-sm leading-relaxed text-zinc-300">
          Sistem temu kembali citra medis berbasis konten untuk mengidentifikasi kemiripan citra T1-weighted
          Contrast-Enhanced MRI (CE-MRI) pada tiga kelas tumor otak (Meningioma, Glioma, Pituitary) menggunakan
          representasi fitur CNN pretrained, cosine similarity, dan Rocchio Relevance Feedback.
        </p>

        <div className="mt-5 flex flex-wrap items-center gap-3">
          <AdaptiveGlassButton asChild material="clear" size="md" tint={0.2}>
            <a
              href="https://doi.org/10.24433/CO.9065907.v1"
              target="_blank"
              rel="noopener noreferrer"
            >
              Code Ocean (DOI: 10.24433/CO.9065907.v1)
            </a>
          </AdaptiveGlassButton>

          <AdaptiveGlassButton asChild material="clear" size="md" tint={0.2}>
            <a
              href="https://doi.org/10.6084/m9.figshare.1512427.v5"
              target="_blank"
              rel="noopener noreferrer"
            >
              Dataset Figshare CE-MRI (DOI)
            </a>
          </AdaptiveGlassButton>
        </div>
      </section>

      {/* Grid: Authors & Pipeline */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <section className="glass-surface p-5 lg:col-span-5">
          <h2 className="text-[16px] font-semibold text-white">Tim Pengembang &amp; Dosen Pembimbing</h2>
          <dl className="mt-4 flex flex-col gap-3 text-sm">
            <div className="glass-tile rounded-xl p-3.5">
              <dt className="text-xs text-zinc-400">Penulis 1</dt>
              <dd className="mt-0.5 font-semibold text-white">Akhmad Zamri Ardani</dd>
              <dd className="text-xs text-blue-300 tabular-nums">NIM 202310370311406</dd>
            </div>
            <div className="glass-tile rounded-xl p-3.5">
              <dt className="text-xs text-zinc-400">Penulis 2</dt>
              <dd className="mt-0.5 font-semibold text-white">Muchammad Rifqi Dzaki Arrafi</dd>
              <dd className="text-xs text-blue-300 tabular-nums">NIM 202310370311441</dd>
            </div>
            <div className="glass-tile rounded-xl p-3.5">
              <dt className="text-xs text-zinc-400">Dosen Pengampu / Pembimbing</dt>
              <dd className="mt-0.5 font-semibold text-white">
                Dr. Ir. Agus Eko Minarno, S.Kom., M.Kom., IPM.
              </dd>
              <dd className="text-xs text-zinc-400">Program Studi Informatika · Universitas Muhammadiyah Malang</dd>
            </div>
          </dl>
        </section>

        <section className="glass-surface p-5 lg:col-span-7">
          <h2 className="text-[16px] font-semibold text-white">Arsitektur &amp; Protokol Evaluasi</h2>
          <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div className="glass-tile rounded-xl p-3.5">
              <h3 className="text-xs font-semibold text-blue-300">3 Arsitektur CNN Pretrained</h3>
              <p className="mt-1.5 text-xs leading-relaxed text-zinc-300">
                ResNet50 (2048-D), EfficientNet-B0 (1280-D), dan DenseNet121 (1024-D) dilatih menggunakan 5-fold
                patient-level GroupKFold tanpa kebocoran pasien antara galeri dan query uji.
              </p>
            </div>

            <div className="glass-tile rounded-xl p-3.5">
              <h3 className="text-xs font-semibold text-blue-300">3 Skenario Eksperimen</h3>
              <p className="mt-1.5 text-xs leading-relaxed text-zinc-300">
                Skenario 1 (Original), Skenario 2 (Augmentation), dan Skenario 3 (Percentile Clipping + Otsu ROI Crop +
                CLAHE + Augmentation). Total 45 model checkpoint (.pth) siap inferensi lokal.
              </p>
            </div>

            <div className="glass-tile rounded-xl p-3.5">
              <h3 className="text-xs font-semibold text-blue-300">Cosine Similarity &amp; Rocchio RF</h3>
              <p className="mt-1.5 text-xs leading-relaxed text-zinc-300">
                Vektor fitur L2-normalized dibandingkan dengan dot-product cosine similarity, lalu diperbarui secara
                interaktif dengan rumus Rocchio: q′ = α·q₀ + β·μ(R⁺) − γ·μ(R⁻).
              </p>
            </div>

            <div className="glass-tile rounded-xl p-3.5">
              <h3 className="text-xs font-semibold text-blue-300">Runtime Sistem Aktif</h3>
              <p className="mt-1.5 text-xs leading-relaxed text-zinc-300 tabular-nums">
                Perangkat: {health?.device_name ?? "Memuat"} · {health?.model_count ?? 45} model `.pth` read-only ·{" "}
                {analytics?.kpis.total_slices.toLocaleString("id-ID") ?? "3.064"} slice MRI Figshare (CC BY 4.0).
              </p>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}
