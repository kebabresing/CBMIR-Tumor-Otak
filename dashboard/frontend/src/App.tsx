import { Suspense, lazy, useCallback, useEffect, useState } from "react";
import type { AnalyticsResponse, HealthResponse, ModelName, SampleItem, ScenarioName, TabId } from "@/types/api";
import { fetchAnalytics, fetchHealth, fetchSamples } from "@/lib/api";
import { NavigationDock } from "@/components/NavigationDock";
import { RetrievalWorkspace } from "@/components/RetrievalWorkspace";
import { WelcomeView } from "@/components/WelcomeView";
import type { DetailModalTarget } from "@/components/DetailDialog";

const LazyAnalyticsView = lazy(() =>
  import("@/components/AnalyticsView").then((m) => ({ default: m.AnalyticsView })),
);
const LazyAboutView = lazy(() =>
  import("@/components/AboutView").then((m) => ({ default: m.AboutView })),
);
const LazyDetailDialog = lazy(() =>
  import("@/components/DetailDialog").then((m) => ({ default: m.DetailDialog })),
);

const VALID_TABS: TabId[] = ["retrieval", "analytics", "about"];

function readInitialRoute(): { onWelcome: boolean; tab: TabId } {
  if (typeof window === "undefined") return { onWelcome: true, tab: "retrieval" };
  const raw = new URLSearchParams(window.location.search).get("tab");
  if (raw && VALID_TABS.includes(raw as TabId)) {
    return { onWelcome: false, tab: raw as TabId };
  }
  return { onWelcome: true, tab: "retrieval" };
}

function PanelSkeleton() {
  return (
    <div className="mx-auto w-full max-w-[1600px] px-4 sm:px-5">
      <div className="glass-surface h-[460px] animate-pulse p-6" />
    </div>
  );
}

export function App() {
  const initial = readInitialRoute();
  const [onWelcome, setOnWelcome] = useState<boolean>(initial.onWelcome);
  const [activeTab, setActiveTab] = useState<TabId>(initial.tab);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [analytics, setAnalytics] = useState<AnalyticsResponse | null>(null);
  const [samples, setSamples] = useState<SampleItem[]>([]);
  const [loadingSamples, setLoadingSamples] = useState<boolean>(true);

  const [scenario, setScenario] = useState<ScenarioName>("Augmentation");
  const [model, setModel] = useState<ModelName>("ResNet50");
  const [fold, setFold] = useState<number>(1);
  const [topK, setTopK] = useState<number>(10);

  const [modalTarget, setModalTarget] = useState<DetailModalTarget>(null);
  // Shared callback hooks kept light for DetailDialog
  const [emptySet] = useState<Set<number>>(() => new Set());

  // Sync URL query on browser back/forward
  useEffect(() => {
    const onPop = () => {
      const next = readInitialRoute();
      setOnWelcome(next.onWelcome);
      setActiveTab(next.tab);
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  // Load health & analytics on mount
  useEffect(() => {
    const ctrl = new AbortController();
    Promise.all([fetchHealth(ctrl.signal), fetchAnalytics(ctrl.signal)])
      .then(([h, a]) => {
        setHealth(h);
        setAnalytics(a);
      })
      .catch((err) => {
        if ((err as Error).name !== "AbortError") {
          console.error("Gagal memuat status awal:", err);
        }
      });
    return () => ctrl.abort();
  }, []);

  // Load 6 test samples whenever fold changes
  useEffect(() => {
    const ctrl = new AbortController();
    setLoadingSamples(true);
    fetchSamples(fold, ctrl.signal)
      .then((res) => {
        setSamples(res.samples);
        setLoadingSamples(false);
      })
      .catch((err) => {
        if ((err as Error).name !== "AbortError") {
          setLoadingSamples(false);
        }
      });
    return () => ctrl.abort();
  }, [fold]);

  const navigateToTab = useCallback((tab: TabId) => {
    setActiveTab(tab);
    setOnWelcome(false);
    const url = new URL(window.location.href);
    url.searchParams.set("tab", tab);
    window.history.pushState(null, "", url.toString());
  }, []);

  const navigateHome = useCallback(() => {
    setOnWelcome(true);
    const url = new URL(window.location.href);
    url.searchParams.delete("tab");
    window.history.pushState(null, "", url.toString());
  }, []);

  const handleVerifyReady = useCallback(async () => {
    const h = await fetchHealth();
    setHealth(h);
    if (!h.ready) {
      throw new Error("Backend belum siap.");
    }
  }, []);

  if (onWelcome) {
    return (
      <WelcomeView
        health={health}
        analytics={analytics}
        onEnterWorkspace={navigateToTab}
        onVerifyReady={handleVerifyReady}
      />
    );
  }

  return (
    <div className="desktop-app-shell flex min-h-dvh w-full flex-col gap-3.5 bg-[#09090b]">
      <NavigationDock
        activeTab={activeTab}
        onTabChange={navigateToTab}
        onGoHome={navigateHome}
        health={health}
      />

      <main className="min-h-0 flex-1">
        {activeTab === "retrieval" && (
          <RetrievalWorkspace
            samples={samples}
            loadingSamples={loadingSamples}
            scenario={scenario}
            onScenarioChange={setScenario}
            model={model}
            onModelChange={setModel}
            fold={fold}
            onFoldChange={setFold}
            topK={topK}
            onTopKChange={setTopK}
          />
        )}

        {activeTab === "analytics" && (
          <Suspense fallback={<PanelSkeleton />}>
            <LazyAnalyticsView analytics={analytics} onInspectChart={setModalTarget} />
          </Suspense>
        )}

        {activeTab === "about" && (
          <Suspense fallback={<PanelSkeleton />}>
            <LazyAboutView health={health} analytics={analytics} />
          </Suspense>
        )}
      </main>

      {modalTarget && (
        <Suspense fallback={null}>
          <LazyDetailDialog
            target={modalTarget}
            onClose={() => setModalTarget(null)}
            relevantSet={emptySet}
            nonRelevantSet={emptySet}
            onToggleRelevant={() => {}}
            onToggleNonRelevant={() => {}}
          />
        </Suspense>
      )}
    </div>
  );
}

export default App;
