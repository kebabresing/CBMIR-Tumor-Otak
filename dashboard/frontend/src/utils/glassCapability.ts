let cachedSupport: boolean | null = null;

/**
 * Probes hardware and accessibility capabilities before mounting WebGL2 Liquid Glass.
 * Returns false on low-core devices, headless software renderers, or reduced motion/transparency preferences.
 */
export function supportsLiquidGlass(): boolean {
  if (cachedSupport !== null) return cachedSupport;
  if (typeof window === "undefined" || typeof document === "undefined") {
    cachedSupport = false;
    return false;
  }

  try {
    const reducedMotion = window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches ?? false;
    const reducedTransparency = window.matchMedia?.("(prefers-reduced-transparency: reduce)")?.matches ?? false;
    const lowCores = typeof navigator.hardwareConcurrency === "number" && navigator.hardwareConcurrency <= 2;

    if (reducedMotion || reducedTransparency || lowCores) {
      cachedSupport = false;
      return false;
    }

    const canvas = document.createElement("canvas");
    const gl = canvas.getContext("webgl2", {
      failIfMajorPerformanceCaveat: true,
      alpha: true,
      antialias: false,
    });

    if (!gl) {
      cachedSupport = false;
      return false;
    }

    const loseExt = gl.getExtension("WEBGL_lose_context");
    loseExt?.loseContext();

    cachedSupport = true;
    return true;
  } catch {
    cachedSupport = false;
    return false;
  }
}
