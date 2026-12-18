import React, {
  Suspense,
  cloneElement,
  lazy,
  startTransition,
  useEffect,
  useRef,
  useState,
  type ButtonHTMLAttributes,
  type ReactElement,
  type ReactNode,
} from "react";
import type { GlassActionSweep } from "@/components/liquid-glass/glass-action-button";
import type { GlassButtonProps } from "@/components/liquid-glass/glass-button";
import type { GlassTabOption } from "@/components/liquid-glass/glass-tabs";
import { supportsLiquidGlass } from "@/utils/glassCapability";

let glassActivated = false;
let listenerBound = false;
const listeners = new Set<() => void>();

function triggerGlassUpgrade() {
  if (glassActivated || !supportsLiquidGlass()) return;
  glassActivated = true;
  startTransition(() => {
    listeners.forEach((fn) => fn());
  });
}

function bindFirstInteractionUpgrade() {
  if (listenerBound || glassActivated || typeof window === "undefined") return;
  listenerBound = true;
  const opts: AddEventListenerOptions = { once: true, passive: true, capture: true };
  window.addEventListener("pointermove", triggerGlassUpgrade, opts);
  window.addEventListener("pointerdown", triggerGlassUpgrade, opts);
  window.addEventListener("keydown", triggerGlassUpgrade, opts);
  window.addEventListener("wheel", triggerGlassUpgrade, opts);
}

/**
 * Progressive Liquid Glass activation: renders instant, zero-TBT CSS fallbacks at initial load,
 * then seamlessly upgrades to WebGL2 Liquid Glass on the first user interaction on capable hardware.
 */
function useLiquidGlassActive(): boolean {
  const [active, setActive] = useState<boolean>(() => glassActivated && supportsLiquidGlass());

  useEffect(() => {
    if (!supportsLiquidGlass()) return;
    if (glassActivated) {
      setActive(true);
      return;
    }
    const update = () => setActive(true);
    listeners.add(update);
    bindFirstInteractionUpgrade();
    return () => {
      listeners.delete(update);
    };
  }, []);

  return active;
}

const LazyGlassActionButton = lazy(() =>
  import("@/components/liquid-glass/glass-action-button").then((m) => ({ default: m.GlassActionButton })),
);
const LazyGlassButton = lazy(() =>
  import("@/components/liquid-glass/glass-button").then((m) => ({ default: m.GlassButton })),
);
const LazyGlassTabs = lazy(() =>
  import("@/components/liquid-glass/glass-tabs").then((m) => ({ default: m.GlassTabs })),
);
const LazyRangeSlider = lazy(() =>
  import("@/components/liquid-glass/controls/RangeSlider").then((m) => ({ default: m.RangeSlider })),
);
const LazyGlassCounter = lazy(() =>
  import("@/components/liquid-glass/glass-counter").then((m) => ({ default: m.GlassCounter })),
);
const LazyGlassDialog = lazy(() =>
  import("@/components/liquid-glass/glass-dialog").then((m) => ({ default: m.GlassDialog })),
);
const LazyGlassDialogContent = lazy(() =>
  import("@/components/liquid-glass/glass-dialog").then((m) => ({ default: m.GlassDialogContent })),
);
const LazyGlassDialogTitle = lazy(() =>
  import("@/components/liquid-glass/glass-dialog").then((m) => ({ default: m.GlassDialogTitle })),
);
const LazyGlassDialogDescription = lazy(() =>
  import("@/components/liquid-glass/glass-dialog").then((m) => ({ default: m.GlassDialogDescription })),
);
const LazyGlassDialogClose = lazy(() =>
  import("@/components/liquid-glass/glass-dialog").then((m) => ({ default: m.GlassDialogClose })),
);

// ---------------------------------------------------------------------------
// 1. AdaptiveGlassActionButton (white capsule + separated arrow droplet)
// ---------------------------------------------------------------------------
export type AdaptiveActionButtonProps = {
  children: ReactNode;
  onAction: () => unknown;
  onActionError?: (error: unknown) => void;
  pendingLabel?: ReactNode;
  successLabel?: ReactNode;
  errorLabel?: ReactNode;
  resetAfter?: number;
  resetKey?: unknown;
  icon?: ReactNode;
  sweep?: boolean | GlassActionSweep;
  material?: "clear" | "tinted";
  size?: "sm" | "md" | "lg";
  className?: string;
} & Omit<ButtonHTMLAttributes<HTMLButtonElement>, "children" | "onClick" | "className">;

const actionSizes = {
  sm: "h-8 px-4 text-[13px]",
  md: "h-10 px-5 text-sm",
  lg: "h-12 px-6 text-[15px]",
};

function FallbackGlassActionButton({
  children,
  onAction,
  onActionError,
  pendingLabel,
  successLabel,
  errorLabel,
  resetAfter = 0,
  resetKey,
  icon,
  sweep,
  material = "clear",
  size = "md",
  className = "",
  disabled,
  ...rest
}: AdaptiveActionButtonProps) {
  const [phase, setPhase] = useState<"idle" | "pending" | "success" | "error">("idle");
  const timerRef = useRef<number | null>(null);

  useEffect(() => {
    if (timerRef.current) window.clearTimeout(timerRef.current);
    setPhase("idle");
  }, [resetKey]);

  useEffect(() => {
    return () => {
      if (timerRef.current) window.clearTimeout(timerRef.current);
    };
  }, []);

  const handleClick = async () => {
    if (phase === "pending" || disabled) return;
    setPhase("pending");
    try {
      await Promise.resolve(onAction());
      setPhase("success");
      if (sweep && typeof sweep === "object" && sweep.change) {
        sweep.change();
      }
      if (resetAfter > 0) {
        timerRef.current = window.setTimeout(() => setPhase("idle"), resetAfter);
      }
    } catch (err) {
      setPhase("error");
      onActionError?.(err);
    }
  };

  const label =
    phase === "pending"
      ? (pendingLabel ?? children)
      : phase === "success"
        ? (successLabel ?? children)
        : phase === "error"
          ? (errorLabel ?? children)
          : children;

  const isTinted = material === "tinted";
  const dropletSize = size === "sm" ? "size-8" : size === "lg" ? "size-12" : "size-10";
  const merged = phase === "pending" || phase === "success";
  const surfaceCls = isTinted
    ? className || "bg-white text-neutral-950 font-semibold"
    : `border border-white/15 bg-white/10 text-white backdrop-blur-md ${className}`;

  return (
    <button
      type="button"
      onClick={handleClick}
      disabled={disabled}
      aria-busy={phase === "pending"}
      data-state={phase}
      className={`group inline-flex cursor-pointer items-center select-none disabled:cursor-not-allowed disabled:opacity-45 ${merged ? "gap-0" : "gap-2"} transition-all duration-200`}
      {...rest}
    >
      <span
        className={`inline-flex items-center justify-center gap-2 rounded-full shadow-md transition-all duration-200 ${actionSizes[size]} ${surfaceCls}`}
      >
        <span>{label}</span>
        {merged && (
          <span className="inline-flex size-4 items-center justify-center" aria-hidden="true">
            {phase === "pending" ? (
              <svg className="size-3.5 animate-spin" viewBox="0 0 24 24" fill="none">
                <circle cx="12" cy="12" r="9" stroke="currentColor" strokeOpacity="0.25" strokeWidth="2.5" />
                <path d="M21 12a9 9 0 0 0-9-9" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" />
              </svg>
            ) : (
              <svg className="size-4" viewBox="0 0 24 24" fill="none">
                <path d="M5 12.5l4.5 4.5L19 7.5" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            )}
          </span>
        )}
      </span>
      {!merged && (
        <span
          aria-hidden="true"
          className={`inline-flex shrink-0 items-center justify-center rounded-full shadow-md transition-transform duration-200 group-hover:translate-x-0.5 ${dropletSize} ${surfaceCls}`}
        >
          {icon ?? (
            <svg className="size-4" viewBox="0 0 24 24" fill="none">
              <path d="M5 12h14m-5-5l5 5-5 5" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          )}
        </span>
      )}
      <span role="status" className="sr-only">
        {phase === "pending" ? String(pendingLabel ?? "Memproses") : phase === "success" ? String(successLabel ?? "Selesai") : ""}
      </span>
    </button>
  );
}

export function AdaptiveGlassActionButton(props: AdaptiveActionButtonProps) {
  const canGlass = useLiquidGlassActive();
  if (!canGlass) {
    return <FallbackGlassActionButton {...props} />;
  }
  return (
    <Suspense fallback={<FallbackGlassActionButton {...props} />}>
      <LazyGlassActionButton {...props} />
    </Suspense>
  );
}

// ---------------------------------------------------------------------------
// 2. AdaptiveGlassButton (supports asChild + material="clear"|"tinted")
// ---------------------------------------------------------------------------
const btnSizes = {
  sm: "h-8 gap-1.5 px-3.5 text-[13px]",
  md: "h-10 gap-2 px-5 text-sm",
  lg: "h-12 gap-2 px-6 text-[15px]",
  xl: "h-14 gap-2.5 px-7 text-base",
};

function FallbackGlassButton({
  children,
  material = "clear",
  size = "md",
  icon,
  iconPosition = "end",
  asChild = false,
  className = "",
  type = "button",
  ...rest
}: GlassButtonProps) {
  const own = asChild
    ? `${(children as ReactElement<{ className?: string }>).props?.className ?? ""} ${className}`
    : className;
  const corners = /(^|\s)!?rounded-/.test(own) ? "" : "rounded-full";
  const baseMaterial =
    material === "clear"
      ? "border border-white/15 bg-white/[0.08] text-zinc-100 hover:bg-white/[0.13] backdrop-blur-md shadow-sm"
      : "border border-transparent";
  const classes = `inline-flex shrink-0 cursor-pointer items-center justify-center ${corners} font-semibold whitespace-nowrap select-none transition-colors duration-150 disabled:cursor-not-allowed disabled:opacity-40 ${btnSizes[size]} ${baseMaterial} ${className}`;

  if (asChild) {
    const child = children as ReactElement<{ className?: string; children?: ReactNode }>;
    return cloneElement(child, {
      ...(rest as Record<string, unknown>),
      className: `${classes} ${child.props.className ?? ""}`,
      children: (
        <>
          {icon && iconPosition === "start" && icon}
          {child.props.children}
          {icon && iconPosition === "end" && icon}
        </>
      ),
    });
  }

  return (
    <button type={type} className={classes} {...(rest as ButtonHTMLAttributes<HTMLButtonElement>)}>
      {icon && iconPosition === "start" && icon}
      <span>{children}</span>
      {icon && iconPosition === "end" && icon}
    </button>
  );
}

export function AdaptiveGlassButton(props: GlassButtonProps) {
  const canGlass = useLiquidGlassActive();
  if (!canGlass) {
    return <FallbackGlassButton {...props} />;
  }
  return (
    <Suspense fallback={<FallbackGlassButton {...props} />}>
      <LazyGlassButton {...props} />
    </Suspense>
  );
}

// ---------------------------------------------------------------------------
// 3. AdaptiveGlassTabs
// ---------------------------------------------------------------------------
export type AdaptiveGlassTabsProps<T extends string> = {
  options: readonly GlassTabOption<T>[];
  value: T | null;
  onValueChange: (value: T) => void;
  "aria-label": string;
  orientation?: "horizontal" | "vertical";
  name?: string;
  size?: "sm" | "md" | "lg";
  highlightClassName?: string;
  className?: string;
};

const tabSizes = {
  sm: "h-7 px-3 text-xs gap-1.5",
  md: "h-8 px-3.5 text-[13px] gap-1.5",
  lg: "h-10 px-4 text-sm gap-2",
};

function FallbackGlassTabs<T extends string>({
  options,
  value,
  onValueChange,
  orientation = "horizontal",
  size = "md",
  highlightClassName = "glass-lens-pill",
  className = "",
  ...aria
}: AdaptiveGlassTabsProps<T>) {
  const vertical = orientation === "vertical";
  const corners = /(^|\s)!?rounded-/.test(className) ? "" : vertical ? "rounded-[20px]" : "rounded-full";
  return (
    <div
      role="radiogroup"
      aria-label={aria["aria-label"]}
      aria-orientation={orientation}
      className={`inline-flex ${vertical ? "flex-col items-stretch" : "items-center"} gap-1 ${corners} border border-white/[0.08] bg-[#161618] p-1 ${className}`}
    >
      {options.map((o) => {
        const selected = o.value === value;
        return (
          <button
            key={o.value}
            type="button"
            role="radio"
            aria-checked={selected}
            aria-label={o["aria-label"]}
            onClick={() => onValueChange(o.value)}
            className={`inline-flex cursor-pointer items-center justify-center rounded-full font-semibold whitespace-nowrap transition-colors duration-150 select-none ${tabSizes[size]} ${
              selected ? `text-white ${highlightClassName}` : "text-zinc-400 hover:text-zinc-100"
            }`}
          >
            {o.icon}
            <span>{o.label}</span>
          </button>
        );
      })}
    </div>
  );
}

export function AdaptiveGlassTabs<T extends string>({
  highlightClassName = "glass-lens-pill",
  className = "",
  ...props
}: AdaptiveGlassTabsProps<T>) {
  const canGlass = useLiquidGlassActive();
  const trackClass = `bg-[#161618]! border border-white/[0.08] ${className}`;
  if (!canGlass) {
    return <FallbackGlassTabs {...props} highlightClassName={highlightClassName} className={trackClass} />;
  }
  const TypedLazyTabs = LazyGlassTabs as unknown as React.ComponentType<AdaptiveGlassTabsProps<T>>;
  return (
    <Suspense fallback={<FallbackGlassTabs {...props} highlightClassName={highlightClassName} className={trackClass} />}>
      <TypedLazyTabs {...props} highlightClassName={highlightClassName} className={trackClass} />
    </Suspense>
  );
}

// ---------------------------------------------------------------------------
// 4. AdaptiveRangeSlider
// ---------------------------------------------------------------------------
export interface AdaptiveRangeSliderProps {
  value: number;
  onChange: (value: number) => void;
  min?: number;
  max?: number;
  step?: number;
  label?: string;
  color?: string;
  size?: "sm" | "md" | "lg";
  showValue?: boolean;
}

function FallbackRangeSlider({
  value,
  onChange,
  min = 0,
  max = 100,
  step = 1,
  label = "",
  color = "#2563eb",
  showValue = true,
}: AdaptiveRangeSliderProps) {
  return (
    <div className="flex w-full flex-col gap-1.5">
      {(label || showValue) && (
        <div className="flex items-center justify-between text-[13px] font-medium">
          <label className="text-zinc-200">{label}</label>
          {showValue && <span className="tabular-nums text-zinc-400">{value}</span>}
        </div>
      )}
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        aria-label={label || "Slider"}
        onChange={(e) => onChange(Number(e.target.value))}
        style={{ accentColor: color }}
        className="h-2 w-full cursor-pointer rounded-full bg-white/10"
      />
    </div>
  );
}

export function AdaptiveRangeSlider(props: AdaptiveRangeSliderProps) {
  const canGlass = useLiquidGlassActive();
  if (!canGlass) {
    return <FallbackRangeSlider {...props} />;
  }
  return (
    <Suspense fallback={<FallbackRangeSlider {...props} />}>
      <LazyRangeSlider theme="dark" {...props} />
    </Suspense>
  );
}

// ---------------------------------------------------------------------------
// 5. AdaptiveGlassCounter
// ---------------------------------------------------------------------------
export interface AdaptiveGlassCounterProps {
  value: number;
  format?: Intl.NumberFormatOptions;
  locales?: string;
  className?: string;
  suffix?: string;
}

function FallbackCounter({ value, format, locales = "en-US", className = "", suffix = "" }: AdaptiveGlassCounterProps) {
  const formatted = new Intl.NumberFormat(locales, format).format(value);
  return (
    <span className={`tabular-nums ${className}`}>
      {formatted}
      {suffix}
    </span>
  );
}

export function AdaptiveGlassCounter({ value, format, locales = "en-US", className = "", suffix = "" }: AdaptiveGlassCounterProps) {
  const canGlass = useLiquidGlassActive();
  if (!canGlass) {
    return <FallbackCounter value={value} format={format} locales={locales} className={className} suffix={suffix} />;
  }
  return (
    <span className={`inline-flex items-baseline tabular-nums ${className}`}>
      <Suspense fallback={<FallbackCounter value={value} format={format} locales={locales} />}>
        <LazyGlassCounter value={value} format={format} locales={locales} follow />
      </Suspense>
      {suffix ? <span>{suffix}</span> : null}
    </span>
  );
}

// ---------------------------------------------------------------------------
// 6. AdaptiveGlassDialog
// ---------------------------------------------------------------------------
export interface AdaptiveDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  title: string;
  description?: string;
  maxWidthClass?: string;
  children: ReactNode;
}

function FallbackModal({ open, onOpenChange, title, description, maxWidthClass = "max-w-3xl", children }: AdaptiveDialogProps) {
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onOpenChange(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onOpenChange]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-labelledby="modal-fallback-title"
      onClick={() => onOpenChange(false)}
    >
      <div
        className={`glass-surface w-full ${maxWidthClass} max-h-[90dvh] overflow-y-auto p-6 text-zinc-100`}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="mb-4 flex items-start justify-between gap-4">
          <div>
            <h2 id="modal-fallback-title" className="text-lg font-semibold text-white">
              {title}
            </h2>
            {description ? <p className="mt-1 text-sm text-zinc-400">{description}</p> : null}
          </div>
          <button
            type="button"
            onClick={() => onOpenChange(false)}
            className="inline-flex h-9 items-center rounded-full border border-white/15 bg-white/10 px-4 text-sm font-medium text-zinc-200 hover:bg-white/15"
          >
            Tutup
          </button>
        </div>
        {children}
      </div>
    </div>
  );
}

export function AdaptiveGlassDialog({
  open,
  onOpenChange,
  title,
  description,
  maxWidthClass = "w-[min(56rem,calc(100%-2rem))]",
  children,
}: AdaptiveDialogProps) {
  const canGlass = useLiquidGlassActive();
  if (!canGlass) {
    return (
      <FallbackModal
        open={open}
        onOpenChange={onOpenChange}
        title={title}
        description={description}
        maxWidthClass="max-w-4xl"
      >
        {children}
      </FallbackModal>
    );
  }

  return (
    <Suspense
      fallback={
        <FallbackModal open={open} onOpenChange={onOpenChange} title={title} description={description} maxWidthClass="max-w-4xl">
          {children}
        </FallbackModal>
      }
    >
      <LazyGlassDialog open={open} onOpenChange={onOpenChange}>
        <LazyGlassDialogContent
          dim={0.55}
          tint={0.75}
          className={`${maxWidthClass} max-h-[90dvh] overflow-y-auto rounded-[28px]! border border-white/15 bg-[#111113]/90 p-6! text-zinc-100`}
        >
          <div className="flex items-start justify-between gap-4">
            <div>
              <LazyGlassDialogTitle className="text-lg font-semibold text-white">{title}</LazyGlassDialogTitle>
              {description ? (
                <LazyGlassDialogDescription className="mt-1 text-sm text-zinc-400">
                  {description}
                </LazyGlassDialogDescription>
              ) : null}
            </div>
            <LazyGlassDialogClose variant="quiet" className="h-9! px-4! text-xs!">
              Tutup
            </LazyGlassDialogClose>
          </div>
          {children}
        </LazyGlassDialogContent>
      </LazyGlassDialog>
    </Suspense>
  );
}
