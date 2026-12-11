"use client";

import * as React from "react";
import { useDirection } from "@base-ui/react/direction-provider";
import { Maximize2Icon, Minimize2Icon } from "lucide-react";
import { useTranslation } from "react-i18next";

import { cn } from "@/lib/cva.config";
import { Button } from "@/components/ui/button";
import { SheetContent } from "@/components/ui/sheet";
import { getLocalStorageItem, setLocalStorageItem } from "@/utils/localStorageUtils";

type ResizableSheetContentProps = Omit<React.ComponentProps<typeof SheetContent>, "side" | "style"> & {
  storageKey: string;
  defaultWidthPercent?: number;
  minWidthPercent?: number;
};

const MIN_WIDTH_PX = 720;

function clampWidth(value: number, min: number) {
  return Math.min(100, Math.max(min, value));
}

function effectiveMinPercent(minWidthPercent: number, viewportWidth: number) {
  if (!viewportWidth) return minWidthPercent;
  return Math.min(100, Math.max(minWidthPercent, (MIN_WIDTH_PX / viewportWidth) * 100));
}

function readViewportWidth() {
  return typeof window === "undefined" ? 0 : window.innerWidth;
}

function readStoredWidth(storageKey: string, defaultWidthPercent: number, minWidthPercent: number) {
  const stored = Number(getLocalStorageItem(storageKey));
  if (!Number.isFinite(stored)) return defaultWidthPercent;
  if (stored < minWidthPercent || stored > 100) return defaultWidthPercent;
  return stored;
}

function ResizableSheetContent({
  className,
  children,
  storageKey,
  defaultWidthPercent = 75,
  minWidthPercent = 40,
  ...props
}: ResizableSheetContentProps) {
  const { t } = useTranslation();
  const isRtl = useDirection() === "rtl";
  const [width, setWidth] = React.useState(() => readStoredWidth(storageKey, defaultWidthPercent, minWidthPercent));
  const widthRef = React.useRef(width);
  const lastNonFullWidthRef = React.useRef(defaultWidthPercent);
  const cleanupRef = React.useRef<(() => void) | null>(null);
  const [viewportWidth, setViewportWidth] = React.useState(readViewportWidth);
  const isFull = width >= 100;
  const minPercent = effectiveMinPercent(minWidthPercent, viewportWidth);
  const renderedWidth = clampWidth(width, minPercent);

  React.useEffect(() => () => cleanupRef.current?.(), []);

  React.useEffect(() => {
    const onResize = () => setViewportWidth(window.innerWidth);
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);

  const applyWidth = (next: number, persist: boolean) => {
    const clamped = clampWidth(next, effectiveMinPercent(minWidthPercent, window.innerWidth));
    widthRef.current = clamped;
    setWidth(clamped);
    if (persist) setLocalStorageItem(storageKey, String(clamped));
  };

  const onPointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
    event.preventDefault();
    cleanupRef.current?.();
    const onMove = (e: PointerEvent) => {
      const widthFromEdge = isRtl ? e.clientX : window.innerWidth - e.clientX;
      applyWidth((widthFromEdge / window.innerWidth) * 100, false);
    };
    const onUp = () => {
      cleanupRef.current?.();
      cleanupRef.current = null;
      if (widthRef.current < 100) setLocalStorageItem(storageKey, String(widthRef.current));
    };
    cleanupRef.current = () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onUp);
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onUp);
  };

  const toggle = () => {
    if (isFull) {
      applyWidth(lastNonFullWidthRef.current, true);
      return;
    }
    lastNonFullWidthRef.current = width;
    applyWidth(100, false);
  };

  const onKeyDown = (event: React.KeyboardEvent<HTMLDivElement>) => {
    if (event.key === (isRtl ? "ArrowRight" : "ArrowLeft")) {
      event.preventDefault();
      applyWidth(widthRef.current + 5, true);
      return;
    }
    if (event.key === (isRtl ? "ArrowLeft" : "ArrowRight")) {
      event.preventDefault();
      applyWidth(widthRef.current - 5, true);
      return;
    }
    if (event.key === "Home") {
      event.preventDefault();
      applyWidth(100, false);
      return;
    }
    if (event.key === "End") {
      event.preventDefault();
      applyWidth(effectiveMinPercent(minWidthPercent, window.innerWidth), true);
    }
  };

  return (
    <SheetContent
      side="inline-end"
      className={cn(
        "data-[axis=inline]:w-full data-[axis=inline]:sm:w-(--sheet-width) data-[axis=inline]:sm:min-w-[min(720px,100%)] data-[axis=inline]:sm:max-w-none",
        className,
      )}
      style={{ "--sheet-width": `${width}%` } as React.CSSProperties}
      {...props}
    >
      <div className="flex min-h-0 flex-1 flex-col overflow-y-auto">{children}</div>
      <div
        role="separator"
        aria-orientation="vertical"
        aria-label={t("ui.resizableSheetContent.resize")}
        data-slot="sheet-resize-handle"
        className="absolute inset-y-0 start-0 hidden w-1.5 cursor-col-resize touch-none select-none hover:bg-border focus-visible:bg-border focus-visible:outline-none sm:block"
        tabIndex={0}
        aria-valuenow={Math.round(renderedWidth)}
        aria-valuemin={Math.round(minPercent)}
        aria-valuemax={100}
        onPointerDown={onPointerDown}
        onKeyDown={onKeyDown}
      />
      <Button
        variant="ghost"
        size="icon-sm"
        className="absolute top-4 end-14 hidden sm:inline-flex"
        aria-label={isFull ? t("ui.resizableSheetContent.collapse") : t("ui.resizableSheetContent.expand")}
        onClick={toggle}
      >
        {isFull ? <Minimize2Icon /> : <Maximize2Icon />}
      </Button>
    </SheetContent>
  );
}

export { ResizableSheetContent };
