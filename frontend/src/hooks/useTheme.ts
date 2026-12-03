import { useCallback, useEffect, useState } from "react";

export type ResolvedTheme = "light" | "dark";

const STORAGE_KEY = "color-scheme";
const SYNC_EVENT = "optilab-color-scheme-change";

function getSystemTheme(): ResolvedTheme {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
    return "light";
  }
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function getStoredScheme(): ResolvedTheme | null {
  try {
    const val = localStorage.getItem(STORAGE_KEY);
    return val === "light" || val === "dark" ? val : null;
  } catch {
    return null;
  }
}

function applyMetaColorScheme(stored: ResolvedTheme | null): void {
  if (typeof document === "undefined") return;
  let meta = document.querySelector('meta[name="color-scheme"]') as HTMLMetaElement | null;
  if (!meta) {
    meta = document.createElement("meta");
    meta.name = "color-scheme";
    document.head.appendChild(meta);
  }
  meta.content = stored ?? "light dark";
}

function computeResolved(stored: ResolvedTheme | null, system: ResolvedTheme): ResolvedTheme {
  return stored ?? system;
}

/**
 * Dual-mode color-scheme hook following the modern two-state toggle model:
 * - Defaults to following OS `prefers-color-scheme` (`meta[name="color-scheme"]` = `"light dark"`).
 * - Toggling to the opposite of the currently rendered theme stores a literal `"light"`/`"dark"` override;
 *   toggling back to match the current OS preference removes the stored override so system tracking resumes.
 * - Never clears an explicit override retroactively when the OS scheme changes.
 */
export function useTheme(): {
  resolvedTheme: ResolvedTheme;
  isDark: boolean;
  isPinned: boolean;
  toggleTheme: () => void;
} {
  const [stored, setStored] = useState<ResolvedTheme | null>(() => getStoredScheme());
  const [system, setSystem] = useState<ResolvedTheme>(() => getSystemTheme());

  useEffect(() => {
    applyMetaColorScheme(stored);
  }, [stored]);

  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") return;
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const onSystemChange = (e: MediaQueryListEvent) => {
      setSystem(e.matches ? "dark" : "light");
    };
    const onStorage = (e: StorageEvent) => {
      if (e.key === null || e.key === STORAGE_KEY) {
        const next = getStoredScheme();
        setStored(next);
        applyMetaColorScheme(next);
      }
    };
    const onLocalSync = () => {
      const next = getStoredScheme();
      setStored(next);
      applyMetaColorScheme(next);
    };
    mq.addEventListener("change", onSystemChange);
    window.addEventListener("storage", onStorage);
    window.addEventListener(SYNC_EVENT, onLocalSync);
    return () => {
      mq.removeEventListener("change", onSystemChange);
      window.removeEventListener("storage", onStorage);
      window.removeEventListener(SYNC_EVENT, onLocalSync);
    };
  }, []);

  const resolvedTheme = computeResolved(stored, system);

  const toggleTheme = useCallback(() => {
    const curSystem = getSystemTheme();
    const curRendered = computeResolved(getStoredScheme(), curSystem);
    const target: ResolvedTheme = curRendered === "dark" ? "light" : "dark";
    const nextStored: ResolvedTheme | null = target === curSystem ? null : target;
    try {
      if (nextStored === null) {
        localStorage.removeItem(STORAGE_KEY);
      } else {
        localStorage.setItem(STORAGE_KEY, nextStored);
      }
    } catch {
      // Still apply theme to document even if localStorage is blocked
    }
    setStored(nextStored);
    applyMetaColorScheme(nextStored);
    if (typeof window !== "undefined") {
      window.dispatchEvent(new Event(SYNC_EVENT));
    }
  }, []);

  return {
    resolvedTheme,
    isDark: resolvedTheme === "dark",
    isPinned: stored !== null,
    toggleTheme,
  };
}
