import { useCallback, useEffect, useRef, useState } from "react";

export interface LiveQuery<T> {
  data: T | null;
  error: string | null;
  loading: boolean;
  updatedAt: number | null;
  refresh: () => void;
}

/**
 * Fetches `load` immediately and then every `intervalMs` while the tab is visible.
 * `refresh()` forces a fetch now (used right after the agent may have written to the DB).
 * Pass `null` as `load` to stay idle (e.g. while a token is being minted).
 */
export function useLiveQuery<T>(
  load: ((signal: AbortSignal) => Promise<T>) | null,
  intervalMs: number,
  deps: unknown[],
): LiveQuery<T> {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [updatedAt, setUpdatedAt] = useState<number | null>(null);
  const [tick, setTick] = useState(0);
  const refresh = useCallback(() => setTick((t) => t + 1), []);

  // Reset when the query identity changes, so stale data from another customer never shows.
  useEffect(() => {
    setData(null);
    setError(null);
    setUpdatedAt(null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);

  useEffect(() => {
    if (!load) return;
    const ctrl = new AbortController();
    setLoading(true);
    load(ctrl.signal)
      .then((d) => {
        setData(d);
        setError(null);
        setUpdatedAt(Date.now());
      })
      .catch((e: Error) => {
        if (e.name !== "AbortError") setError(e.message);
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setLoading(false);
      });
    return () => ctrl.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, tick, load === null]);

  useEffect(() => {
    if (!load) return;
    const id = window.setInterval(() => {
      if (document.visibilityState === "visible") refresh();
    }, intervalMs);
    const onVisible = () => document.visibilityState === "visible" && refresh();
    document.addEventListener("visibilitychange", onVisible);
    return () => {
      window.clearInterval(id);
      document.removeEventListener("visibilitychange", onVisible);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, intervalMs, load === null]);

  return { data, error, loading, updatedAt, refresh };
}

/** Re-renders every second so "updated 4s ago" labels stay current. */
export function useNow(intervalMs = 1000): number {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    const id = window.setInterval(() => setNow(Date.now()), intervalMs);
    return () => window.clearInterval(id);
  }, [intervalMs]);
  return now;
}

/**
 * Returns the keys whose value changed since the previous render's map, held for `holdMs`.
 * Used to flash orders whose status just changed in the DB.
 */
export function useChangedKeys(current: Map<string, string> | null, holdMs = 4000): Set<string> {
  const prev = useRef<Map<string, string> | null>(null);
  const [changed, setChanged] = useState<Set<string>>(new Set());

  useEffect(() => {
    if (!current) {
      prev.current = null;
      return;
    }
    const before = prev.current;
    prev.current = current;
    if (!before) return;
    const diff = new Set<string>();
    for (const [k, v] of current) if (before.get(k) !== v) diff.add(k);
    if (diff.size === 0) return;
    setChanged(diff);
    const id = window.setTimeout(() => setChanged(new Set()), holdMs);
    return () => window.clearTimeout(id);
  }, [current, holdMs]);

  return changed;
}

export function timeAgo(ts: number | null, now: number): string {
  if (!ts) return "never";
  const s = Math.max(0, Math.round((now - ts) / 1000));
  if (s < 5) return "just now";
  if (s < 60) return `${s}s ago`;
  return `${Math.floor(s / 60)}m ago`;
}
