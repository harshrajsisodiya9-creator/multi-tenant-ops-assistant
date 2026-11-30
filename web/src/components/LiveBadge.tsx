import { timeAgo, useNow } from "../hooks";

export function LiveBadge({
  updatedAt,
  loading,
  error,
  onRefresh,
}: {
  updatedAt: number | null;
  loading: boolean;
  error: string | null;
  onRefresh: () => void;
}) {
  const now = useNow();
  const state = error ? "error" : loading && !updatedAt ? "loading" : "live";
  return (
    <div className={`live-badge ${state}`} title={error ?? undefined}>
      <span className="dot" aria-hidden />
      <span>
        {state === "error"
          ? "Disconnected"
          : state === "loading"
            ? "Loading…"
            : `Live from DB · ${timeAgo(updatedAt, now)}`}
      </span>
      <button className="link" onClick={onRefresh} disabled={loading}>
        Refresh
      </button>
    </div>
  );
}
