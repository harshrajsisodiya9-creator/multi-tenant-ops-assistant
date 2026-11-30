import { api } from "../api";
import { useLiveQuery } from "../hooks";
import { getApiKey } from "../keys";
import type { TenantSummary } from "../types";
import { LiveBadge } from "./LiveBadge";

export function TenantDirectory({ onSelect }: { onSelect: (t: TenantSummary) => void }) {
  const q = useLiveQuery((signal) => api.listTenants(signal), 15000, []);

  return (
    <section>
      <div className="page-head">
        <div>
          <h1>Tenants</h1>
          <p className="muted">Pick a storefront to see its customers and talk to the agent as one of them.</p>
        </div>
        <LiveBadge {...q} onRefresh={q.refresh} />
      </div>

      {q.error && !q.data && <div className="notice error">{q.error}</div>}

      <div className="card-grid">
        {q.data?.map((t) => (
          <button key={t.tenant_id} className="card tenant-card" onClick={() => onSelect(t)}>
            <div className="avatar">{t.name.charAt(0).toUpperCase()}</div>
            <div className="card-body">
              <h2>{t.name}</h2>
              {t.support_email && <p className="muted">{t.support_email}</p>}
              <div className="stats">
                <span><strong>{t.customer_count}</strong> customers</span>
                <span><strong>{t.order_count}</strong> orders</span>
              </div>
              <span className={`pill ${getApiKey(t.name) ? "ok" : "warn"}`}>
                {getApiKey(t.name) ? "API key set" : "No API key"}
              </span>
            </div>
          </button>
        ))}
        {q.data?.length === 0 && <p className="muted">No tenants in the database yet.</p>}
      </div>
    </section>
  );
}
