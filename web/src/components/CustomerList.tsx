import { useState } from "react";
import { api } from "../api";
import { useLiveQuery } from "../hooks";
import { getApiKey, setApiKey } from "../keys";
import type { CustomerRow, TenantSummary } from "../types";
import { KeyDialog } from "./KeyDialog";
import { LiveBadge } from "./LiveBadge";
import { PolicyChips } from "./PolicyChips";

export function CustomerList({
  tenant,
  onSelect,
}: {
  tenant: TenantSummary;
  onSelect: (c: CustomerRow) => void;
}) {
  const [apiKey, setKey] = useState(() => getApiKey(tenant.name));
  const [editingKey, setEditingKey] = useState(false);
  const q = useLiveQuery(
    apiKey ? (signal) => api.tenantOverview(apiKey, signal) : null,
    10000,
    [tenant.tenant_id, apiKey],
  );

  return (
    <section>
      <div className="page-head">
        <div>
          <h1>{tenant.name}</h1>
          <p className="muted">{tenant.support_email ?? "Customers"}</p>
        </div>
        <div className="head-actions">
          {apiKey && <LiveBadge {...q} onRefresh={q.refresh} />}
          <button className="secondary" onClick={() => setEditingKey(true)}>
            {apiKey ? "Change API key" : "Set API key"}
          </button>
        </div>
      </div>

      {!apiKey && (
        <div className="notice warn">
          This tenant has no API key in this browser. Set one to load its customers.
        </div>
      )}
      {q.error && <div className="notice error">{q.error}</div>}

      {q.data && <PolicyChips policy={q.data.policy} />}

      <div className="table-wrap">
        <table className="table">
          <thead>
            <tr>
              <th>Customer</th>
              <th>Email</th>
              <th className="num">Orders</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {q.data?.customers.map((c) => (
              <tr key={c.customer_id} className="clickable" onClick={() => onSelect(c)}>
                <td>
                  <div className="strong">{c.name || "—"}</div>
                  <div className="mono muted">{c.customer_id}</div>
                </td>
                <td>{c.email}</td>
                <td className="num">{c.order_count}</td>
                <td className="num">
                  <span className="link">Open chat →</span>
                </td>
              </tr>
            ))}
            {q.data?.customers.length === 0 && (
              <tr>
                <td colSpan={4} className="muted">No customers for this tenant.</td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      {editingKey && (
        <KeyDialog
          tenantName={tenant.name}
          initial={apiKey}
          onClose={() => setEditingKey(false)}
          onSave={(k) => {
            setApiKey(tenant.name, k);
            setKey(k);
            setEditingKey(false);
          }}
        />
      )}
    </section>
  );
}
