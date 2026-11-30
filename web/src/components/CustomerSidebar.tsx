import { useMemo, useState } from "react";
import { formatDate, formatMoney } from "../format";
import { type LiveQuery, useChangedKeys } from "../hooks";
import type { CustomerRow, CustomerSnapshot, Order, TenantSummary } from "../types";
import { LiveBadge } from "./LiveBadge";

function OrderCard({ order, flash }: { order: Order; flash: boolean }) {
  const [open, setOpen] = useState(false);
  return (
    <li className={`order ${flash ? "flash" : ""}`}>
      <button className="order-main" onClick={() => setOpen((o) => !o)} aria-expanded={open}>
        <div className="order-top">
          <span className="mono">{order.order_id}</span>
          <span className={`status s-${order.status}`}>{order.status}</span>
        </div>
        <div className="order-product">{order.product}</div>
        <div className="order-meta muted">
          <span>{formatMoney(order.amount)}</span>
          <span>{order.category}</span>
          <span>{formatDate(order.order_date)}</span>
        </div>
      </button>
      {open && (
        <div className="order-detail">
          {order.tracking_number && (
            <div className="small">
              {order.shipping_carrier ?? "Carrier"} · <span className="mono">{order.tracking_number}</span>
            </div>
          )}
          {order.delivery_date && <div className="small">Delivered {formatDate(order.delivery_date)}</div>}
          {order.items.length > 0 && (
            <ul className="items">
              {order.items.map((it) => (
                <li key={it.item_id}>
                  <span>{it.product}</span>
                  <span className="muted">
                    {formatMoney(it.amount)} · {it.status}
                  </span>
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </li>
  );
}

export function CustomerSidebar({
  tenant,
  customer,
  query,
}: {
  tenant: TenantSummary;
  customer: CustomerRow;
  query: LiveQuery<CustomerSnapshot>;
}) {
  const snap = query.data;

  // Status per order plus per item, so a partial (item-level) change also flashes.
  const statusMap = useMemo(() => {
    if (!snap) return null;
    const m = new Map<string, string>();
    for (const o of snap.orders) {
      m.set(o.order_id, `${o.status}|${o.items.map((i) => i.status).join(",")}`);
    }
    return m;
  }, [snap]);
  const changed = useChangedKeys(statusMap);

  return (
    <aside className="sidebar">
      <div className="profile">
        <div className="avatar">{(customer.name || "?").charAt(0).toUpperCase()}</div>
        <div>
          <div className="strong">{customer.name || "—"}</div>
          <div className="muted small">{customer.email}</div>
          <div className="mono muted small">
            {customer.customer_id} · {tenant.name}
          </div>
        </div>
      </div>

      <LiveBadge {...query} onRefresh={query.refresh} />
      {query.error && <div className="notice error small">{query.error}</div>}

      {snap && (
        <>
          <div className="section-label">
            Orders <span className="muted">({snap.orders.length})</span>
          </div>
          <ul className="orders">
            {snap.orders.map((o) => (
              <OrderCard key={o.order_id} order={o} flash={changed.has(o.order_id)} />
            ))}
            {snap.orders.length === 0 && <li className="muted small">No orders.</li>}
          </ul>

          <div className="section-label">
            Refunds <span className="muted">({snap.refunds_last_30d} in last 30 days)</span>
          </div>
          <ul className="refunds">
            {snap.refunds.map((r) => (
              <li key={`${r.order_id}-${r.refund_date}`}>
                <span className="mono">{r.order_id}</span>
                <span>{formatMoney(r.amount)}</span>
                <span className="muted">{formatDate(r.refund_date)}</span>
              </li>
            ))}
            {snap.refunds.length === 0 && <li className="muted small">No refunds.</li>}
          </ul>
        </>
      )}
    </aside>
  );
}
