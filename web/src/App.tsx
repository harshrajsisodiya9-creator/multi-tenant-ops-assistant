import { useState } from "react";
import type { CustomerRow, TenantSummary } from "./types";
import { TenantDirectory } from "./components/TenantDirectory";
import { CustomerList } from "./components/CustomerList";
import { ChatPage } from "./components/ChatPage";

type View =
  | { page: "tenants" }
  | { page: "customers"; tenant: TenantSummary }
  | { page: "chat"; tenant: TenantSummary; customer: CustomerRow };

export default function App() {
  const [view, setView] = useState<View>({ page: "tenants" });

  return (
    <div className="app">
      <header className="topbar">
        <button className="brand" onClick={() => setView({ page: "tenants" })}>
          AI Ops Console
        </button>
        <nav className="crumbs" aria-label="Breadcrumb">
          {view.page !== "tenants" && (
            <>
              <span className="sep">/</span>
              <button onClick={() => setView({ page: "customers", tenant: view.tenant })}>
                {view.tenant.name}
              </button>
            </>
          )}
          {view.page === "chat" && (
            <>
              <span className="sep">/</span>
              <span>{view.customer.name || view.customer.customer_id}</span>
            </>
          )}
        </nav>
      </header>

      <main className="content">
        {view.page === "tenants" && (
          <TenantDirectory onSelect={(tenant) => setView({ page: "customers", tenant })} />
        )}
        {view.page === "customers" && (
          <CustomerList
            tenant={view.tenant}
            onSelect={(customer) => setView({ page: "chat", tenant: view.tenant, customer })}
          />
        )}
        {view.page === "chat" && (
          <ChatPage
            key={`${view.tenant.tenant_id}:${view.customer.customer_id}`}
            tenant={view.tenant}
            customer={view.customer}
          />
        )}
      </main>
    </div>
  );
}
