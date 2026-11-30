// The DB stores only a hash of each tenant's API key, so the console has to be told the
// plaintext key. Keys entered in the UI are kept in localStorage, keyed by tenant name.
const STORAGE_KEY = "aiops_api_keys_v2";

// Keys created by the local dev seed. Harmless outside a local database.
const DEV_SEED_KEYS: Record<string, string> = {
  megamart: "megamart-dev-api-key-for-local-testing-only",
  "tiny-candles": "tinycandles-dev-api-key-for-local-testing-only",
};

// Used when this browser has no saved key for a tenant. A deployed demo sets
// VITE_DEMO_KEY_MEGAMART / VITE_DEMO_KEY_TINY_CANDLES (Vercel env vars) so any browser
// works without entering keys. Vite inlines them into the public bundle, so anyone who
// can open the console can use them. Local dev falls back to the seed keys.
const DEFAULT_KEYS: Record<string, string> = {
  megamart:
    import.meta.env.VITE_DEMO_KEY_MEGAMART ||
    (import.meta.env.DEV ? DEV_SEED_KEYS.megamart : ""),
  "tiny-candles":
    import.meta.env.VITE_DEMO_KEY_TINY_CANDLES ||
    (import.meta.env.DEV ? DEV_SEED_KEYS["tiny-candles"] : ""),
};

function readSaved(): Record<string, string> {
  try {
    return JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");
  } catch {
    return {};
  }
}

export function getApiKey(tenantName: string): string {
  return readSaved()[tenantName] || DEFAULT_KEYS[tenantName] || "";
}

export function setApiKey(tenantName: string, key: string): void {
  const saved = readSaved();
  if (key) saved[tenantName] = key;
  else delete saved[tenantName];
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(saved));
  } catch {
    /* storage unavailable: key lasts for this page load only via caller state */
  }
}
