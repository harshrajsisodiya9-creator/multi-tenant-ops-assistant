import { useState } from "react";

export function KeyDialog({
  tenantName,
  initial,
  onSave,
  onClose,
}: {
  tenantName: string;
  initial: string;
  onSave: (key: string) => void;
  onClose: () => void;
}) {
  const [value, setValue] = useState(initial);
  return (
    <div className="modal-backdrop" onClick={onClose}>
      <form
        className="modal"
        onClick={(e) => e.stopPropagation()}
        onSubmit={(e) => {
          e.preventDefault();
          onSave(value.trim());
        }}
      >
        <h2>API key for {tenantName}</h2>
        <p className="muted">
          The database stores only a hash of the key, so paste the plaintext key here. It is saved
          in this browser only.
        </p>
        <input
          type="password"
          autoFocus
          value={value}
          onChange={(e) => setValue(e.target.value)}
          placeholder="X-API-Key value"
        />
        <div className="modal-actions">
          <button type="button" className="secondary" onClick={onClose}>
            Cancel
          </button>
          <button type="submit">Save</button>
        </div>
      </form>
    </div>
  );
}
