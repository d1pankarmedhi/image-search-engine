import { useId } from 'react';
import type { ChangeEvent } from 'react';

interface IngestControlProps {
  busy: boolean;
  onFiles: (files: File[]) => void;
}

export function IngestControl({ busy, onFiles }: IngestControlProps) {
  const inputId = useId();

  const handleChange = (event: ChangeEvent<HTMLInputElement>) => {
    const selected = Array.from(event.target.files ?? []);
    event.target.value = '';
    if (selected.length > 0) onFiles(selected);
  };

  return (
    <div className="ingest-control">
      <input
        id={inputId}
        className="sr-only"
        type="file"
        accept="image/*"
        multiple
        onChange={handleChange}
        disabled={busy}
      />
      <label htmlFor={inputId} className="button button--outline" aria-disabled={busy}>
        {busy ? 'Adding images…' : 'Add images'}
      </label>
    </div>
  );
}
