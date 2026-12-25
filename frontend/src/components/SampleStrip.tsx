import { keyToFilename } from '../api';
import type { SampleImage } from '../api';

interface SampleStripProps {
  samples: SampleImage[];
  loading: boolean;
  error: string | null;
  activeKey: string | null;
  busyKey: string | null;
  onSelect: (sample: SampleImage) => void;
}

export function SampleStrip({
  samples,
  loading,
  error,
  activeKey,
  busyKey,
  onSelect,
}: SampleStripProps) {
  if (loading) {
    return (
      <div className="sample-track" aria-busy="true">
        {Array.from({ length: 4 }).map((_, index) => (
          <div className="skeleton-card" key={index} aria-hidden="true">
            <div className="skeleton-frame" />
            <div className="skeleton-line skeleton-line--short" />
          </div>
        ))}
      </div>
    );
  }

  if (error) {
    return (
      <p className="sample-message" role="status">
        Sample images are unavailable right now. {error}
      </p>
    );
  }

  if (samples.length === 0) {
    return (
      <p className="sample-message" role="status">
        No sample images in the library yet. Use <strong>Add images</strong> to build the collection.
      </p>
    );
  }

  return (
    <ul className="sample-track">
      {samples.map((sample) => {
        const filename = keyToFilename(sample.key);
        const isBusy = busyKey === sample.key;
        const isActive = activeKey === sample.key;
        return (
          <li key={sample.key}>
            <button
              type="button"
              className={`sample-card${isActive ? ' is-active' : ''}${isBusy ? ' is-busy' : ''}`}
              onClick={() => onSelect(sample)}
              aria-label={`Search with sample image ${filename}`}
              aria-pressed={isActive}
              aria-busy={isBusy}
              disabled={busyKey !== null}
            >
              <span className="sample-frame">
                <img
                  src={sample.url}
                  alt=""
                  width={160}
                  height={120}
                  loading="lazy"
                  decoding="async"
                />
                {isBusy && (
                  <span className="sample-overlay" aria-hidden="true">
                    Loading
                  </span>
                )}
              </span>
              <span className="sample-name" title={filename}>
                {filename}
              </span>
            </button>
          </li>
        );
      })}
    </ul>
  );
}
