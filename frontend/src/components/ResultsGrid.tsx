import { useState } from 'react';
import { keyToFilename } from '../api';
import type { SearchResult } from '../api';

interface ResultsGridProps {
  results: SearchResult[];
  loading: boolean;
  error: string | null;
  searched: boolean;
  topK: number;
}

function similarityPercent(score: number): number {
  const clamped = Math.min(1, Math.max(0, Number.isFinite(score) ? score : 0));
  return Math.round(clamped * 100);
}

interface ResultCardProps {
  result: SearchResult;
  rank: number;
}

function ResultCard({ result, rank }: ResultCardProps) {
  const [broken, setBroken] = useState(false);
  const filename = keyToFilename(result.key);
  const percent = similarityPercent(result.score);

  return (
    <li className="result-card">
      <figure className="result-figure">
        <div className="result-frame">
          {broken ? (
            <div className="result-fallback">
              <span>Image unavailable</span>
            </div>
          ) : (
            <img
              src={result.url}
              alt={`${filename}, ${percent} percent similar to the query`}
              width={400}
              height={300}
              loading="lazy"
              decoding="async"
              onError={() => setBroken(true)}
            />
          )}
          <span className="result-rank" aria-hidden="true">
            {String(rank).padStart(2, '0')}
          </span>
        </div>
        <figcaption className="result-caption">
          <div className="result-line">
            <span className="result-name" title={filename}>
              {filename}
            </span>
            <span className="result-score">
              {percent}%<span className="sr-only"> similarity</span>
            </span>
          </div>
          <span className="result-bar" aria-hidden="true">
            <span className="result-bar-fill" style={{ width: `${percent}%` }} />
          </span>
        </figcaption>
      </figure>
    </li>
  );
}

export function ResultsGrid({ results, loading, error, searched, topK }: ResultsGridProps) {
  if (loading) {
    const placeholders = Array.from({ length: Math.min(Math.max(topK, 1), 12) });
    return (
      <div className="results-body" aria-busy="true">
        <p className="sr-only" role="status">
          Loading results
        </p>
        <ul className="results-grid" aria-hidden="true">
          {placeholders.map((_, index) => (
            <li className="skeleton-card" key={index}>
              <div className="skeleton-frame" />
              <div className="skeleton-line" />
              <div className="skeleton-line skeleton-line--short" />
            </li>
          ))}
        </ul>
      </div>
    );
  }

  if (error) {
    return (
      <div className="results-body">
        <div className="state-panel state-panel--error" role="alert">
          <h3 className="state-title">The search did not complete</h3>
          <p className="state-copy">{error}</p>
          <p className="state-copy">
            Check that the backend is running, then submit the query again.
          </p>
        </div>
      </div>
    );
  }

  if (results.length === 0) {
    if (searched) {
      return (
        <div className="results-body">
          <div className="state-panel">
            <h3 className="state-title">No close matches found</h3>
            <p className="state-copy">
              The collection returned no results for this query. Try another image, a different
              phrase, or add more images to the library.
            </p>
          </div>
        </div>
      );
    }
    return (
      <div className="results-body">
        <div className="state-panel">
          <h3 className="state-title">Nothing searched yet</h3>
          <p className="state-copy">
            Choose a query image or switch to Text, then run a search. You can also pick one of the
            sample images below to search with it directly.
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="results-body">
      <ul className="results-grid">
        {results.map((result, index) => (
          <ResultCard key={`${result.key}-${index}`} result={result} rank={index + 1} />
        ))}
      </ul>
    </div>
  );
}
