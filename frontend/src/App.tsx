import { useCallback, useEffect, useRef, useState } from 'react';
import type { FormEvent, KeyboardEvent } from 'react';
import {
  fetchHealth,
  fetchSamples,
  ingestImages,
  keyToFilename,
  loadSampleAsFile,
  searchByImage,
  searchByText,
} from './api';
import type { Health, SampleImage, SearchResult } from './api';
import { IngestControl } from './components/IngestControl';
import { ResultsGrid } from './components/ResultsGrid';
import { SampleStrip } from './components/SampleStrip';
import { UploadZone } from './components/UploadZone';

type Mode = 'image' | 'text';
type SearchStatus = 'idle' | 'loading' | 'success' | 'error';
type Theme = 'light' | 'dark';

interface IngestFeedback {
  tone: 'ok' | 'error';
  text: string;
}

type SearchTarget = { mode: 'image'; file: File } | { mode: 'text'; query: string };

function readInitialTheme(): Theme {
  const current = document.documentElement.dataset.theme;
  return current === 'dark' ? 'dark' : 'light';
}

export default function App() {
  const [theme, setTheme] = useState<Theme>(readInitialTheme);
  const [health, setHealth] = useState<Health | null>(null);
  const [healthError, setHealthError] = useState(false);

  const [samples, setSamples] = useState<SampleImage[]>([]);
  const [samplesLoading, setSamplesLoading] = useState(true);
  const [samplesError, setSamplesError] = useState<string | null>(null);
  const [sampleLoadingKey, setSampleLoadingKey] = useState<string | null>(null);
  const [activeSampleKey, setActiveSampleKey] = useState<string | null>(null);

  const [mode, setMode] = useState<Mode>('image');
  const [file, setFile] = useState<File | null>(null);
  const [textQuery, setTextQuery] = useState('');
  const [topK, setTopK] = useState(6);

  const [results, setResults] = useState<SearchResult[]>([]);
  const [resultTopK, setResultTopK] = useState<number | null>(null);
  const [searchStatus, setSearchStatus] = useState<SearchStatus>('idle');
  const [searchError, setSearchError] = useState<string | null>(null);
  const [queryLabel, setQueryLabel] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState('Ready.');

  const [ingestBusy, setIngestBusy] = useState(false);
  const [ingestFeedback, setIngestFeedback] = useState<IngestFeedback | null>(null);

  const requestSeq = useRef(0);
  const formRef = useRef<HTMLFormElement>(null);
  const imageTabRef = useRef<HTMLButtonElement>(null);
  const textTabRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem('theme', theme);
    } catch {
      // Storage can be unavailable in private browsing; the theme still applies for this session.
    }
  }, [theme]);

  const refreshHealth = useCallback(async () => {
    try {
      const data = await fetchHealth();
      setHealth(data);
      setHealthError(false);
    } catch {
      setHealthError(true);
    }
  }, []);

  const refreshSamples = useCallback(async () => {
    setSamplesLoading(true);
    setSamplesError(null);
    try {
      const data = await fetchSamples();
      setSamples(data);
    } catch (error) {
      setSamplesError(
        error instanceof Error ? error.message : 'The sample list could not be loaded.',
      );
    } finally {
      setSamplesLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshHealth();
    void refreshSamples();
  }, [refreshHealth, refreshSamples]);

  const runSearch = async (target: SearchTarget) => {
    const seq = ++requestSeq.current;
    const label = target.mode === 'image' ? target.file.name : `"${target.query}"`;
    setSearchStatus('loading');
    setSearchError(null);
    setQueryLabel(label);
    setStatusMessage(
      target.mode === 'image'
        ? `Searching for images similar to ${target.file.name}.`
        : `Searching for ${target.query}.`,
    );

    try {
      const response =
        target.mode === 'image'
          ? await searchByImage(target.file, topK)
          : await searchByText(target.query, topK);
      if (seq !== requestSeq.current) return;
      const returned = response.results ?? [];
      setResults(returned);
      setResultTopK(typeof response.top_k === 'number' ? response.top_k : topK);
      setSearchStatus('success');
      const count = returned.length;
      setStatusMessage(`Search complete: ${count} result${count === 1 ? '' : 's'} returned.`);
    } catch (error) {
      if (seq !== requestSeq.current) return;
      const message = error instanceof Error ? error.message : 'The search request failed.';
      setResults([]);
      setResultTopK(null);
      setSearchError(message);
      setSearchStatus('error');
      setStatusMessage(`Search failed: ${message}`);
    }
  };

  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (searchStatus === 'loading') return;
    if (mode === 'image') {
      if (!file) return;
      void runSearch({ mode: 'image', file });
      return;
    }
    const query = textQuery.trim();
    if (!query) return;
    void runSearch({ mode: 'text', query });
  };

  const handleQueryFileChange = (nextFile: File | null) => {
    setActiveSampleKey(null);
    setFile(nextFile);
  };

  const handleSampleSelect = async (sample: SampleImage) => {
    const label = keyToFilename(sample.key);
    const seq = ++requestSeq.current;
    setSampleLoadingKey(sample.key);
    setSearchStatus('loading');
    setSearchError(null);
    setQueryLabel(label);
    setStatusMessage(`Loading sample ${label}.`);

    try {
      const sampleFile = await loadSampleAsFile(sample);
      if (seq !== requestSeq.current) return;
      setMode('image');
      setFile(sampleFile);
      setActiveSampleKey(sample.key);
      await runSearch({ mode: 'image', file: sampleFile });
    } catch (error) {
      if (seq !== requestSeq.current) return;
      const message = error instanceof Error ? error.message : 'The sample could not be loaded.';
      setResults([]);
      setResultTopK(null);
      setSearchError(message);
      setSearchStatus('error');
      setStatusMessage(`Sample failed to load: ${message}`);
    } finally {
      setSampleLoadingKey((current) => (current === sample.key ? null : current));
    }
  };

  const handleIngest = async (files: File[]) => {
    if (files.length === 0) return;
    setIngestBusy(true);
    setIngestFeedback(null);
    try {
      const response = await ingestImages(files);
      const added = response.ingested;
      setIngestFeedback({
        tone: 'ok',
        text: `Added ${added} image${added === 1 ? '' : 's'}. ${response.images_indexed.toLocaleString()} images are now indexed.`,
      });
      void refreshHealth();
      void refreshSamples();
    } catch (error) {
      const message = error instanceof Error ? error.message : 'The upload failed.';
      setIngestFeedback({ tone: 'error', text: `Could not add images: ${message}` });
    } finally {
      setIngestBusy(false);
    }
  };

  const handleTabKeyDown = (event: KeyboardEvent<HTMLButtonElement>) => {
    if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
    event.preventDefault();
    const nextMode: Mode = mode === 'image' ? 'text' : 'image';
    setMode(nextMode);
    (nextMode === 'image' ? imageTabRef : textTabRef).current?.focus();
  };

  const handleTextKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if ((event.metaKey || event.ctrlKey) && event.key === 'Enter') {
      event.preventDefault();
      formRef.current?.requestSubmit();
    }
  };

  const isLoading = searchStatus === 'loading';
  const canSubmit = !isLoading && (mode === 'image' ? Boolean(file) : textQuery.trim().length > 0);

  const statusState = healthError ? 'is-offline' : health ? 'is-online' : 'is-pending';
  const statusLabel = healthError
    ? 'Backend offline'
    : health
      ? `${health.images_indexed.toLocaleString()} images indexed`
      : 'Checking backend';

  return (
    <div className="page">
      <header className="site-header">
        <div className="header-inner">
          <div className="brand">
            <h1 className="wordmark">Image Search Engine</h1>
            <p className="tagline">
              Find visually similar images in a local collection, using an example image or a
              written description.
            </p>
          </div>
          <div className="header-tools">
            <div
              className={`index-status ${statusState}`}
              role="status"
              aria-live="polite"
            >
              <span className="status-dot" aria-hidden="true" />
              <span>{statusLabel}</span>
            </div>
            <button
              type="button"
              className="text-button"
              onClick={() => setTheme(theme === 'light' ? 'dark' : 'light')}
              aria-label={`Switch to ${theme === 'light' ? 'dark' : 'light'} theme`}
            >
              {theme === 'light' ? 'Dark theme' : 'Light theme'}
            </button>
          </div>
        </div>
      </header>

      <p className="sr-only" role="status" aria-live="polite">
        {statusMessage}
      </p>

      <main>
        <div className="workspace">
          <aside className="query-panel" aria-labelledby="query-title">
            <div className="section-head">
              <div>
                <p className="section-kicker">Query</p>
                <h2 id="query-title" className="section-title">
                  Compose a search
                </h2>
              </div>
            </div>

            <div className="mode-tabs" role="tablist" aria-label="Search mode">
              <button
                ref={imageTabRef}
                id="tab-image"
                type="button"
                role="tab"
                aria-selected={mode === 'image'}
                aria-controls="query-panel"
                tabIndex={mode === 'image' ? 0 : -1}
                className={`mode-tab${mode === 'image' ? ' is-active' : ''}`}
                onClick={() => setMode('image')}
                onKeyDown={handleTabKeyDown}
              >
                Image
              </button>
              <button
                ref={textTabRef}
                id="tab-text"
                type="button"
                role="tab"
                aria-selected={mode === 'text'}
                aria-controls="query-panel"
                tabIndex={mode === 'text' ? 0 : -1}
                className={`mode-tab${mode === 'text' ? ' is-active' : ''}`}
                onClick={() => setMode('text')}
                onKeyDown={handleTabKeyDown}
              >
                Text
              </button>
            </div>

            <form ref={formRef} className="query-form" onSubmit={handleSubmit} noValidate>
              <div
                id="query-panel"
                role="tabpanel"
                aria-labelledby={mode === 'image' ? 'tab-image' : 'tab-text'}
              >
                {mode === 'image' ? (
                  <div className="field">
                    <span className="field-label">Query image</span>
                    <UploadZone
                      file={file}
                      onFileChange={handleQueryFileChange}
                      disabled={isLoading}
                    />
                  </div>
                ) : (
                  <div className="field">
                    <label className="field-label" htmlFor="text-query">
                      Describe the image
                    </label>
                    <textarea
                      id="text-query"
                      className="text-input"
                      rows={4}
                      value={textQuery}
                      onChange={(event) => setTextQuery(event.target.value)}
                      onKeyDown={handleTextKeyDown}
                      placeholder="A golden retriever running along a beach at sunset"
                      disabled={isLoading}
                      aria-describedby="text-query-hint"
                    />
                    <p className="field-hint" id="text-query-hint">
                      Press <kbd>Ctrl</kbd> or <kbd>Cmd</kbd> and <kbd>Enter</kbd> to search.
                    </p>
                  </div>
                )}

                <div className="field" style={{ marginTop: 'var(--space-5)' }}>
                  <div className="field-head">
                    <label className="field-label" htmlFor="top-k">
                      Number of results
                    </label>
                    <output className="field-value" htmlFor="top-k">
                      {topK}
                    </output>
                  </div>
                  <input
                    id="top-k"
                    className="range-input"
                    type="range"
                    min={1}
                    max={12}
                    step={1}
                    value={topK}
                    onChange={(event) => setTopK(Number(event.target.value))}
                    aria-valuetext={`${topK} result${topK === 1 ? '' : 's'}`}
                  />
                  <div className="range-scale" aria-hidden="true">
                    <span>1</span>
                    <span>12</span>
                  </div>
                </div>

                <button
                  type="submit"
                  className="button button--primary"
                  disabled={!canSubmit}
                  style={{ marginTop: 'var(--space-5)' }}
                >
                  {isLoading ? (
                    <>
                      <span className="spinner" aria-hidden="true" />
                      Searching…
                    </>
                  ) : (
                    'Search collection'
                  )}
                </button>
              </div>
            </form>
          </aside>

          <section className="results-panel" aria-labelledby="results-title">
            <div className="section-head">
              <div>
                <p className="section-kicker">Results</p>
                <h2 id="results-title" className="section-title">
                  Closest matches
                </h2>
              </div>
              {searchStatus === 'success' && queryLabel && resultTopK !== null && (
                <p className="result-meta">
                  {results.length} of top {resultTopK} for {queryLabel}
                </p>
              )}
            </div>

            <ResultsGrid
              results={results}
              loading={isLoading}
              error={searchError}
              searched={searchStatus === 'success'}
              topK={topK}
            />
          </section>
        </div>

        <section className="library" aria-labelledby="library-title">
          <div className="section-head">
            <div>
              <p className="section-kicker">Library</p>
              <h2 id="library-title" className="section-title">
                Collection
              </h2>
            </div>
            <IngestControl busy={ingestBusy} onFiles={handleIngest} />
          </div>

          <SampleStrip
            samples={samples}
            loading={samplesLoading}
            error={samplesError}
            activeKey={activeSampleKey}
            busyKey={sampleLoadingKey}
            onSelect={(sample) => void handleSampleSelect(sample)}
          />

          <div className="ingest-feedback" role="status" aria-live="polite">
            {ingestFeedback && (
              <p className={`feedback feedback--${ingestFeedback.tone}`}>{ingestFeedback.text}</p>
            )}
          </div>
        </section>
      </main>

      <footer className="colophon">
        <span>Runs locally</span>
        <span aria-hidden="true">/</span>
        <span>FastAPI, Qdrant, CLIP ViT-B/32</span>
        {health?.model && (
          <>
            <span aria-hidden="true">/</span>
            <span>{health.model}</span>
          </>
        )}
      </footer>
    </div>
  );
}
