export interface Health {
  status: string;
  images_indexed: number;
  model: string;
}

export interface SampleImage {
  key: string;
  url: string;
}

export interface SamplesResponse {
  samples: SampleImage[];
}

export interface SearchResult {
  key: string;
  url: string;
  score: number;
}

export interface SearchResponse {
  results: SearchResult[];
  top_k?: number;
  query?: string;
}

export interface IngestResponse {
  ingested: number;
  images_indexed: number;
  results: SearchResult[];
}

export class ApiError extends Error {
  status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

async function errorMessage(response: Response): Promise<string> {
  try {
    const payload: unknown = await response.json();
    if (payload && typeof payload === 'object') {
      const record = payload as Record<string, unknown>;
      if (typeof record.detail === 'string' && record.detail.trim()) return record.detail;
      if (typeof record.message === 'string' && record.message.trim()) return record.message;
    }
  } catch {
    // Fall through to the status line below.
  }
  const statusText = response.statusText ? ` ${response.statusText}` : '';
  return `Request failed (${response.status}${statusText}).`;
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(url, init);
  } catch {
    throw new ApiError('Could not reach the search service. Is the backend running?', 0);
  }
  if (!response.ok) {
    throw new ApiError(await errorMessage(response), response.status);
  }
  try {
    return (await response.json()) as T;
  } catch {
    throw new ApiError('The search service returned an unreadable response.', response.status);
  }
}

export function fetchHealth(): Promise<Health> {
  return request<Health>('/api/health');
}

export async function fetchSamples(): Promise<SampleImage[]> {
  const payload = await request<SamplesResponse>('/api/samples');
  return Array.isArray(payload.samples) ? payload.samples : [];
}

export function searchByImage(file: File, topK: number): Promise<SearchResponse> {
  const form = new FormData();
  form.append('file', file, file.name || 'query.png');
  form.append('top_k', String(topK));
  return request<SearchResponse>('/api/search', { method: 'POST', body: form });
}

export function searchByText(query: string, topK: number): Promise<SearchResponse> {
  return request<SearchResponse>('/api/search/text', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ query, top_k: topK }),
  });
}

export function ingestImages(files: File[]): Promise<IngestResponse> {
  const form = new FormData();
  for (const file of files) {
    form.append('files', file, file.name);
  }
  return request<IngestResponse>('/api/ingest', { method: 'POST', body: form });
}

export async function loadSampleAsFile(sample: SampleImage): Promise<File> {
  let response: Response;
  try {
    response = await fetch(sample.url);
  } catch {
    throw new ApiError('Could not reach the search service to load the sample.', 0);
  }
  if (!response.ok) {
    throw new ApiError(await errorMessage(response), response.status);
  }
  const blob = await response.blob();
  return new File([blob], keyToFilename(sample.key), { type: blob.type || 'image/jpeg' });
}

export function keyToFilename(key: string): string {
  const segments = key.split('/').filter(Boolean);
  const last = segments[segments.length - 1] ?? key;
  try {
    return decodeURIComponent(last);
  } catch {
    return last;
  }
}
