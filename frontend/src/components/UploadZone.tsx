import { useEffect, useId, useRef, useState } from 'react';
import type { ChangeEvent, DragEvent } from 'react';

interface UploadZoneProps {
  file: File | null;
  onFileChange: (file: File | null) => void;
  disabled?: boolean;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function UploadZone({ file, onFileChange, disabled = false }: UploadZoneProps) {
  const inputId = useId();
  const inputRef = useRef<HTMLInputElement>(null);
  const dragDepth = useRef(0);
  const [dragging, setDragging] = useState(false);
  const [rejected, setRejected] = useState<string | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);

  useEffect(() => {
    if (!file) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const acceptCandidate = (candidate: File | undefined) => {
    if (!candidate) return;
    if (!candidate.type.startsWith('image/')) {
      setRejected(`"${candidate.name}" is not an image. Choose a PNG, JPG, WebP, or GIF file.`);
      return;
    }
    setRejected(null);
    onFileChange(candidate);
  };

  const handleInputChange = (event: ChangeEvent<HTMLInputElement>) => {
    acceptCandidate(event.target.files?.[0]);
    event.target.value = '';
  };

  const handleDragEnter = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    if (disabled) return;
    dragDepth.current += 1;
    setDragging(true);
  };

  const handleDragOver = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    if (disabled) return;
    event.dataTransfer.dropEffect = 'copy';
  };

  const handleDragLeave = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    dragDepth.current = Math.max(0, dragDepth.current - 1);
    if (dragDepth.current === 0) setDragging(false);
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    dragDepth.current = 0;
    setDragging(false);
    if (disabled) return;
    acceptCandidate(event.dataTransfer.files?.[0]);
  };

  return (
    <div
      className="dropzone-shell"
      onDragEnter={handleDragEnter}
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
    >
      <input
        ref={inputRef}
        id={inputId}
        className="sr-only"
        type="file"
        accept="image/*"
        onChange={handleInputChange}
        disabled={disabled}
      />

      {file && previewUrl ? (
        <div className="preview">
          <div className="preview-frame">
            <img src={previewUrl} alt={`Selected query image: ${file.name}`} />
          </div>
          <div className="preview-meta">
            <span className="preview-name" title={file.name}>
              {file.name}
            </span>
            <span className="preview-size">{formatBytes(file.size)}</span>
          </div>
          <div className="preview-actions">
            <button
              type="button"
              className="button button--quiet"
              onClick={() => inputRef.current?.click()}
              disabled={disabled}
            >
              Replace image
            </button>
            <button
              type="button"
              className="button button--quiet"
              onClick={() => {
                setRejected(null);
                onFileChange(null);
              }}
              disabled={disabled}
            >
              Remove
            </button>
          </div>
        </div>
      ) : (
        <label
          htmlFor={inputId}
          className={`dropzone${dragging ? ' is-dragging' : ''}`}
          aria-label="Choose a query image or drop one here"
        >
          <span className="dropzone-title">
            {dragging ? 'Release to use this image' : 'Drop an image here'}
          </span>
          <span className="dropzone-hint">
            or <span className="dropzone-link">browse files</span>. PNG, JPG, WebP, or GIF.
          </span>
        </label>
      )}

      {rejected && (
        <p className="field-error" role="alert">
          {rejected}
        </p>
      )}
    </div>
  );
}
