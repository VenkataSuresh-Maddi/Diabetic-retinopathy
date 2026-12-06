import React, { useEffect, useRef, useState } from 'react';
import { Activity, ArrowRight, CircleHelp, Eye, FlaskConical, ImagePlus, RotateCcw, ScanLine, X } from 'lucide-react';
import { fetchModelStatus, requestPrediction } from './api.js';

// Keep the browser limits in sync with backend/inference.py.
// The backend also checks the decoded dimensions and the real image format.
const MAX_BYTES = 10 * 1024 * 1024;

function ModelStatus({ status }) {
  // The label communicates readiness even without the colored indicator.
  const labels = {
    checking: 'Checking model',
    ready: 'Model ready',
    unavailable: 'Checkpoint unavailable',
    offline: 'API unavailable',
  };
  return (
    <span className={`model-status ${status}`} role="status">
      <span className="status-dot" />{labels[status]}
    </span>
  );
}

function Results({ result, busy }) {
  if (busy || !result) {
    return (
      <div className="result-empty" aria-live="polite" aria-busy={busy}>
        <div className="icon-tile"><ScanLine size={24} aria-hidden="true" /></div>
        <h3>{busy ? 'Analyzing the image…' : 'No analysis yet'}</h3>
        <p>{busy ? 'RetinaFusion is calculating the five grade scores.' : 'The predicted grade and score breakdown will appear here.'}</p>
      </div>
    );
  }

  // Keep the five bars in grade order. Convert scores to percentages for display.
  return (
    <div className="results" aria-live="polite">
      <div className="prediction">
        <span className="grade-chip">Grade {result.grade}</span>
        <h3>{result.label}</h3>
      </div>
      <div className="score-heading">Model scores</div>
      <ul className="scores">
        {result.scores.map(({ grade, label, score }) => (
          <li className={grade === result.grade ? 'selected-score' : ''} key={grade}>
            <span>{grade} · {label}</span>
            <span className="score-value">{(score * 100).toFixed(1)}%</span>
            <div className="score-track" aria-hidden="true">
              <div style={{ width: `${score * 100}%` }} />
            </div>
          </li>
        ))}
      </ul>
    </div>
  );
}

export default function App() {
  const [status, setStatus] = useState('checking');
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState('');
  const [dragging, setDragging] = useState(false);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [statusAttempt, setStatusAttempt] = useState(0);
  const fileInput = useRef(null);

  useEffect(() => {
    // Cancel the health request if the page unmounts or a new check starts.
    const controller = new AbortController();
    fetchModelStatus(controller.signal)
      .then((ready) => setStatus(ready ? 'ready' : 'unavailable'))
      .catch((failure) => {
        if (failure.name !== 'AbortError') setStatus('offline');
      });
    return () => controller.abort();
  }, [statusAttempt]);

  useEffect(() => {
    // A local object URL previews the image before it is sent to the server.
    if (!file) {
      setPreview('');
      return;
    }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  function chooseFile(nextFile) {
    if (!nextFile || busy) return;
    setResult(null);
    setError('');
    setFile(null);
    if (!/\.(png|jpe?g)$/i.test(nextFile.name)) {
      setError('Choose a PNG or JPEG image.');
      return;
    }
    if (!nextFile.size || nextFile.size > MAX_BYTES) {
      setError('Choose a nonempty image no larger than 10 MiB.');
      return;
    }
    setFile(nextFile);
  }

  function handleFileChange(event) {
    chooseFile(event.target.files[0]);
    // Reset the native control so reselecting the same file fires a change event.
    event.target.value = '';
  }

  function handleDrop(event) {
    event.preventDefault();
    setDragging(false);
    chooseFile(event.dataTransfer.files[0]);
  }

  function handleRemove() {
    setFile(null);
    setResult(null);
    setError('');
  }

  function retryStatus() {
    setStatus('checking');
    setStatusAttempt((count) => count + 1);
  }

  async function analyzeImage(event) {
    event.preventDefault();
    if (!file || busy || status !== 'ready') return;
    setBusy(true);
    setError('');
    setResult(null);
    try {
      setResult(await requestPrediction(file));
    } catch (failure) {
      setError(failure.message);
      retryStatus();
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      {/* The header shows the project identity and current API readiness. */}
      <header className="topbar">
        <div className="shell topbar-inner">
          <div className="brand"><span className="brand-mark"><Eye size={23} aria-hidden="true" /></span>RetinaFusion</div>
          <ModelStatus status={status} />
        </div>
      </header>

      <main className="shell main">
        <section className="intro" aria-labelledby="page-title">
          <div className="intro-copy">
            <span className="context"><FlaskConical size={15} aria-hidden="true" /> Research workspace</span>
            <h1 id="page-title">Fundus image analysis</h1>
            <p>Upload a retinal fundus image to estimate its diabetic retinopathy grade with RetinaFusion.</p>
          </div>
          {/* CSS rings provide a decorative scan motif without displaying a patient image. */}
          <div className="scan-motif" aria-hidden="true">
            <div className="scan-ring" /><div className="scan-ring" /><div className="scan-ring" />
            <Activity size={112} strokeWidth={1} />
          </div>
        </section>

        <div className="workspace">
          <section className="panel" aria-labelledby="upload-title">
            <div className="panel-heading">
              <div className="icon-tile small"><ImagePlus size={19} aria-hidden="true" /></div>
              <div>
                <h2 id="upload-title">Upload image</h2>
                <p>Choose a raw retinal fundus image. Ben Graham preprocessing runs automatically.</p>
              </div>
            </div>
            <form className="upload-form" onSubmit={analyzeImage}>
              <input ref={fileInput} type="file" accept=".png,.jpg,.jpeg" onChange={handleFileChange} hidden />
              {file ? (
                <div className="preview">
                  <img src={preview || undefined} alt="Selected fundus image preview" />
                  <span title={file.name}>{file.name}</span>
                  <button type="button" className="remove" aria-label="Remove image" onClick={handleRemove} disabled={busy}><X size={18} /></button>
                </div>
              ) : (
                <div
                  className={`drop-zone${dragging ? ' dragging' : ''}`}
                  onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
                  onDragLeave={(event) => {
                    if (!event.currentTarget.contains(event.relatedTarget)) setDragging(false);
                  }}
                  onDrop={handleDrop}
                >
                  <div className="icon-tile"><ImagePlus size={23} aria-hidden="true" /></div>
                  <strong>Drop an image here</strong>
                  <p>PNG or JPEG · Up to 10 MiB</p>
                  <button type="button" className="browse" onClick={() => fileInput.current.click()}>Browse files</button>
                </div>
              )}
              {error && <p className="error" role="alert">{error}</p>}
              <button className="primary" type="submit" disabled={!file || busy || status !== 'ready'}>
                {busy ? 'Analyzing…' : 'Analyze image'} <ArrowRight size={18} aria-hidden="true" />
              </button>
              {(status === 'unavailable' || status === 'offline') && (
                <div className="connection-note">
                  <span>{status === 'unavailable' ? 'Configure your checkpoint and restart FastAPI.' : 'Start the FastAPI server to run analysis.'}</span>
                  <button type="button" onClick={retryStatus}><RotateCcw size={13} aria-hidden="true" /> Recheck</button>
                </div>
              )}
            </form>
          </section>

          <section className="panel result-panel" aria-labelledby="result-title">
            <div className="panel-heading">
              <div className="icon-tile small"><Activity size={19} aria-hidden="true" /></div>
              <div>
                <h2 id="result-title">Analysis results</h2>
                <p>Predicted grade and five model scores.</p>
              </div>
            </div>
            <Results result={result} busy={busy} />
          </section>
        </div>

        <footer className="footnote">
          <CircleHelp size={17} aria-hidden="true" />
          <span>For research use only. A qualified eye-care professional should make clinical decisions.</span>
        </footer>
      </main>
    </>
  );
}
