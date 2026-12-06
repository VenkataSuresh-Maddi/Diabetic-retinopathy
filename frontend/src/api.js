// Read readiness separately so the page can explain why analysis is unavailable.
export async function fetchModelStatus(signal) {
  const response = await fetch('/api/health', { signal });
  if (!response.ok) throw new Error('The API is unreachable.');
  return (await response.json()).model_ready;
}

// The form field name must match the UploadFile argument in backend/main.py.
export async function requestPrediction(file) {
  const body = new FormData();
  body.append('image', file);
  // Every website upload needs the APTOS Ben Graham preprocessing.
  body.append('image_kind', 'raw');
  const response = await fetch('/api/predict', { method: 'POST', body });
  const data = await response.json().catch(() => null);
  if (!response.ok || !data) {
    throw new Error(
      typeof data?.detail === 'string' ? data.detail : 'Analysis failed. Please try again.',
    );
  }
  return data;
}
