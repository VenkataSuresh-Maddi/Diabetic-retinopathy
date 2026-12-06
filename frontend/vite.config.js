import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// During development, forward API calls to the local FastAPI server.
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: { '/api': 'http://127.0.0.1:8000' },
  },
});
