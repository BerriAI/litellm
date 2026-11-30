import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

// The console is served under /ui by the gateway itself (same origin); the build has no inline
// script and no inlined asset, so the CSP can stay `script-src 'self'`.
export default defineConfig({
  base: '/ui/',
  plugins: [react()],
  build: {
    outDir: 'dist',
    assetsDir: 'assets',
    assetsInlineLimit: 0,
    sourcemap: false,
    modulePreload: { polyfill: false },
  },
});
