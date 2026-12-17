import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    proxy: {
      '/api': { target: 'http://127.0.0.1:8096', changeOrigin: true },
      '/v1': { target: 'http://127.0.0.1:8096', changeOrigin: true },
      '/health': { target: 'http://127.0.0.1:8096', changeOrigin: true },
      '/metrics': { target: 'http://127.0.0.1:8096', changeOrigin: true },
    },
  },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    sourcemap: false,
    rollupOptions: {
      output: {
        manualChunks: {
          vendor: ['react', 'react-dom', 'lucide-react'],
          markdown: ['marked', 'highlight.js'],
          openui: ['@openuidev/react-lang', '@openuidev/react-ui'],
        },
      },
    },
  },
});
