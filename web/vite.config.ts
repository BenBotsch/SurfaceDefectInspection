import { defineConfig } from 'vite';

export default defineConfig({
  // Relative URLs, so the build works under any GitHub Pages path.
  base: './',
  optimizeDeps: { exclude: ['onnxruntime-web'] },
});
