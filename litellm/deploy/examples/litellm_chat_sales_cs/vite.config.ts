import { defineConfig } from "vite";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  plugins: [tailwindcss()],
  esbuild: { jsx: "automatic" },
  server: { port: 5173, strictPort: true, proxy: { "/api": "http://127.0.0.1:8015" } },
});
