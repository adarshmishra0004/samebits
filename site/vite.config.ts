import { defineConfig } from "vite";

// base "./" keeps every URL relative, so the built bundle works from any sub-path of a static host
// (a personal website) and from file-less servers like `vite preview`.
export default defineConfig({
  base: "./",
  build: { target: "es2022", chunkSizeWarningLimit: 4000, assetsInlineLimit: 0 },
  server: { host: "127.0.0.1", port: 5173 },
  preview: { host: "127.0.0.1", port: 4173 },
});
