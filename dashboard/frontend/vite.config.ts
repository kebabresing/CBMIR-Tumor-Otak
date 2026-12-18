import { fileURLToPath, URL } from "node:url";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig(({ mode }) => {
  const isStatic = mode === "static" || process.env.VITE_STATIC_MODE === "true";
  return {
    base: isStatic ? "./" : "/",
    plugins: [react(), tailwindcss()],
    resolve: {
      alias: {
        "@": fileURLToPath(new URL("./src", import.meta.url)),
      },
    },
    server: {
      port: 5173,
      proxy: {
        "/api": {
          target: "http://127.0.0.1:8000",
          changeOrigin: true,
        },
      },
    },
    build: {
      outDir: isStatic ? "../hf_space" : "dist",
      emptyOutDir: true,
      target: "es2022",
      cssCodeSplit: true,
      rollupOptions: {
        output: {
          manualChunks(id) {
            if (id.includes("node_modules/react/") || id.includes("node_modules/react-dom/")) {
              return "react-vendor";
            }
            if (id.includes("node_modules/@ui-sdk/")) {
              return "ui-sdk";
            }
            if (id.includes("node_modules/three/")) {
              return "three-vendor";
            }
            if (id.includes("/src/components/liquid-glass/") || id.includes("\\src\\components\\liquid-glass\\")) {
              return "liquid-glass";
            }
            return undefined;
          },
        },
      },
    },
  };
});
