import { defineConfig } from "vite";

// GitHub Pages（https://<user>.github.io/KnotLab/）でも動くよう相対パスで出力する
export default defineConfig({
  base: "./",
  build: { outDir: "dist", target: "es2022" },
});
