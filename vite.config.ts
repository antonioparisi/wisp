import { defineConfig } from "vite";

export default defineConfig({
  clearScreen: false,
  server: { port: 1420, strictPort: true },
  build: {
    outDir: "dist",
    rollupOptions: {
      input: {
        indicator: "indicator.html",
        meeting: "meeting.html",
        onboarding: "onboarding.html",
        settings: "settings.html",
      }
    }
  }
});
