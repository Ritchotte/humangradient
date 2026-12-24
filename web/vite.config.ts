import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

export default defineConfig({
  plugins: [react()],
  // Three.js is about 1 MB. It only loads on the brain page, so I'm fine with that.
  build: { chunkSizeWarningLimit: 1100 },
})
