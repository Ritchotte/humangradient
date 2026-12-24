import { defineConfig, devices } from '@playwright/test'

const DATABASE_URL = process.env.TEST_DATABASE_URL ?? 'postgresql://localhost/human_gradient_test'

// Seeding deletes whatever was there, so this can't point at a real database.
if (!DATABASE_URL.endsWith('_test')) throw new Error('TEST_DATABASE_URL must end in _test')

export const ADMIN_TOKEN = 'only for the browser test'

export default defineConfig({
  testDir: 'e2e',
  timeout: 60_000,
  retries: 0,
  use: {
    ...devices['Pixel 7'],
    baseURL: 'http://localhost:4173',
    trace: 'retain-on-failure',
    launchOptions: {
      executablePath: process.env.CHROMIUM_PATH,
      args: ['--enable-unsafe-swiftshader'], // draws 3D without a graphics card
    },
  },
  webServer: [
    {
      // The real API and worker, with the pretend model.
      command:
        'python -m api.seed && (python -m worker.run & python -m uvicorn api.main:app --port 8000)',
      cwd: '..',
      url: 'http://localhost:8000/health',
      env: { DATABASE_URL, ADMIN_TOKEN, SITE_ORIGIN: 'http://localhost:4173' },
    },
    { command: 'npm run build && npm run preview -- --port 4173', url: 'http://localhost:4173' },
  ],
})
