import { defineConfig } from '@playwright/test';

export default defineConfig({
  testDir: 'e2e',
  timeout: 120_000,
  // The first load fetches about 26 MB of runtime and model.
  expect: { timeout: 60_000 },
  use: { baseURL: 'http://127.0.0.1:4179' },
  webServer: {
    command: 'npm run preview -- --host 127.0.0.1',
    url: 'http://127.0.0.1:4179',
    reuseExistingServer: false,
  },
});
