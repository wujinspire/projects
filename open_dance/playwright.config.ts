import { existsSync } from 'node:fs'
import { resolve } from 'node:path'

import { defineConfig } from '@playwright/test'

const baseURL = process.env.E2E_URL || 'http://127.0.0.1:5183'

export default defineConfig({
  testDir: './tests',
  testMatch:
    process.env.E2E_CATALOG === '1'
      ? '*.spec.ts'
      : ['game.spec.ts', 'duo.spec.ts', 'autoplay.spec.ts', 'language.spec.ts'],
  workers: 1,
  timeout: 60_000,
  expect: { timeout: 15_000 },
  globalSetup: './scripts/fixture.mjs',
  use: {
    baseURL,
    channel: existsSync('/Applications/Google Chrome.app') ? 'chrome' : undefined,
    launchOptions: {
      args: [
        '--use-fake-device-for-media-stream',
        '--use-file-for-fake-video-capture=' + resolve('.studio/pose.y4m'),
      ],
    },
  },
  webServer: process.env.E2E_URL
    ? undefined
    : {
        command: 'npm run dev -- --host 127.0.0.1 --port 5183 --strictPort',
        url: baseURL,
      },
})
