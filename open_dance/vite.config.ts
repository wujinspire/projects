import { cp } from 'node:fs/promises'
import { basename } from 'node:path'

import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

import { pair } from './api/pair'
import tracks from './src/tracks.json'

const published = new Set(tracks.map((song) => song.id))

export default defineConfig({
  build: {
    copyPublicDir: false,
    rollupOptions: {
      input: ['index.html', 'cn.html'],
      output: {
        manualChunks(id) {
          if (id.endsWith('/three/build/three.core.js')) return 'three-core'
        },
      },
    },
  },
  worker: { format: 'es' },
  optimizeDeps: { include: ['@mediapipe/tasks-vision'] },
  server: {
    watch: { ignored: ['**/.studio/**', '**/test-results/**', '**/playwright-report/**'] },
    fs: { deny: ['.env', '.env.*', '*.{crt,pem}', '**/.git/**', '**/.studio/**', '**/.vercel/**'] },
  },
  plugins: [
    react(),
    {
      name: 'published-media',
      apply: 'build',
      async writeBundle({ dir }) {
        await cp('public', dir!, {
          recursive: true,
          filter(path) {
            const asset = /^(\d+)\.(?:mp3|webp)$/.exec(basename(path))
            return !asset || published.has(Number(asset[1]))
          },
        })
      },
    },
    {
      name: 'local-pairing',
      configureServer(server) {
        server.middlewares.use((req, res, next) => {
          if (req.url?.startsWith('/vision/')) {
            req.url = req.url.split('?')[0]
            res.setHeader('Cache-Control', 'public, max-age=3600')
          }
          next()
        })
        server.middlewares.use('/api/pair', async (req, res) => {
          let body = ''
          for await (const chunk of req) body += chunk
          const response = await pair(
            new Request('http://localhost/api/pair', {
              method: req.method,
              headers: req.headers as HeadersInit,
              body: body || undefined,
            }),
          )
          res.writeHead(response.status, { 'Content-Type': 'application/json' })
          res.end(await response.text())
        })
      },
    },
  ],
})
