import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

import { pair } from './api/pair'

export default defineConfig({
  worker: { format: 'es' },
  optimizeDeps: { include: ['@mediapipe/tasks-vision'] },
  server: {
    fs: { deny: ['.env', '.env.*', '*.{crt,pem}', '**/.git/**', '**/.studio/**', '**/.vercel/**'] },
  },
  plugins: [
    react(),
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
