import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import path from 'node:path'
import { defineConfig, loadEnv } from 'vite'

export default defineConfig(({ mode }) => {
  const rootDir = import.meta.dirname
  const env = loadEnv(mode, rootDir, '')
  const proxyTarget = env.VITE_PROXY_TARGET || 'http://127.0.0.1:8000'

  return {
    root: rootDir,
    envDir: rootDir,
    plugins: [react(), tailwindcss()],
    resolve: {
      alias: {
        '@': path.resolve(rootDir, './src'),
      },
    },
    build: {
      rolldownOptions: {
        output: {
          codeSplitting: {
            groups: [
              { name: 'vendor-react', test: /node_modules[\\/](react|react-dom|react-router)/ },
              { name: 'vendor-charts', test: /node_modules[\\/]recharts/ },
              { name: 'vendor-motion', test: /node_modules[\\/]framer-motion/ },
              { name: 'vendor-query', test: /node_modules[\\/]@tanstack/ },
            ],
          },
        },
      },
    },
    server: {
      port: 5173,
      strictPort: true,
      proxy: {
        '/api': {
          target: proxyTarget,
          changeOrigin: false,
          ws: true,
        },
      },
    },
  }
})
