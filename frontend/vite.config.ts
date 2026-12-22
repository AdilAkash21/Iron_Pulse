import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig(({ mode }) => {
  const { VITE_API_PROXY_TARGET } = loadEnv(mode, '.', 'VITE_')
  const backendTarget = VITE_API_PROXY_TARGET || 'http://127.0.0.1:8000'

  return {
    plugins: [react()],
    server: {
      host: '0.0.0.0',
      port: 5173,
      proxy: {
        '/api': {
          target: backendTarget,
          changeOrigin: true,
          ws: true,
        },
        '/reports': {
          target: backendTarget,
          changeOrigin: true,
        },
        '/training-csvs': {
          target: backendTarget,
          changeOrigin: true,
        },
      },
    },
  }
})
