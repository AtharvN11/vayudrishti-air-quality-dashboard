import path from 'node:path';
import { createRequire } from 'node:module';
import type { IncomingMessage, ServerResponse } from 'node:http';
import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';

const require = createRequire(import.meta.url);

function attachVercelStyleApi(middlewares: any) {
  const routes: Record<string, string> = {
    '/api/summary': path.resolve(__dirname, '..', 'api', 'summary.js'),
    '/api/metrics': path.resolve(__dirname, '..', 'api', 'metrics.js'),
    '/api/models': path.resolve(__dirname, '..', 'api', 'models.js'),
    '/api/predict': path.resolve(__dirname, '..', 'api', 'predict.js'),
  };

  middlewares.use((req: IncomingMessage & { query?: any; body?: any }, res: ServerResponse, next: () => void) => {
    const urlObj = new URL(req.url || '/', 'http://localhost');
    const handlerPath = routes[urlObj.pathname];
    if (!handlerPath) {
      return next();
    }

    const query: Record<string, string> = {};
    urlObj.searchParams.forEach((v, k) => {
      query[k] = v;
    });
    req.query = query;

    const wrappedRes = {
      status(code: number) {
        res.statusCode = code;
        return wrappedRes;
      },
      json(payload: any) {
        res.setHeader('Content-Type', 'application/json');
        res.end(JSON.stringify(payload));
        return wrappedRes;
      },
    };

    const invoke = () => {
      try {
        delete require.cache[handlerPath];
        const handler = require(handlerPath);
        handler(req, wrappedRes);
      } catch (err) {
        res.statusCode = 500;
        res.setHeader('Content-Type', 'application/json');
        res.end(JSON.stringify({ error: 'Local API execution error', detail: String(err) }));
      }
    };

    if (req.method === 'POST' || req.method === 'PUT') {
      let raw = '';
      req.on('data', (chunk) => {
        raw += chunk;
      });
      req.on('end', () => {
        try {
          req.body = raw ? JSON.parse(raw) : {};
        } catch {
          req.body = raw;
        }
        invoke();
      });
      return;
    }

    invoke();
  });
}

function localVercelApiPlugin(): Plugin {
  return {
    name: 'local-vercel-api',
    configureServer(server) {
      attachVercelStyleApi(server.middlewares);
    },
    configurePreviewServer(server) {
      attachVercelStyleApi(server.middlewares);
    },
  };
}

export default defineConfig({
  plugins: [react(), localVercelApiPlugin()],
  publicDir: '../public',
  server: {
    port: 5173,
    host: true,
  },
});
