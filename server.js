import express from 'express';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const PORT = Number(process.env.PORT) || 8080;
const HOST = process.env.K_SERVICE ? '0.0.0.0' : '127.0.0.1';

app.disable('x-powered-by');

app.use((req, res, next) => {
  res.setHeader('Permissions-Policy', 'camera=(self)');
  res.setHeader('X-Content-Type-Options', 'nosniff');
  next();
});

// Serve pre-compressed GNM-v4 binary with zero server-side compression overhead
const gnmBinGzPath = path.join(__dirname, 'public', 'gnm_v4_openxr.bin.gz');
app.get('/gnm_v4_openxr.bin', (req, res) => {
  if (!fs.existsSync(gnmBinGzPath)) {
    return res.status(404).send('GNM-v4 model asset not found');
  }
  const acceptEncoding = req.headers['accept-encoding'] || '';
  res.setHeader('Content-Type', 'application/octet-stream');
  res.setHeader('Cache-Control', 'public, max-age=86400');
  if (acceptEncoding.includes('gzip')) {
    res.setHeader('Content-Encoding', 'gzip');
    res.setHeader('Vary', 'Accept-Encoding');
    return fs.createReadStream(gnmBinGzPath).pipe(res);
  }
  return fs.createReadStream(gnmBinGzPath).pipe(zlib.createGunzip()).pipe(res);
});

// Serve Three.js & MediaPipe Tasks Vision directly from node_modules for zero CDN dependency
app.use(
  '/vendor/three',
  express.static(path.join(__dirname, 'node_modules', 'three'), {
    maxAge: '7d',
    immutable: true,
  })
);

app.use(
  '/vendor/mediapipe',
  express.static(path.join(__dirname, 'node_modules', '@mediapipe', 'tasks-vision'), {
    maxAge: '7d',
    immutable: true,
  })
);

// Serve static public assets
app.use(
  express.static(path.join(__dirname, 'public'), {
    setHeaders(res, filePath) {
      if (filePath.endsWith('.task') || filePath.endsWith('.json')) {
        res.setHeader('Cache-Control', 'public, max-age=86400');
      } else {
        res.setHeader('Cache-Control', 'no-cache');
      }
    },
  })
);

app.get('/healthz', (_req, res) => {
  res.json({ ok: true });
});

app.get('*', (_req, res) => {
  res.sendFile(path.join(__dirname, 'public', 'index.html'));
});

app.listen(PORT, HOST, () => {
  console.log(`GNM Face Studio listening at http://localhost:${PORT}`);
});
