/*
 * Offline shell for "add to home screen". Network first, so a testing-stage update shows up on the next load;
 * the cache only answers when the network does not. Only this app's own GET requests are touched
 * (the WebSocket and /healthz are outside the scope and never cached).
 */
const CACHE = 'livecode-app-v50'; // keep WEB_VERSION in app.js in step
const SHELL = ['./', 'index.html', 'app.css', 'app.js', 'client.js', 'audio.js', 'opus.js', 'auth.js', 'waveform.js', 'admin.js', 'qr.js', 'memory.js', 'control.js', 'voiceprint.js', 'task-card.js', 'workspace-preview.js', 'service-calls.js', 'mode-prefs.js', 'voice-clone.js', 'i18n.js', 'i18n-en.js', 'capture-worklet.js',
  'playback-worklet.js', 'ui-icons.js', 'manifest.webmanifest', 'icons/icon.svg', 'icons/icon-192.png', 'icons/apple-touch-icon.png'];

self.addEventListener('install', event => {
  event.waitUntil(caches.open(CACHE).then(cache => cache.addAll(SHELL)).then(() => self.skipWaiting()));
});

self.addEventListener('activate', event => {
  event.waitUntil(
    caches.keys()
      .then(keys => Promise.all(keys.filter(key => key.startsWith('livecode-app-') && key !== CACHE)
        .map(key => caches.delete(key))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', event => {
  const request = event.request;
  if (request.method !== 'GET') return;
  const url = new URL(request.url);
  if (url.origin !== self.location.origin || !url.pathname.startsWith(new URL('./', self.location).pathname)) return;
  if (url.search) return; // nothing of ours has a query; never store one that might carry a credential
  event.respondWith(
    fetch(request)
      .then(response => {
        if (response.ok && response.type === 'basic') {
          const copy = response.clone();
          caches.open(CACHE).then(cache => cache.put(request, copy)).catch(() => undefined);
        }
        return response;
      })
      .catch(() => caches.match(request).then(hit => hit || caches.match('index.html')))
  );
});
