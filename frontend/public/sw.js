/* OmniClips Studio Service Worker — enables mobile/desktop OS finished-video notifications. */

self.addEventListener('install', (event) => {
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(self.clients.claim());
});

self.addEventListener('notificationclick', (event) => {
  event.notification.close();
  const jobId = (event.notification.data && event.notification.data.jobId) || '';

  event.waitUntil(
    self.clients.matchAll({ type: 'window', includeUncontrolled: true }).then((clientList) => {
      for (const client of clientList) {
        if ('focus' in client) {
          return client
            .focus()
            .then((focused) => {
              (focused || client).postMessage({ type: 'OMNICLIPS_OPEN_JOB', jobId });
              return focused;
            })
            .catch(() => {
              client.postMessage({ type: 'OMNICLIPS_OPEN_JOB', jobId });
              return undefined;
            });
        }
      }
      if (self.clients.openWindow) {
        const target = jobId ? `/?job=${encodeURIComponent(jobId)}` : '/';
        return self.clients.openWindow(target);
      }
      return undefined;
    }),
  );
});
