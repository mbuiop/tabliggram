/* Service Worker — رادار تحلیل کریپتو
   وظایف: ۱) قابل‌نصب بودن (PWA)  ۲) اعلان Push  ۳) باز شدن سریع و حالت آفلاین */
const VER = 'radar-v2';
const SHELL = ['./', 'manifest.json', 'icons/icon-192.png', 'icons/icon-512.png'];

self.addEventListener('install', e => {
  e.waitUntil(
    caches.open(VER).then(c => c.addAll(SHELL)).catch(() => {}).then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', e => {
  e.waitUntil(
    caches.keys()
      .then(keys => Promise.all(keys.filter(k => k !== VER).map(k => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

/* فقط فایل‌های همین سایت؛ درخواست‌های API/Supabase/بازار دست نمی‌خورند */
self.addEventListener('fetch', e => {
  const req = e.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;

  // صفحه: اول شبکه (همیشه آخرین نسخه)، اگر آفلاین بود از کش
  if (req.mode === 'navigate') {
    e.respondWith(
      fetch(req).then(res => {
        const copy = res.clone();
        caches.open(VER).then(c => c.put('./', copy)).catch(() => {});
        return res;
      }).catch(() => caches.match('./'))
    );
    return;
  }

  // آیکون‌ها و مانیفست: اول کش، پشت‌صحنه به‌روزرسانی
  if (/\/(icons\/|manifest\.json|favicon)/.test(url.pathname)) {
    e.respondWith(
      caches.match(req).then(hit => {
        const net = fetch(req).then(res => {
          const copy = res.clone();
          caches.open(VER).then(c => c.put(req, copy)).catch(() => {});
          return res;
        }).catch(() => hit);
        return hit || net;
      })
    );
  }
});

/* دریافت اعلان (پیام مدیریت، امتیاز، هشدارها) */
self.addEventListener('push', e => {
  let d = {};
  try { d = e.data ? e.data.json() : {}; }
  catch (_) { d = { body: e.data ? e.data.text() : '' }; }
  const title = d.title || 'رادار تحلیل کریپتو';
  e.waitUntil(self.registration.showNotification(title, {
    body: d.body || d.message || '',
    icon: 'icons/icon-192.png',
    badge: 'icons/icon-192.png',
    tag: d.tag || ('radar-' + Date.now()),
    renotify: true,
    lang: 'fa',
    dir: 'rtl',
    vibrate: [150, 80, 150],
    data: { url: d.url || self.registration.scope }
  }));
});

/* با لمس اعلان، برنامه باز می‌شود (یا اگر باز بود، جلو می‌آید) */
self.addEventListener('notificationclick', e => {
  e.notification.close();
  const target = (e.notification.data && e.notification.data.url) || self.registration.scope;
  e.waitUntil(
    self.clients.matchAll({ type: 'window', includeUncontrolled: true }).then(list => {
      for (const c of list) {
        if (c.url.split('#')[0] === target.split('#')[0] && 'focus' in c) return c.focus();
      }
      return self.clients.openWindow(target);
    })
  );
});
