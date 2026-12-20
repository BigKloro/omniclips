const SOUND_STORAGE_KEY = 'omniclips_notif_sound';
const NOTIFIED_TASKS_KEY = 'omniclips_notified_tasks';

let swRegistrationPromise = null;

export function registerNotificationServiceWorker() {
  if (typeof window === 'undefined' || !('serviceWorker' in navigator)) {
    return Promise.resolve(null);
  }
  if (!swRegistrationPromise) {
    swRegistrationPromise = navigator.serviceWorker
      .register('/sw.js', { scope: '/' })
      .catch(() => {
        swRegistrationPromise = null;
        return null;
      });
  }
  return swRegistrationPromise;
}

export function getNotificationPermission() {
  if (typeof window === 'undefined' || !('Notification' in window)) {
    return 'unsupported';
  }
  return Notification.permission;
}

export async function requestNotificationPermission() {
  if (typeof window === 'undefined' || !('Notification' in window)) {
    return 'unsupported';
  }
  try {
    return await Notification.requestPermission();
  } catch {
    return Notification.permission || 'default';
  }
}

export function getSoundEnabled() {
  try {
    const raw = window.localStorage.getItem(SOUND_STORAGE_KEY);
    return raw === null ? true : raw === 'true';
  } catch {
    return true;
  }
}

export function setSoundEnabled(enabled) {
  try {
    window.localStorage.setItem(SOUND_STORAGE_KEY, enabled ? 'true' : 'false');
  } catch {
    // Ignore storage access errors.
  }
}

function loadNotifiedSet() {
  try {
    const raw = window.localStorage.getItem(NOTIFIED_TASKS_KEY);
    const arr = raw ? JSON.parse(raw) : [];
    return Array.isArray(arr) ? arr : [];
  } catch {
    return [];
  }
}

export function hasNotifiedTask(taskId) {
  if (!taskId) return false;
  return loadNotifiedSet().includes(taskId);
}

export function markTaskNotified(taskId) {
  if (!taskId) return;
  try {
    const list = loadNotifiedSet().filter((id) => id !== taskId);
    list.push(taskId);
    window.localStorage.setItem(NOTIFIED_TASKS_KEY, JSON.stringify(list.slice(-60)));
  } catch {
    // Ignore storage access errors.
  }
}

export function isIosSafariNotStandalone() {
  if (typeof window === 'undefined') return false;
  const ua = window.navigator?.userAgent || '';
  const isIos = /iPad|iPhone|iPod/.test(ua) || (ua.includes('Mac') && 'ontouchend' in document);
  const standalone =
    window.matchMedia?.('(display-mode: standalone)')?.matches ||
    window.navigator?.standalone === true;
  return isIos && !standalone;
}

export function playCompletionChime(ok = true) {
  if (typeof window === 'undefined') return;
  try {
    if ('vibrate' in navigator) {
      navigator.vibrate(ok ? [160, 80, 160] : [240, 100, 240]);
    }
  } catch {
    // Ignore vibration permission restrictions.
  }
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;
    const ctx = new AudioCtx();
    const notes = ok ? [587.33, 880.0] : [349.23, 277.18];
    const startAt = ctx.currentTime;
    notes.forEach((freq, idx) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(freq, startAt + idx * 0.14);
      gain.gain.setValueAtTime(0.001, startAt + idx * 0.14);
      gain.gain.exponentialRampToValueAtTime(0.11, startAt + idx * 0.14 + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.001, startAt + idx * 0.14 + 0.24);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(startAt + idx * 0.14);
      osc.stop(startAt + idx * 0.14 + 0.26);
    });
    setTimeout(() => {
      ctx.close().catch(() => {});
    }, 800);
  } catch {
    // AudioContext may be blocked prior to user interaction.
  }
}

export async function showOsNotification({ title, body, tag, jobId = '', ok = true }) {
  if (getNotificationPermission() !== 'granted') return false;

  const options = {
    body,
    icon: '/icon-192.png',
    badge: '/icon-192.png',
    tag: tag || `omniclips-${jobId || Date.now()}`,
    renotify: true,
    vibrate: ok ? [180, 80, 180] : [260, 100, 260],
    data: { jobId },
  };

  if ('serviceWorker' in navigator) {
    try {
      await registerNotificationServiceWorker();
      const reg = await Promise.race([
        navigator.serviceWorker.ready,
        new Promise((resolve) => setTimeout(() => resolve(null), 1500)),
      ]);
      if (reg && typeof reg.showNotification === 'function') {
        await reg.showNotification(title, options);
        return true;
      }
    } catch {
      // Fall back to window Notification below.
    }
  }

  try {
    const n = new Notification(title, options);
    n.onclick = () => {
      window.focus();
      if (jobId) {
        window.dispatchEvent(new CustomEvent('omniclips-open-job', { detail: { jobId } }));
      }
      n.close();
    };
    return true;
  } catch {
    return false;
  }
}

export function buildNotificationCopy({ jobId, ok, clipCount, hasCompilation, error }) {
  const title = ok ? 'OmniClips: Video finished!' : 'OmniClips: Pipeline failed';
  let body;
  if (ok) {
    const parts = [];
    if (typeof clipCount === 'number' && clipCount > 0) {
      parts.push(`${clipCount} clip${clipCount === 1 ? '' : 's'}`);
    }
    if (hasCompilation) {
      parts.push('compilation reel');
    }
    const summary = parts.length ? `${parts.join(' + ')} ready` : 'Finished rendering';
    body = `${jobId} · ${summary}. Tap to open in Clip Studio.`;
  } else {
    body = `${jobId}: ${error || 'Pipeline failed'}`;
  }
  return { title, body };
}

export async function dispatchVideoNotification({
  taskId,
  jobId,
  ok = true,
  clipCount,
  hasCompilation = false,
  error = '',
  soundEnabled = true,
  force = false,
}) {
  if (taskId && !force && hasNotifiedTask(taskId)) {
    return { dispatched: false, osShown: false, title: '', body: '' };
  }
  if (taskId && !force) {
    markTaskNotified(taskId);
  }

  const { title, body } = buildNotificationCopy({ jobId, ok, clipCount, hasCompilation, error });
  const osShown = await showOsNotification({
    title,
    body,
    tag: `omniclips-${taskId || jobId || 'alert'}`,
    jobId,
    ok,
  });

  if (soundEnabled) {
    playCompletionChime(ok);
  }

  return { dispatched: true, osShown, title, body };
}
