const STORAGE_KEY = 'omniclips_api_base';
const TOKEN_STORAGE_KEY = 'omniclips_api_token';

export function getApiToken() {
  try {
    const saved = window.sessionStorage.getItem(TOKEN_STORAGE_KEY);
    if (saved !== null && saved.trim() !== '') {
      return saved.trim();
    }
  } catch {
    // Ignore storage access errors in restricted contexts.
  }
  return '';
}

export function setApiToken(token) {
  const cleaned = (token || '').trim();
  try {
    if (!cleaned) {
      window.sessionStorage.removeItem(TOKEN_STORAGE_KEY);
    } else {
      window.sessionStorage.setItem(TOKEN_STORAGE_KEY, cleaned);
    }
  } catch {
    // Ignore storage access errors.
  }
  return cleaned;
}

export function safeExternalUrl(rawUrl) {
  if (!rawUrl) return null;
  try {
    const parsed = new URL(String(rawUrl).trim());
    if (parsed.protocol === 'http:' || parsed.protocol === 'https:') {
      return parsed.href;
    }
  } catch {
    // Invalid URL
  }
  return null;
}

export function getApiBase() {
  try {
    const saved = window.localStorage.getItem(STORAGE_KEY);
    if (saved !== null && saved.trim() !== '') {
      return saved.trim().replace(/\/+$/, '');
    }
  } catch {
    // Ignore storage access errors in restricted contexts.
  }
  const envBase = import.meta.env.VITE_API_BASE_URL || '';
  return envBase.trim().replace(/\/+$/, '');
}

export function setApiBase(url) {
  const cleaned = (url || '').trim().replace(/\/+$/, '');
  try {
    if (!cleaned) {
      window.localStorage.removeItem(STORAGE_KEY);
    } else {
      window.localStorage.setItem(STORAGE_KEY, cleaned);
    }
  } catch {
    // Ignore storage access errors.
  }
  return cleaned;
}

export function resolveMediaUrl(relativePath, cacheKey = null) {
  if (!relativePath) return '';
  if (/^https?:\/\//i.test(relativePath)) {
    return cacheKey ? `${relativePath}${relativePath.includes('?') ? '&' : '?'}v=${cacheKey}` : relativePath;
  }
  const base = getApiBase();
  const path = relativePath.startsWith('/') ? relativePath : `/${relativePath}`;
  let full = `${base}${path}`;
  if (cacheKey) {
    full = `${full}${full.includes('?') ? '&' : '?'}v=${cacheKey}`;
  }
  return full;
}

export function isRemoteStaticHost() {
  if (typeof window === 'undefined') return false;
  const host = (window.location.hostname || '').toLowerCase();
  const port = String(window.location.port || '');
  if (
    host === 'localhost' ||
    host === '127.0.0.1' ||
    host === '::1' ||
    host === '[::1]' ||
    port === '8000' ||
    port === '5173' ||
    port === '4173'
  ) {
    return false;
  }
  return true;
}

async function apiFetch(path, options = {}) {
  const base = getApiBase();
  if (!base && isRemoteStaticHost()) {
    throw new Error(
      'No Backend Tunnel URL configured yet. Click the Connection Pill in the top bar to connect your local tunnel.',
    );
  }
  const url = `${base}${path.startsWith('/') ? path : `/${path}`}`;
  const token = getApiToken();
  const headers = {
    Accept: 'application/json',
    'ngrok-skip-browser-warning': 'true',
    ...(token ? { Authorization: `Bearer ${token}` } : {}),
    ...(options.body !== undefined && !(options.body instanceof Blob)
      ? { 'Content-Type': 'application/json' }
      : {}),
    ...(options.headers || {}),
  };

  const res = await fetch(url, {
    ...options,
    headers,
  });

  const contentType = (res.headers.get('content-type') || '').toLowerCase();
  const text = await res.text();
  let data = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = text;
    }
  }
  if (!res.ok) {
    const detail =
      data && typeof data === 'object' && data.detail
        ? typeof data.detail === 'string'
          ? data.detail
          : JSON.stringify(data.detail)
        : `HTTP ${res.status} ${res.statusText}`;
    throw new Error(detail);
  }
  if (typeof data === 'string' || !contentType.includes('application/json')) {
    throw new Error('Endpoint returned HTML/text instead of JSON. Configure your Backend Tunnel URL.');
  }
  return data;
}

export const api = {
  health: async () => {
    const data = await apiFetch('/api/health');
    if (!data || typeof data !== 'object' || data.status !== 'ok') {
      throw new Error('Invalid health check payload');
    }
    return data;
  },
  systemStatus: () => apiFetch('/api/system/status'),
  fonts: (fontsDir = '') =>
    apiFetch(fontsDir ? `/api/fonts?fonts_dir=${encodeURIComponent(fontsDir)}` : '/api/fonts'),
  getConfig: () => apiFetch('/api/config'),
  patchConfig: (patch, persist = false) =>
    apiFetch(`/api/config?persist=${persist ? 'true' : 'false'}`, {
      method: 'PATCH',
      body: JSON.stringify(patch),
    }),
  getVocab: () => apiFetch('/api/vocab'),
  putVocab: (vocab) =>
    apiFetch('/api/vocab', {
      method: 'PUT',
      body: JSON.stringify(vocab),
    }),
  listLexicons: () => apiFetch('/api/lexicons'),
  saveLexicon: (name, payload) =>
    apiFetch(`/api/lexicons/${encodeURIComponent(name)}`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  getBrandingAssets: () => apiFetch('/api/branding/assets'),
  rerenderCompilation: (jobId, payload) =>
    apiFetch(`/api/jobs/${encodeURIComponent(jobId)}/compilation/rerender`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  probeVod: (url) =>
    apiFetch('/api/ingest/probe', {
      method: 'POST',
      body: JSON.stringify({ url }),
    }),
  listJobs: () => apiFetch('/api/jobs'),
  deleteJob: (jobId) => apiFetch(`/api/jobs/${encodeURIComponent(jobId)}`, { method: 'DELETE' }),
  deleteAllJobs: () => apiFetch('/api/jobs', { method: 'DELETE' }),
  runJob: (payload) =>
    apiFetch('/api/jobs/run', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  runStage: (jobId, stageName, dryRun = false) =>
    apiFetch(`/api/jobs/${encodeURIComponent(jobId)}/stages/${encodeURIComponent(stageName)}?dry_run=${dryRun}`, {
      method: 'POST',
    }),
  listTasks: () => apiFetch('/api/tasks'),
  getTasksOverview: () => apiFetch('/api/tasks/overview'),
  getTask: (taskId) => apiFetch(`/api/tasks/${encodeURIComponent(taskId)}`),
  killTask: (taskId) =>
    apiFetch(`/api/tasks/${encodeURIComponent(taskId)}/kill`, {
      method: 'POST',
    }),
  killAllInstances: (includeObs = true) =>
    apiFetch('/api/tasks/kill-all', {
      method: 'POST',
      body: JSON.stringify({ include_obs: Boolean(includeObs) }),
    }),
  killChildProcess: (pid) =>
    apiFetch(`/api/tasks/processes/${encodeURIComponent(pid)}/kill`, {
      method: 'POST',
    }),
  getManifest: (jobId) => apiFetch(`/api/jobs/${encodeURIComponent(jobId)}/manifest`),
  getTimeline: (jobId) => apiFetch(`/api/jobs/${encodeURIComponent(jobId)}/timeline`),
  getVodMetadata: (jobId) => apiFetch(`/api/jobs/${encodeURIComponent(jobId)}/vod-metadata`),
  getPublishReport: (jobId) => apiFetch(`/api/jobs/${encodeURIComponent(jobId)}/publish-report`),
  getSafeZone: (jobId, clipId, params = {}) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== null && (v !== '' || k === 'hook_text')) {
        qs.set(k, String(v));
      }
    });
    const suffix = qs.toString() ? `?${qs.toString()}` : '';
    return apiFetch(
      `/api/jobs/${encodeURIComponent(jobId)}/clips/${encodeURIComponent(clipId)}/safe-zone${suffix}`,
    );
  },
  updateClip: (jobId, clipId, payload) =>
    apiFetch(`/api/jobs/${encodeURIComponent(jobId)}/clips/${encodeURIComponent(clipId)}`, {
      method: 'PATCH',
      body: JSON.stringify(payload),
    }),
  rerenderClip: (jobId, clipId, payload) =>
    apiFetch(`/api/jobs/${encodeURIComponent(jobId)}/clips/${encodeURIComponent(clipId)}/rerender`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  getSubtitles: (jobId, clipId) =>
    apiFetch(`/api/jobs/${encodeURIComponent(jobId)}/clips/${encodeURIComponent(clipId)}/subtitles`),
  putSubtitles: (jobId, clipId, content) =>
    apiFetch(`/api/jobs/${encodeURIComponent(jobId)}/clips/${encodeURIComponent(clipId)}/subtitles`, {
      method: 'PUT',
      body: JSON.stringify({ content }),
    }),
  translateSubtitles: (jobId, clipId, targetLanguages, backend = 'local_glossary') =>
    apiFetch(`/api/jobs/${encodeURIComponent(jobId)}/clips/${encodeURIComponent(clipId)}/translate`, {
      method: 'POST',
      body: JSON.stringify({ target_languages: targetLanguages, backend }),
    }),
  exportNle: (jobId) =>
    apiFetch(`/api/jobs/${encodeURIComponent(jobId)}/exports/nle`, { method: 'POST' }),
  exportCompilation: (jobId) =>
    apiFetch(`/api/jobs/${encodeURIComponent(jobId)}/exports/compilation`, { method: 'POST' }),
  enhanceClip: (jobId, clipId, upscale = true, fps60 = true) =>
    apiFetch(
      `/api/jobs/${encodeURIComponent(jobId)}/clips/${encodeURIComponent(clipId)}/enhance?upscale=${upscale}&fps60=${fps60}`,
      { method: 'POST' },
    ),
  discover: (payload) =>
    apiFetch('/api/discovery', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  listDiscoverySnapshots: () => apiFetch('/api/discovery/snapshots'),
  getScoreboard: () => apiFetch('/api/scoreboard'),
  updateScoreboard: (clipUid, payload) =>
    apiFetch(`/api/scoreboard/${encodeURIComponent(clipUid)}`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  getTaste: () => apiFetch('/api/taste'),
  fitTaste: () => apiFetch('/api/taste/fit', { method: 'POST' }),
  resetTaste: (clearEdits = false) =>
    apiFetch(`/api/taste/reset?clear_edits=${clearEdits ? 'true' : 'false'}`, {
      method: 'POST',
    }),
  listPacks: () => apiFetch('/api/packs'),
  getPack: (packId) => apiFetch(`/api/packs/${encodeURIComponent(packId)}`),
  exportPack: (payload) =>
    apiFetch('/api/packs/export', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  importPack: (file, filename = '') => {
    const chosenName = filename || (file && file.name) || 'pack.ocpack.zip';
    const blob = file instanceof Blob ? file : new Blob([file]);
    return apiFetch(`/api/packs/import?filename=${encodeURIComponent(chosenName)}`, {
      method: 'POST',
      body: blob,
      headers: {
        'Content-Type': 'application/octet-stream',
      },
    });
  },
  applyPack: (packId, payload) =>
    apiFetch(`/api/packs/${encodeURIComponent(packId)}/apply`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  deletePack: (packId) =>
    apiFetch(`/api/packs/${encodeURIComponent(packId)}`, {
      method: 'DELETE',
    }),
  obsStatus: () => apiFetch('/api/obs/status'),
  obsStart: (payload = {}) =>
    apiFetch('/api/obs/start', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  obsStop: () => apiFetch('/api/obs/stop', { method: 'POST' }),
};

export function formatSec(sec) {
  if (sec === null || sec === undefined || Number.isNaN(Number(sec))) return '0:00';
  const total = Math.max(0, Number(sec));
  const hrs = Math.floor(total / 3600);
  const mins = Math.floor((total % 3600) / 60);
  const secs = Math.floor(total % 60);
  const tenths = Math.floor((total % 1) * 10);
  if (hrs > 0) {
    return `${hrs}:${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
  }
  return `${mins}:${String(secs).padStart(2, '0')}${tenths > 0 ? `.${tenths}` : ''}`;
}

export function formatBytes(bytes) {
  if (!bytes || bytes <= 0) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB'];
  let idx = 0;
  let val = Number(bytes);
  while (val >= 1024 && idx < units.length - 1) {
    val /= 1024;
    idx += 1;
  }
  return `${val.toFixed(val >= 100 || idx === 0 ? 0 : 1)} ${units[idx]}`;
}

export function buildSocialCaptionPack(clip, manifest) {
  const hook = (clip?.hook_text || clip?.title || '').trim();
  const creator = (manifest?.creator_name || '').trim();
  const suggested = (clip?.publish_check?.suggested_caption || '').trim();
  if (suggested && (!hook || suggested.includes(hook))) {
    return suggested;
  }
  const lines = [];
  if (hook) lines.push(hook);
  if (creator) lines.push(`Credit: ${creator}`);
  if (suggested) {
    const extraTags = suggested
      .split(/\s+/)
      .filter((tok) => tok.startsWith('#'))
      .join(' ');
    if (extraTags) lines.push(extraTags);
  }
  return lines.join('\n');
}
