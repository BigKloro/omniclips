import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity,
  BarChart3,
  Bell,
  BookOpen,
  CheckCircle2,
  Compass,
  Cpu,
  FolderKanban,
  Home,
  Moon,
  Scissors,
  Sun,
  Volume2,
  VolumeX,
  WifiOff,
  XCircle,
} from 'lucide-react';
import { api, getApiBase, isRemoteStaticHost, resolveMediaUrl } from './api/client';
import {
  dispatchVideoNotification,
  getNotificationPermission,
  getSoundEnabled,
  hasNotifiedTask,
  isIosSafariNotStandalone,
  registerNotificationServiceWorker,
  requestNotificationPermission,
  setSoundEnabled as persistSoundEnabled,
} from './utils/notifications';
import ClipStudio from './components/ClipStudio';
import DiscoveryTab from './components/DiscoveryTab';
import ExportAndSettingsTab from './components/ExportAndSettingsTab';
import GuideTab from './components/GuideTab';
import HomeWorkspace from './components/HomeWorkspace';
import { taskProgress } from './components/ProgressBar';
import ProgressBar from './components/ProgressBar';
import ScoreboardTab from './components/ScoreboardTab';
import TasksTab from './components/TasksTab';
import TelemetryTab from './components/TelemetryTab';
import TunnelModal from './components/TunnelModal';
import ModalDialog, { ConfirmDialog } from './components/ModalDialog';

const DESKTOP_TABS = [
  { id: 'home', label: 'Create' },
  { id: 'studio', label: 'Clip Studio' },
  { id: 'discovery', label: 'Discovery' },
  { id: 'scoreboard', label: 'Scoreboard' },
  { id: 'tasks', label: 'Running Tasks' },
  { id: 'telemetry', label: 'Telemetry' },
  { id: 'exports', label: 'Exports & Settings' },
  { id: 'guide', label: 'Guide' },
];

const MOBILE_TABS = [
  { id: 'home', label: 'Create', icon: Home },
  { id: 'studio', label: 'Studio', icon: Scissors },
  { id: 'discovery', label: 'Discover', icon: Compass },
  { id: 'scoreboard', label: 'Score', icon: BarChart3 },
  { id: 'hub', label: 'More', icon: FolderKanban },
];

const PAGE_META = {
  home: {
    title: 'Turn long streams into vertical clips',
    sub: 'Choose a format, add a stream or local file, and launch the clipping pipeline.',
  },
  studio: {
    title: 'Polish every frame before posting',
    sub: 'Inspect platform safe zones, adjust framing, trim silences, and re-render.',
  },
  discovery: {
    title: 'Spot trending streams worth clipping',
    sub: 'Scan YouTube for fast-rising VODs and live broadcasts without an API key.',
  },
  scoreboard: {
    title: 'See which clips hold attention',
    sub: 'Log 24h and 72h numbers to compare framing, hooks, and publish tiers.',
  },
  tasks: {
    title: 'Monitor active pipeline runs',
    sub: 'Track worker stages, spawned FFmpeg or yt-dlp processes, and stop active runs.',
  },
  telemetry: {
    title: 'Inspect ingest and facecam tracking',
    sub: 'Review download savings, replay peaks, webcam bounds, and re-run stages.',
  },
  exports: {
    title: 'Export projects and tune defaults',
    sub: 'Download DaVinci Resolve, Premiere Pro, OpenTimelineIO, Kdenlive, or Shotcut timelines, manage packs, and check tools.',
  },
  hub: {
    title: 'Workspace tools and diagnostics',
    sub: 'Switch between running tasks, editor exports, settings, telemetry, and the guide.',
  },
  guide: {
    title: 'Master the OmniClips workflow',
    sub: 'A practical reference for modes, safe zones, captions, and backend setup.',
  },
};

const JOB_TABS = new Set(['studio', 'telemetry', 'exports', 'hub']);
const VALID_TABS = new Set(['home', 'studio', 'discovery', 'scoreboard', 'tasks', 'telemetry', 'exports', 'hub', 'guide']);
const BASE_TITLE = 'OmniClips Studio';

function readUrlState() {
  if (typeof window === 'undefined') return { tab: '', job: '', clip: '' };
  try {
    const params = new URLSearchParams(window.location.search);
    const rawTab = params.get('tab') || '';
    return {
      tab: VALID_TABS.has(rawTab) ? rawTab : '',
      job: params.get('job') || '',
      clip: params.get('clip') || '',
    };
  } catch {
    return { tab: '', job: '', clip: '' };
  }
}

function writeUrlState({ tab, job, clip }, mode = 'push') {
  if (typeof window === 'undefined') return;
  try {
    const params = new URLSearchParams(window.location.search);
    if (tab && tab !== 'home') params.set('tab', tab);
    else params.delete('tab');
    if (job) params.set('job', job);
    else params.delete('job');
    if (clip && tab === 'studio') params.set('clip', clip);
    else params.delete('clip');
    const qs = params.toString();
    const nextUrl = `${window.location.pathname}${qs ? `?${qs}` : ''}${window.location.hash || ''}`;
    if (nextUrl === `${window.location.pathname}${window.location.search}${window.location.hash || ''}`) return;
    if (mode === 'replace') window.history.replaceState({}, '', nextUrl);
    else window.history.pushState({}, '', nextUrl);
  } catch {
    // Ignore history API errors
  }
}

function BrandApertureMark() {
  return (
    <span className="brand-mark" aria-hidden="true">
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none">
        <rect x="6.5" y="2.5" width="11" height="19" rx="2.2" stroke="#ffffff" strokeWidth="2" />
        <circle cx="12" cy="8.2" r="2" fill="var(--accent)" />
        <path d="M10.4 12.2v5l4.4-2.5-4.4-2.5z" fill="#ffffff" />
      </svg>
    </span>
  );
}

export default function App() {
  const [activeTab, setActiveTab] = useState(() => {
    const u = readUrlState();
    return u.tab || (u.job ? 'studio' : 'home');
  });
  const [hubSubTab, setHubSubTab] = useState('exports');
  const [guideAnchor, setGuideAnchor] = useState('');
  // null until the first health check answers
  const [connected, setConnected] = useState(null);
  const connState = connected === null ? 'checking' : connected ? 'online' : 'offline';
  const [tunnelModalOpen, setTunnelModalOpen] = useState(false);
  const [scrolled, setScrolled] = useState(false);
  const [theme, setTheme] = useState(() => {
    if (typeof document !== 'undefined') {
      const attr = document.documentElement.dataset.theme;
      if (attr === 'dark' || attr === 'light') return attr;
    }
    try {
      const saved = window.localStorage.getItem('omniclips_theme');
      if (saved === 'dark' || saved === 'light') return saved;
    } catch {
      // Ignore storage errors
    }
    return typeof window !== 'undefined' && window.matchMedia?.('(prefers-color-scheme: dark)').matches
      ? 'dark'
      : 'light';
  });

  const [jobs, setJobs] = useState([]);
  const [jobsLoading, setJobsLoading] = useState(true);
  const [jobsError, setJobsError] = useState('');
  const [selectedJobId, setSelectedJobId] = useState(() => readUrlState().job);
  const [selectedClipId, setSelectedClipId] = useState(() => readUrlState().clip);
  const [timeline, setTimeline] = useState(null);
  const [timelineLoading, setTimelineLoading] = useState(false);
  const [timelineError, setTimelineError] = useState('');
  const [mediaCacheKey, setMediaCacheKey] = useState(() => Date.now());
  const [confirmDialog, setConfirmDialog] = useState(null);
  const [confirmBusy, setConfirmBusy] = useState(false);

  const [config, setConfig] = useState(null);
  const [fontsInfo, setFontsInfo] = useState(null);
  const [lexiconsInfo, setLexiconsInfo] = useState(null);
  const [brandingAssets, setBrandingAssets] = useState(null);
  const [systemStatus, setSystemStatus] = useState(null);
  const [obsStatus, setObsStatus] = useState(null);

  const [activeTaskId, setActiveTaskId] = useState('');
  const [activeTask, setActiveTask] = useState(null);
  const [runningInstancesCount, setRunningInstancesCount] = useState(0);
  const [readyInfo, setReadyInfo] = useState(null);
  const [launchDraft, setLaunchDraft] = useState(null);
  const [toasts, setToasts] = useState([]);

  const [notifPermission, setNotifPermission] = useState(() => getNotificationPermission());
  const [soundEnabled, setSoundEnabledState] = useState(() => getSoundEnabled());
  const [notifModalOpen, setNotifModalOpen] = useState(false);
  const [notifications, setNotifications] = useState([]);

  const activeTaskIdRef = useRef(activeTaskId);
  activeTaskIdRef.current = activeTaskId;
  const activeTabRef = useRef(activeTab);
  activeTabRef.current = activeTab;
  const selectedJobIdRef = useRef(selectedJobId);
  selectedJobIdRef.current = selectedJobId;
  const soundEnabledRef = useRef(soundEnabled);
  soundEnabledRef.current = soundEnabled;
  const sessionStartedAtRef = useRef(Date.now());
  const timelineRequestIdRef = useRef(0);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      window.localStorage.setItem('omniclips_theme', theme);
    } catch {
      // Ignore storage errors
    }
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.setAttribute('content', theme === 'dark' ? '#141311' : '#f6f4ef');
  }, [theme]);

  useEffect(() => {
    const onPopState = () => {
      const u = readUrlState();
      setActiveTab(u.tab || (u.job ? 'studio' : 'home'));
      if (u.job) setSelectedJobId(u.job);
      if (u.clip) setSelectedClipId(u.clip);
    };
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  useEffect(() => {
    writeUrlState({ tab: activeTab, job: selectedJobId, clip: selectedClipId }, 'replace');
  }, [activeTab, selectedJobId, selectedClipId]);

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 8);
    onScroll();
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  const notify = useCallback((message, kind = 'info') => {
    const id = `${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
    setToasts((prev) => [...prev.slice(-3), { id, message, kind }]);
    setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 3600);
  }, []);

  const recordFinishedTaskNotification = useCallback(async (snap) => {
    if (!snap || (snap.status !== 'completed' && snap.status !== 'failed')) return;
    const ok = snap.status === 'completed';
    const res = await dispatchVideoNotification({
      taskId: snap.task_id,
      jobId: snap.job_id,
      ok,
      clipCount: snap.result?.clip_count,
      hasCompilation: Boolean(snap.result?.manifest?.compilation),
      error: snap.error || '',
      soundEnabled: soundEnabledRef.current,
    });
    if (!res.dispatched) return;
    setNotifications((prev) =>
      [
        {
          id: snap.task_id || `${Date.now()}`,
          taskId: snap.task_id,
          jobId: snap.job_id,
          ok,
          title: res.title,
          body: res.body,
          at: snap.finished_at || new Date().toISOString(),
          read: false,
        },
        ...prev.filter((item) => item.taskId !== snap.task_id),
      ].slice(0, 20),
    );
  }, []);

  const loadTimeline = useCallback(
    async (jobId, bumpMediaCache = false) => {
      const reqId = ++timelineRequestIdRef.current;
      if (!jobId) {
        setTimeline(null);
        setTimelineLoading(false);
        setTimelineError('');
        return;
      }
      setTimelineLoading(true);
      setTimelineError('');
      try {
        const tl = await api.getTimeline(jobId);
        if (reqId !== timelineRequestIdRef.current) return;
        setTimeline(tl);
        setTimelineError('');
        if (bumpMediaCache) {
          setMediaCacheKey(Date.now());
        }
        setSelectedClipId((prev) => {
          const clips = tl?.manifest?.clips || [];
          const hasComp = Boolean(tl?.manifest?.compilation);
          if (prev === '__compilation__' && hasComp) return prev;
          if (prev && clips.some((c) => c.clip_id === prev)) return prev;
          if (clips.length > 0) return clips[0].clip_id;
          return hasComp ? '__compilation__' : '';
        });
      } catch (err) {
        if (reqId !== timelineRequestIdRef.current) return;
        setTimeline(null);
        setTimelineError(err.message || `Could not load job "${jobId}".`);
        notify(`Could not load job "${jobId}": ${err.message}`, 'error');
      } finally {
        if (reqId === timelineRequestIdRef.current) {
          setTimelineLoading(false);
        }
      }
    },
    [notify],
  );

  const applyTasksOverview = useCallback(
    (ov, { checkRecentFinished = false } = {}) => {
      if (!ov || typeof ov !== 'object') return;
      if (typeof ov.running_instances_count === 'number') {
        setRunningInstancesCount(ov.running_instances_count);
      }
      const list = Array.isArray(ov.tasks) ? ov.tasks : [];
      const liveTask = list.find((t) => t.status === 'running' || t.status === 'queued');
      if (liveTask && !activeTaskIdRef.current) {
        activeTaskIdRef.current = liveTask.task_id;
        setActiveTaskId(liveTask.task_id);
        setActiveTask(liveTask);
      }
      if (checkRecentFinished) {
        const freshCompleted = list.filter((t) => {
          if (t.status !== 'completed' && t.status !== 'failed') return false;
          if (!t.finished_at || hasNotifiedTask(t.task_id)) return false;
          const endedMs = Date.parse(t.finished_at);
          return Number.isFinite(endedMs) && endedMs >= sessionStartedAtRef.current;
        });
        if (freshCompleted.length > 0) {
          freshCompleted.forEach((snap) => {
            recordFinishedTaskNotification(snap);
            if (snap.status === 'completed') {
              notify(`Video finished: "${snap.job_id}" is ready.`, 'success');
              if (activeTabRef.current !== 'studio') {
                setSelectedJobId(snap.job_id);
                loadTimeline(snap.job_id, true);
              } else if (selectedJobIdRef.current === snap.job_id) {
                loadTimeline(snap.job_id, true);
              }
            }
          });
          api
            .listJobs()
            .then((j) => setJobs(Array.isArray(j) ? j : []))
            .catch(() => {});
        }
      }
    },
    [recordFinishedTaskNotification, notify, loadTimeline],
  );

  const loadBootstrapData = useCallback(async () => {
    setJobsLoading(true);
    setJobsError('');
    try {
      const healthRes = await api.health();
      if (!healthRes || healthRes.status !== 'ok') {
        throw new Error('Backend health check did not return ok');
      }
      setConnected(true);
    } catch {
      setConnected(false);
      setJobsLoading(false);
      setJobsError('Backend is offline. Start the local server or connect a tunnel URL to load jobs.');
      if (!getApiBase() && isRemoteStaticHost()) {
        setTunnelModalOpen(true);
      }
      return;
    }

    try {
      const [jobsList, cfg, fonts, lexicons, branding, sys, obs, tasksOv] = await Promise.all([
        api.listJobs(),
        api.getConfig(),
        api.fonts(),
        api.listLexicons().catch(() => null),
        api.getBrandingAssets().catch(() => null),
        api.systemStatus(),
        api.obsStatus().catch(() => null),
        api.getTasksOverview().catch(() => null),
      ]);
      const safeJobs = Array.isArray(jobsList) ? jobsList : [];
      setJobs(safeJobs);
      setJobsError('');
      setConfig(cfg && typeof cfg === 'object' ? cfg : null);
      setFontsInfo(fonts && typeof fonts === 'object' ? fonts : null);
      if (lexicons && typeof lexicons === 'object') setLexiconsInfo(lexicons);
      if (branding && typeof branding === 'object') setBrandingAssets(branding);
      setSystemStatus(sys && typeof sys === 'object' ? sys : null);
      if (obs && typeof obs === 'object') setObsStatus(obs);
      if (tasksOv) applyTasksOverview(tasksOv, { checkRecentFinished: false });
      const urlState = readUrlState();
      const queryJob = urlState.job || null;
      const hasQueryJob = Boolean(queryJob && safeJobs.some((j) => j.job_id === queryJob));
      if (hasQueryJob && !urlState.tab) {
        setActiveTab('studio');
      }
      setSelectedJobId((prev) => {
        if (hasQueryJob) return queryJob;
        if (prev && safeJobs.some((j) => j.job_id === prev)) return prev;
        return safeJobs[0]?.job_id || '';
      });
    } catch (err) {
      setJobsError(err.message || 'Failed loading studio state.');
      notify(`Failed loading studio state: ${err.message}`, 'error');
    } finally {
      setJobsLoading(false);
    }
  }, [notify, applyTasksOverview]);

  useEffect(() => {
    loadBootstrapData();
  }, [loadBootstrapData]);

  useEffect(() => {
    setTimeline(null);
    if (connected && selectedJobId) {
      loadTimeline(selectedJobId);
    }
  }, [connected, selectedJobId, loadTimeline]);

  useEffect(() => {
    if (!activeTaskId) return undefined;
    let cancelled = false;
    let inFlight = false;
    const poll = async () => {
      if (inFlight) return;
      inFlight = true;
      try {
        const snap = await api.getTask(activeTaskId);
        if (cancelled) return;
        setActiveTask(snap);
        if (snap.status === 'completed' || snap.status === 'failed' || snap.status === 'cancelled') {
          activeTaskIdRef.current = '';
          setActiveTaskId('');
          if (snap.status !== 'cancelled') {
            recordFinishedTaskNotification(snap);
          }
          const freshJobs = await api.listJobs();
          setJobs(freshJobs || []);
          api
            .getTasksOverview()
            .then((ov) => applyTasksOverview(ov, { checkRecentFinished: false }))
            .catch(() => {});
          api
            .systemStatus()
            .then((sys) => {
              if (sys && typeof sys === 'object') setSystemStatus(sys);
            })
            .catch(() => {});
          if (snap.status === 'cancelled') {
            setReadyInfo(null);
            notify(`Job "${snap.job_id}" was cancelled.`, 'error');
            return;
          }
          if (snap.job_id && (freshJobs || []).some((j) => j.job_id === snap.job_id)) {
            setSelectedJobId(snap.job_id);
            await loadTimeline(snap.job_id, true);
          }
          const ok = snap.status === 'completed';
          setReadyInfo({ jobId: snap.job_id, ok, error: snap.error || '' });
          if (ok) {
            notify(`Job "${snap.job_id}" finished.`, 'success');
          } else {
            notify(`Job "${snap.job_id}" failed: ${snap.error || 'Unknown error'}`, 'error');
          }
          if (document.hidden) {
            document.title = `${ok ? 'Clips ready' : 'Job failed'} | ${BASE_TITLE}`;
          }
        }
      } catch {
        // Retry next interval
      } finally {
        inFlight = false;
      }
    };
    poll();
    const timer = setInterval(poll, 1600);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [activeTaskId, loadTimeline, notify, applyTasksOverview, recordFinishedTaskNotification]);

  useEffect(() => {
    if (!connected) return undefined;
    let cancelled = false;
    let inFlight = false;
    const syncOverview = async () => {
      if (inFlight) return;
      inFlight = true;
      try {
        const ov = await api.getTasksOverview();
        if (!cancelled) applyTasksOverview(ov, { checkRecentFinished: true });
      } catch {
        // Ignore transient polling failures
      } finally {
        inFlight = false;
      }
    };
    const timer = setInterval(syncOverview, 5000);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [connected, applyTasksOverview]);

  useEffect(() => {
    registerNotificationServiceWorker();
    const onSwMessage = (event) => {
      if (event.data?.type === 'OMNICLIPS_OPEN_JOB' && event.data?.jobId) {
        setSelectedJobId(event.data.jobId);
        setActiveTab('studio');
      }
    };
    const onOpenJobEvent = (event) => {
      const jobId = event.detail?.jobId;
      if (jobId) {
        setSelectedJobId(jobId);
        setActiveTab('studio');
      }
    };
    navigator.serviceWorker?.addEventListener?.('message', onSwMessage);
    window.addEventListener('omniclips-open-job', onOpenJobEvent);
    return () => {
      navigator.serviceWorker?.removeEventListener?.('message', onSwMessage);
      window.removeEventListener('omniclips-open-job', onOpenJobEvent);
    };
  }, []);

  useEffect(() => {
    const onVisible = () => {
      if (document.hidden) return;
      document.title = BASE_TITLE;
      setNotifPermission(getNotificationPermission());
      if (!connected) return;
      api
        .getTasksOverview()
        .then((ov) => applyTasksOverview(ov, { checkRecentFinished: true }))
        .catch(() => {});
      api
        .listJobs()
        .then((list) => {
          if (Array.isArray(list)) setJobs(list);
        })
        .catch(() => {});
    };
    document.addEventListener('visibilitychange', onVisible);
    return () => document.removeEventListener('visibilitychange', onVisible);
  }, [connected, applyTasksOverview]);

  const refreshJobsAfterDelete = async () => {
    const fresh = (await api.listJobs().catch(() => [])) || [];
    setJobs(fresh);
    const next = fresh.some((j) => j.job_id === selectedJobId) ? selectedJobId : fresh[0]?.job_id || '';
    setSelectedJobId(next);
    if (!next) {
      setTimeline(null);
      setSelectedClipId('');
    }
  };

  const handleDeleteJob = (jobId) => {
    if (!jobId) return;
    setConfirmDialog({
      title: 'Delete job?',
      message: `Delete job "${jobId}" and all its clips and exports? This cannot be undone.`,
      confirmLabel: 'Delete job',
      onConfirm: async () => {
        setConfirmBusy(true);
        try {
          await api.deleteJob(jobId);
          notify(`Deleted job "${jobId}".`, 'success');
        } catch (err) {
          notify(`Delete failed: ${err.message}`, 'error');
        } finally {
          setConfirmBusy(false);
          setConfirmDialog(null);
        }
        await refreshJobsAfterDelete();
      },
    });
  };

  const handleClearAllJobs = () => {
    if (!jobs.length) return;
    setConfirmDialog({
      title: `Delete all ${jobs.length} jobs?`,
      message: `Delete ALL ${jobs.length} jobs and their clips and exports? This cannot be undone.`,
      confirmLabel: 'Delete all jobs',
      onConfirm: async () => {
        setConfirmBusy(true);
        try {
          const res = await api.deleteAllJobs();
          const skipped = res?.skipped_running?.length || 0;
          notify(
            `Deleted ${res?.deleted?.length || 0} jobs${skipped ? `, skipped ${skipped} still running` : ''}.`,
            skipped ? 'info' : 'success',
          );
        } catch (err) {
          notify(`Clear failed: ${err.message}`, 'error');
        } finally {
          setConfirmBusy(false);
          setConfirmDialog(null);
        }
        await refreshJobsAfterDelete();
      },
    });
  };

  const handleSyncFonts = async (fontsDir) => {
    const res = await api.fonts(fontsDir);
    setFontsInfo(res);
    return res;
  };

  const handleRefreshLexicons = async () => {
    const res = await api.listLexicons();
    setLexiconsInfo(res);
    return res;
  };

  const handleTaskStarted = (taskId, jobId) => {
    setActiveTaskId(taskId);
    setReadyInfo(null);
    setActiveTask({
      task_id: taskId,
      job_id: jobId,
      status: 'running',
      current_stage: 'stage_1_ingest',
      completed_stages: [],
      logs: [],
      started_at: new Date().toISOString(),
    });
    if ('Notification' in window && Notification.permission === 'default') {
      Notification.requestPermission().catch(() => {});
    }
  };

  const handleOpenClipStudio = (clipId) => {
    setSelectedClipId(clipId);
    setActiveTab('studio');
    writeUrlState({ tab: 'studio', job: selectedJobId, clip: clipId }, 'push');
  };

  const handleOpenCompilationStudio = () => {
    setSelectedClipId('__compilation__');
    setActiveTab('studio');
    writeUrlState({ tab: 'studio', job: selectedJobId, clip: '__compilation__' }, 'push');
  };

  const handleClipCandidateFromDiscovery = (candidate) => {
    setLaunchDraft(candidate);
    setActiveTab('home');
    writeUrlState({ tab: 'home', job: selectedJobId, clip: '' }, 'push');
    notify(`Loaded "${candidate.title}" into the launcher.`, 'success');
  };

  const openGuide = (anchor = '') => {
    setGuideAnchor(anchor);
    setActiveTab('guide');
    writeUrlState({ tab: 'guide', job: selectedJobId, clip: '' }, 'push');
  };

  const goTo = (tab) => {
    setActiveTab(tab);
    writeUrlState({ tab, job: selectedJobId, clip: tab === 'studio' ? selectedClipId : '' }, 'push');
    window.scrollTo({ top: 0 });
  };

  const handleEnableOsNotifications = async () => {
    await registerNotificationServiceWorker();
    const perm = await requestNotificationPermission();
    setNotifPermission(perm);
    if (perm === 'granted') {
      notify('OS notifications enabled for finished videos.', 'success');
    } else if (perm === 'denied') {
      notify('OS notifications blocked in browser settings.', 'error');
    } else if (perm === 'unsupported') {
      notify('This browser requires Add to Home Screen (PWA) or does not support Notification API.', 'info');
    }
  };

  const handleToggleSound = () => {
    const next = !soundEnabled;
    setSoundEnabledState(next);
    persistSoundEnabled(next);
  };

  const handleTestNotification = async () => {
    const targetJob = selectedJobId || jobs[0]?.job_id || 'demo_job';
    const res = await dispatchVideoNotification({
      taskId: `test_${Date.now()}`,
      jobId: targetJob,
      ok: true,
      clipCount: 3,
      hasCompilation: false,
      soundEnabled,
      force: true,
    });
    setNotifications((prev) =>
      [
        {
          id: `test_${Date.now()}`,
          taskId: `test_${Date.now()}`,
          jobId: targetJob,
          ok: true,
          title: res.title,
          body: res.body,
          at: new Date().toISOString(),
          read: true,
        },
        ...prev,
      ].slice(0, 20),
    );
    notify(
      res.osShown
        ? 'Sent OS and audio test alert.'
        : 'Played in-app test alert (enable OS notifications for system banners).',
      'success',
    );
  };

  const openNotificationsModal = () => {
    setNotifications((prev) => prev.map((n) => ({ ...n, read: true })));
    setNotifPermission(getNotificationPermission());
    setNotifModalOpen(true);
  };

  const unreadNotifCount = notifications.filter((n) => !n.read).length;

  const activeClipCount =
    (timeline?.manifest?.clips?.length || 0) + (timeline?.manifest?.compilation ? 1 : 0);
  const apiBaseLabel = getApiBase() ? getApiBase().replace(/^https?:\/\//, '') : 'Local backend';
  const taskRunning = activeTask && (activeTask.status === 'running' || activeTask.status === 'queued');
  const effectiveRunningCount = Math.max(runningInstancesCount, taskRunning ? 1 : 0);
  const meta = PAGE_META[activeTab] || PAGE_META.home;

  const exportsTab = (
    <ExportAndSettingsTab
      connected={connected}
      jobId={selectedJobId}
      timeline={timeline}
      mediaCacheKey={mediaCacheKey}
      systemStatus={systemStatus}
      config={config}
      brandingAssets={brandingAssets}
      onConfigSaved={loadBootstrapData}
      onRefreshSystem={() => api.systemStatus().then(setSystemStatus).catch(() => {})}
      onTimelineRefresh={() => loadTimeline(selectedJobId, true)}
      notify={notify}
    />
  );

  const telemetryTab = (
    <TelemetryTab
      connected={connected}
      jobId={selectedJobId}
      timeline={timeline}
      onTaskStarted={handleTaskStarted}
      notify={notify}
    />
  );

  const handleOverviewUpdate = useCallback((ov) => {
    if (ov && typeof ov.running_instances_count === 'number') {
      setRunningInstancesCount(ov.running_instances_count);
    }
    if (ov?.obs_listener && typeof ov.obs_listener === 'object') {
      setObsStatus(ov.obs_listener);
    }
  }, []);

  const handleInstancesKilled = useCallback(
    (info = null) => {
      if (info?.type === 'obs') {
        api.obsStatus().then(setObsStatus).catch(() => {});
        return;
      }
      if (info?.type === 'task') {
        if (info.taskId && info.taskId === activeTaskIdRef.current) {
          activeTaskIdRef.current = '';
          setActiveTaskId('');
          setActiveTask(null);
        }
        api
          .getTasksOverview()
          .then((ov) => applyTasksOverview(ov, { checkRecentFinished: false }))
          .catch(() => {});
        return;
      }
      activeTaskIdRef.current = '';
      setActiveTaskId('');
      setActiveTask(null);
      setRunningInstancesCount(0);
      loadBootstrapData();
    },
    [loadBootstrapData, applyTasksOverview],
  );

  const tasksTab = (
    <TasksTab
      connected={connected}
      onOpenJobStudio={(jid) => {
        setSelectedJobId(jid);
        goTo('studio');
      }}
      onOverviewUpdate={handleOverviewUpdate}
      onInstancesKilled={handleInstancesKilled}
      notify={notify}
    />
  );

  return (
    <div className={`app-shell ${activeTab === 'home' ? 'has-launch-bar' : ''}`}>
      {/* Single-line architectural top masthead */}
      <header className={`topbar ${scrolled ? 'scrolled' : ''}`}>
        <div className="topbar-inner">
          <button type="button" className="brand" onClick={() => goTo('home')}>
            <BrandApertureMark />
            <span className="brand-name">OmniClips</span>
          </button>

          <nav className="desktop-nav" aria-label="Primary navigation">
            {DESKTOP_TABS.map((tab) => (
              <button
                key={tab.id}
                type="button"
                className={`nav-link ${activeTab === tab.id ? 'active' : ''}`}
                onClick={() => (tab.id === 'guide' ? openGuide() : goTo(tab.id))}
              >
                <span>{tab.label}</span>
                {tab.id === 'studio' && activeClipCount > 0 && (
                  <span className="nav-count">{activeClipCount}</span>
                )}
                {tab.id === 'tasks' && effectiveRunningCount > 0 && (
                  <span className="nav-count danger">{effectiveRunningCount}</span>
                )}
              </button>
            ))}
          </nav>

          <div className="topbar-actions">
            <button
              type="button"
              className="icon-btn"
              aria-label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
              title={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
              onClick={() => setTheme((curr) => (curr === 'dark' ? 'light' : 'dark'))}
            >
              {theme === 'dark' ? <Sun size={17} /> : <Moon size={17} />}
            </button>
            <button
              type="button"
              className="icon-btn"
              aria-label={unreadNotifCount > 0 ? `Video notifications (${unreadNotifCount} unread)` : 'Video notifications'}
              title="Video-finished notifications"
              onClick={openNotificationsModal}
            >
              <Bell size={17} color={notifPermission === 'granted' ? 'var(--emerald)' : undefined} />
              {unreadNotifCount > 0 && <span className="notif-indicator" aria-hidden="true" />}
            </button>
            <button
              type="button"
              className="conn-btn"
              aria-label={{ checking: 'Connecting to backend', online: 'Backend connected', offline: 'Backend offline' }[connState]}
              title="Backend connection"
              onClick={() => setTunnelModalOpen(true)}
            >
              <span className={`status-dot ${connState}`} aria-hidden="true" />
              <span className="conn-label">{{ checking: 'Connecting…', online: apiBaseLabel, offline: 'Offline' }[connState]}</span>
            </button>
          </div>
        </div>

        {taskRunning && (
          <button
            type="button"
            className="topbar-progress"
            aria-label="View Running Tasks"
            title="View Running Tasks"
            onClick={() => goTo('tasks')}
          >
            <ProgressBar value={taskProgress(activeTask).value} thin label="Pipeline progress" />
          </button>
        )}
      </header>

      <main className="main-stage">
        <div className="page-head">
          <div>
            <h1 className="page-title">{meta.title}</h1>
            <p className="page-sub">{meta.sub}</p>
          </div>
          {JOB_TABS.has(activeTab) && jobs.length > 0 && (
            <label className="job-select">
              <span className="hint">Active job</span>
              <select
                className="select"
                value={selectedJobId}
                onChange={(e) => setSelectedJobId(e.target.value)}
              >
                {jobs.map((j) => (
                  <option key={j.job_id} value={j.job_id}>
                    {j.job_id} ({j.has_compilation ? 'reel' : `${j.clip_count} clips`})
                  </option>
                ))}
              </select>
            </label>
          )}
        </div>

        {connected === false && (
          <div className="alert-banner">
            <div className="row">
              <WifiOff size={18} color="var(--crimson)" />
              <div>
                <div className="strong">Backend not connected</div>
                <div className="small muted">
                  Run <code>uvicorn web.bridge:app --port 8000</code> locally, or connect a tunnel URL.
                </div>
              </div>
            </div>
            <button type="button" className="btn btn-sm btn-primary" onClick={() => setTunnelModalOpen(true)}>
              Connect backend
            </button>
          </div>
        )}

        <div key={activeTab} className="view-stage">
          {activeTab === 'home' && (
            <HomeWorkspace
              jobs={jobs}
              jobsLoading={jobsLoading}
              jobsError={jobsError}
              onRetryJobs={loadBootstrapData}
              selectedJobId={selectedJobId}
              onSelectJob={setSelectedJobId}
              onDeleteJob={handleDeleteJob}
              onClearAllJobs={handleClearAllJobs}
              timeline={timeline}
              mediaCacheKey={mediaCacheKey}
              config={config}
              fontsInfo={fontsInfo}
              onSyncFonts={handleSyncFonts}
              lexiconsInfo={lexiconsInfo}
              onLexiconsChanged={handleRefreshLexicons}
              brandingAssets={brandingAssets}
              rawFiles={systemStatus?.raw_files || []}
              activeTask={activeTask}
              onTaskStarted={handleTaskStarted}
              obsStatus={obsStatus}
              onObsChanged={() => api.obsStatus().then(setObsStatus).catch(() => {})}
              onOpenClipStudio={handleOpenClipStudio}
              onOpenCompilationStudio={handleOpenCompilationStudio}
              launchDraft={launchDraft}
              onClearLaunchDraft={() => setLaunchDraft(null)}
              onOpenGuide={openGuide}
              notify={notify}
            />
          )}

          {activeTab === 'studio' && (
            <ClipStudio
              jobId={selectedJobId}
              timeline={timeline}
              timelineLoading={timelineLoading}
              timelineError={timelineError}
              onRetryTimeline={() => loadTimeline(selectedJobId)}
              selectedClipId={selectedClipId}
              onSelectClipId={setSelectedClipId}
              mediaCacheKey={mediaCacheKey}
              onClipUpdated={(bumpCache) => loadTimeline(selectedJobId, bumpCache)}
              config={config}
              fontsInfo={fontsInfo}
              onSyncFonts={handleSyncFonts}
              brandingAssets={brandingAssets}
              notify={notify}
            />
          )}

          {activeTab === 'discovery' && (
            <DiscoveryTab
              connected={connected}
              onClipCandidate={handleClipCandidateFromDiscovery}
              notify={notify}
            />
          )}

          {activeTab === 'scoreboard' && <ScoreboardTab connected={connected} notify={notify} />}

          {activeTab === 'tasks' && tasksTab}

          {activeTab === 'telemetry' && telemetryTab}

          {activeTab === 'exports' && exportsTab}

          {activeTab === 'hub' && (
            <div className="stack-lg">
              <div className="segmented">
                <button
                  type="button"
                  className={hubSubTab === 'tasks' ? 'active' : ''}
                  onClick={() => setHubSubTab('tasks')}
                >
                  <Cpu size={14} /> Running Tasks{effectiveRunningCount > 0 ? ` (${effectiveRunningCount})` : ''}
                </button>
                <button
                  type="button"
                  className={hubSubTab === 'exports' ? 'active' : ''}
                  onClick={() => setHubSubTab('exports')}
                >
                  <FolderKanban size={14} /> Exports & Settings
                </button>
                <button
                  type="button"
                  className={hubSubTab === 'telemetry' ? 'active' : ''}
                  onClick={() => setHubSubTab('telemetry')}
                >
                  <Activity size={14} /> Telemetry
                </button>
                <button
                  type="button"
                  className={hubSubTab === 'guide' ? 'active' : ''}
                  onClick={() => setHubSubTab('guide')}
                >
                  <BookOpen size={14} /> Guide
                </button>
              </div>
              {hubSubTab === 'tasks'
                ? tasksTab
                : hubSubTab === 'exports'
                  ? exportsTab
                  : hubSubTab === 'telemetry'
                    ? telemetryTab
                    : <GuideTab anchor={guideAnchor} onGoTo={goTo} />}
            </div>
          )}

          {activeTab === 'guide' && <GuideTab anchor={guideAnchor} onGoTo={goTo} />}
        </div>
      </main>

      {/* Mobile bottom navigation */}
      <nav className="mobile-bottom-nav" aria-label="Mobile navigation">
        {MOBILE_TABS.map((item) => {
          const Icon = item.icon;
          const isActive =
            activeTab === item.id ||
            (item.id === 'hub' &&
              (activeTab === 'exports' || activeTab === 'telemetry' || activeTab === 'tasks' || activeTab === 'guide'));
          return (
            <button
              key={item.id}
              type="button"
              className={`mobile-nav-btn ${isActive ? 'active' : ''}`}
              onClick={() => goTo(item.id)}
            >
              <Icon size={19} />
              <span>{item.label}</span>
              {item.id === 'hub' && effectiveRunningCount > 0 && (
                <>
                  <span className="mobile-nav-dot" aria-hidden="true" />
                  <span className="sr-only"> ({effectiveRunningCount} running)</span>
                </>
              )}
            </button>
          );
        })}
      </nav>

      <TunnelModal
        open={tunnelModalOpen}
        onClose={() => setTunnelModalOpen(false)}
        onConnected={loadBootstrapData}
        connected={connected}
      />

      <ConfirmDialog
        open={Boolean(confirmDialog)}
        title={confirmDialog?.title || ''}
        message={confirmDialog?.message || ''}
        confirmLabel={confirmDialog?.confirmLabel || 'Delete'}
        busy={confirmBusy}
        onCancel={() => setConfirmDialog(null)}
        onConfirm={() => confirmDialog?.onConfirm?.()}
      />

      {notifModalOpen && (
        <NotificationsModal
          permission={notifPermission}
          soundEnabled={soundEnabled}
          notifications={notifications}
          onClose={() => setNotifModalOpen(false)}
          onEnableOs={handleEnableOsNotifications}
          onToggleSound={handleToggleSound}
          onTestAlert={handleTestNotification}
          onClearAll={() => setNotifications([])}
          onOpenJob={(jobId) => {
            setNotifModalOpen(false);
            setSelectedJobId(jobId);
            goTo('studio');
          }}
        />
      )}

      {readyInfo && (
        <ReadyDialog
          info={readyInfo}
          task={activeTask}
          timeline={timeline}
          mediaCacheKey={mediaCacheKey}
          onClose={() => setReadyInfo(null)}
          onOpenStudio={(clipId) => {
            setReadyInfo(null);
            if (clipId === '__compilation__') handleOpenCompilationStudio();
            else handleOpenClipStudio(clipId);
          }}
          onViewAll={() => {
            setReadyInfo(null);
            goTo('home');
            setTimeout(() => document.getElementById('library')?.scrollIntoView({ behavior: 'smooth' }), 50);
          }}
        />
      )}

      <div className="toast-stack" aria-live="polite">
        {toasts.map((t) => (
          <div key={t.id} className={`toast ${t.kind}`}>
            {t.kind === 'error' ? (
              <XCircle size={16} color="#ff6b78" />
            ) : (
              <CheckCircle2 size={16} color="#34d399" />
            )}
            <span>{t.message}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

function ReadyDialog({ info, task, timeline, mediaCacheKey, onClose, onOpenStudio, onViewAll }) {
  const [showLogs, setShowLogs] = useState(false);
  const manifest = timeline?.manifest?.job_id === info.jobId ? timeline.manifest : null;
  const mediaUrls = manifest ? timeline.media_urls || {} : {};
  const clips = manifest?.clips || [];
  const firstClip = clips[0];
  const previewPath = firstClip
    ? mediaUrls[`enhanced:${firstClip.clip_id}`] || mediaUrls[`clip:${firstClip.clip_id}`]
    : mediaUrls.compilation;
  const previewUrl = previewPath ? resolveMediaUrl(previewPath, mediaCacheKey) : '';
  const openTarget = firstClip ? firstClip.clip_id : manifest?.compilation ? '__compilation__' : '';

  return (
    <ModalDialog open onClose={onClose} labelledBy="ready-title">
        <div className="ready-hero">
          <div className={`ready-icon ${info.ok ? '' : 'error'}`}>
            {info.ok ? <CheckCircle2 size={24} /> : <XCircle size={24} />}
          </div>
          <div className="grow">
            <h2 id="ready-title" className="section-heading">
              {info.ok ? 'Your clips are ready' : 'Pipeline failed'}
            </h2>
            <p className="section-sub">
              <code>{info.jobId}</code>
              {info.ok && manifest && (
                <>
                  {' · '}
                  {clips.length} clip{clips.length === 1 ? '' : 's'}
                  {manifest.compilation ? ' plus compilation reel' : ''}
                </>
              )}
            </p>
          </div>
        </div>

        {info.ok && previewUrl && (
          <div className="ready-preview">
            <div className="video-916-frame">
              <video src={previewUrl} controls playsInline autoPlay muted preload="metadata" />
            </div>
          </div>
        )}

        {!info.ok && (
          <>
            <div className="alert-banner" style={{ margin: 0 }}>
              <span className="small">{info.error || 'Unknown error'}</span>
            </div>
            {task?.logs?.length > 0 && (
              <>
                <button type="button" className="btn btn-sm" onClick={() => setShowLogs((s) => !s)}>
                  {showLogs ? 'Hide logs' : `Show logs (${task.logs.length})`}
                </button>
                {showLogs && <div className="log-console">{task.logs.join('\n')}</div>}
              </>
            )}
          </>
        )}

        <div className="row-end">
          <button type="button" className="btn btn-ghost" onClick={onClose}>
            Close
          </button>
          {info.ok && (
            <button type="button" className="btn" onClick={onViewAll}>
              View all clips
            </button>
          )}
          {info.ok && openTarget && (
            <button type="button" className="btn btn-primary" onClick={() => onOpenStudio(openTarget)}>
              <Scissors size={16} /> Open in Studio
            </button>
          )}
        </div>
    </ModalDialog>
  );
}

function NotificationsModal({
  permission,
  soundEnabled,
  notifications,
  onClose,
  onEnableOs,
  onToggleSound,
  onTestAlert,
  onClearAll,
  onOpenJob,
}) {
  const permClass =
    permission === 'granted'
      ? 'status-text good'
      : permission === 'denied'
        ? 'status-text bad'
        : 'status-text neutral';
  const permLabel =
    permission === 'granted'
      ? 'OS alerts enabled'
      : permission === 'denied'
        ? 'OS alerts blocked'
        : permission === 'unsupported'
          ? 'OS alerts unsupported'
          : 'OS alerts off';
  const iosTip = isIosSafariNotStandalone();

  return (
    <ModalDialog open onClose={onClose} labelledBy="notif-modal-title">
        <div className="row-between wrap">
          <div>
            <h2 id="notif-modal-title" className="section-heading">
              <Bell size={18} /> Video notifications
            </h2>
            <p className="section-sub">
              Get desktop and mobile alerts whenever a video finishes rendering.
            </p>
          </div>
          <span className={permClass}>
            <span className="status-pip" />
            {permLabel}
          </span>
        </div>

        <div className="row wrap">
          <button
            type="button"
            className="btn btn-sm btn-primary"
            onClick={onEnableOs}
            disabled={permission === 'granted'}
          >
            <Bell size={14} /> {permission === 'granted' ? 'OS notifications active' : 'Enable OS notifications'}
          </button>
          <button type="button" className="btn btn-sm" onClick={onTestAlert}>
            Test alert
          </button>
        </div>

        <label className="toggle-row">
          <span className="row">
            {soundEnabled ? <Volume2 size={16} color="var(--accent)" /> : <VolumeX size={16} />}
            <span>Sound and vibration chime when finished</span>
          </span>
          <input type="checkbox" checked={soundEnabled} onChange={onToggleSound} />
        </label>

        {iosTip && (
          <div className="alert-banner warn small" style={{ margin: 0 }}>
            On iPhone or iPad Safari, tap <strong>Share → Add to Home Screen</strong> first to receive OS notifications.
          </div>
        )}

        <div className="stack-sm">
          <div className="row-between">
            <span className="small muted tabular">Recent video alerts ({notifications.length})</span>
            {notifications.length > 0 && (
              <button type="button" className="btn btn-sm btn-ghost" onClick={onClearAll}>
                Clear all
              </button>
            )}
          </div>
          {notifications.length === 0 ? (
            <div className="empty">No finished-video alerts in this session yet.</div>
          ) : (
            <div className="notif-list">
              {notifications.map((item) => (
                <div key={item.id} className={`notif-item ${item.read ? '' : 'unread'}`}>
                  <div className="stack-xs grow">
                    <div className="row wrap">
                      <strong className="small">{item.title}</strong>
                      <span className={item.ok ? 'status-text good' : 'status-text bad'}>
                        {item.ok ? 'Ready' : 'Failed'}
                      </span>
                    </div>
                    <span className="hint">{item.body}</span>
                  </div>
                  {item.jobId && item.ok && (
                    <button
                      type="button"
                      className="btn btn-sm btn-primary"
                      onClick={() => onOpenJob(item.jobId)}
                    >
                      Open
                    </button>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="row-end">
          <button type="button" className="btn btn-ghost" onClick={onClose}>
            Close
          </button>
        </div>
    </ModalDialog>
  );
}
