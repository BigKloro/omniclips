import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  OctagonX,
  Radio,
  RefreshCw,
  Scissors,
  Terminal,
  Trash2,
} from 'lucide-react';
import { api } from '../api/client';
import { TaskProgress } from './ProgressBar';

const HISTORY_FILTERS = [
  { id: 'all', label: 'All' },
  { id: 'running', label: 'Active' },
  { id: 'completed', label: 'Completed' },
  { id: 'cancelled', label: 'Cancelled' },
  { id: 'failed', label: 'Failed' },
];

function statusTone(status) {
  if (status === 'completed') return 'success';
  if (status === 'running' || status === 'queued') return 'accent';
  if (status === 'cancelled' || status === 'failed') return 'danger';
  return 'muted';
}

function formatDuration(startedAt, finishedAt) {
  const s = startedAt ? Date.parse(startedAt) : NaN;
  if (!Number.isFinite(s)) return '';
  const e = finishedAt ? Date.parse(finishedAt) : Date.now();
  const sec = Math.max(0, Math.floor((e - s) / 1000));
  const m = Math.floor(sec / 60);
  return m > 0 ? `${m}m ${String(sec % 60).padStart(2, '0')}s` : `${sec}s`;
}

function formatClock(iso) {
  if (!iso) return '';
  const ms = Date.parse(iso);
  if (!Number.isFinite(ms)) return '';
  try {
    return new Date(ms).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
  } catch {
    return iso;
  }
}

export default function TasksTab({
  connected = true,
  onOpenJobStudio,
  onInstancesKilled,
  onOverviewUpdate,
  notify,
}) {
  const [overview, setOverview] = useState(null);
  const [loading, setLoading] = useState(true);
  const [killingAll, setKillingAll] = useState(false);
  const [killingTaskId, setKillingTaskId] = useState('');
  const [killingPid, setKillingPid] = useState(null);
  const [stoppingObs, setStoppingObs] = useState(false);
  const [includeObs, setIncludeObs] = useState(true);
  const [historyFilter, setHistoryFilter] = useState('all');
  const [expandedLogs, setExpandedLogs] = useState({});
  const [lastKillSummary, setLastKillSummary] = useState(null);
  const hasLoadedRef = useRef(false);
  const inFlightRef = useRef(false);
  const mountedRef = useRef(true);
  const onOverviewUpdateRef = useRef(onOverviewUpdate);
  const notifyRef = useRef(notify);
  onOverviewUpdateRef.current = onOverviewUpdate;
  notifyRef.current = notify;

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const loadOverview = useCallback(async () => {
    if (inFlightRef.current) return;
    inFlightRef.current = true;
    try {
      const data = await api.getTasksOverview();
      if (!mountedRef.current) return;
      hasLoadedRef.current = true;
      setOverview(data);
      if (onOverviewUpdateRef.current) onOverviewUpdateRef.current(data);
    } catch (err) {
      if (mountedRef.current && !hasLoadedRef.current && notifyRef.current) {
        notifyRef.current(`Failed to load running tasks: ${err.message}`, 'error');
      }
    } finally {
      inFlightRef.current = false;
      if (mountedRef.current) setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!connected) return undefined;
    loadOverview();
    const timer = setInterval(loadOverview, 2000);
    return () => clearInterval(timer);
  }, [connected, loadOverview]);

  const tasks = overview?.tasks || [];
  const activeTasks = tasks.filter((t) => t.status === 'running' || t.status === 'queued');
  const childProcesses = overview?.child_processes || [];
  const obs = overview?.obs_listener || { running: false };
  const runningInstances =
    overview?.running_instances_count ?? activeTasks.length + childProcesses.length + (obs.running ? 1 : 0);

  const toggleLogs = (taskId) => {
    setExpandedLogs((prev) => ({ ...prev, [taskId]: !prev[taskId] }));
  };

  const handleKillAll = async () => {
    setKillingAll(true);
    try {
      const res = await api.killAllInstances(includeObs);
      setLastKillSummary(res);
      const taskCount = res.killed_tasks?.length || 0;
      const procCount = res.killed_processes?.length || 0;
      const parts = [`${taskCount} task(s)`, `${procCount} process(es)`];
      if (res.stopped_obs) parts.push('OBS listener');
      notify(`Stopped running instances: ${parts.join(', ')}.`, taskCount + procCount > 0 || res.stopped_obs ? 'success' : 'info');
      await loadOverview();
      if (onInstancesKilled) onInstancesKilled(res);
    } catch (err) {
      notify(`Kill All failed: ${err.message}`, 'error');
    } finally {
      setKillingAll(false);
    }
  };

  const handleKillTask = async (taskId) => {
    setKillingTaskId(taskId);
    try {
      const res = await api.killTask(taskId);
      const procCount = res.killed_processes?.length || 0;
      notify(
        procCount > 0
          ? `Stopped task ${taskId} and terminated ${procCount} child process(es).`
          : `Stopped task ${taskId}.`,
        'success',
      );
      await loadOverview();
      if (onInstancesKilled) {
        onInstancesKilled({
          type: 'task',
          taskId,
          killed_tasks: res.killed ? [res.task] : [],
          killed_processes: res.killed_processes || [],
        });
      }
    } catch (err) {
      notify(`Failed to stop task: ${err.message}`, 'error');
    } finally {
      setKillingTaskId('');
    }
  };

  const handleKillProcess = async (pid) => {
    setKillingPid(pid);
    try {
      const res = await api.killChildProcess(pid);
      notify(res.killed ? `Terminated child PID ${pid}.` : `PID ${pid} already exited.`, 'success');
      await loadOverview();
    } catch (err) {
      notify(`Failed to terminate PID ${pid}: ${err.message}`, 'error');
    } finally {
      setKillingPid(null);
    }
  };

  const handleStopObs = async () => {
    setStoppingObs(true);
    try {
      await api.obsStop();
      notify('Stopped OBS auto-clipper listener.', 'success');
      await loadOverview();
      if (onInstancesKilled) onInstancesKilled({ type: 'obs' });
    } catch (err) {
      notify(`Failed stopping OBS listener: ${err.message}`, 'error');
    } finally {
      setStoppingObs(false);
    }
  };

  const filteredTasks = tasks.filter((t) => {
    if (historyFilter === 'all') return true;
    if (historyFilter === 'running') return t.status === 'running' || t.status === 'queued';
    return t.status === historyFilter;
  });

  return (
    <div className="stack-lg">
      {/* Control Banner & Summary Stats */}
      <section className="surface-sheet stack-lg">
        <div className="section-header">
          <div>
            <h2 className="section-heading">Active workers and running instances</h2>
            <p className="section-desc">
              Monitor pipeline workers, FFmpeg or yt-dlp subprocesses, and background services. Auto-refreshes every 2s.
              {overview?.server_pid ? (
                <>
                  {' '}Server PID <code>{overview.server_pid}</code> is protected.
                </>
              ) : null}
            </p>
          </div>
          <div className="row wrap">
            <button
              type="button"
              className="btn btn-sm"
              onClick={loadOverview}
              disabled={loading}
              title="Refresh task list"
            >
              <RefreshCw size={14} /> Refresh
            </button>
            <button
              type="button"
              className="btn btn-sm btn-danger"
              onClick={handleKillAll}
              disabled={killingAll}
              data-testid="kill-all-btn"
            >
              <OctagonX size={15} />
              {killingAll ? 'Killing All Instances...' : 'Kill All Running Instances'}
            </button>
          </div>
        </div>

        <label className="toggle-row standalone">
          <span>
            <strong className="strong">Include OBS listener during Kill All</strong>
            <span className="field-hint">Also disconnects the OBS WebSocket auto-clipper when stopping all instances</span>
          </span>
          <input
            type="checkbox"
            checked={includeObs}
            onChange={(e) => setIncludeObs(e.target.checked)}
          />
        </label>

        <div className="metric-strip cols-4">
          <div className="metric-cell">
            <span className="metric-label">Running instances</span>
            <span className={`metric-value ${runningInstances > 0 ? 'text-danger' : 'text-success'}`}>
              {runningInstances}
            </span>
            <span className="metric-sub">Tasks, child PIDs, and OBS</span>
          </div>
          <div className="metric-cell">
            <span className="metric-label">Active pipeline tasks</span>
            <span className="metric-value">{activeTasks.length}</span>
            <span className="metric-sub">{tasks.length} total recorded</span>
          </div>
          <div className="metric-cell">
            <span className="metric-label">Child processes</span>
            <span className="metric-value">{childProcesses.length}</span>
            <span className="metric-sub">FFmpeg, yt-dlp, workers</span>
          </div>
          <div className="metric-cell">
            <span className="metric-label">OBS listener</span>
            <span className="metric-value">{obs.running ? 'Listening' : 'Stopped'}</span>
            <span className="metric-sub">{obs.host ? `${obs.host}:${obs.port}` : 'Idle'}</span>
          </div>
        </div>

        {lastKillSummary && (
          <div className="surface-recessed row-between wrap">
            <span className="small">
              Last Kill All sweep stopped <strong>{lastKillSummary.killed_tasks?.length || 0}</strong> task(s) and
              terminated <strong>{lastKillSummary.killed_processes?.length || 0}</strong> child process(es)
              {lastKillSummary.stopped_obs ? ', plus the OBS listener' : ''}.
            </span>
            <button type="button" className="btn btn-sm btn-ghost" onClick={() => setLastKillSummary(null)}>
              Dismiss
            </button>
          </div>
        )}
      </section>

      {/* Currently Running Pipeline & Stage Tasks */}
      <section className="surface-sheet stack-md">
        <div className="section-header">
          <h2 className="section-heading">Currently running tasks</h2>
          <span className={`status-label ${activeTasks.length > 0 ? 'accent' : 'muted'}`}>
            {activeTasks.length} active
          </span>
        </div>

        {activeTasks.length === 0 ? (
          <div className="empty-state">No active pipeline or stage tasks running right now.</div>
        ) : (
          <div className="line-list">
            {activeTasks.map((t) => {
              const showLogs = Boolean(expandedLogs[t.task_id]);
              return (
                <div key={t.task_id} className="line-row">
                  <div className="row-between wrap">
                    <div className="meta-line">
                      <code>{t.job_id}</code>
                      <span className={`status-label ${statusTone(t.status)}`}>{t.status}</span>
                      <span className="meta-sep">·</span>
                      <span>{t.kind}</span>
                      {t.thread_id && (
                        <>
                          <span className="meta-sep">·</span>
                          <span>TID {t.thread_id}</span>
                        </>
                      )}
                      <span className="meta-sep">·</span>
                      <span>Started {formatClock(t.started_at)}</span>
                    </div>
                    <div className="row">
                      <button type="button" className="btn btn-sm" onClick={() => toggleLogs(t.task_id)}>
                        <Terminal size={14} /> {showLogs ? 'Hide logs' : `Logs (${t.logs?.length || 0})`}
                      </button>
                      <button
                        type="button"
                        className="btn btn-sm btn-danger-outline"
                        onClick={() => handleKillTask(t.task_id)}
                        disabled={killingTaskId === t.task_id}
                      >
                        <Trash2 size={14} />
                        {killingTaskId === t.task_id ? 'Stopping...' : 'Kill task'}
                      </button>
                    </div>
                  </div>
                  <TaskProgress task={t} />
                  {showLogs && (
                    <div className="log-console">
                      {(t.logs || []).length > 0 ? t.logs.join('\n') : 'Waiting for logs...'}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </section>

      {/* Spawned Child OS Processes & OBS Listener */}
      <section className="surface-sheet stack-md">
        <div className="section-header">
          <h2 className="section-heading">Subprocesses and background services</h2>
          <span className={`status-label ${childProcesses.length > 0 ? 'danger' : 'muted'}`}>
            {childProcesses.length} child process{childProcesses.length === 1 ? '' : 'es'}
          </span>
        </div>

        <div className="line-list">
          <div className="line-row inline">
            <div className="row wrap">
              <Radio size={17} color={obs.running ? 'var(--success)' : 'var(--text-muted)'} />
              <div>
                <div className="strong">OBS WebSocket auto-clipper</div>
                <div className="small muted">
                  {obs.host ? `${obs.host}:${obs.port}` : 'ws://127.0.0.1:4455'}
                  {obs.last_error ? ` · ${obs.last_error}` : ''}
                </div>
              </div>
            </div>
            <div className="row">
              <span className={`status-label ${obs.running ? 'success' : 'muted'}`}>
                {obs.running ? 'Running' : 'Stopped'}
              </span>
              {obs.running && (
                <button
                  type="button"
                  className="btn btn-sm btn-danger-outline"
                  onClick={handleStopObs}
                  disabled={stoppingObs}
                >
                  {stoppingObs ? 'Stopping...' : 'Stop OBS'}
                </button>
              )}
            </div>
          </div>

          {childProcesses.length === 0 ? (
            <div className="line-row">
              <span className="small muted">No active child subprocesses spawned under the OmniClips server.</span>
            </div>
          ) : (
            childProcesses.map((proc) => (
              <div key={proc.pid} className="line-row inline">
                <div className="meta-line">
                  <code>PID {proc.pid}</code>
                  <strong style={{ color: 'var(--text)' }}>{proc.name || 'subprocess'}</strong>
                  <span className="meta-sep">·</span>
                  <span>Parent PID {proc.parent_pid}</span>
                </div>
                <button
                  type="button"
                  className="btn btn-sm btn-danger-outline"
                  onClick={() => handleKillProcess(proc.pid)}
                  disabled={killingPid === proc.pid}
                >
                  {killingPid === proc.pid ? 'Stopping...' : 'Kill PID'}
                </button>
              </div>
            ))
          )}
        </div>
      </section>

      {/* Recent Task History */}
      <section className="surface-sheet stack-md">
        <div className="section-header">
          <h2 className="section-heading">Recent task history</h2>
          <div className="segmented" role="radiogroup" aria-label="Filter task history">
            {HISTORY_FILTERS.map((f) => (
              <button
                key={f.id}
                type="button"
                role="radio"
                aria-checked={historyFilter === f.id}
                className={historyFilter === f.id ? 'active' : ''}
                onClick={() => setHistoryFilter(f.id)}
              >
                {f.label}
              </button>
            ))}
          </div>
        </div>

        {filteredTasks.length === 0 ? (
          <div className="empty-state">No recorded tasks match the selected filter.</div>
        ) : (
          <div className="line-list">
            {filteredTasks.map((t) => {
              const showLogs = Boolean(expandedLogs[t.task_id]);
              return (
                <div key={t.task_id} className="line-row">
                  <div className="row-between wrap">
                    <div className="meta-line">
                      <code>{t.job_id}</code>
                      <span className={`status-label ${statusTone(t.status)}`}>{t.status}</span>
                      <span className="meta-sep">·</span>
                      <span>{t.kind}</span>
                      <span className="meta-sep">·</span>
                      <span>
                        {formatClock(t.started_at)} ({formatDuration(t.started_at, t.finished_at)})
                      </span>
                    </div>
                    <div className="row">
                      <button type="button" className="btn btn-sm" onClick={() => toggleLogs(t.task_id)}>
                        {showLogs ? 'Hide logs' : `Logs (${t.logs?.length || 0})`}
                      </button>
                      {(t.status === 'running' || t.status === 'queued') && (
                        <button
                          type="button"
                          className="btn btn-sm btn-danger-outline"
                          onClick={() => handleKillTask(t.task_id)}
                          disabled={killingTaskId === t.task_id}
                        >
                          Kill
                        </button>
                      )}
                      {t.status === 'completed' && onOpenJobStudio && (
                        <button
                          type="button"
                          className="btn btn-sm"
                          onClick={() => onOpenJobStudio(t.job_id)}
                        >
                          <Scissors size={14} /> Open Studio
                        </button>
                      )}
                    </div>
                  </div>
                  {t.error && <div className="small text-danger">{t.error}</div>}
                  {showLogs && (
                    <div className="log-console">
                      {(t.logs || []).length > 0 ? t.logs.join('\n') : 'No log output captured.'}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
}
