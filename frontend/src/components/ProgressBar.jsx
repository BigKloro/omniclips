import React, { useEffect, useState } from 'react';
import { Check } from 'lucide-react';

export const PIPELINE_STAGES = [
  { id: 'stage_1_ingest', label: 'Download and ingest' },
  { id: 'stage_2_audio_asr', label: 'Audio and transcription' },
  { id: 'stage_3_vision_highlights', label: 'Find highlights' },
  { id: 'stage_4_subtitles_assembly', label: 'Captions and assembly' },
  { id: 'stage_5_enhance_export', label: 'Enhance and export' },
];

/** value 0..1 renders a determinate bar; omitted value renders an indeterminate bar. */
export default function ProgressBar({ value, tone = '', thin = false, label }) {
  const indeterminate = value == null;
  const pct = indeterminate ? 0 : Math.round(Math.max(0, Math.min(1, value)) * 100);
  return (
    <div
      className={`progress ${indeterminate ? 'indeterminate' : ''} ${tone} ${thin ? 'thin' : ''}`}
      role="progressbar"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={indeterminate ? undefined : pct}
    >
      <div
        className="progress-fill"
        style={indeterminate ? undefined : { transform: `scaleX(${pct / 100})` }}
      />
    </div>
  );
}

/** Stage-granular progress of a pipeline task snapshot. */
export function taskProgress(task) {
  if (!task) return { value: 0, index: 0, stage: null, done: false, failed: false, cancelled: false };
  const doneIds = new Set(task.completed_stages || []);
  const doneCount = PIPELINE_STAGES.filter((s) => doneIds.has(s.id)).length;
  const runningIdx = PIPELINE_STAGES.findIndex((s) => s.id === task.current_stage);
  const isRunning = task.status === 'running' || task.status === 'queued';
  const finished = task.status === 'completed';
  const cancelled = task.status === 'cancelled';
  const value = finished ? 1 : Math.min(0.97, (doneCount + (isRunning && runningIdx >= 0 ? 0.5 : 0)) / PIPELINE_STAGES.length);
  return {
    value,
    index: runningIdx >= 0 ? runningIdx : Math.min(doneCount, PIPELINE_STAGES.length - 1),
    stage: PIPELINE_STAGES[runningIdx] || null,
    done: finished,
    failed: task.status === 'failed',
    cancelled,
    running: isRunning,
  };
}

export function stageState(task, manifest, stageId) {
  if (!task) return manifest?.completed_stages?.includes(stageId) ? 'done' : 'pending';
  if (task.completed_stages?.includes(stageId)) return 'done';
  if ((task.status === 'running' || task.status === 'queued') && task.current_stage === stageId) return 'running';
  return 'pending';
}

function formatElapsed(ms) {
  const s = Math.max(0, Math.floor(ms / 1000));
  const m = Math.floor(s / 60);
  return m > 0 ? `${m}m ${String(s % 60).padStart(2, '0')}s` : `${s}s`;
}

/** Live bar, stage label, and elapsed timer for a running pipeline task. */
export function TaskProgress({ task, compact = false }) {
  const p = taskProgress(task);
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!p.running) return undefined;
    const t = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(t);
  }, [p.running]);

  if (!task) return null;
  const started = task.started_at ? Date.parse(task.started_at) : NaN;
  const ended = task.finished_at ? Date.parse(task.finished_at) : now;
  const elapsed = Number.isFinite(started) ? formatElapsed(ended - started) : '';
  const tone = p.failed || p.cancelled ? 'error' : p.done ? 'success' : '';

  let text;
  if (p.cancelled) text = 'Cancelled';
  else if (p.failed) text = 'Failed';
  else if (p.done) text = 'Done';
  else text = `Stage ${p.index + 1} of ${PIPELINE_STAGES.length}: ${(p.stage || PIPELINE_STAGES[p.index]).label}`;

  return (
    <div className="stack-xs">
      <div className="progress-label">
        <span style={{ color: 'var(--text)', fontWeight: 500 }}>
          {text}
        </span>
        <span>
          {Math.round(p.value * 100)}%{elapsed ? ` · ${elapsed}` : ''}
        </span>
      </div>
      <ProgressBar value={p.value} tone={tone} thin={compact} label="Pipeline progress" />
    </div>
  );
}

export function StageList({ task, manifest }) {
  return (
    <ol className="steps">
      {PIPELINE_STAGES.map((st) => {
        const state = stageState(task, manifest, st.id);
        return (
          <li key={st.id} className={`step ${state}`}>
            <span className="step-dot">{state === 'done' && <Check size={11} strokeWidth={3} />}</span>
            {st.label}
          </li>
        );
      })}
    </ol>
  );
}
