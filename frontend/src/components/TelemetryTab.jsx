import React, { useEffect, useState } from 'react';
import { Play } from 'lucide-react';
import { api, formatBytes, formatSec } from '../api/client';
import HeatmapChart from './HeatmapChart';

const STAGES = [
  { id: 'stage_1_ingest', label: 'Stage 1: Download and ingest' },
  { id: 'stage_2_audio_asr', label: 'Stage 2: Audio and transcription' },
  { id: 'stage_3_vision_highlights', label: 'Stage 3: Find highlights' },
  { id: 'stage_4_subtitles_assembly', label: 'Stage 4: Captions and assembly' },
  { id: 'stage_5_enhance_export', label: 'Stage 5: Enhance and export' },
];

export default function TelemetryTab({ connected = true, jobId, timeline, onTaskStarted, notify }) {
  const [vodMeta, setVodMeta] = useState(null);
  const [runningStage, setRunningStage] = useState('');

  useEffect(() => {
    if (!connected || !jobId) {
      setVodMeta(null);
      return undefined;
    }
    let cancelled = false;
    api
      .getVodMetadata(jobId)
      .then((res) => {
        if (!cancelled) setVodMeta(res?.metadata || null);
      })
      .catch(() => {
        if (!cancelled) setVodMeta(null);
      });
    return () => {
      cancelled = true;
    };
  }, [connected, jobId]);

  const manifest = timeline?.manifest;
  const tracking = timeline?.tracking;
  const calibration = tracking?.webcam_calibration;
  const ingestStats = manifest?.ingest_stats;

  const triggerStage = async (stageId) => {
    if (!jobId) return;
    setRunningStage(stageId);
    try {
      const res = await api.runStage(jobId, stageId, false);
      onTaskStarted(res.task_id, res.job_id);
      notify(`Triggered ${stageId} for ${jobId}.`, 'success');
    } catch (err) {
      notify(`Stage trigger failed: ${err.message}`, 'error');
    } finally {
      setRunningStage('');
    }
  };

  if (!manifest) {
    return (
      <div className="empty-state">
        Pick an active job to inspect download savings, webcam calibration, and per-clip layout segments.
      </div>
    );
  }

  return (
    <div className="stack-lg">
      {/* Two-Pass Bandwidth & Heatmap */}
      <section className="surface-sheet stack-lg">
        <div className="section-header">
          <div>
            <h2 className="section-heading">Download efficiency</h2>
            <p className="section-desc">
              Ingest strategy <code>{ingestStats?.resolved_mode || manifest.ingest_mode || 'local'}</code>
            </p>
          </div>
          {ingestStats?.bandwidth_saved_pct != null && (
            <span className="status-label success">Saved {ingestStats.bandwidth_saved_pct}% bandwidth</span>
          )}
        </div>

        <div className="metric-strip">
          <div className="metric-cell">
            <span className="metric-label">Downloaded</span>
            <span className="metric-value">{formatBytes(ingestStats?.total_downloaded_bytes || 0)}</span>
            <span className="metric-sub">
              of {ingestStats?.estimated_full_vod_bytes ? formatBytes(ingestStats.estimated_full_vod_bytes) : 'N/A'} full video
            </span>
          </div>
          <div className="metric-cell">
            <span className="metric-label">Sections pulled</span>
            <span className="metric-value">{manifest.downloaded_sections?.length || 0}</span>
            <span className="metric-sub">Peak ranges fetched</span>
          </div>
          <div className="metric-cell">
            <span className="metric-label">Skipped modules</span>
            <span className="metric-value">{manifest.skipped_modules?.length || 0}</span>
            <span className="metric-sub">
              {manifest.skipped_modules?.length ? manifest.skipped_modules.join(', ') : 'None skipped'}
            </span>
          </div>
        </div>

        <HeatmapChart
          points={vodMeta?.heatmap || []}
          durationSec={vodMeta?.duration_sec || manifest.vod_duration_sec || 0}
          windows={(manifest.downloaded_sections || []).map((s) => ({
            start_sec: s.vod_start_sec,
            end_sec: s.vod_end_sec,
          }))}
          title="Replay heatmap and downloaded sections"
        />
      </section>

      {/* Vision Calibration & Layout Segments */}
      <section className="surface-sheet stack-lg">
        <div className="section-header">
          <h2 className="section-heading">Webcam calibration and layout tracking</h2>
          {tracking && (
            <span className="status-label muted">
              {tracking.frame_width}x{tracking.frame_height} at {tracking.fps} fps
            </span>
          )}
        </div>

        {calibration ? (
          <div className="metric-strip">
            <div className="metric-cell">
              <span className="metric-label">Webcam position</span>
              <span className="metric-value">
                {calibration.has_corner_webcam ? `${calibration.corner}` : 'No fixed webcam'}
              </span>
              {calibration.webcam_box && (
                <span className="metric-sub">
                  x={calibration.webcam_box.x}, y={calibration.webcam_box.y}, {calibration.webcam_box.width}x{calibration.webcam_box.height}
                </span>
              )}
            </div>
            <div className="metric-cell">
              <span className="metric-label">Face visibility</span>
              <span className="metric-value">{Math.round((calibration.presence_ratio || 0) * 100)}%</span>
              <span className="metric-sub">
                Centroid IQR: {calibration.centroid_iqr_ratio?.toFixed(4) ?? 'N/A'}
              </span>
            </div>
            <div className="metric-cell">
              <span className="metric-label">Border clarity (SNR)</span>
              <span className="metric-value">{calibration.border_edge_snr?.toFixed(2) ?? 'N/A'}</span>
              <span className="metric-sub">
                Green-screen fallback: {calibration.fallback_roi_used ? 'Yes' : 'No'}
              </span>
            </div>
          </div>
        ) : (
          <div className="empty-state">No webcam tracking data recorded for this job.</div>
        )}

        {(tracking?.clips || []).length > 0 && (
          <div className="line-list">
            {tracking.clips.map((ct) => (
              <div key={ct.clip_id} className="line-row">
                <div className="row-between wrap">
                  <strong className="strong">
                    {ct.clip_id} <span className="muted">({ct.crop_mode})</span>
                  </strong>
                  <span className="small muted tabular">
                    {formatSec(ct.start_sec)} to {formatSec(ct.end_sec)} · {ct.frames?.length || 0} samples
                  </span>
                </div>
                {ct.layout_segments?.length > 0 && (
                  <div className="meta-line">
                    {ct.layout_segments.map((seg, i) => (
                      <span key={i}>
                        {i > 0 && <span className="meta-sep"> · </span>}
                        {seg.crop_mode}: {seg.start_sec.toFixed(1)}s to {seg.end_sec.toFixed(1)}s
                      </span>
                    ))}
                  </div>
                )}
              </div>
            ))}
          </div>
        )}
      </section>

      {/* Stage-by-Stage Runner */}
      <section className="surface-sheet stack-md">
        <div>
          <h2 className="section-heading">Re-run a single pipeline stage</h2>
          <p className="section-desc">Trigger one processing stage without redoing earlier work.</p>
        </div>
        <div className="row wrap">
          {STAGES.map((st) => (
            <button
              key={st.id}
              type="button"
              className="btn btn-sm"
              disabled={Boolean(runningStage)}
              onClick={() => triggerStage(st.id)}
            >
              <Play size={13} /> {runningStage === st.id ? 'Starting...' : st.label}
            </button>
          ))}
        </div>
      </section>
    </div>
  );
}
