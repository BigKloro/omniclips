import React, { useEffect, useId, useState } from 'react';
import { BellRing, Edit3, ExternalLink, RefreshCw } from 'lucide-react';
import { api, safeExternalUrl } from '../api/client';
import ModalDialog from './ModalDialog';
import ProgressBar from './ProgressBar';

export default function ScoreboardTab({ connected = true, notify }) {
  const idPrefix = useId();
  const [data, setData] = useState({ entries: [], report: null });
  const [loading, setLoading] = useState(false);
  const [editingEntry, setEditingEntry] = useState(null);
  const [formState, setFormState] = useState({
    platform: 'tiktok',
    post_url: '',
    posted_at: '',
    views_24h: '',
    views_72h: '',
    avg_watch_pct: '',
    likes: '',
    notes: '',
  });
  const [saving, setSaving] = useState(false);

  const loadScoreboard = async () => {
    setLoading(true);
    try {
      const res = await api.getScoreboard();
      setData(res);
    } catch (err) {
      notify(`Failed loading scoreboard: ${err.message}`, 'error');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (connected) loadScoreboard();
  }, [connected]);

  const openEditModal = (entry) => {
    setEditingEntry(entry);
    setFormState({
      platform: entry.platform || 'tiktok',
      post_url: entry.post_url || '',
      posted_at: entry.posted_at || new Date().toISOString(),
      views_24h: entry.views_24h ?? '',
      views_72h: entry.views_72h ?? '',
      avg_watch_pct: entry.avg_watch_pct ?? '',
      likes: entry.likes ?? '',
      notes: entry.notes || '',
    });
  };

  const handleSaveMetrics = async (e) => {
    e.preventDefault();
    if (!editingEntry) return;
    setSaving(true);
    try {
      const payload = {
        platform: formState.platform || null,
        post_url: formState.post_url.trim() || null,
        posted_at: formState.posted_at.trim() || null,
        views_24h: formState.views_24h === '' ? null : Number(formState.views_24h),
        views_72h: formState.views_72h === '' ? null : Number(formState.views_72h),
        avg_watch_pct: formState.avg_watch_pct === '' ? null : Number(formState.avg_watch_pct),
        likes: formState.likes === '' ? null : Number(formState.likes),
        notes: formState.notes,
      };
      await api.updateScoreboard(editingEntry.clip_uid, payload);
      setEditingEntry(null);
      await loadScoreboard();
      notify(`Updated scoreboard for ${editingEntry.clip_uid}.`, 'success');
    } catch (err) {
      notify(`Failed updating metrics: ${err.message}`, 'error');
    } finally {
      setSaving(false);
    }
  };

  const report = data.report || {};
  const overall = report.overall || {};
  const due24 = report.due_for_checkin_24h || [];
  const due72 = report.due_for_checkin_72h || [];

  return (
    <div className="stack-lg">
      {/* Analytics Summary */}
      <section className="surface-sheet stack-lg">
        <div className="section-header">
          <div>
            <h2 className="section-heading">Retention and reach overview</h2>
            <p className="section-desc">Compare clip performance across TikTok, YouTube Shorts, and Reels.</p>
          </div>
          <button type="button" className="btn btn-sm" onClick={loadScoreboard} disabled={loading}>
            <RefreshCw size={14} className={loading ? 'spin' : ''} /> Refresh
          </button>
        </div>

        {loading && <ProgressBar thin label="Loading scoreboard" />}

        <div className="metric-strip">
          <div className="metric-cell">
            <span className="metric-label">Total clips</span>
            <span className="metric-value">{report.total_clips ?? 0}</span>
            <span className="metric-sub">{report.posted_clips ?? 0} posted</span>
          </div>
          <div className="metric-cell">
            <span className="metric-label">Average views (24h)</span>
            <span className="metric-value">
              {overall.mean_views_24h != null ? Math.round(overall.mean_views_24h).toLocaleString() : 'N/A'}
            </span>
            <span className="metric-sub">
              Median {overall.median_views_24h != null ? Math.round(overall.median_views_24h).toLocaleString() : 'N/A'}
            </span>
          </div>
          <div className="metric-cell">
            <span className="metric-label">Average watch retention</span>
            <span className="metric-value">
              {overall.mean_avg_watch_pct != null ? `${overall.mean_avg_watch_pct}%` : 'N/A'}
            </span>
            <span className="metric-sub">
              {overall.mean_views_72h != null
                ? `${Math.round(overall.mean_views_72h).toLocaleString()} avg views at 72h`
                : 'No 72h check-ins yet'}
            </span>
          </div>
        </div>

        {/* Grouped Breakdown */}
        <div className="grid-3">
          {[
            { title: 'By vertical framing', groups: report.by_crop_mode || {} },
            { title: 'By quality tier', groups: report.by_publish_tier || {} },
            { title: 'Opening hook impact', groups: report.by_hook_presence || {} },
          ].map((sec) => (
            <div key={sec.title} className="stack-xs">
              <h3 className="subheading">{sec.title}</h3>
              {Object.entries(sec.groups).length === 0 ? (
                <span className="small muted">No logged data yet.</span>
              ) : (
                <div className="line-list">
                  {Object.entries(sec.groups).map(([name, stats]) => (
                    <div key={name} className="kv-row">
                      <span>
                        {name} <span className="muted">({stats.count})</span>
                      </span>
                      <span className="strong">
                        {stats.mean_views_24h != null ? `${Math.round(stats.mean_views_24h).toLocaleString()} views` : 'N/A'}
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          ))}
        </div>
      </section>

      {/* 24h / 72h Check-ins Due */}
      {(due24.length > 0 || due72.length > 0) && (
        <section className="alert-banner warn" style={{ marginBottom: 0 }}>
          <div className="stack-xs">
            <div className="row" style={{ gap: 8 }}>
              <BellRing size={17} color="var(--warn)" />
              <strong className="strong">Check-ins due for posted clips</strong>
            </div>
            <div className="meta-line">
              {due24.map((d) => (
                <span key={`24-${d.clip_uid}`} className="status-label warn">
                  24h: {d.clip_uid} ({d.hours_since_post}h ago)
                </span>
              ))}
              {due72.map((d) => (
                <span key={`72-${d.clip_uid}`} className="status-label danger">
                  72h: {d.clip_uid} ({d.hours_since_post}h ago)
                </span>
              ))}
            </div>
          </div>
        </section>
      )}

      {/* Ledger Entries */}
      <section className="surface-sheet stack-md">
        <h2 className="section-heading">Clip ledger ({data.entries?.length || 0})</h2>
        {!data.entries || data.entries.length === 0 ? (
          <div className="empty-state">Exported clips appear here automatically after a pipeline run.</div>
        ) : (
          <div className="grid-auto">
            {data.entries.map((entry) => {
              const tierTone =
                entry.publish_tier === 'A' ? 'success' : entry.publish_tier === 'B' ? 'warn' : 'muted';
              return (
                <article key={entry.clip_uid} className="clip-item">
                  <div className="row-between">
                    <code>{entry.clip_uid}</code>
                    <span className={`status-label ${tierTone}`}>
                      Tier {entry.publish_tier || 'N/A'}
                    </span>
                  </div>
                  <div className="clip-title">{entry.hook_text || 'No opening hook recorded'}</div>
                  <div className="meta-line">
                    <span>{entry.crop_mode}</span>
                    <span className="meta-sep">·</span>
                    <span>{entry.duration_sec}s</span>
                    {entry.platform && (
                      <>
                        <span className="meta-sep">·</span>
                        <span>{entry.platform}</span>
                      </>
                    )}
                  </div>
                  {(entry.views_24h != null || entry.views_72h != null || entry.avg_watch_pct != null || entry.likes != null) && (
                    <div className="meta-line">
                      {entry.views_24h != null && <span className="strong">24h: {entry.views_24h.toLocaleString()}</span>}
                      {entry.views_72h != null && (
                        <>
                          {entry.views_24h != null && <span className="meta-sep">·</span>}
                          <span className="strong">72h: {entry.views_72h.toLocaleString()}</span>
                        </>
                      )}
                      {entry.avg_watch_pct != null && (
                        <>
                          {(entry.views_24h != null || entry.views_72h != null) && <span className="meta-sep">·</span>}
                          <span>{entry.avg_watch_pct}% watch</span>
                        </>
                      )}
                      {entry.likes != null && (
                        <>
                          {(entry.views_24h != null || entry.views_72h != null || entry.avg_watch_pct != null) && (
                            <span className="meta-sep">·</span>
                          )}
                          <span>{entry.likes.toLocaleString()} likes</span>
                        </>
                      )}
                    </div>
                  )}
                  {entry.notes && (
                    <div className="small muted" style={{ wordBreak: 'break-word' }}>
                      {entry.notes}
                    </div>
                  )}
                  <div className="row" style={{ marginTop: 'auto' }}>
                    {(() => {
                      const safePostUrl = safeExternalUrl(entry.post_url);
                      return safePostUrl ? (
                        <a href={safePostUrl} target="_blank" rel="noopener noreferrer" className="btn btn-sm">
                          <ExternalLink size={14} /> View post
                        </a>
                      ) : null;
                    })()}
                    <button
                      type="button"
                      className="btn btn-sm btn-primary"
                      style={{ flex: 1 }}
                      onClick={() => openEditModal(entry)}
                    >
                      <Edit3 size={14} /> Log metrics
                    </button>
                  </div>
                </article>
              );
            })}
          </div>
        )}
      </section>

      {/* Edit Metrics Modal */}
      <ModalDialog
        open={Boolean(editingEntry)}
        onClose={() => setEditingEntry(null)}
        labelledBy={`${idPrefix}-scoreboard-modal-title`}
      >
        {editingEntry && (
          <form className="stack-md" onSubmit={handleSaveMetrics}>
            <div>
              <h2 id={`${idPrefix}-scoreboard-modal-title`} className="section-heading">Log post metrics</h2>
              <p className="small muted" style={{ margin: '4px 0 0' }}>
                <code>{editingEntry.clip_uid}</code>
              </p>
            </div>

            <div className="grid-2">
              <div className="field">
                <label className="field-label" htmlFor={`${idPrefix}-sb-platform`}><span>Platform</span></label>
                <select id={`${idPrefix}-sb-platform`} className="select" value={formState.platform} onChange={(e) => setFormState({ ...formState, platform: e.target.value })}>
                  <option value="tiktok">TikTok</option>
                  <option value="shorts">YouTube Shorts</option>
                  <option value="reels">Instagram Reels</option>
                </select>
              </div>
              <div className="field">
                <label className="field-label" htmlFor={`${idPrefix}-sb-posted-at`}><span>Posted at</span></label>
                <input id={`${idPrefix}-sb-posted-at`} type="text" className="input" value={formState.posted_at} onChange={(e) => setFormState({ ...formState, posted_at: e.target.value })} />
              </div>
            </div>

            <div className="field">
              <label className="field-label" htmlFor={`${idPrefix}-sb-post-url`}><span>Post URL</span></label>
              <input id={`${idPrefix}-sb-post-url`} type="url" className="input" placeholder="https://..." value={formState.post_url} onChange={(e) => setFormState({ ...formState, post_url: e.target.value })} />
            </div>

            <div className="grid-2">
              <div className="field">
                <label className="field-label" htmlFor={`${idPrefix}-sb-views-24h`}><span>Views (24h)</span></label>
                <input id={`${idPrefix}-sb-views-24h`} type="number" min="0" className="input tabular" value={formState.views_24h} onChange={(e) => setFormState({ ...formState, views_24h: e.target.value })} />
              </div>
              <div className="field">
                <label className="field-label" htmlFor={`${idPrefix}-sb-views-72h`}><span>Views (72h)</span></label>
                <input id={`${idPrefix}-sb-views-72h`} type="number" min="0" className="input tabular" value={formState.views_72h} onChange={(e) => setFormState({ ...formState, views_72h: e.target.value })} />
              </div>
              <div className="field">
                <label className="field-label" htmlFor={`${idPrefix}-sb-avg-watch`}><span>Avg watch %</span></label>
                <input id={`${idPrefix}-sb-avg-watch`} type="number" min="0" step="0.1" className="input tabular" value={formState.avg_watch_pct} onChange={(e) => setFormState({ ...formState, avg_watch_pct: e.target.value })} />
              </div>
              <div className="field">
                <label className="field-label" htmlFor={`${idPrefix}-sb-likes`}><span>Likes</span></label>
                <input id={`${idPrefix}-sb-likes`} type="number" min="0" className="input tabular" value={formState.likes} onChange={(e) => setFormState({ ...formState, likes: e.target.value })} />
              </div>
            </div>

            <div className="field">
              <label className="field-label" htmlFor={`${idPrefix}-sb-notes`}><span>Notes</span></label>
              <input id={`${idPrefix}-sb-notes`} type="text" className="input" value={formState.notes} onChange={(e) => setFormState({ ...formState, notes: e.target.value })} />
            </div>

            <div className="row-end">
              <button type="button" className="btn btn-ghost" onClick={() => setEditingEntry(null)}>Cancel</button>
              <button type="submit" className="btn btn-primary" disabled={saving}>
                {saving ? 'Saving...' : 'Save metrics'}
              </button>
            </div>
          </form>
        )}
      </ModalDialog>
    </div>
  );
}
