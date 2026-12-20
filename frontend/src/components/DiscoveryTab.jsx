import React, { useEffect, useId, useState } from 'react';
import { ExternalLink, Flame, Radio, Rocket, Search } from 'lucide-react';
import { api, formatSec, safeExternalUrl } from '../api/client';
import ProgressBar from './ProgressBar';

export default function DiscoveryTab({ connected = true, onClipCandidate, notify }) {
  const idPrefix = useId();
  const [query, setQuery] = useState('GTA 6 gameplay');
  const [mode, setMode] = useState('vod');
  const [hours, setHours] = useState(24);
  const [top, setTop] = useState(10);
  const [candidates, setCandidates] = useState([]);
  const [snapshots, setSnapshots] = useState([]);
  const [activeSnapshot, setActiveSnapshot] = useState('');
  const [searching, setSearching] = useState(false);

  const loadSnapshots = () => {
    api
      .listDiscoverySnapshots()
      .then((res) => setSnapshots(res || []))
      .catch(() => {});
  };

  useEffect(() => {
    if (connected) loadSnapshots();
  }, [connected]);

  const handleDiscover = async (e) => {
    e.preventDefault();
    if (!query.trim()) {
      notify('Enter a search query or YouTube channel URL.', 'error');
      return;
    }
    setSearching(true);
    try {
      const res = await api.discover({
        query: query.trim(),
        mode,
        hours: Number(hours),
        top: Number(top),
        save_snapshot: true,
      });
      setCandidates(res.candidates || []);
      setActiveSnapshot('');
      loadSnapshots();
      notify(`Found ${res.candidates?.length || 0} candidate(s).`, 'success');
    } catch (err) {
      notify(`Discovery failed: ${err.message}`, 'error');
    } finally {
      setSearching(false);
    }
  };

  return (
    <div className="stack-lg">
      <form className="surface-sheet stack-lg" onSubmit={handleDiscover}>
        <div className="section-header">
          <div>
            <h2 className="section-heading">Find high-velocity videos to clip</h2>
            <p className="section-desc">
              Scans YouTube for fast-growing uploads or active livestreams locally without an API key.
            </p>
          </div>
          <div className="segmented" role="radiogroup" aria-label="Discovery mode">
            <button
              type="button"
              role="radio"
              aria-checked={mode === 'vod'}
              className={mode === 'vod' ? 'active' : ''}
              onClick={() => setMode('vod')}
            >
              <Flame size={14} /> Trending videos
            </button>
            <button
              type="button"
              role="radio"
              aria-checked={mode === 'live'}
              className={mode === 'live' ? 'active' : ''}
              onClick={() => setMode('live')}
            >
              <Radio size={14} /> Live now
            </button>
          </div>
        </div>

        <div className="grid-3">
          <div className="field">
            <label className="field-label" htmlFor={`${idPrefix}-query`}>
              <span>Topic or channel URL</span>
            </label>
            <input
              id={`${idPrefix}-query`}
              type="text"
              className="input"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="GTA 6, Valorant clutch, or channel URL..."
            />
          </div>

          <div className="field">
            <label className="field-label" htmlFor={`${idPrefix}-hours`}>
              <span>Look back window</span>
              <span className="field-value">{hours}h</span>
            </label>
            <input
              id={`${idPrefix}-hours`}
              type="range"
              className="range-input"
              min={1}
              max={168}
              value={hours}
              disabled={mode === 'live'}
              onChange={(e) => setHours(Number(e.target.value))}
            />
          </div>

          <div className="field">
            <label className="field-label" htmlFor={`${idPrefix}-top`}>
              <span>Result limit</span>
              <span className="field-value">{top}</span>
            </label>
            <input
              id={`${idPrefix}-top`}
              type="range"
              className="range-input"
              min={3}
              max={30}
              value={top}
              onChange={(e) => setTop(Number(e.target.value))}
            />
          </div>
        </div>

        {searching && (
          <div className="stack-xs">
            <ProgressBar label="Scanning YouTube" />
            <span className="field-hint">Scanning YouTube. This usually takes 10 to 30 seconds.</span>
          </div>
        )}

        <div className="row-end">
          <button type="submit" className="btn btn-primary" disabled={searching}>
            <Search size={16} /> {searching ? 'Scanning...' : 'Scan YouTube'}
          </button>
        </div>
      </form>

      {candidates.length > 0 && (
        <section className="surface-sheet stack-md">
          <div className="section-header">
            <h2 className="section-heading">Scan results ({candidates.length})</h2>
          </div>
          <div className="grid-auto">
            {candidates.map((c) => (
              <article key={c.video_id} className="clip-item">
                <div className="meta-line">
                  <span className={`status-label ${c.already_archived ? 'warn' : 'success'}`}>
                    {c.already_archived ? 'Already clipped' : 'New'}
                  </span>
                  <span className="meta-sep">·</span>
                  <span className="strong">
                    {c.mode === 'live'
                      ? `${(c.concurrent_viewers || 0).toLocaleString()} watching`
                      : `${Math.round(c.views_per_hour).toLocaleString()} views/hr`}
                  </span>
                </div>
                <div className="stack-xs">
                  <div className="clip-title">{c.title}</div>
                  <div className="meta-line">
                    <span>{c.channel || 'Unknown channel'}</span>
                    <span className="meta-sep">·</span>
                    <span>{formatSec(c.duration_sec)}</span>
                    {c.age_hours != null && (
                      <>
                        <span className="meta-sep">·</span>
                        <span>{c.age_hours.toFixed(1)}h ago</span>
                      </>
                    )}
                  </div>
                </div>
                <div className="row" style={{ marginTop: 'auto' }}>
                  {(() => {
                    const safeUrl = safeExternalUrl(c.url);
                    return safeUrl ? (
                      <a href={safeUrl} target="_blank" rel="noopener noreferrer" className="btn btn-sm">
                        <ExternalLink size={14} /> Open
                      </a>
                    ) : null;
                  })()}
                  <button
                    type="button"
                    className="btn btn-sm btn-primary"
                    style={{ flex: 1 }}
                    onClick={() => onClipCandidate(c)}
                  >
                    <Rocket size={14} /> Load in Create
                  </button>
                </div>
              </article>
            ))}
          </div>
        </section>
      )}

      {snapshots.length > 0 && (
        <section className="surface-sheet stack-sm">
          <h2 className="section-heading">Saved scans</h2>
          <div className="tab-strip" role="tablist" aria-label="Saved discovery scans">
            {snapshots.map((snap) => (
              <button
                key={snap.filename}
                type="button"
                role="tab"
                aria-selected={activeSnapshot === snap.filename}
                className={`tab-strip-item ${activeSnapshot === snap.filename ? 'active' : ''}`}
                onClick={() => {
                  setCandidates(snap.candidates || []);
                  setActiveSnapshot(snap.filename);
                  notify(`Loaded snapshot "${snap.query}" (${snap.candidates?.length || 0} items).`, 'success');
                }}
              >
                <span>{snap.query || snap.filename}</span>
                <span className="muted">({snap.candidates?.length || 0})</span>
              </button>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
