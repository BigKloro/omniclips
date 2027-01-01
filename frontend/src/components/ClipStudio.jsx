import React, { useEffect, useId, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowUpRight,
  Check,
  CheckCircle2,
  Copy,
  Download,
  Eye,
  Globe,
  Layers,
  Play,
  RefreshCw,
  Save,
  Scissors,
  Sliders,
  Type,
} from 'lucide-react';
import { api, buildSocialCaptionPack, formatSec, resolveMediaUrl } from '../api/client';
import BrandingControls, {
  defaultOutroState,
  defaultWatermarkState,
  matchBrandingAsset,
} from './BrandingControls';
import CaptionStyleCustomizer from './CaptionStyleCustomizer';
import FramingPicker from './FramingPicker';
import ProgressBar from './ProgressBar';

const SAFE_ZONE_PLATFORMS = [
  { id: 'off', label: 'Off' },
  { id: 'tiktok', label: 'TikTok' },
  { id: 'reels', label: 'Reels' },
  { id: 'shorts', label: 'Shorts' },
  { id: 'all', label: 'All' },
];

const LANG_OPTIONS = ['id', 'es', 'fr', 'pt', 'de', 'ja', 'ko'];

export default function ClipStudio({
  jobId,
  timeline,
  timelineLoading = false,
  timelineError = '',
  onRetryTimeline = null,
  selectedClipId,
  onSelectClipId,
  mediaCacheKey,
  onClipUpdated,
  config,
  fontsInfo,
  brandingAssets,
  onSyncFonts,
  notify,
}) {
  const idPrefix = useId();
  const videoRef = useRef(null);
  const [trimError, setTrimError] = useState('');
  const manifest = timeline?.manifest;
  const clips = manifest?.clips || [];
  const compilation = manifest?.compilation || null;
  const hasCompilation = Boolean(compilation);
  const activeClip = clips.find((c) => c.clip_id === selectedClipId) || clips[0] || null;
  const isCompilationView = hasCompilation && (selectedClipId === '__compilation__' || !activeClip);
  const mediaUrls = timeline?.media_urls || {};

  const [safeZoneMode, setSafeZoneMode] = useState('tiktok');
  const [safeZoneData, setSafeZoneData] = useState(null);
  const [mediaSourceKey, setMediaSourceKey] = useState('rendered');
  const [brandingPreview, setBrandingPreview] = useState('off');
  const [inspectorTab, setInspectorTab] = useState('style');
  const [currentTimeSec, setCurrentTimeSec] = useState(0);

  const [title, setTitle] = useState('');
  const [hookText, setHookText] = useState('');
  const [cropMode, setCropMode] = useState('split_facecam_gameplay');
  const [startSec, setStartSec] = useState(0);
  const [endSec, setEndSec] = useState(30);

  const [captionStyle, setCaptionStyle] = useState({
    font_name: config?.assembly?.captions?.font_name ?? 'Arial Black',
    fonts_dir: config?.assembly?.captions?.fonts_dir ?? '',
    font_size: config?.assembly?.captions?.font_size ?? 76,
    outline: config?.assembly?.captions?.outline ?? 6.5,
    uppercase: config?.assembly?.captions?.uppercase ?? false,
    active_word_color: config?.assembly?.captions?.active_word_color ?? '#FFE600',
    anchor_mode: config?.assembly?.captions?.anchor_mode ?? 'auto',
  });
  const [watermarkState, setWatermarkState] = useState(() =>
    defaultWatermarkState(config, brandingAssets),
  );
  const [outroState, setOutroState] = useState(() =>
    defaultOutroState(config, brandingAssets),
  );

  const [assText, setAssText] = useState('');
  const [selectedLangs, setSelectedLangs] = useState(['id']);
  const [translateBackend, setTranslateBackend] = useState('local_glossary');
  const [startDraft, setStartDraft] = useState('0');
  const [endDraft, setEndDraft] = useState('30');

  const [busyAction, setBusyAction] = useState('');
  const [syncingFonts, setSyncingFonts] = useState(false);

  useEffect(() => {
    const cap = config?.assembly?.captions;
    if (!cap) return;
    setCaptionStyle((prev) => ({
      ...prev,
      font_name: cap.font_name ?? prev.font_name,
      fonts_dir: cap.fonts_dir ?? prev.fonts_dir,
      font_size: cap.font_size ?? prev.font_size,
      outline: cap.outline ?? prev.outline,
      uppercase: cap.uppercase ?? prev.uppercase,
      active_word_color: cap.active_word_color ?? prev.active_word_color,
      anchor_mode: cap.anchor_mode ?? prev.anchor_mode,
    }));
  }, [config]);

  useEffect(() => {
    setStartDraft(String(startSec));
  }, [startSec]);

  useEffect(() => {
    setEndDraft(String(endSec));
  }, [endSec]);

  useEffect(() => {
    const baseWm = defaultWatermarkState(config, brandingAssets);
    const baseOutro = defaultOutroState(config, brandingAssets);
    setCurrentTimeSec(0);
    if (isCompilationView && compilation) {
      setSafeZoneData(null);
      setTitle(compilation.title || '');
      setHookText(compilation.hook_text || '');
      setMediaSourceKey('compilation');
      setWatermarkState(compilation.watermark ? { ...baseWm, ...compilation.watermark } : baseWm);
      setOutroState(compilation.outro ? { ...baseOutro, ...compilation.outro } : baseOutro);
      return;
    }
    if (!activeClip) return;
    setTitle(activeClip.title || '');
    setHookText(activeClip.hook_text || '');
    setCropMode(activeClip.crop_mode || 'split_facecam_gameplay');
    setStartSec(activeClip.start_sec ?? 0);
    setEndSec(activeClip.end_sec ?? 30);
    setWatermarkState(activeClip.watermark ? { ...baseWm, ...activeClip.watermark } : baseWm);
    setOutroState(activeClip.outro ? { ...baseOutro, ...activeClip.outro } : baseOutro);

    if (mediaUrls[`enhanced:${activeClip.clip_id}`]) {
      setMediaSourceKey('enhanced');
    } else if (mediaUrls[`clip:${activeClip.clip_id}`]) {
      setMediaSourceKey('rendered');
    } else {
      setMediaSourceKey('source');
    }
  }, [
    activeClip?.clip_id,
    activeClip?.rendered_path,
    activeClip?.enhanced_path,
    activeClip?.start_sec,
    activeClip?.end_sec,
    activeClip?.title,
    activeClip?.hook_text,
    isCompilationView,
    compilation?.compilation_id,
    compilation?.rendered_path,
    jobId,
    config,
    brandingAssets,
  ]);

  useEffect(() => {
    if (!jobId || !activeClip || isCompilationView) {
      setSafeZoneData(null);
      return undefined;
    }
    let cancelled = false;
    const timer = setTimeout(() => {
      api
        .getSafeZone(jobId, activeClip.clip_id, {
          crop_mode: cropMode,
          font_size: captionStyle.font_size,
          anchor_mode: captionStyle.anchor_mode,
          hook_text: hookText,
        })
        .then((res) => {
          if (!cancelled) setSafeZoneData(res);
        })
        .catch(() => {});
    }, 180);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [jobId, activeClip?.clip_id, isCompilationView, cropMode, captionStyle.font_size, captionStyle.anchor_mode, hookText]);

  useEffect(() => {
    if (inspectorTab !== 'captions' || !jobId || !activeClip || isCompilationView) return undefined;
    let cancelled = false;
    api
      .getSubtitles(jobId, activeClip.clip_id)
      .then((res) => {
        if (!cancelled) setAssText(res?.content || '');
      })
      .catch(() => {
        if (!cancelled) setAssText('');
      });
    return () => {
      cancelled = true;
    };
  }, [inspectorTab, jobId, activeClip?.clip_id, isCompilationView]);

  const compilationSegments = useMemo(() => {
    if (!compilation?.segments?.length) return [];
    let cursor = 0;
    return compilation.segments.map((seg, idx) => {
      const dur = Math.max(0.1, Number(seg.end_sec) - Number(seg.start_sec));
      const item = {
        ...seg,
        index: idx + 1,
        duration: dur,
        cumStart: Number(cursor.toFixed(3)),
        cumEnd: Number((cursor + dur).toFixed(3)),
      };
      cursor += dur;
      return item;
    });
  }, [compilation]);

  const clipWords = useMemo(() => {
    if (!activeClip || isCompilationView || !timeline?.transcript) return [];
    const doc = timeline.transcript;
    const allWords = doc.words?.length
      ? doc.words
      : (doc.segments || []).flatMap((s) => s.words || []);
    if (!allWords.length) return [];

    let matching = allWords.filter(
      (w) => w.end > activeClip.start_sec && w.start < activeClip.end_sec,
    );
    let offset = activeClip.start_sec;
    if (!matching.length && activeClip.section_offset_sec > 0) {
      const vodS = activeClip.section_offset_sec + activeClip.start_sec;
      const vodE = activeClip.section_offset_sec + activeClip.end_sec;
      matching = allWords.filter((w) => w.end > vodS && w.start < vodE);
      offset = vodS;
    }
    return matching.map((w) => ({
      ...w,
      relStart: Math.max(0, w.start - offset),
      relEnd: Math.max(0, w.end - offset),
    }));
  }, [activeClip, isCompilationView, timeline?.transcript]);

  if (timelineLoading) {
    return (
      <div className="surface-sheet stack-md" role="status" aria-live="polite">
        <ProgressBar label="Loading clip timeline" />
        <p className="small muted" style={{ margin: 0 }}>
          Loading clips and metadata for <code>{jobId || 'job'}</code>...
        </p>
      </div>
    );
  }

  if (timelineError) {
    return (
      <div className="alert-banner" role="alert">
        <div className="row">
          <AlertTriangle size={18} color="var(--danger)" />
          <div>
            <div className="strong">Could not load job timeline</div>
            <div className="small muted">{timelineError}</div>
          </div>
        </div>
        {onRetryTimeline && (
          <button type="button" className="btn btn-sm btn-primary" onClick={onRetryTimeline}>
            Retry
          </button>
        )}
      </div>
    );
  }

  if (!manifest || (!activeClip && !hasCompilation)) {
    return (
      <div className="empty-state">
        No clips yet. Launch a job on the Create page, or select a completed job to open the studio.
      </div>
    );
  }

  const resolvedMediaPath = (() => {
    if (isCompilationView) {
      return mediaUrls.compilation || '';
    }
    const cid = activeClip.clip_id;
    if (mediaSourceKey === 'enhanced') return mediaUrls[`enhanced:${cid}`] || mediaUrls[`clip:${cid}`];
    if (mediaSourceKey === 'rendered') return mediaUrls[`clip:${cid}`] || mediaUrls[`enhanced:${cid}`];
    if (mediaSourceKey === 'source') return mediaUrls[`clip_source:${cid}`] || mediaUrls.source;
    if (mediaSourceKey === 'vocals') return mediaUrls[`clip_vocals:${cid}`] || mediaUrls.vocals;
    if (mediaSourceKey === 'accompaniment') {
      return mediaUrls[`clip_accompaniment:${cid}`] || mediaUrls.accompaniment;
    }
    return mediaUrls[`clip:${cid}`];
  })();

  const activeMediaUrl = resolveMediaUrl(resolvedMediaPath, mediaCacheKey);
  const isAudioOnly = mediaSourceKey === 'vocals' || mediaSourceKey === 'accompaniment';
  const matchedWmAsset = matchBrandingAsset(watermarkState?.image_path, brandingAssets?.watermarks);
  const matchedOutroAsset = matchBrandingAsset(outroState?.video_path, brandingAssets?.outros);

  const buildWatermarkPayload = () => ({
    enabled: Boolean(watermarkState?.enabled),
    image_path: watermarkState?.image_path || null,
    scale: Number(watermarkState?.scale ?? 1.0),
    opacity: Number(watermarkState?.opacity ?? 1.0),
    offset_x: Number(watermarkState?.offset_x ?? 0),
    offset_y: Number(watermarkState?.offset_y ?? 0),
  });

  const buildOutroPayload = () => ({
    enabled: Boolean(outroState?.enabled),
    video_path: outroState?.video_path || null,
    scale: Number(outroState?.scale ?? 1.0),
    opacity: Number(outroState?.opacity ?? 1.0),
  });

  const handleSyncFonts = async (dir) => {
    setSyncingFonts(true);
    try {
      await onSyncFonts(dir);
      notify('Synced fonts directory.', 'success');
    } catch (err) {
      notify(`Font sync failed: ${err.message}`, 'error');
    } finally {
      setSyncingFonts(false);
    }
  };

  const handlePatchClip = async (extraPayload = {}, successMsg = 'Saved clip settings.') => {
    const startNum = Number(startSec);
    const endNum = Number(endSec);
    if (!Number.isFinite(startNum) || !Number.isFinite(endNum) || startNum >= endNum) {
      setTrimError('Clip start time must be less than end time.');
      return;
    }
    setTrimError('');
    setBusyAction('patch');
    try {
      const updated = await api.updateClip(jobId, activeClip.clip_id, {
        title: title.trim() || activeClip.title,
        hook_text: hookText,
        crop_mode: cropMode,
        start_sec: startNum,
        end_sec: endNum,
        watermark: buildWatermarkPayload(),
        outro: buildOutroPayload(),
        ...extraPayload,
      });
      setStartSec(updated.start_sec);
      setEndSec(updated.end_sec);
      setHookText(updated.hook_text || '');
      await onClipUpdated(false);
      notify(successMsg, 'success');
    } catch (err) {
      notify(`Update failed: ${err.message}`, 'error');
    } finally {
      setBusyAction('');
    }
  };

  const handleRerender = async (useRawAss = false) => {
    const startNum = Number(startSec);
    const endNum = Number(endSec);
    if (!Number.isFinite(startNum) || !Number.isFinite(endNum) || startNum >= endNum) {
      notify('Clip start time must be less than end time.', 'error');
      return;
    }
    setBusyAction('rerender');
    try {
      const res = await api.rerenderClip(jobId, activeClip.clip_id, {
        title: title.trim() || activeClip.title,
        crop_mode: cropMode,
        hook_text: hookText,
        start_sec: startNum,
        end_sec: endNum,
        use_raw_ass: useRawAss,
        watermark: buildWatermarkPayload(),
        outro: buildOutroPayload(),
        caption_style: {
          font_name: captionStyle.font_name,
          fonts_dir: captionStyle.fonts_dir ?? '',
          font_size: Number(captionStyle.font_size),
          outline: Number(captionStyle.outline),
          uppercase: Boolean(captionStyle.uppercase),
          active_word_color: captionStyle.active_word_color || '#FFE600',
          anchor_mode: captionStyle.anchor_mode || 'auto',
        },
      });
      setBrandingPreview('off');
      await onClipUpdated(true);
      if (inspectorTab === 'captions') {
        const sub = await api.getSubtitles(jobId, activeClip.clip_id);
        setAssText(sub?.content || '');
      }
      notify(
        res.rendered_video
          ? `Re-rendered ${activeClip.clip_id} MP4 and subtitles.`
          : `Updated .ass subtitles for ${activeClip.clip_id}.`,
        'success',
      );
    } catch (err) {
      notify(`Re-render failed: ${err.message}`, 'error');
    } finally {
      setBusyAction('');
    }
  };

  const handleRerenderCompilation = async () => {
    setBusyAction('rerender');
    try {
      const res = await api.rerenderCompilation(jobId, {
        watermark: buildWatermarkPayload(),
        outro: buildOutroPayload(),
        hook_text: hookText,
      });
      setBrandingPreview('off');
      await onClipUpdated(true);
      notify(
        res.rendered_video
          ? 'Re-rendered compilation MP4 with updated watermark and outro.'
          : 'Saved compilation watermark and outro settings.',
        'success',
      );
    } catch (err) {
      notify(`Compilation re-render failed: ${err.message}`, 'error');
    } finally {
      setBusyAction('');
    }
  };

  const handleSaveRawAss = async () => {
    setBusyAction('ass');
    try {
      await api.putSubtitles(jobId, activeClip.clip_id, assText);
      notify('Saved raw .ass file. Use Re-render from this file to burn changes.', 'success');
    } catch (err) {
      notify(`Failed saving .ass: ${err.message}`, 'error');
    } finally {
      setBusyAction('');
    }
  };

  const handleTranslate = async () => {
    if (!selectedLangs.length) {
      notify('Select at least one target language.', 'error');
      return;
    }
    setBusyAction('translate');
    try {
      const res = await api.translateSubtitles(jobId, activeClip.clip_id, selectedLangs, translateBackend);
      await onClipUpdated(false);
      notify(`Generated translations: ${Object.keys(res.multilang_subtitles || {}).join(', ')}`, 'success');
    } catch (err) {
      notify(`Translation failed: ${err.message}`, 'error');
    } finally {
      setBusyAction('');
    }
  };

  const handleEnhance = async () => {
    setBusyAction('enhance');
    try {
      await api.enhanceClip(jobId, activeClip.clip_id, true, true);
      await onClipUpdated(true);
      notify(`AI enhancement finished for ${activeClip.clip_id}.`, 'success');
    } catch (err) {
      notify(`Enhance failed: ${err.message}`, 'error');
    } finally {
      setBusyAction('');
    }
  };

  const handleCopyCaptionPack = async () => {
    const pack = buildSocialCaptionPack({ ...activeClip, title: title.trim() || activeClip?.title, hook_text: hookText }, manifest);
    if (!pack) {
      notify('Add a hook title or creator credit first.', 'error');
      return;
    }
    try {
      if (!navigator?.clipboard?.writeText) {
        throw new Error('Clipboard API unavailable in this browser context');
      }
      await navigator.clipboard.writeText(pack);
      notify('Copied social caption pack.', 'success');
    } catch (err) {
      notify(`Could not copy caption pack: ${err.message}`, 'error');
    }
  };

  const splitY = safeZoneData?.split_seam_y ?? 672;
  const capBox = safeZoneData?.caption_box;
  const hookBox = safeZoneData?.hook_box;
  const captionPreviewY = (() => {
    if (!capBox) return cropMode === 'split_facecam_gameplay' ? splitY - 20 : 1380;
    if (capBox.alignment === 8) return capBox.margin_v;
    if (capBox.alignment === 5) return 910;
    return 1920 - capBox.margin_v - 110;
  })();

  const tierTone =
    activeClip?.publish_tier === 'A'
      ? 'success'
      : activeClip?.publish_tier === 'B'
        ? 'warn'
        : 'danger';

  return (
    <div className="stack-lg">
      {/* Horizontal underlined clip & compilation switcher */}
      <div className="stack-xs">
        <div className="meta-line">
          <span>Job</span>
          <code>{manifest.job_id}</code>
          <span className="meta-sep">·</span>
          <span>{(manifest.clip_mode || 'highlights').replace(/_/g, ' ')}</span>
        </div>
        <div className="tab-strip" role="tablist" aria-label="Job clips">
          {hasCompilation && (
            <button
              type="button"
              role="tab"
              aria-selected={isCompilationView}
              className={`tab-strip-item ${isCompilationView ? 'active' : ''}`}
              onClick={() => onSelectClipId('__compilation__')}
            >
              <Layers size={14} /> Compilation reel ({compilation.segments?.length || 0})
            </button>
          )}
          {clips.map((c) => (
            <button
              key={c.clip_id}
              type="button"
              role="tab"
              aria-selected={!isCompilationView && c.clip_id === activeClip?.clip_id}
              className={`tab-strip-item ${!isCompilationView && c.clip_id === activeClip?.clip_id ? 'active' : ''}`}
              onClick={() => onSelectClipId(c.clip_id)}
            >
              <span>{c.clip_id}</span>
              {c.publish_tier && <span className="muted">Tier {c.publish_tier}</span>}
            </button>
          ))}
        </div>
      </div>

      {/* Main split: Obsidian Broadcast Monitor (left) + White Architectural Inspector (right) */}
      <div className="studio-layout">
        <div className="studio-monitor-col">
          <div className="stack-sm">
            <div className="row-between wrap" style={{ gap: 8 }}>
              <span className="small row" style={{ gap: 6, color: '#ffffff', fontWeight: 600 }}>
                <Eye size={15} color="#f97352" /> Safe zones
              </span>
              {(watermarkState?.enabled || outroState?.enabled) && (
                <div className="segmented" role="radiogroup" aria-label="Branding preview">
                  {[
                    { id: 'off', label: 'Off' },
                    ...(watermarkState?.enabled ? [{ id: 'watermark', label: 'Watermark' }] : []),
                    ...(outroState?.enabled ? [{ id: 'outro', label: 'Outro' }] : []),
                  ].map((bMode) => (
                    <button
                      key={bMode.id}
                      type="button"
                      role="radio"
                      aria-checked={brandingPreview === bMode.id}
                      className={brandingPreview === bMode.id ? 'active' : ''}
                      onClick={() => setBrandingPreview(bMode.id)}
                    >
                      {bMode.label}
                    </button>
                  ))}
                </div>
              )}
            </div>

            <div className="segmented" role="radiogroup" aria-label="Safe zone platform" style={{ width: '100%', justifyContent: 'space-between' }}>
              {SAFE_ZONE_PLATFORMS.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  role="radio"
                  aria-checked={safeZoneMode === p.id}
                  className={safeZoneMode === p.id ? 'active' : ''}
                  style={{ flex: 1, justifyContent: 'center' }}
                  onClick={() => setSafeZoneMode(p.id)}
                >
                  {p.label}
                </button>
              ))}
            </div>
          </div>

          <div className="studio-frame-lg">
            {brandingPreview === 'outro' && outroState?.enabled && matchedOutroAsset?.url ? (
              <div className="branding-outro-preview">
                <video
                  src={resolveMediaUrl(matchedOutroAsset.url)}
                  autoPlay
                  loop
                  muted
                  playsInline
                  style={{
                    transform: `scale(${Number(outroState.scale ?? 1.0)})`,
                    opacity: Number(outroState.opacity ?? 1.0),
                  }}
                />
                <span className="branding-preview-caption">
                  Outro preview · {Math.round((outroState.scale ?? 1) * 100)}% scale · {Math.round((outroState.opacity ?? 1) * 100)}% alpha
                </span>
              </div>
            ) : activeMediaUrl ? (
              isAudioOnly ? (
                <div style={{ height: '100%', display: 'grid', placeItems: 'center', padding: 20 }}>
                  <div className="stack-sm" style={{ width: '100%', textAlign: 'center' }}>
                    <span className="small" style={{ color: '#93c5fd', fontWeight: 600 }}>
                      Audio stem: {mediaSourceKey}
                    </span>
                    <audio
                      ref={videoRef}
                      src={activeMediaUrl}
                      controls
                      onTimeUpdate={(e) => setCurrentTimeSec(e.currentTarget.currentTime)}
                      style={{ width: '100%' }}
                    />
                  </div>
                </div>
              ) : (
                <video
                  ref={videoRef}
                  src={activeMediaUrl}
                  controls
                  playsInline
                  onTimeUpdate={(e) => setCurrentTimeSec(e.currentTarget.currentTime)}
                />
              )
            ) : (
              <div style={{ height: '100%', display: 'grid', placeItems: 'center', color: 'rgba(255,255,255,0.6)', padding: 20, textAlign: 'center' }}>
                No video for this preview source yet.
              </div>
            )}

            {brandingPreview === 'watermark' && watermarkState?.enabled && matchedWmAsset?.url && !isAudioOnly && (
              <div className="branding-overlay-wrap" aria-hidden="true">
                <img
                  src={resolveMediaUrl(matchedWmAsset.url)}
                  alt=""
                  className="branding-overlay-img"
                  style={{
                    opacity: Number(watermarkState.opacity ?? 1.0),
                    transform: `translate(${((watermarkState.offset_x ?? 0) / 1080) * 100}%, ${((watermarkState.offset_y ?? 0) / 1920) * 100}%) scale(${Number(watermarkState.scale ?? 1.0)})`,
                  }}
                />
              </div>
            )}

            {safeZoneMode !== 'off' && !isAudioOnly && !isCompilationView && brandingPreview !== 'outro' && (
              <svg className="safe-zone-svg" viewBox="0 0 1080 1920" preserveAspectRatio="xMidYMid meet">
                <rect
                  x="0"
                  y="0"
                  width="1080"
                  height={safeZoneMode === 'shorts' ? 190 : 210}
                  fill="rgba(244, 63, 94, 0.24)"
                />
                <text x="28" y="64" fill="#fda4af" fontSize="28" fontWeight="700">
                  {safeZoneMode.toUpperCase()} TOP UI HAZARD
                </text>

                <rect
                  x={safeZoneMode === 'reels' || safeZoneMode === 'all' ? 900 : 910}
                  y={safeZoneMode === 'tiktok' || safeZoneMode === 'all' ? 680 : 760}
                  width={safeZoneMode === 'all' ? 180 : 170}
                  height={safeZoneMode === 'all' ? 860 : 780}
                  rx="16"
                  fill="rgba(244, 63, 94, 0.24)"
                />
                <text
                  x="995"
                  y="1120"
                  fill="#fda4af"
                  fontSize="24"
                  fontWeight="700"
                  textAnchor="middle"
                  transform="rotate(-90 995 1120)"
                >
                  LIKE / COMMENT / SHARE
                </text>

                <rect
                  x="0"
                  y={safeZoneMode === 'shorts' ? 1480 : 1440}
                  width="1080"
                  height={safeZoneMode === 'shorts' ? 440 : 480}
                  fill="rgba(244, 63, 94, 0.26)"
                />
                <text x="28" y="1855" fill="#fda4af" fontSize="28" fontWeight="700">
                  DESCRIPTION & AUDIO BAR HAZARD
                </text>

                <rect
                  x="60"
                  y="220"
                  width="830"
                  height="1210"
                  fill="none"
                  stroke="rgba(16, 185, 129, 0.8)"
                  strokeWidth="4"
                  strokeDasharray="16 10"
                />

                {cropMode === 'split_facecam_gameplay' && (
                  <>
                    <line
                      x1="0"
                      y1={splitY}
                      x2="1080"
                      y2={splitY}
                      stroke="#38bdf8"
                      strokeWidth="4"
                      strokeDasharray="12 8"
                    />
                    <text x="24" y={splitY - 12} fill="#38bdf8" fontSize="26" fontWeight="700">
                      SPLIT SEAM ({Math.round((splitY / 1920) * 100)}%)
                    </text>
                  </>
                )}

                {hookText?.trim() && hookBox && hookBox.enabled !== false && (
                  <g>
                    <rect
                      x={hookBox.margin_l}
                      y={hookBox.margin_v}
                      width={Math.max(240, 1080 - hookBox.margin_l - hookBox.margin_r)}
                      height={hookBox.box_height}
                      rx="18"
                      fill="rgba(13, 15, 19, 0.78)"
                      stroke="#f59e0b"
                      strokeWidth="4"
                    />
                    <text
                      x={hookBox.margin_l + (1080 - hookBox.margin_l - hookBox.margin_r) / 2}
                      y={hookBox.margin_v + hookBox.box_height / 2 + 12}
                      fill="#ffffff"
                      fontSize="44"
                      fontWeight="800"
                      textAnchor="middle"
                    >
                      {hookText.slice(0, 26)}
                    </text>
                  </g>
                )}

                <rect
                  x={capBox?.margin_l ?? 80}
                  y={captionPreviewY}
                  width={Math.max(260, 1080 - (capBox?.margin_l ?? 80) - (capBox?.margin_r ?? 160))}
                  height="110"
                  rx="14"
                  fill="rgba(201, 48, 18, 0.16)"
                  stroke={captionStyle.active_word_color || '#FFE600'}
                  strokeWidth="4"
                />
                <text
                  x={(capBox?.margin_l ?? 80) + (1080 - (capBox?.margin_l ?? 80) - (capBox?.margin_r ?? 160)) / 2}
                  y={captionPreviewY + 68}
                  fill={captionStyle.active_word_color || '#FFE600'}
                  fontSize="44"
                  fontWeight="900"
                  textAnchor="middle"
                >
                  {captionStyle.uppercase ? 'CAPTION SAFE ZONE' : 'Caption Safe Zone'}
                </text>
              </svg>
            )}
          </div>

          {!isCompilationView ? (
            <div className="segmented" role="radiogroup" aria-label="Preview media source" style={{ width: '100%' }}>
              {[
                { key: 'rendered', label: 'Rendered' },
                { key: 'enhanced', label: 'Enhanced' },
                { key: 'source', label: 'Raw' },
                { key: 'vocals', label: 'Voice' },
                { key: 'accompaniment', label: 'Game' },
              ].map((src) => (
                <button
                  key={src.key}
                  type="button"
                  role="radio"
                  aria-checked={mediaSourceKey === src.key}
                  className={mediaSourceKey === src.key ? 'active' : ''}
                  style={{ flex: 1, justifyContent: 'center' }}
                  onClick={() => setMediaSourceKey(src.key)}
                >
                  {src.label}
                </button>
              ))}
            </div>
          ) : (
            <div className="meta-line" style={{ justifyContent: 'center', color: 'rgba(255,255,255,0.78)' }}>
              <span style={{ color: '#ffffff', fontWeight: 600 }}>Compilation</span>
              {compilation?.total_duration_sec > 0 && (
                <>
                  <span>·</span>
                  <span>{formatSec(compilation.total_duration_sec)}</span>
                </>
              )}
              {compilation?.audio_stats?.input_lufs != null && (
                <>
                  <span>·</span>
                  <span style={{ color: '#34d399', fontWeight: 600 }}>
                    {(
                      Number(compilation.audio_stats.input_lufs) +
                      Number(compilation.audio_stats.applied_gain_db ?? 0)
                    ).toFixed(1)}{' '}
                    LUFS
                  </span>
                </>
              )}
            </div>
          )}
        </div>

        {/* Right: Compilation Explorer OR Single-Clip Tabbed Inspector */}
        {isCompilationView && compilation ? (
          <div className="surface-sheet stack-lg">
            <div className="section-header">
              <div>
                <h2 className="section-heading">{compilation.title}</h2>
                <p className="section-desc">
                  {String(compilation.mode || '').replace(/_/g, ' ')} · {compilationSegments.length} segments
                  {compilation.topic_prompt ? ` · "${compilation.topic_prompt}"` : ''}
                </p>
              </div>
              <span className="status-label success">{formatSec(compilation.total_duration_sec)}</span>
            </div>

            {compilation.keywords?.length > 0 && (
              <div className="meta-line">
                <strong style={{ color: 'var(--text)' }}>Matched terms:</strong>
                <span>{compilation.keywords.join(', ')}</span>
              </div>
            )}

            <div className="field">
              <label className="field-label">
                <span>
                  Timeline segments <span className="field-hint">click a segment to seek</span>
                </span>
                <span className="field-value">{formatSec(currentTimeSec)}</span>
              </label>
              <div className="segment-list">
                {compilationSegments.map((seg) => {
                  const isActive = currentTimeSec >= seg.cumStart && currentTimeSec < seg.cumEnd;
                  return (
                    <button
                      key={seg.segment_id}
                      type="button"
                      className={`segment-row ${isActive ? 'active' : ''}`}
                      onClick={() => {
                        if (brandingPreview === 'outro') setBrandingPreview('off');
                        if (videoRef.current) {
                          videoRef.current.currentTime = seg.cumStart;
                          videoRef.current.play().catch(() => {});
                        }
                      }}
                    >
                      <div className="row-between wrap" style={{ width: '100%' }}>
                        <strong className="row" style={{ gap: 6 }}>
                          <Play size={13} color="var(--accent)" /> #{seg.index}{' '}
                          {seg.chapter_label ||
                            (seg.matched_keywords?.length
                              ? seg.matched_keywords.join(', ')
                              : seg.segment_id)}
                        </strong>
                        <span className="small muted tabular">
                          {formatSec(seg.cumStart)} to {formatSec(seg.cumEnd)} ({seg.duration.toFixed(1)}s)
                        </span>
                      </div>
                      <div className="meta-line">
                        {seg.creator_credit && <span>{seg.creator_credit}</span>}
                        {seg.hit_count > 1 && (
                          <>
                            <span className="meta-sep">·</span>
                            <span className="text-warn">{seg.hit_count} hits</span>
                          </>
                        )}
                        {seg.relevance_score != null && (
                          <>
                            <span className="meta-sep">·</span>
                            <span className="text-success">Relevance {Math.round(seg.relevance_score)}</span>
                          </>
                        )}
                        {seg.audio_stats?.input_lufs != null && (
                          <>
                            <span className="meta-sep">·</span>
                            <span>{Number(seg.audio_stats.input_lufs).toFixed(1)} LUFS source</span>
                          </>
                        )}
                      </div>
                      {seg.rationale && (
                        <div className="small muted" style={{ textAlign: 'left' }}>
                          {seg.rationale}
                        </div>
                      )}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="stack-md">
              <h3 className="subheading">Watermark and outro branding</h3>
              <BrandingControls
                watermark={watermarkState}
                outro={outroState}
                onWatermarkChange={setWatermarkState}
                onOutroChange={setOutroState}
                brandingAssets={brandingAssets}
                showOffsets
                onPreviewWatermark={() => setBrandingPreview('watermark')}
                onPreviewOutro={() => setBrandingPreview('outro')}
              />
              <div className="row-end">
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={Boolean(busyAction)}
                  onClick={handleRerenderCompilation}
                >
                  <RefreshCw size={15} className={busyAction === 'rerender' ? 'spin' : ''} />
                  {busyAction === 'rerender' ? 'Re-rendering compilation...' : 'Apply and re-render compilation'}
                </button>
              </div>
            </div>

            <div className="row wrap">
              {mediaUrls.compilation && (
                <a
                  href={resolveMediaUrl(mediaUrls.compilation, mediaCacheKey)}
                  download={`${manifest.job_id}_compilation.mp4`}
                  className="btn"
                >
                  <Download size={15} /> Download MP4
                </a>
              )}
              {mediaUrls.compilation_subtitles && (
                <a
                  href={resolveMediaUrl(mediaUrls.compilation_subtitles, mediaCacheKey)}
                  download={`${manifest.job_id}_compilation.ass`}
                  className="btn"
                >
                  <Download size={15} /> Subtitles (.ass)
                </a>
              )}
              {mediaUrls.kdenlive && (
                <a
                  href={resolveMediaUrl(mediaUrls.kdenlive, mediaCacheKey)}
                  download={`${manifest.job_id}.kdenlive`}
                  className="btn"
                >
                  <Download size={15} /> {manifest.job_id}.kdenlive
                </a>
              )}
              {mediaUrls.shotcut && (
                <a
                  href={resolveMediaUrl(mediaUrls.shotcut, mediaCacheKey)}
                  download={`${manifest.job_id}.mlt`}
                  className="btn"
                >
                  <Download size={15} /> {manifest.job_id}.mlt
                </a>
              )}
            </div>
          </div>
        ) : (
          <div className="surface-sheet stack-lg">
            <div className="segmented" role="tablist" aria-label="Clip inspector">
              {[
                { id: 'style', label: 'Style', icon: Sliders },
                { id: 'trim', label: 'Trim', icon: Scissors },
                { id: 'captions', label: 'Captions', icon: Globe },
                { id: 'publish', label: 'Publish', icon: CheckCircle2 },
              ].map((tab) => {
                const Icon = tab.icon;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    role="tab"
                    aria-selected={inspectorTab === tab.id}
                    className={inspectorTab === tab.id ? 'active' : ''}
                    onClick={() => setInspectorTab(tab.id)}
                  >
                    <Icon size={14} /> {tab.label}
                  </button>
                );
              })}
            </div>

            {busyAction && (
              <div className="stack-xs">
                <ProgressBar label="Working" />
                <span className="field-hint">
                  {{
                    patch: 'Saving clip settings...',
                    rerender: 'Re-rendering video and subtitles. This can take a minute.',
                    ass: 'Saving subtitle file...',
                    translate: 'Translating subtitles...',
                    enhance: 'AI enhancing (upscale and 60 fps). This can take a while.',
                  }[busyAction] || 'Working...'}
                </span>
              </div>
            )}

            {/* TAB 1: Style & Hook */}
            {inspectorTab === 'style' && (
              <div className="stack-lg">
                <div className="grid-2">
                  <div className="field">
                    <label className="field-label" htmlFor={`${idPrefix}-clip-title`}>
                      <span>Title</span>
                    </label>
                    <input
                      id={`${idPrefix}-clip-title`}
                      type="text"
                      className="input"
                      value={title}
                      onChange={(e) => setTitle(e.target.value)}
                    />
                  </div>
                  <div className="field">
                    <div className="field-label">
                      <label htmlFor={`${idPrefix}-clip-hook`}>Opening hook</label>
                      <button
                        type="button"
                        className="help-link"
                        disabled={busyAction === 'patch'}
                        onClick={() => handlePatchClip({ auto_generate_hook: true }, 'Auto-extracted local opening hook.')}
                      >
                        <Type size={14} /> Auto-generate
                      </button>
                    </div>
                    <input
                      id={`${idPrefix}-clip-hook`}
                      type="text"
                      className="input"
                      placeholder="Banner text shown for the first 3s"
                      value={hookText}
                      onChange={(e) => setHookText(e.target.value)}
                    />
                  </div>
                </div>

                <div className="field">
                  <label className="field-label">
                    <span>Vertical framing</span>
                  </label>
                  <FramingPicker value={cropMode} onChange={setCropMode} />
                </div>

                <div className="workflow-section">
                  <h3 className="subheading">Caption styling</h3>
                  <CaptionStyleCustomizer
                    style={captionStyle}
                    onChange={setCaptionStyle}
                    fontsInfo={fontsInfo}
                    onSyncFonts={handleSyncFonts}
                    syncingFonts={syncingFonts}
                    showAnchorMode
                    compact
                  />
                </div>

                <div className="workflow-section">
                  <h3 className="subheading">Watermark and outro branding</h3>
                  <BrandingControls
                    watermark={watermarkState}
                    outro={outroState}
                    onWatermarkChange={setWatermarkState}
                    onOutroChange={setOutroState}
                    brandingAssets={brandingAssets}
                    showOffsets
                    onPreviewWatermark={() => setBrandingPreview('watermark')}
                    onPreviewOutro={() => setBrandingPreview('outro')}
                  />
                </div>

                <div className="row-end">
                  <button
                    type="button"
                    className="btn"
                    disabled={Boolean(busyAction)}
                    onClick={() => handlePatchClip({}, 'Saved metadata to manifest.json.')}
                    title="Saves title, hook, and framing without re-rendering the video"
                  >
                    <Save size={15} /> Save metadata
                  </button>
                  <button
                    type="button"
                    className="btn btn-primary"
                    disabled={Boolean(busyAction)}
                    onClick={() => handleRerender(false)}
                  >
                    <RefreshCw size={15} className={busyAction === 'rerender' ? 'spin' : ''} />
                    {busyAction === 'rerender' ? 'Re-rendering...' : 'Re-render clip'}
                  </button>
                </div>
              </div>
            )}

            {/* TAB 2: Trim & Jump-Cuts */}
            {inspectorTab === 'trim' && (
              <div className="stack-lg">
                <div className="grid-2">
                  <div className="field">
                    <label className="field-label" htmlFor={`${idPrefix}-trim-start`}>
                      <span>Start (seconds)</span>
                      <span className="field-value">{formatSec(startSec)}</span>
                    </label>
                    <div className="row" style={{ gap: 6 }}>
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() => {
                          setTrimError('');
                          setStartSec((s) => Math.max(0, Number((Number(s) - 0.25).toFixed(2))));
                        }}
                      >
                        -0.25s
                      </button>
                      <input
                        id={`${idPrefix}-trim-start`}
                        type="number"
                        step="0.05"
                        min="0"
                        className={`input tabular ${trimError ? 'is-invalid' : ''}`}
                        value={startDraft}
                        onChange={(e) => {
                          setTrimError('');
                          const raw = e.target.value;
                          setStartDraft(raw);
                          if (raw.trim() !== '') {
                            const num = Number(raw);
                            if (Number.isFinite(num) && num >= 0) setStartSec(num);
                          }
                        }}
                        onBlur={() => setStartDraft(String(startSec))}
                      />
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() => {
                          setTrimError('');
                          setStartSec((s) =>
                            Math.min(
                              Math.max(0, Number(endSec) - 0.5),
                              Number((Number(s) + 0.25).toFixed(2)),
                            ),
                          );
                        }}
                      >
                        +0.25s
                      </button>
                    </div>
                  </div>

                  <div className="field">
                    <label className="field-label" htmlFor={`${idPrefix}-trim-end`}>
                      <span>End (seconds)</span>
                      <span className="field-value">
                        {formatSec(endSec)} ({(endSec - startSec).toFixed(2)}s)
                      </span>
                    </label>
                    <div className="row" style={{ gap: 6 }}>
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() => {
                          setTrimError('');
                          setEndSec((s) => Math.max(Number(startSec) + 1, Number((Number(s) - 0.25).toFixed(2))));
                        }}
                      >
                        -0.25s
                      </button>
                      <input
                        id={`${idPrefix}-trim-end`}
                        type="number"
                        step="0.05"
                        min="0.5"
                        className={`input tabular ${trimError ? 'is-invalid' : ''}`}
                        value={endDraft}
                        onChange={(e) => {
                          setTrimError('');
                          const raw = e.target.value;
                          setEndDraft(raw);
                          if (raw.trim() !== '') {
                            const num = Number(raw);
                            if (Number.isFinite(num) && num >= 0.5) setEndSec(num);
                          }
                        }}
                        onBlur={() => setEndDraft(String(endSec))}
                      />
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() => {
                          setTrimError('');
                          setEndSec((s) => Number((Number(s) + 0.25).toFixed(2)));
                        }}
                      >
                        +0.25s
                      </button>
                    </div>
                  </div>
                </div>
                {trimError && (
                  <span className="field-error" role="alert">
                    {trimError}
                  </span>
                )}

                <div className="row wrap">
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={Boolean(busyAction)}
                    onClick={() => handlePatchClip({ snap_to_words: true }, 'Snapped clip bounds to clean word boundaries.')}
                  >
                    <Scissors size={15} /> Snap to words
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={Boolean(busyAction)}
                    onClick={() => handlePatchClip({ apply_dead_air_jump_cuts: true }, 'Computed dead-air jump-cut segments.')}
                  >
                    <Scissors size={15} /> Cut silences
                  </button>
                  {activeClip.edit_segments?.length > 0 && (
                    <button
                      type="button"
                      className="btn btn-sm btn-danger-outline"
                      disabled={Boolean(busyAction)}
                      onClick={() => handlePatchClip({ apply_dead_air_jump_cuts: false }, 'Cleared jump-cut segments.')}
                    >
                      Undo cuts
                    </button>
                  )}
                </div>

                <div className="field">
                  <label className="field-label">
                    <span>Kept segments</span>
                    <span className="field-value">{activeClip.edit_segments?.length || 0}</span>
                  </label>
                  {activeClip.edit_segments?.length > 0 ? (
                    <div className="line-list">
                      {activeClip.edit_segments.map((seg, i) => (
                        <div key={i} className="kv-row">
                          <span className="strong">Segment #{i + 1}</span>
                          <span>
                            {seg.start_sec.toFixed(2)}s to {seg.end_sec.toFixed(2)}s
                          </span>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <div className="small muted tabular">
                      One continuous range from {Number(startSec).toFixed(2)}s to {Number(endSec).toFixed(2)}s.
                    </div>
                  )}
                </div>

                <div className="row-end">
                  <button
                    type="button"
                    className="btn"
                    disabled={Boolean(busyAction)}
                    onClick={() => handlePatchClip({}, 'Saved trim bounds.')}
                  >
                    <Save size={15} /> Save trim
                  </button>
                  <button
                    type="button"
                    className="btn btn-primary"
                    disabled={Boolean(busyAction)}
                    onClick={() => handleRerender(false)}
                  >
                    <RefreshCw size={15} /> Re-render with trim
                  </button>
                </div>
              </div>
            )}

            {/* TAB 3: Transcript, Raw .ASS & Translation */}
            {inspectorTab === 'captions' && (
              <div className="stack-lg">
                <div className="field">
                  <label className="field-label">
                    <span>
                      Transcript <span className="field-hint">click a word to seek</span>
                    </span>
                    <span className="field-value">{clipWords.length} words</span>
                  </label>
                  <div className="word-cloud">
                    {clipWords.length === 0 ? (
                      <span className="small muted">
                        No word-level transcript timestamps found for this clip window.
                      </span>
                    ) : (
                      clipWords.map((w, idx) => {
                        const isFullSource =
                          mediaSourceKey === 'source' ||
                          mediaSourceKey === 'vocals' ||
                          mediaSourceKey === 'accompaniment';
                        const clipRelTime = isFullSource
                          ? currentTimeSec - Number(activeClip?.start_sec || 0)
                          : currentTimeSec;
                        const isActive = clipRelTime >= w.relStart && clipRelTime <= w.relEnd + 0.15;
                        const seekTime = isFullSource
                          ? Number(activeClip?.start_sec || 0) + w.relStart
                          : w.relStart;
                        return (
                          <button
                            key={`${w.start}-${idx}`}
                            type="button"
                            className={`word-chip ${isActive ? 'active' : ''}`}
                            onClick={() => {
                              if (brandingPreview === 'outro') setBrandingPreview('off');
                              if (videoRef.current) {
                                videoRef.current.currentTime = seekTime;
                                videoRef.current.play().catch(() => {});
                              }
                            }}
                          >
                            {w.word}
                          </button>
                        );
                      })
                    )}
                  </div>
                </div>

                <div className="field">
                  <label className="field-label" htmlFor={`${idPrefix}-ass-text`}>
                    <span>
                      Subtitle file <span className="field-hint">.ass markup for manual fixes</span>
                    </span>
                  </label>
                  <textarea
                    id={`${idPrefix}-ass-text`}
                    className="textarea code-area"
                    value={assText}
                    onChange={(e) => setAssText(e.target.value)}
                    placeholder="Dialogue events appear here after Stage 4 or a re-render..."
                  />
                  <div className="row wrap">
                    <button type="button" className="btn btn-sm" disabled={Boolean(busyAction)} onClick={handleSaveRawAss}>
                      <Save size={14} /> Save file
                    </button>
                    <button type="button" className="btn btn-sm btn-primary" disabled={Boolean(busyAction)} onClick={() => handleRerender(true)}>
                      <RefreshCw size={14} /> Re-render from this file
                    </button>
                  </div>
                </div>

                <div className="workflow-section">
                  <div className="row-between wrap">
                    <h3 className="subheading">Translate subtitles</h3>
                    <select
                      aria-label="Translation backend"
                      className="select"
                      style={{ width: 'auto', minHeight: 36, padding: '4px 12px', fontSize: 'var(--text-sm)' }}
                      value={translateBackend}
                      onChange={(e) => setTranslateBackend(e.target.value)}
                    >
                      <option value="local_glossary">Local glossary (free)</option>
                      <option value="gemini">Gemini (requires GEMINI_API_KEY)</option>
                    </select>
                  </div>
                  <div className="lang-grid" role="group" aria-label="Target languages">
                    {LANG_OPTIONS.map((lang) => (
                      <label key={lang} className="lang-check">
                        <input
                          type="checkbox"
                          checked={selectedLangs.includes(lang)}
                          onChange={() =>
                            setSelectedLangs((prev) =>
                              prev.includes(lang) ? prev.filter((x) => x !== lang) : [...prev, lang],
                            )
                          }
                        />
                        <span>{lang.toUpperCase()}</span>
                      </label>
                    ))}
                  </div>
                  <div className="row wrap">
                    <button
                      type="button"
                      className="btn btn-sm"
                      disabled={Boolean(busyAction)}
                      onClick={handleTranslate}
                    >
                      <Globe size={14} /> {busyAction === 'translate' ? 'Translating...' : 'Generate translations'}
                    </button>
                    {activeClip.multilang_subtitles &&
                      Object.keys(activeClip.multilang_subtitles).map((lang) => {
                        const dlUrl = resolveMediaUrl(
                          mediaUrls[`multilang_subtitles:${activeClip.clip_id}:${lang}`],
                          mediaCacheKey,
                        );
                        return (
                          <a
                            key={lang}
                            href={dlUrl}
                            download={`${activeClip.clip_id}_${lang}.ass`}
                            className="btn btn-sm"
                          >
                            <Download size={14} /> {lang.toUpperCase()}.ass
                          </a>
                        );
                      })}
                  </div>
                </div>
              </div>
            )}

            {/* TAB 4: Quality Check & Export */}
            {inspectorTab === 'publish' && (
              <div className="stack-lg">
                <div className="stack-sm">
                  <div className="row-between wrap">
                    <h3 className="subheading">Publish quality check</h3>
                    <div className="row wrap" style={{ gap: 6 }}>
                      {activeClip.taste_adjustment != null && activeClip.taste_adjustment !== 0 && (
                        <span
                          className={`status-label ${activeClip.taste_adjustment > 0 ? 'success' : 'warn'}`}
                          title="Closed-loop Creator Taste score adjustment"
                        >
                          {activeClip.taste_adjustment > 0 ? '+' : ''}
                          {Number(activeClip.taste_adjustment).toFixed(1)} taste
                        </span>
                      )}
                      <span className={`status-label ${tierTone}`}>
                        Tier {activeClip.publish_tier || 'N/A'} · Score{' '}
                        {Math.round(activeClip.publish_check?.score ?? activeClip.virality_score ?? 0)}
                      </span>
                    </div>
                  </div>

                  {(activeClip.publish_check?.violations || []).map((v, i) => (
                    <div key={i} className="issue-row text-danger">
                      <AlertTriangle size={15} /> {v}
                    </div>
                  ))}
                  {(activeClip.publish_check?.warnings || []).map((w, i) => (
                    <div key={i} className="issue-row text-warn">
                      <AlertTriangle size={15} /> {w}
                    </div>
                  ))}
                  {!activeClip.publish_check?.violations?.length && (
                    <div className="issue-row text-success">
                      <Check size={15} /> Passed 1080x1920 geometry, loudness, duration, and banned-phrase checks.
                    </div>
                  )}
                </div>

                <div className="field">
                  <label className="field-label" htmlFor={`${idPrefix}-caption-pack`}>
                    <span>Social caption pack</span>
                  </label>
                  <textarea
                    id={`${idPrefix}-caption-pack`}
                    className="textarea"
                    style={{ minHeight: 76 }}
                    readOnly
                    value={buildSocialCaptionPack({ ...activeClip, hook_text: hookText }, manifest)}
                  />
                  <div>
                    <button type="button" className="btn btn-sm" onClick={handleCopyCaptionPack}>
                      <Copy size={14} /> Copy caption
                    </button>
                  </div>
                </div>

                <div className="workflow-section">
                  <h3 className="subheading">Export files</h3>
                  <div className="row wrap">
                    {mediaUrls[`clip:${activeClip.clip_id}`] && (
                      <a
                        href={resolveMediaUrl(mediaUrls[`clip:${activeClip.clip_id}`], mediaCacheKey)}
                        download={`${activeClip.clip_id}.mp4`}
                        className="btn btn-primary"
                      >
                        <Download size={15} /> Download MP4
                      </a>
                    )}
                    {mediaUrls[`subtitles:${activeClip.clip_id}`] && (
                      <a
                        href={resolveMediaUrl(mediaUrls[`subtitles:${activeClip.clip_id}`], mediaCacheKey)}
                        download={`${activeClip.clip_id}.ass`}
                        className="btn"
                      >
                        <Download size={15} /> Subtitles (.ass)
                      </a>
                    )}
                    <button
                      type="button"
                      className="btn"
                      disabled={Boolean(busyAction)}
                      onClick={handleEnhance}
                    >
                      <ArrowUpRight size={15} /> {busyAction === 'enhance' ? 'Enhancing...' : 'AI enhance (upscale + 60 fps)'}
                    </button>
                  </div>
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
