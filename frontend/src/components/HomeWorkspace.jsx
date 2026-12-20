import React, { useEffect, useId, useRef, useState } from 'react';
import {
  AlertTriangle,
  BookOpen,
  Check,
  ChevronRight,
  Compass,
  Copy,
  Download,
  FolderOpen,
  Hash,
  HelpCircle,
  Layers,
  Link2,
  Play,
  Plus,
  Radio,
  Save,
  Scissors,
  Search,
  Sliders,
  Terminal,
  Trash2,
  Type,
  X,
  Zap,
} from 'lucide-react';
import { api, buildSocialCaptionPack, formatBytes, formatSec, resolveMediaUrl } from '../api/client';
import CaptionStyleCustomizer from './CaptionStyleCustomizer';
import BrandingControls, { defaultOutroState, defaultWatermarkState } from './BrandingControls';
import FramingPicker, { CROP_MODES } from './FramingPicker';
import HeatmapChart from './HeatmapChart';
import ProgressBar, { StageList, TaskProgress } from './ProgressBar';

export const CURATION_MODES = [
  { id: 'highlights', label: 'Auto Highlights', desc: 'Finds the strongest viral moments and exports several short clips.', icon: Zap },
  { id: 'one_part_story', label: 'One-Part Story', desc: 'Cuts one longer narrative clip from a time range or described moment.', icon: BookOpen },
  { id: 'supercut_keywords', label: 'Keyword Supercut', desc: 'Stitches every spoken match of your words into one reel locally.', icon: Hash },
  { id: 'thematic_compilation', label: 'Topic Compilation', desc: 'Combines matching chapters from multiple videos into a themed reel.', icon: Layers },
];

const LLM_MODEL_PRESETS = ['gemini-4-hydrogen', 'gemini-3.8-flash', 'gemini-2.5-flash', 'gemini-2.5-pro'];

export default function HomeWorkspace({
  jobs,
  jobsLoading = false,
  jobsError = '',
  onRetryJobs = null,
  selectedJobId,
  onSelectJob,
  onDeleteJob,
  onClearAllJobs,
  timeline,
  mediaCacheKey,
  config,
  fontsInfo,
  onSyncFonts,
  lexiconsInfo,
  onLexiconsChanged,
  brandingAssets,
  rawFiles,
  activeTask,
  onTaskStarted,
  obsStatus,
  onObsChanged,
  onOpenClipStudio,
  onOpenCompilationStudio,
  launchDraft,
  onClearLaunchDraft,
  onOpenGuide,
  notify,
}) {
  const idPrefix = useId();
  const [fieldErrors, setFieldErrors] = useState({});
  const extraUrlsRef = useRef(null);
  const discoverTopicRef = useRef(null);
  const sourceUrlRef = useRef(null);
  const localSourceRef = useRef(null);
  const storyStartRef = useRef(null);
  const storyEndRef = useRef(null);
  const clearFieldError = (key) => {
    setFieldErrors((prev) => {
      if (!prev[key]) return prev;
      const next = { ...prev };
      delete next[key];
      return next;
    });
  };
  const [clipMode, setClipMode] = useState('highlights');
  const [sourceType, setSourceType] = useState('url');
  const [sourceUrl, setSourceUrl] = useState('');
  const [localSource, setLocalSource] = useState('');
  const [jobIdOverride, setJobIdOverride] = useState('');
  const [creatorName, setCreatorName] = useState('');
  const [maxClips, setMaxClips] = useState(config?.highlights?.max_clips ?? 12);
  const [minDuration, setMinDuration] = useState(config?.highlights?.min_duration_sec ?? 10);
  const [maxDuration, setMaxDuration] = useState(config?.highlights?.max_duration_sec ?? 45);
  const [storyMinDuration, setStoryMinDuration] = useState(config?.story?.min_duration_sec ?? 15);
  const [storyMaxDuration, setStoryMaxDuration] = useState(config?.story?.max_duration_sec ?? 120);
  const [cropMode, setCropMode] = useState('split_facecam_gameplay');
  const [hookText, setHookText] = useState('');
  const [autoGenerateHook, setAutoGenerateHook] = useState(
    config?.assembly?.captions?.hook_overlay?.auto_generate_local ?? true,
  );
  const [captionStyle, setCaptionStyle] = useState({
    font_name: config?.assembly?.captions?.font_name ?? 'Arial Black',
    fonts_dir: config?.assembly?.captions?.fonts_dir ?? '',
    font_size: config?.assembly?.captions?.font_size ?? 76,
    outline: config?.assembly?.captions?.outline ?? 6.5,
    uppercase: config?.assembly?.captions?.uppercase ?? false,
    active_word_color: config?.assembly?.captions?.active_word_color ?? '#FFE600',
  });
  const [watermarkCfg, setWatermarkCfg] = useState(() =>
    defaultWatermarkState(config, brandingAssets),
  );
  const [outroCfg, setOutroCfg] = useState(() =>
    defaultOutroState(config, brandingAssets),
  );

  const [storyStartTime, setStoryStartTime] = useState('');
  const [storyEndTime, setStoryEndTime] = useState('');
  const [condenseMode, setCondenseMode] = useState(config?.story?.condense_mode ?? 'local_dead_air');

  const [keywordTags, setKeywordTags] = useState([]);
  const [keywordDraft, setKeywordDraft] = useState('');
  const [selectedLexicon, setSelectedLexicon] = useState('');
  const [customLexiconName, setCustomLexiconName] = useState('');
  const [savingLexicon, setSavingLexicon] = useState(false);
  const [supercutSort, setSupercutSort] = useState(config?.supercut?.sort_order ?? 'chronological');
  const [showCounter, setShowCounter] = useState(config?.supercut?.show_counter ?? true);
  const [censorBleep, setCensorBleep] = useState(config?.supercut?.censor_bleep ?? false);

  const [topicPrompt, setTopicPrompt] = useState('');
  const [thematicSourceMode, setThematicSourceMode] = useState('multi_urls');
  const [extraUrlsText, setExtraUrlsText] = useState('');
  const [discoverTopic, setDiscoverTopic] = useState('');
  const [discoverTop, setDiscoverTop] = useState(4);
  const [showChapterBadges, setShowChapterBadges] = useState(
    config?.thematic?.show_chapter_badges ?? true,
  );
  const [showCreatorCredit, setShowCreatorCredit] = useState(
    config?.thematic?.show_creator_credit ?? true,
  );

  const [llmModel, setLlmModel] = useState(config?.llm?.model ?? 'gemini-4-hydrogen');
  const [ingestMode, setIngestMode] = useState(config?.ingest?.mode ?? 'auto');
  const [liveFromStart, setLiveFromStart] = useState(false);
  const [forceIgnoreArchive, setForceIgnoreArchive] = useState(false);
  const [asrBackend, setAsrBackend] = useState(config?.pipeline?.asr_backend ?? 'whisper_stable');
  const [enableDemucs, setEnableDemucs] = useState(config?.pipeline?.enable_demucs ?? true);
  const [enableDeepFilter, setEnableDeepFilter] = useState(config?.pipeline?.enable_deepfilternet ?? false);
  const [enableDiarization, setEnableDiarization] = useState(config?.pipeline?.enable_diarization ?? false);
  const [enableUpscale, setEnableUpscale] = useState(config?.pipeline?.enable_realesrgan ?? false);
  const [enableRife, setEnableRife] = useState(config?.pipeline?.enable_rife ?? false);
  const [enableCompilation, setEnableCompilation] = useState(
    config?.pipeline?.enable_editly_compilation ?? false,
  );
  const [onlyPublishReady, setOnlyPublishReady] = useState(false);
  const [dryRun, setDryRun] = useState(false);

  const [probing, setProbing] = useState(false);
  const [probeResult, setProbeResult] = useState(null);
  const [launching, setLaunching] = useState(false);
  const [launchError, setLaunchError] = useState('');
  const [syncingFonts, setSyncingFonts] = useState(false);
  const [showLogs, setShowLogs] = useState(false);
  const [copiedClipId, setCopiedClipId] = useState(null);

  useEffect(() => {
    if (!config) return;
    setMaxClips(config.highlights?.max_clips ?? 12);
    setMinDuration(config.highlights?.min_duration_sec ?? 10);
    setMaxDuration(config.highlights?.max_duration_sec ?? 45);
    setStoryMinDuration(config.story?.min_duration_sec ?? 15);
    setStoryMaxDuration(config.story?.max_duration_sec ?? 120);
    setCondenseMode(config.story?.condense_mode ?? 'local_dead_air');
    setSupercutSort(config.supercut?.sort_order ?? 'chronological');
    setShowCounter(config.supercut?.show_counter ?? true);
    setCensorBleep(config.supercut?.censor_bleep ?? false);
    setShowChapterBadges(config.thematic?.show_chapter_badges ?? true);
    setShowCreatorCredit(config.thematic?.show_creator_credit ?? true);
    setLlmModel(config.llm?.model ?? 'gemini-4-hydrogen');
    setIngestMode(config.ingest?.mode ?? 'auto');
    setAsrBackend(config.pipeline?.asr_backend ?? 'whisper_stable');
    setEnableDemucs(config.pipeline?.enable_demucs ?? true);
    setEnableDeepFilter(config.pipeline?.enable_deepfilternet ?? false);
    setEnableDiarization(config.pipeline?.enable_diarization ?? false);
    setEnableUpscale(config.pipeline?.enable_realesrgan ?? false);
    setEnableRife(config.pipeline?.enable_rife ?? false);
    setEnableCompilation(config.pipeline?.enable_editly_compilation ?? false);
    setCaptionStyle((prev) => ({
      ...prev,
      font_name: config.assembly?.captions?.font_name ?? prev.font_name,
      fonts_dir: config.assembly?.captions?.fonts_dir ?? prev.fonts_dir,
      font_size: config.assembly?.captions?.font_size ?? prev.font_size,
      outline: config.assembly?.captions?.outline ?? prev.outline,
      uppercase: config.assembly?.captions?.uppercase ?? prev.uppercase,
      active_word_color: config.assembly?.captions?.active_word_color ?? prev.active_word_color,
    }));
    setWatermarkCfg(defaultWatermarkState(config, brandingAssets));
    setOutroCfg(defaultOutroState(config, brandingAssets));
    if (config?.vision?.curation?.auto_generate_hook !== undefined) {
      setAutoGenerateHook(Boolean(config.vision.curation.auto_generate_hook));
    }
  }, [config, brandingAssets]);

  const localSourceInitRef = useRef(false);
  useEffect(() => {
    if (!localSourceInitRef.current && rawFiles?.length) {
      localSourceInitRef.current = true;
      setLocalSource((prev) => prev || rawFiles[0].name);
    }
  }, [rawFiles]);

  useEffect(() => {
    if (!launchDraft) return;
    setSourceType('url');
    setSourceUrl(launchDraft.url || '');
    if (launchDraft.channel) setCreatorName(launchDraft.channel);
    setProbeResult(null);
    onClearLaunchDraft?.();
  }, [launchDraft, onClearLaunchDraft]);

  useEffect(() => {
    setLaunchError('');
    setFieldErrors({});
  }, [clipMode, sourceType, sourceUrl, localSource, thematicSourceMode, jobIdOverride]);

  const handleProbe = async () => {
    if (!sourceUrl.trim()) {
      notify('Enter a YouTube or VOD URL to probe first.', 'error');
      return;
    }
    setProbing(true);
    try {
      const res = await api.probeVod(sourceUrl.trim());
      setProbeResult(res);
      notify(`Probed "${res.metadata?.title || 'VOD'}" (${res.heatmap_windows?.length || 0} heatmap peaks)`, 'success');
    } catch (err) {
      notify(`Probe failed: ${err.message}`, 'error');
    } finally {
      setProbing(false);
    }
  };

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

  const addKeywordTokens = (rawText) => {
    const incoming = String(rawText || '')
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);
    if (!incoming.length) return;
    setKeywordTags((prev) => {
      const seen = new Set(prev.map((x) => x.toLowerCase()));
      const next = [...prev];
      for (const tok of incoming) {
        if (!seen.has(tok.toLowerCase())) {
          seen.add(tok.toLowerCase());
          next.push(tok);
        }
      }
      return next;
    });
    setKeywordDraft('');
  };

  const handleSaveCustomLexicon = async () => {
    const pendingDraft = keywordDraft
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);
    const merged = Array.from(new Set([...keywordTags, ...pendingDraft]));
    if (!merged.length) {
      notify('Add at least one keyword tag before saving a preset lexicon.', 'error');
      return;
    }
    const cleanName = customLexiconName.trim().replace(/\.json$/i, '');
    if (!cleanName) {
      notify('Enter a preset name (e.g. my_catchphrases) to save.', 'error');
      return;
    }
    setSavingLexicon(true);
    try {
      const saved = await api.saveLexicon(cleanName, { language: 'auto', patterns: merged });
      setKeywordTags(merged);
      setKeywordDraft('');
      setSelectedLexicon(saved.name);
      setCustomLexiconName('');
      await onLexiconsChanged?.();
      notify(`Saved custom lexicon preset "${saved.name}" (${saved.pattern_count} terms).`, 'success');
    } catch (err) {
      notify(`Failed saving lexicon: ${err.message}`, 'error');
    } finally {
      setSavingLexicon(false);
    }
  };

  const handleLaunch = async (e) => {
    e.preventDefault();
    const isThematic = clipMode === 'thematic_compilation';
    const parsedExtraUrls = extraUrlsText
      .split(/[\n\r]+/)
      .flatMap((line) => line.trim().split(/\s+/))
      .map((u) => u.trim())
      .filter(Boolean);

    const failField = (key, msg, ref) => {
      setFieldErrors({ [key]: msg });
      setLaunchError(msg);
      if (ref?.current) ref.current.focus();
    };

    if (isThematic) {
      if (thematicSourceMode === 'multi_urls' && !parsedExtraUrls.length) {
        failField('extraUrls', 'Paste one or more YouTube or VOD URLs for Multi-Source Compilation.', extraUrlsRef);
        return;
      }
      if (thematicSourceMode === 'discover' && !discoverTopic.trim()) {
        failField('discoverTopic', 'Enter an auto-discover search query for DiscoveryRadar.', discoverTopicRef);
        return;
      }
      if (thematicSourceMode === 'single_source') {
        if (sourceType === 'url' && !sourceUrl.trim()) {
          failField('sourceUrl', 'Please paste a VOD or stream URL.', sourceUrlRef);
          return;
        }
        if (sourceType === 'local' && !localSource.trim()) {
          failField('localSource', 'Please choose or enter a local video path under data/raw/.', localSourceRef);
          return;
        }
      }
    } else {
      if (sourceType === 'url' && !sourceUrl.trim()) {
        failField('sourceUrl', 'Please paste a VOD or livestream URL.', sourceUrlRef);
        return;
      }
      if (sourceType === 'local' && !localSource.trim()) {
        failField('localSource', 'Please choose or enter a local video path under data/raw/.', localSourceRef);
        return;
      }
    }

    let combinedRange = null;
    if (clipMode === 'one_part_story') {
      const sVal = storyStartTime.trim();
      const eVal = storyEndTime.trim();
      if ((sVal && !eVal) || (!sVal && eVal)) {
        failField(
          'storyRange',
          'Enter both Start time and End time, or leave both blank to describe the moment.',
          !sVal ? storyStartRef : storyEndRef,
        );
        return;
      }
      if (sVal && eVal) {
        combinedRange = `${sVal}-${eVal}`;
      }
    }
    setFieldErrors({});

    const pendingKeywords = keywordDraft
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);
    const effectiveKeywords = Array.from(new Set([...keywordTags, ...pendingKeywords]));

    setLaunchError('');
    setLaunching(true);
    try {
      const payload = {
        clip_mode: clipMode,
        source_url:
          isThematic && thematicSourceMode !== 'single_source'
            ? null
            : sourceType === 'url'
              ? sourceUrl.trim() || null
              : null,
        local_source:
          isThematic && thematicSourceMode !== 'single_source'
            ? null
            : sourceType === 'local'
              ? localSource.trim() || null
              : null,
        job_id: jobIdOverride.trim() || null,
        max_clips: Number(maxClips),
        min_duration_sec:
          clipMode === 'one_part_story' ? Number(storyMinDuration) : Number(minDuration),
        max_duration_sec:
          clipMode === 'one_part_story' ? Number(storyMaxDuration) : Number(maxDuration),
        crop_mode: cropMode,
        hook_text: hookText.trim() || null,
        auto_generate_hook: Boolean(autoGenerateHook),
        creator_name: creatorName.trim() || null,
        only_publish_ready: Boolean(onlyPublishReady),
        llm_model: llmModel.trim() || null,
        caption_style: {
          font_name: captionStyle.font_name,
          fonts_dir: captionStyle.fonts_dir ?? '',
          font_size: Number(captionStyle.font_size),
          outline: Number(captionStyle.outline),
          uppercase: Boolean(captionStyle.uppercase),
          active_word_color: captionStyle.active_word_color || '#FFE600',
        },
        watermark: {
          enabled: Boolean(watermarkCfg.enabled),
          image_path: watermarkCfg.image_path || null,
          scale: Number(watermarkCfg.scale ?? 1.0),
          opacity: Number(watermarkCfg.opacity ?? 1.0),
          offset_x: Number(watermarkCfg.offset_x ?? 0),
          offset_y: Number(watermarkCfg.offset_y ?? 0),
        },
        outro: {
          enabled: Boolean(outroCfg.enabled),
          video_path: outroCfg.video_path || null,
          scale: Number(outroCfg.scale ?? 1.0),
          opacity: Number(outroCfg.opacity ?? 1.0),
        },
        ...(clipMode === 'one_part_story'
          ? {
              range_spec: combinedRange,
              topic_prompt: topicPrompt.trim() || null,
              condense_mode: condenseMode,
            }
          : {}),
        ...(clipMode === 'supercut_keywords'
          ? {
              keywords: effectiveKeywords.length ? effectiveKeywords : null,
              lexicon: selectedLexicon || null,
              supercut_sort: supercutSort,
              show_counter: Boolean(showCounter),
              censor_bleep: Boolean(censorBleep),
            }
          : {}),
        ...(isThematic
          ? {
              topic_prompt: topicPrompt.trim() || null,
              extra_urls: thematicSourceMode === 'multi_urls' ? parsedExtraUrls : null,
              discover_topic: thematicSourceMode === 'discover' ? discoverTopic.trim() : null,
              discover_top: thematicSourceMode === 'discover' ? Number(discoverTop) : null,
              show_chapter_badges: Boolean(showChapterBadges),
              show_creator_credit: Boolean(showCreatorCredit),
            }
          : {}),
        ingest_mode: ingestMode,
        live_from_start: Boolean(liveFromStart),
        force: Boolean(forceIgnoreArchive),
        asr_backend: asrBackend,
        enable_demucs: Boolean(enableDemucs),
        enable_deepfilternet: Boolean(enableDeepFilter),
        enable_diarization: Boolean(enableDiarization),
        enable_realesrgan: Boolean(enableUpscale),
        enable_rife: Boolean(enableRife),
        enable_editly_compilation: Boolean(enableCompilation),
        dry_run: Boolean(dryRun),
      };
      const res = await api.runJob(payload);
      onTaskStarted(res.task_id, res.job_id);
      notify(`Pipeline (${clipMode}) launched for job "${res.job_id}"`, 'success');
    } catch (err) {
      setLaunchError(err.message);
      notify(`Launch failed: ${err.message}`, 'error');
    } finally {
      setLaunching(false);
    }
  };

  const handleToggleObs = async () => {
    try {
      if (obsStatus?.running) {
        await api.obsStop();
        notify('OBS WebSocket listener stopped.', 'success');
      } else {
        await api.obsStart();
        notify('OBS WebSocket listener connected.', 'success');
      }
      onObsChanged?.();
    } catch (err) {
      notify(`OBS connection error: ${err.message}`, 'error');
    }
  };

  const handleCopyCaption = async (clip, manifest) => {
    const pack = buildSocialCaptionPack(clip, manifest);
    if (!pack) {
      notify('No hook title or creator credit to copy yet. Edit Hook title in Clip Studio.', 'error');
      return;
    }
    try {
      await navigator.clipboard.writeText(pack);
      setCopiedClipId(clip.clip_id);
      setTimeout(() => setCopiedClipId((curr) => (curr === clip.clip_id ? null : curr)), 2000);
      notify(`Copied social caption pack for ${clip.clip_id}.`, 'success');
    } catch {
      notify('Clipboard permission blocked by browser.', 'error');
    }
  };

  const activeManifest = timeline?.manifest || null;
  const mediaUrls = timeline?.media_urls || {};
  const clips = activeManifest?.clips || [];
  const taskRunning = Boolean(activeTask && (activeTask.status === 'running' || activeTask.status === 'queued'));
  const isThematic = clipMode === 'thematic_compilation';
  const usesSingleSource = !(isThematic && thematicSourceMode !== 'single_source');
  const modeMeta = CURATION_MODES.find((m) => m.id === clipMode) || CURATION_MODES[0];
  const cropMeta = CROP_MODES.find((m) => m.value === cropMode) || CROP_MODES[0];

  const sourceSummary = (() => {
    if (isThematic && thematicSourceMode === 'multi_urls') {
      const n = extraUrlsText.split(/\s+/).filter(Boolean).length;
      return n ? `${n} URL${n === 1 ? '' : 's'}` : 'Not set';
    }
    if (isThematic && thematicSourceMode === 'discover') return discoverTopic.trim() || 'Not set';
    if (sourceType === 'local') return localSource || 'Not set';
    try {
      return sourceUrl.trim() ? new URL(sourceUrl.trim()).hostname.replace(/^www\./, '') : 'Not set';
    } catch {
      return sourceUrl.trim() || 'Not set';
    }
  })();

  const lengthSummary =
    clipMode === 'one_part_story'
      ? `${storyMinDuration} to ${storyMaxDuration}s story`
      : `${maxClips} clips, ${minDuration} to ${maxDuration}s`;

  const extractUrlJobId = (rawUrl) => {
    const cleaned = String(rawUrl || '').trim();
    if (!cleaned) return '';
    try {
      const u = new URL(cleaned);
      const v = u.searchParams.get('v');
      if (v) return v.replace(/[^A-Za-z0-9_-]+/g, '_').replace(/^_+|_+$/g, '');
      const parts = (u.pathname || '').split('/').filter(Boolean);
      const host = (u.hostname || '').toLowerCase();
      if ((host === 'youtu.be' || host === 'www.youtu.be') && parts.length) {
        return parts[0].replace(/[^A-Za-z0-9_-]+/g, '_').replace(/^_+|_+$/g, '');
      }
      for (const prefix of ['live', 'shorts', 'embed', 'v', 'videos']) {
        const idx = parts.indexOf(prefix);
        if (idx >= 0 && idx + 1 < parts.length) {
          return parts[idx + 1].replace(/[^A-Za-z0-9_-]+/g, '_').replace(/^_+|_+$/g, '');
        }
      }
      if (parts.length) {
        const stem = parts[parts.length - 1].replace(/\.[^.]+$/, '');
        return stem.replace(/[^A-Za-z0-9_-]+/g, '_').replace(/^_+|_+$/g, '');
      }
    } catch {
      return '';
    }
    return '';
  };

  const targetJobId = (() => {
    if (jobIdOverride.trim()) return jobIdOverride.trim();
    if (isThematic && thematicSourceMode === 'multi_urls') {
      const firstUrl = extraUrlsText.split(/\s+/).map((s) => s.trim()).filter(Boolean)[0];
      const fid = firstUrl ? extractUrlJobId(firstUrl) : '';
      return fid ? `thematic_${fid}` : '';
    }
    if (isThematic && thematicSourceMode === 'discover') {
      return discoverTopic.trim() ? 'auto (discover)' : '';
    }
    if (sourceType === 'local') {
      const val = (localSource || '').trim();
      if (!val) return '';
      const matched = (rawFiles || []).find((f) => f.name === val || f.path === val);
      if (matched?.suggested_job_id) return matched.suggested_job_id;
      const base = val.split(/[/\\]/).pop() || val;
      const stem = base.replace(/\.[^.]+$/, '');
      return stem.replace(/[^A-Za-z0-9_-]+/g, '_').replace(/^[_-]+|[_-]+$/g, '').slice(0, 64);
    }
    return probeResult?.suggested_job_id || extractUrlJobId(sourceUrl);
  })();

  const progressJobId = activeTask?.job_id || activeManifest?.job_id || '';
  const progressManifest = activeTask
    ? activeManifest?.job_id === activeTask.job_id
      ? activeManifest
      : null
    : activeManifest;

  const launchLabel = launching ? 'Starting...' : taskRunning ? 'Pipeline running...' : 'Launch pipeline';

  const sectionHead = (title, desc, guide) => (
    <div className="section-header">
      <div className="grow">
        <h2 className="section-heading">{title}</h2>
        {desc && <p className="section-desc">{desc}</p>}
      </div>
      {guide && onOpenGuide && (
        <button type="button" className="help-link" onClick={() => onOpenGuide(guide)}>
          <HelpCircle size={15} /> Help
        </button>
      )}
    </div>
  );

  return (
    <div className="stack-xl home-page">
      <div className="home-layout">
        {/* Left: open architectural launcher form */}
        <form id="launch-form" className="surface-sheet" onSubmit={handleLaunch}>
          {/* Mode selection */}
          <section className="workflow-section">
            {sectionHead('Choose a curation mode', 'Select how the pipeline cuts and structures your vertical video.', 'modes')}
            <div className="mode-switcher" role="tablist" aria-label="Curation mode">
              {CURATION_MODES.map((m) => {
                const Icon = m.icon;
                return (
                  <button
                    key={m.id}
                    type="button"
                    role="tab"
                    aria-selected={clipMode === m.id}
                    data-clip-mode={m.id}
                    className={`mode-btn ${clipMode === m.id ? 'active' : ''}`}
                    onClick={() => setClipMode(m.id)}
                  >
                    <span className="mode-icon">
                      <Icon size={18} />
                    </span>
                    <strong>{m.label}</strong>
                    <span>{m.desc}</span>
                  </button>
                );
              })}
            </div>
          </section>

          {/* Source input */}
          <section className="workflow-section">
            {sectionHead('Attach a video source', 'Paste a YouTube or Twitch link, or select a local recording.', 'source')}

            {isThematic && (
              <div className="segmented" role="tablist" aria-label="Compilation source type">
                <button
                  type="button"
                  role="tab"
                  aria-selected={thematicSourceMode === 'multi_urls'}
                  className={thematicSourceMode === 'multi_urls' ? 'active' : ''}
                  onClick={() => setThematicSourceMode('multi_urls')}
                >
                  <Layers size={14} /> Several URLs
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={thematicSourceMode === 'discover'}
                  className={thematicSourceMode === 'discover' ? 'active' : ''}
                  onClick={() => setThematicSourceMode('discover')}
                >
                  <Compass size={14} /> Auto-discover
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={thematicSourceMode === 'single_source'}
                  className={thematicSourceMode === 'single_source' ? 'active' : ''}
                  onClick={() => setThematicSourceMode('single_source')}
                >
                  <Link2 size={14} /> Single video
                </button>
              </div>
            )}

            {usesSingleSource && (
              <div className="segmented" role="tablist" aria-label="Source input type">
                <button
                  type="button"
                  role="tab"
                  aria-selected={sourceType === 'url'}
                  className={sourceType === 'url' ? 'active' : ''}
                  onClick={() => setSourceType('url')}
                >
                  <Link2 size={14} /> Video link
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={sourceType === 'local'}
                  className={sourceType === 'local' ? 'active' : ''}
                  onClick={() => setSourceType('local')}
                >
                  <FolderOpen size={14} /> Local file ({rawFiles?.length || 0})
                </button>
              </div>
            )}

            {isThematic && thematicSourceMode === 'multi_urls' ? (
              <div className="field">
                <label className="field-label" htmlFor={`${idPrefix}-extra-urls`}>
                  <span>
                    Video URLs <span className="field-hint">one per line, only chosen chapters download</span>
                  </span>
                </label>
                <textarea
                  ref={extraUrlsRef}
                  id={`${idPrefix}-extra-urls`}
                  className={`textarea code-area ${fieldErrors.extraUrls ? 'is-invalid' : ''}`}
                  style={{ minHeight: 100 }}
                  placeholder={'https://www.youtube.com/watch?v=VIDEO_1\nhttps://www.youtube.com/watch?v=VIDEO_2'}
                  value={extraUrlsText}
                  onChange={(e) => {
                    clearFieldError('extraUrls');
                    setExtraUrlsText(e.target.value);
                  }}
                />
                {fieldErrors.extraUrls && (
                  <span className="field-error" role="alert">{fieldErrors.extraUrls}</span>
                )}
              </div>
            ) : isThematic && thematicSourceMode === 'discover' ? (
              <div className="grid-2">
                <div className="field">
                  <label className="field-label" htmlFor={`${idPrefix}-discover-topic`}>
                    <span>
                      Search topic <span className="field-hint">--discover-topic</span>
                    </span>
                  </label>
                  <input
                    ref={discoverTopicRef}
                    id={`${idPrefix}-discover-topic`}
                    type="text"
                    className={`input ${fieldErrors.discoverTopic ? 'is-invalid' : ''}`}
                    placeholder="GTA 6 first person trailer analysis"
                    value={discoverTopic}
                    onChange={(e) => {
                      clearFieldError('discoverTopic');
                      setDiscoverTopic(e.target.value);
                    }}
                  />
                  {fieldErrors.discoverTopic && (
                    <span className="field-error" role="alert">{fieldErrors.discoverTopic}</span>
                  )}
                </div>
                <div className="field">
                  <label className="field-label" htmlFor={`${idPrefix}-discover-top`}>
                    <span>Videos to use</span>
                    <span className="field-value">{discoverTop}</span>
                  </label>
                  <input
                    id={`${idPrefix}-discover-top`}
                    type="range"
                    className="range-input"
                    min={1}
                    max={10}
                    step={1}
                    value={discoverTop}
                    onChange={(e) => setDiscoverTop(Number(e.target.value))}
                  />
                </div>
              </div>
            ) : sourceType === 'url' ? (
              <div className="field">
                <label className="field-label" htmlFor={`${idPrefix}-source-url`}>
                  <span>YouTube or Twitch URL</span>
                </label>
                <div className="input-row">
                  <input
                    ref={sourceUrlRef}
                    id={`${idPrefix}-source-url`}
                    type="url"
                    className={`input ${fieldErrors.sourceUrl ? 'is-invalid' : ''}`}
                    placeholder="https://www.youtube.com/watch?v=..."
                    value={sourceUrl}
                    onChange={(e) => {
                      clearFieldError('sourceUrl');
                      setSourceUrl(e.target.value);
                    }}
                  />
                  <button
                    type="button"
                    className="btn"
                    disabled={probing}
                    onClick={handleProbe}
                    title="Fetch title, duration, and replay heatmap without downloading"
                  >
                    <Search size={16} /> {probing ? 'Probing...' : 'Quick probe'}
                  </button>
                </div>
                {fieldErrors.sourceUrl && (
                  <span className="field-error" role="alert">{fieldErrors.sourceUrl}</span>
                )}
                {probing ? (
                  <div className="stack-xs">
                    <ProgressBar label="Probing video" />
                    <span className="field-hint">Fetching video info and replay heatmap...</span>
                  </div>
                ) : (
                  <span className="field-hint">
                    Quick probe loads replay peaks and size estimates before downloading video segments.
                  </span>
                )}
              </div>
            ) : (
              <div className="grid-2">
                <div className="field">
                  <label className="field-label" htmlFor={`${idPrefix}-local-select`}>
                    <span>
                      Pick a file <span className="field-hint">from data/raw/</span>
                    </span>
                  </label>
                  <select id={`${idPrefix}-local-select`} className="select" value={localSource} onChange={(e) => { clearFieldError('localSource'); setLocalSource(e.target.value); }}>
                    {rawFiles?.length === 0 && <option value="">No video files found in data/raw/</option>}
                    {(rawFiles || []).map((f) => (
                      <option key={f.name} value={f.name}>
                        {f.name} ({formatBytes(f.size_bytes)})
                      </option>
                    ))}
                  </select>
                </div>
                <div className="field">
                  <label className="field-label" htmlFor={`${idPrefix}-local-path`}>
                    <span>Or enter a file path</span>
                  </label>
                  <input
                    ref={localSourceRef}
                    id={`${idPrefix}-local-path`}
                    type="text"
                    className={`input ${fieldErrors.localSource ? 'is-invalid' : ''}`}
                    placeholder="data/raw/sample.mp4"
                    value={localSource}
                    onChange={(e) => {
                      clearFieldError('localSource');
                      setLocalSource(e.target.value);
                    }}
                  />
                  {fieldErrors.localSource && (
                    <span className="field-error" role="alert">{fieldErrors.localSource}</span>
                  )}
                </div>
              </div>
            )}

            {probeResult?.metadata && (
              <div className="surface-recessed stack-md">
                <div className="row-between wrap">
                  <div className="grow">
                    <div className="strong">{probeResult.metadata.title || probeResult.metadata.video_id}</div>
                    <div className="meta-line">
                      <span>{formatSec(probeResult.metadata.duration_sec)} long</span>
                      <span className="meta-sep">·</span>
                      <span>
                        Full download approx.{' '}
                        {probeResult.metadata.estimated_filesize_bytes
                          ? formatBytes(probeResult.metadata.estimated_filesize_bytes)
                          : 'N/A'}
                      </span>
                    </div>
                  </div>
                  <div className="row">
                    {probeResult.metadata.is_live && <span className="status-label danger">Live stream</span>}
                    {probeResult.local_file ? (
                      <span className="status-label success" title={probeResult.local_file}>
                        Cached locally
                      </span>
                    ) : probeResult.in_archive ? (
                      <span className="status-label warn">Already archived</span>
                    ) : (
                      <span className="status-label success">New video</span>
                    )}
                  </div>
                </div>
                <HeatmapChart
                  points={probeResult.metadata.heatmap}
                  durationSec={probeResult.metadata.duration_sec}
                  windows={probeResult.heatmap_windows}
                />
              </div>
            )}
          </section>

          {/* Mode-specific options */}
          {clipMode !== 'highlights' && (
            <section className="workflow-section">
              {sectionHead(
                `${modeMeta.label} options`,
                clipMode === 'one_part_story'
                  ? 'Provide a timestamp range, or describe the moment so AI locates it.'
                  : clipMode === 'supercut_keywords'
                    ? 'Every spoken match becomes a cut in the supercut reel. Runs locally at zero API cost.'
                    : 'Describe the theme. Matching chapters across sources are stitched automatically.',
                clipMode,
              )}

              {clipMode === 'one_part_story' && (
                <>
                  <div className="grid-2">
                    <div className="field">
                      <label className="field-label" htmlFor={`${idPrefix}-story-start`}>
                        <span>
                          Start time <span className="field-hint">--range</span>
                        </span>
                      </label>
                      <input
                        ref={storyStartRef}
                        id={`${idPrefix}-story-start`}
                        type="text"
                        className={`input tabular ${fieldErrors.storyRange ? 'is-invalid' : ''}`}
                        placeholder="01:12:00"
                        value={storyStartTime}
                        onChange={(e) => {
                          clearFieldError('storyRange');
                          setStoryStartTime(e.target.value);
                        }}
                      />
                    </div>
                    <div className="field">
                      <label className="field-label" htmlFor={`${idPrefix}-story-end`}>
                        <span>End time</span>
                      </label>
                      <input
                        ref={storyEndRef}
                        id={`${idPrefix}-story-end`}
                        type="text"
                        className={`input tabular ${fieldErrors.storyRange ? 'is-invalid' : ''}`}
                        placeholder="01:15:30"
                        value={storyEndTime}
                        onChange={(e) => {
                          clearFieldError('storyRange');
                          setStoryEndTime(e.target.value);
                        }}
                      />
                    </div>
                  </div>
                  {fieldErrors.storyRange && (
                    <span className="field-error" role="alert">{fieldErrors.storyRange}</span>
                  )}
                  <div className="field">
                    <label className="field-label" htmlFor={`${idPrefix}-story-prompt`}>
                      <span>
                        Or describe the moment <span className="field-hint">used when start and end are blank</span>
                      </span>
                    </label>
                    <input
                      id={`${idPrefix}-story-prompt`}
                      type="text"
                      className="input"
                      placeholder="e.g. the boss fight where chat goes wild"
                      value={topicPrompt}
                      onChange={(e) => setTopicPrompt(e.target.value)}
                    />
                  </div>
                  <div className="field">
                    <label className="field-label">
                      <span>Tighten the story</span>
                    </label>
                    <div className="segmented" role="radiogroup" aria-label="Tighten the story">
                      {[
                        { id: 'none', label: 'Keep everything' },
                        { id: 'local_dead_air', label: 'Cut silences (free)' },
                        { id: 'llm_narrative', label: 'AI narrative edit' },
                      ].map((cm) => (
                        <button
                          key={cm.id}
                          type="button"
                          role="radio"
                          aria-checked={condenseMode === cm.id}
                          className={condenseMode === cm.id ? 'active' : ''}
                          onClick={() => setCondenseMode(cm.id)}
                        >
                          {cm.label}
                        </button>
                      ))}
                    </div>
                  </div>
                  <div className="grid-2">
                    <div className="field">
                      <label className="field-label" htmlFor={`${idPrefix}-story-min`}>
                        <span>Shortest story</span>
                        <span className="field-value">{storyMinDuration}s</span>
                      </label>
                      <input
                        id={`${idPrefix}-story-min`}
                        type="range"
                        className="range-input"
                        min={5}
                        max={90}
                        step={1}
                        value={storyMinDuration}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          setStoryMinDuration(v);
                          if (v > storyMaxDuration) setStoryMaxDuration(v);
                        }}
                      />
                    </div>
                    <div className="field">
                      <label className="field-label" htmlFor={`${idPrefix}-story-max`}>
                        <span>Longest story</span>
                        <span className="field-value">{storyMaxDuration}s</span>
                      </label>
                      <input
                        id={`${idPrefix}-story-max`}
                        type="range"
                        className="range-input"
                        min={15}
                        max={180}
                        step={1}
                        value={storyMaxDuration}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          setStoryMaxDuration(v);
                          if (v < storyMinDuration) setStoryMinDuration(v);
                        }}
                      />
                    </div>
                  </div>
                </>
              )}

              {clipMode === 'supercut_keywords' && (
                <>
                  <div className="field">
                    <label className="field-label" htmlFor={`${idPrefix}-keyword-draft`}>
                      <span>
                        Words or phrases <span className="field-hint">press Enter or comma to add</span>
                      </span>
                      <span className="field-value">{keywordTags.length} added</span>
                    </label>
                    <div className="input-row">
                      <input
                        id={`${idPrefix}-keyword-draft`}
                        type="text"
                        className="input"
                        placeholder="e.g. clutch, no way, let's go"
                        value={keywordDraft}
                        onChange={(e) => setKeywordDraft(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter' || e.key === ',') {
                            e.preventDefault();
                            addKeywordTokens(keywordDraft);
                          }
                        }}
                      />
                      <button type="button" className="btn" onClick={() => addKeywordTokens(keywordDraft)}>
                        <Plus size={16} /> Add
                      </button>
                    </div>
                    {keywordTags.length > 0 && (
                      <div className="tag-list">
                        {keywordTags.map((tag) => (
                          <span key={tag} className="tag-chip">
                            {tag}
                            <button
                              type="button"
                              aria-label={`Remove ${tag}`}
                              onClick={() => setKeywordTags((prev) => prev.filter((x) => x !== tag))}
                            >
                              <X size={13} />
                            </button>
                          </span>
                        ))}
                      </div>
                    )}
                  </div>

                  <div className="grid-2">
                    <div className="field">
                      <label className="field-label" htmlFor={`${idPrefix}-lexicon-select`}>
                        <span>
                          Saved word list <span className="field-hint">lexicon</span>
                        </span>
                        <span className="field-value">{(lexiconsInfo?.lexicons || []).length} presets</span>
                      </label>
                      <select
                        id={`${idPrefix}-lexicon-select`}
                        className="select"
                        value={selectedLexicon}
                        onChange={(e) => setSelectedLexicon(e.target.value)}
                      >
                        <option value="">None (use only words above)</option>
                        {(lexiconsInfo?.lexicons || []).map((lex) => (
                          <option key={lex.name} value={lex.name}>
                            {lex.name} ({lex.pattern_count} terms, {lex.language})
                          </option>
                        ))}
                      </select>
                    </div>
                    <div className="field">
                      <label className="field-label" htmlFor={`${idPrefix}-lexicon-name`}>
                        <span>Save current words as a list</span>
                      </label>
                      <div className="input-row">
                        <input
                          id={`${idPrefix}-lexicon-name`}
                          type="text"
                          className="input"
                          placeholder="List name, e.g. my_catchphrases"
                          value={customLexiconName}
                          onChange={(e) => setCustomLexiconName(e.target.value)}
                        />
                        <button type="button" className="btn" disabled={savingLexicon} onClick={handleSaveCustomLexicon}>
                          <Save size={16} /> {savingLexicon ? 'Saving...' : 'Save'}
                        </button>
                      </div>
                    </div>
                  </div>

                  <div className="field">
                    <label className="field-label" htmlFor={`${idPrefix}-supercut-sort`}>
                      <span>Order of hits</span>
                    </label>
                    <select id={`${idPrefix}-supercut-sort`} className="select" value={supercutSort} onChange={(e) => setSupercutSort(e.target.value)}>
                      <option value="chronological">As they happened</option>
                      <option value="energy_desc">Loudest first</option>
                      <option value="build_up">Build up to the loudest</option>
                    </select>
                  </div>

                  <div className="toggle-list">
                    <label className="toggle-row">
                      <span>
                        <strong className="strong">Show hit counter</strong>
                        <span className="field-hint">Display #1, #2, #3 counter on screen</span>
                      </span>
                      <input type="checkbox" checked={showCounter} onChange={(e) => setShowCounter(e.target.checked)} />
                    </label>
                    <label className="toggle-row">
                      <span>
                        <strong className="strong">Bleep profanity</strong>
                        <span className="field-hint">Replace matched words with a 1 kHz tone</span>
                      </span>
                      <input type="checkbox" checked={censorBleep} onChange={(e) => setCensorBleep(e.target.checked)} />
                    </label>
                  </div>
                </>
              )}

              {isThematic && (
                <>
                  <div className="field">
                    <label className="field-label" htmlFor={`${idPrefix}-thematic-prompt`}>
                      <span>Theme description</span>
                    </label>
                    <textarea
                      id={`${idPrefix}-thematic-prompt`}
                      className="textarea"
                      style={{ minHeight: 84 }}
                      placeholder="e.g. Every first-person camera theory and interior detail in GTA 6"
                      value={topicPrompt}
                      onChange={(e) => setTopicPrompt(e.target.value)}
                    />
                  </div>
                  <div className="toggle-list">
                    <label className="toggle-row">
                      <span>
                        <strong className="strong">Chapter overlays</strong>
                        <span className="field-hint">Burn chapter titles such as "Theory #1" onto transitions</span>
                      </span>
                      <input
                        type="checkbox"
                        checked={showChapterBadges}
                        onChange={(e) => setShowChapterBadges(e.target.checked)}
                      />
                    </label>
                    <label className="toggle-row">
                      <span>
                        <strong className="strong">Creator credits</strong>
                        <span className="field-hint">Show "cr: @creator" for each source segment</span>
                      </span>
                      <input
                        type="checkbox"
                        checked={showCreatorCredit}
                        onChange={(e) => setShowCreatorCredit(e.target.checked)}
                      />
                    </label>
                  </div>
                </>
              )}
            </section>
          )}

          {/* Clip settings & vertical framing */}
          <section className="workflow-section">
            {sectionHead('Configure framing and opening hook', 'Set clip count, vertical layout, and optional opening banner.', 'framing')}

            {clipMode !== 'one_part_story' && (
              <div className="grid-3">
                <div className="field">
                  <label className="field-label" htmlFor={`${idPrefix}-max-clips`}>
                    <span>Number of clips</span>
                    <span className="field-value">{maxClips}</span>
                  </label>
                  <input
                    id={`${idPrefix}-max-clips`}
                    type="range"
                    className="range-input"
                    min={1}
                    max={20}
                    step={1}
                    value={maxClips}
                    onChange={(e) => setMaxClips(Number(e.target.value))}
                  />
                </div>
                <div className="field">
                  <label className="field-label" htmlFor={`${idPrefix}-min-dur`}>
                    <span>Shortest</span>
                    <span className="field-value">{minDuration}s</span>
                  </label>
                  <input
                    id={`${idPrefix}-min-dur`}
                    type="range"
                    className="range-input"
                    min={5}
                    max={55}
                    step={1}
                    value={minDuration}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      setMinDuration(v);
                      if (v > maxDuration) setMaxDuration(v);
                    }}
                  />
                </div>
                <div className="field">
                  <label className="field-label" htmlFor={`${idPrefix}-max-dur`}>
                    <span>Longest</span>
                    <span className="field-value">{maxDuration}s</span>
                  </label>
                  <input
                    id={`${idPrefix}-max-dur`}
                    type="range"
                    className="range-input"
                    min={10}
                    max={60}
                    step={1}
                    value={maxDuration}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      setMaxDuration(v);
                      if (v < minDuration) setMinDuration(v);
                    }}
                  />
                </div>
              </div>
            )}

            <div className="field">
              <label className="field-label">
                <span>Vertical framing</span>
              </label>
              <FramingPicker value={cropMode} onChange={setCropMode} />
            </div>

            <div className="grid-2">
              <div className="field">
                <label className="field-label" htmlFor={`${idPrefix}-hook-text`}>
                  <span>
                    Opening hook <span className="field-hint">banner for the first 3s</span>
                  </span>
                </label>
                <input
                  id={`${idPrefix}-hook-text`}
                  type="text"
                  className="input"
                  placeholder="Leave blank to auto-generate"
                  value={hookText}
                  onChange={(e) => setHookText(e.target.value)}
                />
              </div>
              <div className="field">
                <label className="field-label" htmlFor={`${idPrefix}-creator-name`}>
                  <span>Creator credit</span>
                </label>
                <input
                  id={`${idPrefix}-creator-name`}
                  type="text"
                  className="input"
                  placeholder="@streamer"
                  value={creatorName}
                  onChange={(e) => setCreatorName(e.target.value)}
                />
              </div>
            </div>

            <label className="toggle-row standalone">
              <span>
                <strong className="strong">Auto-generate opening hook</strong>
                <span className="field-hint">Extracts a punchy opening line from the transcript when the hook field is blank</span>
              </span>
              <input
                type="checkbox"
                checked={autoGenerateHook}
                onChange={(e) => setAutoGenerateHook(e.target.checked)}
              />
            </label>
          </section>

          {/* Collapsible disclosures: Captions, Branding, Advanced */}
          <section className="workflow-section">
            <div className="disclosure-group">
              <details className="disclosure">
                <summary>
                  <Type size={16} color="var(--accent)" />
                  <span>Caption style</span>
                  <span className="summary-meta">
                    <span className="swatch-dot" style={{ background: captionStyle.active_word_color }} />
                    {captionStyle.font_name} · {Math.round(captionStyle.font_size)}px
                  </span>
                  <ChevronRight size={16} className="chev" />
                </summary>
                <div className="disclosure-body">
                  <CaptionStyleCustomizer
                    style={captionStyle}
                    onChange={setCaptionStyle}
                    fontsInfo={fontsInfo}
                    onSyncFonts={handleSyncFonts}
                    syncingFonts={syncingFonts}
                  />
                </div>
              </details>

              <details className="disclosure">
                <summary>
                  <Layers size={16} color="var(--info)" />
                  <span>Watermark and outro branding</span>
                  <span className="summary-meta">
                    {watermarkCfg.enabled ? `Watermark ${Math.round((watermarkCfg.scale ?? 1) * 100)}%` : 'Watermark off'} ·{' '}
                    {outroCfg.enabled ? `Outro ${Math.round((outroCfg.scale ?? 1) * 100)}%` : 'Outro off'}
                  </span>
                  <ChevronRight size={16} className="chev" />
                </summary>
                <div className="disclosure-body">
                  <BrandingControls
                    watermark={watermarkCfg}
                    outro={outroCfg}
                    onWatermarkChange={setWatermarkCfg}
                    onOutroChange={setOutroCfg}
                    brandingAssets={brandingAssets}
                  />
                </div>
              </details>

              <details className="disclosure">
                <summary>
                  <Sliders size={16} color="var(--text-muted)" />
                  <span>Advanced pipeline options</span>
                  <span className="summary-meta hide-mobile">Download, transcription, AI model, OBS</span>
                  <ChevronRight size={16} className="chev" />
                </summary>
                <div className="disclosure-body">
                  <div className="grid-3">
                    <div className="field">
                      <label className="field-label" htmlFor={`${idPrefix}-ingest-mode`}>
                        <span>Download strategy</span>
                      </label>
                      <select id={`${idPrefix}-ingest-mode`} className="select" value={ingestMode} onChange={(e) => setIngestMode(e.target.value)}>
                        <option value="auto">Auto (recommended)</option>
                        <option value="two_pass_heatmap">Heatmap first, then hot parts</option>
                        <option value="two_pass_audio">Audio first, then loud parts</option>
                        <option value="single_pass">Download full video</option>
                      </select>
                    </div>
                    <div className="field">
                      <label className="field-label" htmlFor={`${idPrefix}-asr-backend`}>
                        <span>Transcription engine</span>
                      </label>
                      <select id={`${idPrefix}-asr-backend`} className="select" value={asrBackend} onChange={(e) => setAsrBackend(e.target.value)}>
                        <option value="whisper_stable">Whisper (stable-ts)</option>
                        <option value="whisper_cpp">whisper.cpp + VAD</option>
                      </select>
                    </div>
                    <div className="field">
                      <label className="field-label" htmlFor={`${idPrefix}-job-id-override`}>
                        <span>Custom job name</span>
                      </label>
                      <input
                        id={`${idPrefix}-job-id-override`}
                        type="text"
                        className="input"
                        placeholder="Auto from URL or file"
                        value={jobIdOverride}
                        onChange={(e) => setJobIdOverride(e.target.value)}
                      />
                    </div>
                  </div>

                  <div className="field">
                    <label className="field-label" htmlFor={`${idPrefix}-llm-model`}>
                      <span>
                        AI model <span className="field-hint">config.llm.model</span>
                      </span>
                      <span className="field-value">{config?.llm?.provider || 'gemini'}</span>
                    </label>
                    <input
                      id={`${idPrefix}-llm-model`}
                      type="text"
                      className="input"
                      placeholder="gemini-4-hydrogen (or an Ollama model ID)"
                      value={llmModel}
                      onChange={(e) => setLlmModel(e.target.value)}
                    />
                    <div className="segmented" role="radiogroup" aria-label="AI model presets">
                      {LLM_MODEL_PRESETS.map((preset) => (
                        <button
                          key={preset}
                          type="button"
                          role="radio"
                          aria-checked={llmModel === preset}
                          className={llmModel === preset ? 'active' : ''}
                          onClick={() => setLlmModel(preset)}
                        >
                          {preset}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="grid-2">
                    {[
                      ['Separate vocals', 'Demucs stem isolation', enableDemucs, setEnableDemucs],
                      ['Denoise audio', 'DeepFilterNet', enableDeepFilter, setEnableDeepFilter],
                      ['Detect speakers', 'pyannote diarization', enableDiarization, setEnableDiarization],
                      ['AI upscale', 'Real-ESRGAN', enableUpscale, setEnableUpscale],
                      ['Smooth 60 fps', 'RIFE interpolation', enableRife, setEnableRife],
                      ['Build compilation reel', 'Editly stitcher', enableCompilation, setEnableCompilation],
                      ['Only publish-ready clips', 'Skip lower quality tiers', onlyPublishReady, setOnlyPublishReady],
                      ['Livestream from start', '--live-from-start', liveFromStart, setLiveFromStart],
                      ['Force re-download', 'Ignore archive.txt', forceIgnoreArchive, setForceIgnoreArchive],
                      ['Dry run', 'Plan only, no media written', dryRun, setDryRun],
                    ].map(([label, hint, checked, setter]) => (
                      <label key={label} className="toggle-row">
                        <span>
                          <strong className="strong">{label}</strong>
                          <span className="field-hint">{hint}</span>
                        </span>
                        <input type="checkbox" checked={checked} onChange={(e) => setter(e.target.checked)} />
                      </label>
                    ))}
                  </div>

                  <div className="surface-recessed row-between wrap">
                    <div className="row">
                      <Radio size={18} color={obsStatus?.running ? 'var(--success)' : 'var(--text-muted)'} />
                      <div>
                        <div className="strong">OBS auto-clipping</div>
                        <div className="field-hint">
                          {obsStatus?.host || '127.0.0.1'}:{obsStatus?.port || 4455} ·{' '}
                          {obsStatus?.running ? 'Listening for replay-buffer saves' : 'Off'}
                        </div>
                      </div>
                    </div>
                    <button
                      type="button"
                      className={`btn btn-sm ${obsStatus?.running ? 'btn-danger-outline' : ''}`}
                      onClick={handleToggleObs}
                    >
                      {obsStatus?.running ? 'Stop listener' : 'Start listener'}
                    </button>
                  </div>
                </div>
              </details>
            </div>
          </section>
        </form>

        {/* Right: sticky launch deck & live stage progress */}
        <aside className="home-side">
          <div className="surface-block stack-md launch-card">
            <h2 className="section-heading">Run summary</h2>
            <dl className="summary-list">
              <dt>Mode</dt>
              <dd>{modeMeta.label}</dd>
              <dt>Source</dt>
              <dd title={sourceSummary}>{sourceSummary}</dd>
              <dt>Target job</dt>
              <dd>
                <code>{targetJobId || 'auto'}</code>
              </dd>
              <dt>Export path</dt>
              <dd>
                <code>{`data/exports/${targetJobId && !targetJobId.startsWith('auto') ? targetJobId : '<job_id>'}/`}</code>
              </dd>
              <dt>Output</dt>
              <dd>{lengthSummary}</dd>
              <dt>Framing</dt>
              <dd>{cropMeta.label}</dd>
              <dt>Captions</dt>
              <dd>{captionStyle.font_name}</dd>
            </dl>
            {launchError && (
              <div className="alert-banner small" style={{ margin: 0 }}>
                {launchError}
              </div>
            )}
            <button
              type="submit"
              form="launch-form"
              className="btn btn-primary btn-lg btn-block"
              disabled={launching || taskRunning}
            >
              <Play size={17} /> {launchLabel}
            </button>
            {launching && <ProgressBar label="Starting pipeline" />}
          </div>

          {(activeTask || activeManifest) && (
            <div className="surface-block stack-md">
              <div className="row-between">
                <h2 className="section-heading">{activeTask ? 'Live progress' : 'Latest run'}</h2>
                {activeTask?.logs?.length > 0 && (
                  <button type="button" className="btn btn-sm btn-ghost" onClick={() => setShowLogs((s) => !s)}>
                    <Terminal size={14} /> {showLogs ? 'Hide logs' : 'Logs'}
                  </button>
                )}
              </div>
              <div className="meta-line">
                <code>{progressJobId}</code>
                {progressManifest?.ingest_stats?.bandwidth_saved_pct != null && (
                  <>
                    <span className="meta-sep">·</span>
                    <span className="text-success strong">
                      Saved {progressManifest.ingest_stats.bandwidth_saved_pct}% download
                    </span>
                  </>
                )}
              </div>
              {activeTask && <TaskProgress task={activeTask} />}
              <StageList task={activeTask} manifest={progressManifest} />
              {activeTask?.error && (
                <div className="alert-banner small" style={{ margin: 0 }}>
                  {activeTask.error}
                </div>
              )}
              {showLogs && activeTask?.logs?.length > 0 && (
                <div className="log-console">{activeTask.logs.join('\n')}</div>
              )}
            </div>
          )}
        </aside>
      </div>

      {/* Mobile sticky launch bar */}
      <div className="mobile-launch-bar">
        {taskRunning ? (
          <TaskProgress task={activeTask} />
        ) : (
          <button
            type="submit"
            form="launch-form"
            className="btn btn-primary btn-lg btn-block"
            disabled={launching}
          >
            <Play size={17} /> {launchLabel} ({modeMeta.label})
          </button>
        )}
      </div>

      {/* Rendered Clip Library */}
      <section id="library" className="surface-sheet stack-lg" style={{ scrollMarginTop: 84 }}>
        <div className="section-header">
          <div>
            <h2 className="section-heading">Clip library</h2>
            <p className="section-desc">
              {activeManifest
                ? `${clips.length} rendered clip${clips.length === 1 ? '' : 's'} in ${activeManifest.job_id}. Preview, copy social captions, or refine in Clip Studio.`
                : 'Preview completed clips, copy captions, or jump into Clip Studio.'}
            </p>
          </div>
          <div className="row wrap">
            {selectedJobId && (
              <button type="button" className="btn btn-sm" onClick={() => onDeleteJob?.(selectedJobId)}>
                <Trash2 size={15} /> Delete job
              </button>
            )}
            {jobs.length > 0 && (
              <button type="button" className="btn btn-sm btn-ghost" onClick={() => onClearAllJobs?.()}>
                Clear all
              </button>
            )}
          </div>
        </div>

        {jobsLoading && jobs.length === 0 ? (
          <div className="stack-xs" role="status" aria-live="polite">
            <ProgressBar label="Loading jobs" />
            <span className="small muted">Loading completed jobs...</span>
          </div>
        ) : jobsError && jobs.length === 0 ? (
          <div className="alert-banner" role="alert">
            <div className="row">
              <AlertTriangle size={18} color="var(--danger)" />
              <div>
                <div className="strong">Could not load jobs</div>
                <div className="small muted">{jobsError}</div>
              </div>
            </div>
            {onRetryJobs && (
              <button type="button" className="btn btn-sm btn-primary" onClick={onRetryJobs}>
                Retry
              </button>
            )}
          </div>
        ) : jobs.length > 0 ? (
          <div className="tab-strip" role="tablist" aria-label="Completed jobs">
            {jobs.map((job) => (
              <button
                key={job.job_id}
                type="button"
                role="tab"
                aria-selected={job.job_id === selectedJobId}
                className={`tab-strip-item ${job.job_id === selectedJobId ? 'active' : ''}`}
                onClick={() => onSelectJob(job.job_id)}
              >
                <span>{job.job_id}</span>
                <span className="muted">({job.has_compilation ? 'reel' : job.clip_count})</span>
              </button>
            ))}
          </div>
        ) : (
          <div className="empty-state">No jobs yet. Launch your first pipeline run above and finished clips will appear here.</div>
        )}

        {activeManifest?.compilation && (
          <div className="surface-recessed row-between wrap">
            <div className="stack-xs grow">
              <div className="subheading">{activeManifest.compilation.title}</div>
              <div className="meta-line">
                <span>{String(activeManifest.compilation.mode || '').replace(/_/g, ' ')}</span>
                <span className="meta-sep">·</span>
                <span>{activeManifest.compilation.segments?.length || 0} segments</span>
                <span className="meta-sep">·</span>
                <span>{formatSec(activeManifest.compilation.total_duration_sec)}</span>
                {activeManifest.compilation.topic_prompt && (
                  <>
                    <span className="meta-sep">·</span>
                    <span>{activeManifest.compilation.topic_prompt}</span>
                  </>
                )}
              </div>
            </div>
            <div className="row wrap">
              {mediaUrls.compilation && (
                <a
                  href={resolveMediaUrl(mediaUrls.compilation, mediaCacheKey)}
                  download={`${activeManifest.job_id}_compilation.mp4`}
                  className="btn btn-sm"
                >
                  <Download size={15} /> Download
                </a>
              )}
              <button type="button" className="btn btn-sm btn-primary" onClick={() => onOpenCompilationStudio?.()}>
                <Scissors size={15} /> Open in Studio
              </button>
            </div>
          </div>
        )}

        {clips.length > 0 && (
          <div className="grid-auto">
            {clips.map((clip) => {
              const videoUrl = resolveMediaUrl(
                mediaUrls[`enhanced:${clip.clip_id}`] || mediaUrls[`clip:${clip.clip_id}`],
                mediaCacheKey,
              );
              const tier = clip.publish_tier || clip.publish_check?.tier || (clip.publish_ready ? 'A' : 'N/A');
              const tierTone =
                tier === 'A' ? 'success' : tier === 'B' ? 'warn' : tier === 'N/A' ? 'muted' : 'danger';
              const lufs =
                clip.audio_stats?.input_lufs != null && clip.audio_stats?.applied_gain_db != null
                  ? (clip.audio_stats.input_lufs + clip.audio_stats.applied_gain_db).toFixed(1)
                  : null;
              const duration = clip.effective_duration_sec || (clip.end_sec - clip.start_sec).toFixed(1);
              const cropLabel = CROP_MODES.find((m) => m.value === clip.crop_mode)?.label || clip.crop_mode;

              return (
                <article key={clip.clip_id} className="clip-item">
                  {videoUrl ? (
                    <div className="video-916-frame">
                      <video src={videoUrl} controls playsInline preload="metadata" />
                    </div>
                  ) : (
                    <div className="video-916-frame placeholder">
                      Not rendered yet. Open in Clip Studio to render.
                    </div>
                  )}

                  <div className="stack-xs">
                    <div className="clip-title">{clip.title}</div>
                    {clip.hook_text && <div className="clip-hook">"{clip.hook_text}"</div>}
                    <div className="meta-line">
                      <span className={`status-label ${tierTone}`}>Tier {tier}</span>
                      {clip.hook_score != null && (
                        <>
                          <span className="meta-sep">·</span>
                          <span>Hook {Math.round(clip.hook_score)}</span>
                        </>
                      )}
                      <span className="meta-sep">·</span>
                      <span>{duration}s</span>
                      <span className="meta-sep">·</span>
                      <span>{cropLabel}</span>
                      {lufs && (
                        <>
                          <span className="meta-sep">·</span>
                          <span>{lufs} LUFS</span>
                        </>
                      )}
                      {clip.dead_air_ratio != null && (
                        <>
                          <span className="meta-sep">·</span>
                          <span>{Math.round(clip.dead_air_ratio * 100)}% silence</span>
                        </>
                      )}
                    </div>
                  </div>

                  <div className="grid-2" style={{ gap: 8, marginTop: 'auto', gridTemplateColumns: '1fr 1fr' }}>
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() => handleCopyCaption(clip, activeManifest)}
                    >
                      {copiedClipId === clip.clip_id ? (
                        <Check size={15} color="var(--success)" />
                      ) : (
                        <Copy size={15} />
                      )}
                      {copiedClipId === clip.clip_id ? 'Copied' : 'Copy caption'}
                    </button>
                    <button
                      type="button"
                      className="btn btn-sm btn-primary"
                      onClick={() => onOpenClipStudio(clip.clip_id)}
                    >
                      <Scissors size={15} /> Open Studio
                    </button>
                  </div>
                </article>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
}
