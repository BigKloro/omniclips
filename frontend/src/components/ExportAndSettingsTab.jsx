import React, { useEffect, useId, useState } from 'react';
import { CheckCircle2, Download, Film, Save, XCircle } from 'lucide-react';
import { api, resolveMediaUrl } from '../api/client';
import BrandingControls, { defaultOutroState, defaultWatermarkState } from './BrandingControls';
import ProgressBar from './ProgressBar';

const LLM_PRESETS = ['gemini-4-hydrogen', 'gemini-3.8-flash', 'gemini-2.5-flash', 'gemini-2.5-pro'];

export default function ExportAndSettingsTab({
  connected = true,
  jobId,
  timeline,
  mediaCacheKey = null,
  systemStatus,
  config,
  brandingAssets,
  onConfigSaved,
  onRefreshSystem,
  onTimelineRefresh,
  notify,
}) {
  const idPrefix = useId();
  const [vocabJson, setVocabJson] = useState('{}');
  const [vocabLoaded, setVocabLoaded] = useState(false);
  const [configJson, setConfigJson] = useState('');
  const [llmProvider, setLlmProvider] = useState('gemini');
  const [llmModel, setLlmModel] = useState('gemini-4-hydrogen');
  const [llmFallbacks, setLlmFallbacks] = useState('gemini-3.8-flash, gemini-2.5-flash');
  const [llmBaseUrl, setLlmBaseUrl] = useState('');
  const [llmThinkingLevel, setLlmThinkingLevel] = useState('');
  const [defaultWm, setDefaultWm] = useState(() => defaultWatermarkState(config, brandingAssets));
  const [defaultOutro, setDefaultOutro] = useState(() => defaultOutroState(config, brandingAssets));
  const [busy, setBusy] = useState('');

  useEffect(() => {
    if (!connected) return undefined;
    let cancelled = false;
    api
      .getVocab()
      .then((res) => {
        if (!cancelled) {
          setVocabJson(JSON.stringify(res || {}, null, 2));
          setVocabLoaded(true);
        }
      })
      .catch(() => {
        if (!cancelled) setVocabLoaded(false);
      });
    return () => {
      cancelled = true;
    };
  }, [connected]);

  useEffect(() => {
    if (config) {
      setConfigJson(JSON.stringify(config, null, 2));
      if (config.llm) {
        setLlmProvider(config.llm.provider || 'gemini');
        setLlmModel(config.llm.model || 'gemini-4-hydrogen');
        setLlmFallbacks((config.llm.fallback_models || []).join(', '));
        setLlmBaseUrl(config.llm.base_url || '');
        setLlmThinkingLevel(config.llm.thinking_level || '');
      }
      setDefaultWm(defaultWatermarkState(config, brandingAssets));
      setDefaultOutro(defaultOutroState(config, brandingAssets));
    }
  }, [config, brandingAssets]);

  const mediaUrls = timeline?.media_urls || {};
  const manifest = timeline?.manifest;

  const handleExportNle = async () => {
    if (!jobId) return;
    setBusy('nle');
    try {
      await api.exportNle(jobId);
      await onTimelineRefresh?.();
      notify('Exported Kdenlive (.kdenlive) and Shotcut (.mlt) projects.', 'success');
    } catch (err) {
      notify(`NLE export failed: ${err.message}`, 'error');
    } finally {
      setBusy('');
    }
  };

  const handleCompilation = async () => {
    if (!jobId) return;
    setBusy('comp');
    try {
      await api.exportCompilation(jobId);
      await onTimelineRefresh?.();
      notify('Editly compilation export finished.', 'success');
    } catch (err) {
      notify(`Compilation failed: ${err.message}`, 'error');
    } finally {
      setBusy('');
    }
  };

  const handleSaveVocab = async () => {
    setBusy('vocab');
    try {
      const parsed = JSON.parse(vocabJson);
      await api.putVocab(parsed);
      notify('Saved vocab_overrides.json.', 'success');
    } catch (err) {
      notify(`Failed saving vocab: ${err.message}`, 'error');
    } finally {
      setBusy('');
    }
  };

  const handleSaveConfig = async (persist) => {
    setBusy('config');
    try {
      const parsed = JSON.parse(configJson);
      await api.patchConfig(parsed, persist);
      await onConfigSaved?.();
      notify(persist ? 'Saved and persisted config.yaml.' : 'Applied runtime config patch.', 'success');
    } catch (err) {
      notify(`Config update failed: ${err.message}`, 'error');
    } finally {
      setBusy('');
    }
  };

  const handleSaveLlmSettings = async (persist) => {
    if (!llmModel.trim()) {
      notify('Enter a valid LLM model ID (e.g. gemini-4-hydrogen).', 'error');
      return;
    }
    setBusy('llm');
    try {
      const parsedFallbacks = llmFallbacks
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean);
      await api.patchConfig(
        {
          llm: {
            provider: llmProvider,
            model: llmModel.trim(),
            fallback_models: parsedFallbacks,
            base_url: llmBaseUrl.trim() || null,
            thinking_level: llmThinkingLevel || null,
          },
        },
        persist,
      );
      await onConfigSaved?.();
      notify(
        persist
          ? `Saved LLM model "${llmModel.trim()}" to config.yaml.`
          : `Updated runtime LLM model to "${llmModel.trim()}".`,
        'success',
      );
    } catch (err) {
      notify(`LLM update failed: ${err.message}`, 'error');
    } finally {
      setBusy('');
    }
  };

  const handleSaveBrandingDefaults = async (persist) => {
    setBusy('branding');
    try {
      await api.patchConfig(
        {
          assembly: {
            branding: {
              watermark: {
                enabled: Boolean(defaultWm.enabled),
                image_path: defaultWm.image_path || null,
                scale: Number(defaultWm.scale ?? 1.0),
                opacity: Number(defaultWm.opacity ?? 1.0),
                offset_x: Number(defaultWm.offset_x ?? 0),
                offset_y: Number(defaultWm.offset_y ?? 0),
              },
              outro: {
                enabled: Boolean(defaultOutro.enabled),
                video_path: defaultOutro.video_path || null,
                scale: Number(defaultOutro.scale ?? 1.0),
                opacity: Number(defaultOutro.opacity ?? 1.0),
              },
            },
          },
        },
        persist,
      );
      await onConfigSaved?.();
      notify(
        persist ? 'Saved branding defaults to config.yaml.' : 'Applied branding defaults to runtime config.',
        'success',
      );
    } catch (err) {
      notify(`Branding config update failed: ${err.message}`, 'error');
    } finally {
      setBusy('');
    }
  };

  const renderHealthColumn = (title, mapObj = {}) => (
    <div className="stack-xs">
      <h3 className="subheading">{title}</h3>
      <div className="line-list">
        {Object.entries(mapObj).map(([k, ok]) => (
          <div key={k} className="kv-row">
            <span>{k}</span>
            {ok ? (
              <span className="status-label success">
                <CheckCircle2 size={14} /> Ready
              </span>
            ) : (
              <span className="status-label muted">
                <XCircle size={14} /> Missing
              </span>
            )}
          </div>
        ))}
      </div>
    </div>
  );

  return (
    <div className="stack-lg">
      {/* 1. Export Hub */}
      <section className="surface-sheet stack-md">
        <div className="section-header">
          <div>
            <h2 className="section-heading">Export editor projects</h2>
            <p className="section-desc">
              {manifest ? (
                <>
                  Active job <code>{manifest.job_id}</code> in <code>data/exports/{manifest.job_id}/</code>
                </>
              ) : (
                'Pick an active job to generate desktop NLE timelines or a stitched compilation reel.'
              )}
            </p>
          </div>
          {manifest && (
            <div className="row wrap">
              <button type="button" className="btn btn-sm" disabled={Boolean(busy)} onClick={handleCompilation}>
                {busy === 'comp' ? 'Building...' : 'Build compilation reel'}
              </button>
              <button type="button" className="btn btn-sm btn-primary" disabled={Boolean(busy)} onClick={handleExportNle}>
                <Film size={14} /> {busy === 'nle' ? 'Exporting...' : 'Export Kdenlive and Shotcut'}
              </button>
            </div>
          )}
        </div>

        {busy && (
          <div className="stack-xs">
            <ProgressBar label="Working" />
            <span className="field-hint">
              {{
                nle: 'Generating editor projects...',
                comp: 'Building compilation reel. This can take a few minutes.',
                vocab: 'Saving dictionary...',
                config: 'Saving config...',
                llm: 'Saving AI model settings...',
                branding: 'Saving branding defaults...',
              }[busy] || 'Working...'}
            </span>
          </div>
        )}

        {manifest && (
          <div className="row wrap">
            {mediaUrls.kdenlive && (
              <a href={resolveMediaUrl(mediaUrls.kdenlive, mediaCacheKey)} download={`${manifest.job_id}.kdenlive`} className="btn btn-sm">
                <Download size={14} /> {manifest.job_id}.kdenlive
              </a>
            )}
            {mediaUrls.shotcut && (
              <a href={resolveMediaUrl(mediaUrls.shotcut, mediaCacheKey)} download={`${manifest.job_id}.mlt`} className="btn btn-sm">
                <Download size={14} /> {manifest.job_id}.mlt
              </a>
            )}
            {mediaUrls.timeline_ass && (
              <a href={resolveMediaUrl(mediaUrls.timeline_ass, mediaCacheKey)} download={`${manifest.job_id}_timeline.ass`} className="btn btn-sm">
                <Download size={14} /> {manifest.job_id}_timeline.ass
              </a>
            )}
            {mediaUrls.compilation && (
              <a href={resolveMediaUrl(mediaUrls.compilation, mediaCacheKey)} download={`${manifest.job_id}_compilation.mp4`} className="btn btn-sm">
                <Download size={14} /> compilation.mp4
              </a>
            )}
            {mediaUrls.compilation_subtitles && (
              <a href={resolveMediaUrl(mediaUrls.compilation_subtitles, mediaCacheKey)} download={`${manifest.job_id}_compilation.ass`} className="btn btn-sm">
                <Download size={14} /> compilation.ass
              </a>
            )}
          </div>
        )}
      </section>

      {/* 2. AI Model Settings */}
      <section className="surface-sheet stack-md">
        <div className="section-header">
          <div>
            <h2 className="section-heading">AI model configuration</h2>
            <p className="section-desc">Configure Gemini or any local Ollama or OpenAI-compatible model endpoint.</p>
          </div>
          <div className="row wrap">
            <button
              type="button"
              className="btn btn-sm"
              disabled={Boolean(busy)}
              onClick={() => handleSaveLlmSettings(false)}
              title="Apply until backend restarts"
            >
              Apply now
            </button>
            <button
              type="button"
              className="btn btn-sm btn-primary"
              disabled={Boolean(busy)}
              onClick={() => handleSaveLlmSettings(true)}
              title="Write to config.yaml"
            >
              <Save size={14} /> Save
            </button>
          </div>
        </div>

        <div className="grid-2">
          <div className="field">
            <label className="field-label" htmlFor={`${idPrefix}-llm-model`}>
              <span>
                Primary model <span className="field-hint">llm.model</span>
              </span>
              <span className="field-value">{config?.llm?.model || llmModel}</span>
            </label>
            <input
              id={`${idPrefix}-llm-model`}
              type="text"
              className="input"
              placeholder="gemini-4-hydrogen (or Ollama model ID)"
              value={llmModel}
              onChange={(e) => setLlmModel(e.target.value)}
            />
            <div className="segmented" role="radiogroup" aria-label="LLM model presets">
              {LLM_PRESETS.map((preset) => (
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

          <div className="stack-sm">
            <div className="grid-2">
              <div className="field">
                <label className="field-label" htmlFor={`${idPrefix}-llm-provider`}>
                  <span>Provider</span>
                </label>
                <select
                  id={`${idPrefix}-llm-provider`}
                  className="select"
                  value={llmProvider}
                  onChange={(e) => setLlmProvider(e.target.value)}
                >
                  <option value="gemini">Google Gemini SDK</option>
                  <option value="openai_compatible">OpenAI-compatible (Ollama / vLLM)</option>
                </select>
              </div>
              <div className="field">
                <label className="field-label" htmlFor={`${idPrefix}-llm-fallbacks`}>
                  <span>
                    Fallbacks <span className="field-hint">comma-separated</span>
                  </span>
                </label>
                <input
                  id={`${idPrefix}-llm-fallbacks`}
                  type="text"
                  className="input"
                  placeholder="gemini-3.8-flash, gemini-2.5-flash"
                  value={llmFallbacks}
                  onChange={(e) => setLlmFallbacks(e.target.value)}
                />
              </div>
            </div>
            <div className="grid-2">
              <div className="field">
                <label className="field-label" htmlFor={`${idPrefix}-llm-thinking`}>
                  <span>
                    Thinking level <span className="field-hint">optional</span>
                  </span>
                </label>
                <select
                  id={`${idPrefix}-llm-thinking`}
                  className="select"
                  value={llmThinkingLevel}
                  onChange={(e) => setLlmThinkingLevel(e.target.value)}
                >
                  <option value="">Default (auto)</option>
                  <option value="low">low</option>
                  <option value="medium">medium</option>
                  <option value="high">high</option>
                  <option value="xhigh">xhigh</option>
                </select>
              </div>
              <div className="field">
                <label className="field-label" htmlFor={`${idPrefix}-llm-base-url`}>
                  <span>
                    Custom endpoint <span className="field-hint">optional</span>
                  </span>
                </label>
                <input
                  id={`${idPrefix}-llm-base-url`}
                  type="text"
                  className="input"
                  placeholder="http://127.0.0.1:11434/v1"
                  value={llmBaseUrl}
                  onChange={(e) => setLlmBaseUrl(e.target.value)}
                />
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* 3. Default Branding */}
      <section className="surface-sheet stack-md">
        <div className="section-header">
          <div>
            <h2 className="section-heading">Default watermark and outro branding</h2>
            <p className="section-desc">
              Applied automatically to new renders. Watermarks stop cleanly before the outro plays.
            </p>
          </div>
          <div className="row wrap">
            <button
              type="button"
              className="btn btn-sm"
              disabled={Boolean(busy)}
              onClick={() => handleSaveBrandingDefaults(false)}
            >
              Apply now
            </button>
            <button
              type="button"
              className="btn btn-sm btn-primary"
              disabled={Boolean(busy)}
              onClick={() => handleSaveBrandingDefaults(true)}
            >
              <Save size={14} /> Save
            </button>
          </div>
        </div>
        <BrandingControls
          watermark={defaultWm}
          outro={defaultOutro}
          onWatermarkChange={setDefaultWm}
          onOutroChange={setDefaultOutro}
          brandingAssets={brandingAssets}
          showOffsets
        />
      </section>

      {/* 4. System Health */}
      <section className="surface-sheet stack-md">
        <div className="section-header">
          <h2 className="section-heading">System health</h2>
          <button type="button" className="btn btn-sm" onClick={onRefreshSystem}>
            Re-check tools
          </button>
        </div>
        <div className="grid-3">
          {renderHealthColumn('Tools', systemStatus?.binaries)}
          {renderHealthColumn('Environments', systemStatus?.venvs)}
          {renderHealthColumn('Models and packages', {
            ...(systemStatus?.models || {}),
            ...(systemStatus?.packages || {}),
          })}
        </div>
      </section>

      {/* 5. Vocab & Full Config */}
      <div className="grid-2">
        <section className="surface-sheet stack-md">
          <div className="section-header">
            <div>
              <h2 className="section-heading">Transcription dictionary</h2>
              <p className="section-desc">Correct recurring names, games, and slang in transcripts.</p>
            </div>
            <button type="button" className="btn btn-sm btn-primary" disabled={Boolean(busy) || !vocabLoaded} onClick={handleSaveVocab}>
              <Save size={14} /> Save
            </button>
          </div>
          <textarea
            className="textarea code-area"
            style={{ minHeight: 220 }}
            value={vocabJson}
            onChange={(e) => setVocabJson(e.target.value)}
          />
        </section>

        <section className="surface-sheet stack-md">
          <div className="section-header">
            <div>
              <h2 className="section-heading">Full configuration</h2>
              <p className="section-desc">Edit the complete workspace configuration as JSON.</p>
            </div>
            <div className="row">
              <button
                type="button"
                className="btn btn-sm"
                disabled={Boolean(busy)}
                onClick={() => handleSaveConfig(false)}
                title="Apply until backend restarts"
              >
                Apply now
              </button>
              <button
                type="button"
                className="btn btn-sm btn-primary"
                disabled={Boolean(busy)}
                onClick={() => handleSaveConfig(true)}
                title="Write to config.yaml"
              >
                <Save size={14} /> Save
              </button>
            </div>
          </div>
          <textarea
            className="textarea code-area"
            style={{ minHeight: 220 }}
            value={configJson}
            onChange={(e) => setConfigJson(e.target.value)}
          />
        </section>
      </div>
    </div>
  );
}
