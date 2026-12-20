import React, { useId } from 'react';
import { Clapperboard, Eye, Image } from 'lucide-react';

export function matchBrandingAsset(pathVal, items = []) {
  if (!items || !items.length) return null;
  if (!pathVal) return items[0];
  const raw = String(pathVal).trim();
  const base = raw.split(/[/\\]/).pop()?.toLowerCase() || '';
  return (
    items.find((it) => it.path === raw) ||
    items.find((it) => it.name.toLowerCase() === base) ||
    items[0]
  );
}

export function defaultWatermarkState(config, brandingAssets) {
  const cfgWm = config?.assembly?.branding?.watermark || brandingAssets?.default_watermark || {};
  const fallbackAsset = brandingAssets?.watermarks?.[0]?.path || './assets/branding/watermark.png';
  return {
    enabled: Boolean(cfgWm.enabled ?? false),
    image_path: cfgWm.image_path || fallbackAsset,
    scale: Number(cfgWm.scale ?? 1.0),
    opacity: Number(cfgWm.opacity ?? 1.0),
    offset_x: Number(cfgWm.offset_x ?? 0),
    offset_y: Number(cfgWm.offset_y ?? 0),
  };
}

export function defaultOutroState(config, brandingAssets) {
  const cfgOutro = config?.assembly?.branding?.outro || brandingAssets?.default_outro || {};
  const fallbackAsset = brandingAssets?.outros?.[0]?.path || './assets/branding/outro.mov';
  return {
    enabled: Boolean(cfgOutro.enabled ?? false),
    video_path: cfgOutro.video_path || fallbackAsset,
    scale: Number(cfgOutro.scale ?? 1.0),
    opacity: Number(cfgOutro.opacity ?? 1.0),
  };
}

export default function BrandingControls({
  watermark,
  outro,
  onWatermarkChange,
  onOutroChange,
  brandingAssets,
  showOffsets = false,
  onPreviewWatermark = null,
  onPreviewOutro = null,
}) {
  const idPrefix = useId();
  const wmList = brandingAssets?.watermarks || [];
  const outroList = brandingAssets?.outros || [];

  const matchedWm = matchBrandingAsset(watermark?.image_path, wmList);
  const matchedOutro = matchBrandingAsset(outro?.video_path, outroList);

  const patchWm = (patch) => {
    onWatermarkChange({ ...watermark, ...patch });
    if (onPreviewWatermark && patch.enabled !== false) onPreviewWatermark();
  };

  const patchOutro = (patch) => {
    onOutroChange({ ...outro, ...patch });
    if (onPreviewOutro && patch.enabled !== false) onPreviewOutro();
  };

  return (
    <div className="stack-md">
      {/* Watermark overlay block */}
      <div className="stack-sm">
        <label className="toggle-row standalone">
          <span className="row" style={{ gap: 10 }}>
            <Image size={16} color="var(--info)" style={{ flexShrink: 0 }} />
            <span className="stack-xs" style={{ gap: 2 }}>
              <strong className="strong">Watermark PNG overlay</strong>
              <span className="field-hint">Applies across the main clip and cuts cleanly before the outro</span>
            </span>
          </span>
          <input
            type="checkbox"
            checked={Boolean(watermark?.enabled)}
            onChange={(e) => patchWm({ enabled: e.target.checked })}
          />
        </label>

        {watermark?.enabled && (
          <div className="stack-sm" style={{ paddingLeft: 2 }}>
            <div className="row-between wrap" style={{ gap: 8 }}>
              <div className="field" style={{ flex: '1 1 220px' }}>
                <label className="field-label" htmlFor={`${idPrefix}-wm-asset`}>
                  <span>Watermark PNG asset</span>
                </label>
                {wmList.length > 0 ? (
                  <select
                    id={`${idPrefix}-wm-asset`}
                    className="select"
                    value={matchedWm?.path || watermark.image_path || ''}
                    onChange={(e) => patchWm({ image_path: e.target.value })}
                  >
                    {!matchedWm && watermark?.image_path && (
                      <option value={watermark.image_path}>{watermark.image_path}</option>
                    )}
                    {wmList.map((item) => (
                      <option key={item.name} value={item.path}>
                        {item.name}
                      </option>
                    ))}
                  </select>
                ) : (
                  <input
                    id={`${idPrefix}-wm-asset`}
                    type="text"
                    className="input"
                    value={watermark.image_path || ''}
                    onChange={(e) => patchWm({ image_path: e.target.value })}
                    placeholder="./assets/branding/watermark.png"
                  />
                )}
              </div>
              {onPreviewWatermark && (
                <button
                  type="button"
                  className="btn btn-sm"
                  style={{ alignSelf: 'flex-end' }}
                  onClick={onPreviewWatermark}
                >
                  <Eye size={14} /> Preview watermark
                </button>
              )}
            </div>

            <div className="grid-2">
              <div className="field">
                <label className="field-label" htmlFor={`${idPrefix}-wm-scale`}>
                  <span>Watermark scale</span>
                  <span className="field-value">{Math.round((watermark.scale ?? 1.0) * 100)}%</span>
                </label>
                <input
                  id={`${idPrefix}-wm-scale`}
                  type="range"
                  className="range-input"
                  min={0.2}
                  max={1.8}
                  step={0.05}
                  value={watermark.scale ?? 1.0}
                  onChange={(e) => patchWm({ scale: Number(e.target.value) })}
                />
              </div>

              <div className="field">
                <label className="field-label" htmlFor={`${idPrefix}-wm-opacity`}>
                  <span>Watermark opacity</span>
                  <span className="field-value">{Math.round((watermark.opacity ?? 1.0) * 100)}%</span>
                </label>
                <input
                  id={`${idPrefix}-wm-opacity`}
                  type="range"
                  className="range-input"
                  min={0}
                  max={1}
                  step={0.05}
                  value={watermark.opacity ?? 1.0}
                  onChange={(e) => patchWm({ opacity: Number(e.target.value) })}
                />
              </div>
            </div>

            {showOffsets && (
              <div className="grid-2">
                <div className="field">
                  <label className="field-label" htmlFor={`${idPrefix}-wm-ox`}>
                    <span>Horizontal offset</span>
                    <span className="field-value">{watermark.offset_x ?? 0}px</span>
                  </label>
                  <input
                    id={`${idPrefix}-wm-ox`}
                    type="range"
                    className="range-input"
                    min={-400}
                    max={400}
                    step={4}
                    value={watermark.offset_x ?? 0}
                    onChange={(e) => patchWm({ offset_x: Number(e.target.value) })}
                  />
                </div>
                <div className="field">
                  <label className="field-label" htmlFor={`${idPrefix}-wm-oy`}>
                    <span>Vertical offset</span>
                    <span className="field-value">{watermark.offset_y ?? 0}px</span>
                  </label>
                  <input
                    id={`${idPrefix}-wm-oy`}
                    type="range"
                    className="range-input"
                    min={-800}
                    max={800}
                    step={4}
                    value={watermark.offset_y ?? 0}
                    onChange={(e) => patchWm({ offset_y: Number(e.target.value) })}
                  />
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Outro video block */}
      <div className="stack-sm">
        <label className="toggle-row standalone">
          <span className="row" style={{ gap: 10 }}>
            <Clapperboard size={16} color="var(--success)" style={{ flexShrink: 0 }} />
            <span className="stack-xs" style={{ gap: 2 }}>
              <strong className="strong">Append outro video</strong>
              <span className="field-hint">Plays at the end after the watermark stops</span>
            </span>
          </span>
          <input
            type="checkbox"
            checked={Boolean(outro?.enabled)}
            onChange={(e) => patchOutro({ enabled: e.target.checked })}
          />
        </label>

        {outro?.enabled && (
          <div className="stack-sm" style={{ paddingLeft: 2 }}>
            <div className="row-between wrap" style={{ gap: 8 }}>
              <div className="field" style={{ flex: '1 1 220px' }}>
                <label className="field-label" htmlFor={`${idPrefix}-outro-asset`}>
                  <span>Outro video asset</span>
                </label>
                {outroList.length > 0 ? (
                  <select
                    id={`${idPrefix}-outro-asset`}
                    className="select"
                    value={matchedOutro?.path || outro.video_path || ''}
                    onChange={(e) => patchOutro({ video_path: e.target.value })}
                  >
                    {!matchedOutro && outro?.video_path && (
                      <option value={outro.video_path}>{outro.video_path}</option>
                    )}
                    {outroList.map((item) => (
                      <option key={item.name} value={item.path}>
                        {item.name}
                      </option>
                    ))}
                  </select>
                ) : (
                  <input
                    id={`${idPrefix}-outro-asset`}
                    type="text"
                    className="input"
                    value={outro.video_path || ''}
                    onChange={(e) => patchOutro({ video_path: e.target.value })}
                    placeholder="./assets/branding/outro.mov"
                  />
                )}
              </div>
              {onPreviewOutro && (
                <button
                  type="button"
                  className="btn btn-sm"
                  style={{ alignSelf: 'flex-end' }}
                  onClick={onPreviewOutro}
                >
                  <Eye size={14} /> Preview outro
                </button>
              )}
            </div>

            <div className="grid-2">
              <div className="field">
                <label className="field-label" htmlFor={`${idPrefix}-outro-scale`}>
                  <span>Outro scale</span>
                  <span className="field-value">{Math.round((outro.scale ?? 1.0) * 100)}%</span>
                </label>
                <input
                  id={`${idPrefix}-outro-scale`}
                  type="range"
                  className="range-input"
                  min={0.2}
                  max={1.8}
                  step={0.05}
                  value={outro.scale ?? 1.0}
                  onChange={(e) => patchOutro({ scale: Number(e.target.value) })}
                />
              </div>

              <div className="field">
                <label className="field-label" htmlFor={`${idPrefix}-outro-opacity`}>
                  <span>Outro opacity</span>
                  <span className="field-value">{Math.round((outro.opacity ?? 1.0) * 100)}%</span>
                </label>
                <input
                  id={`${idPrefix}-outro-opacity`}
                  type="range"
                  className="range-input"
                  min={0}
                  max={1}
                  step={0.05}
                  value={outro.opacity ?? 1.0}
                  onChange={(e) => patchOutro({ opacity: Number(e.target.value) })}
                />
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
