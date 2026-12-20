import React, { useId } from 'react';
import { RefreshCw, Type } from 'lucide-react';

export const ACTIVE_WORD_SWATCHES = [
  { label: 'Classic Yellow', hex: '#FFE600' },
  { label: 'Electric Cyan', hex: '#22D3EE' },
  { label: 'Neon Mint', hex: '#00FF9C' },
  { label: 'Signal Orange', hex: '#FF6B35' },
  { label: 'Hyper Rose', hex: '#F43F5E' },
  { label: 'Electric Violet', hex: '#A855F7' },
];

export default function CaptionStyleCustomizer({
  style,
  onChange,
  fontsInfo,
  onSyncFonts,
  syncingFonts = false,
  showAnchorMode = false,
  compact = false,
}) {
  const idPrefix = useId();
  const fontOptions = fontsInfo?.all_fonts?.length
    ? fontsInfo.all_fonts
    : ['Arial Black', 'Impact', 'Montserrat', 'Bebas Neue', 'Inter'];

  const customFontSet = new Set(
    (fontsInfo?.custom_fonts || []).map((item) => item.family),
  );

  const activeColor = style.active_word_color || '#FFE600';
  const previewWords = ['CLUTCH', 'MOMENT', 'RIGHT', 'HERE'];
  const displayWord = (w) => (style.uppercase ? w.toUpperCase() : w.charAt(0) + w.slice(1).toLowerCase());

  const update = (patch) => onChange({ ...style, ...patch });

  return (
    <div className="stack-md">
      <div className="grid-2">
        <div className="field">
          <label className="field-label" htmlFor={`${idPrefix}-font-name`}>
            <span>
              Font{' '}
              {customFontSet.has(style.font_name) && (
                <span className="field-hint">Custom font</span>
              )}
            </span>
          </label>
          <select
            id={`${idPrefix}-font-name`}
            className="select"
            value={style.font_name || 'Arial Black'}
            onChange={(e) => update({ font_name: e.target.value })}
          >
            {fontOptions.map((font) => (
              <option key={font} value={font}>
                {customFontSet.has(font) ? `${font} (custom)` : font}
              </option>
            ))}
          </select>
        </div>

        <div className="field">
          <label className="field-label" htmlFor={`${idPrefix}-fonts-dir`}>
            <span>
              Custom fonts folder <span className="field-hint">fonts_dir</span>
            </span>
          </label>
          <div className="row" style={{ gap: 8 }}>
            <input
              id={`${idPrefix}-fonts-dir`}
              type="text"
              className="input"
              placeholder="./bin/fonts"
              value={style.fonts_dir ?? ''}
              onChange={(e) => update({ fonts_dir: e.target.value })}
            />
            {onSyncFonts && (
              <button
                type="button"
                className="btn"
                aria-label="Sync fonts from fonts folder"
                title="Sync fonts from fonts_dir"
                disabled={syncingFonts}
                onClick={() => onSyncFonts(style.fonts_dir || '')}
              >
                <RefreshCw size={15} className={syncingFonts ? 'spin' : ''} />
              </button>
            )}
          </div>
        </div>
      </div>

      <div className={compact ? 'grid-2' : 'grid-3'}>
        <div className="field">
          <label className="field-label" htmlFor={`${idPrefix}-font-size`}>
            <span>Size</span>
            <span className="field-value">{Math.round(style.font_size ?? 76)}px</span>
          </label>
          <input
            id={`${idPrefix}-font-size`}
            type="range"
            className="range-input"
            min={44}
            max={112}
            step={2}
            value={style.font_size ?? 76}
            onChange={(e) => update({ font_size: Number(e.target.value) })}
          />
        </div>

        <div className="field">
          <label className="field-label" htmlFor={`${idPrefix}-font-outline`}>
            <span>Outline</span>
            <span className="field-value">{Number(style.outline ?? 6.5).toFixed(1)}px</span>
          </label>
          <input
            id={`${idPrefix}-font-outline`}
            type="range"
            className="range-input"
            min={0}
            max={12}
            step={0.5}
            value={style.outline ?? 6.5}
            onChange={(e) => update({ outline: Number(e.target.value) })}
          />
        </div>

        <div className="field">
          <label className="field-label">
            <span>Letter case</span>
          </label>
          <label className="toggle-row" style={{ padding: '6px 0', borderBottom: 'none' }}>
            <span className="small">Uppercase captions</span>
            <input
              type="checkbox"
              checked={Boolean(style.uppercase)}
              onChange={(e) => update({ uppercase: e.target.checked })}
            />
          </label>
        </div>
      </div>

      {showAnchorMode && (
        <div className="field">
          <label className="field-label">
            <span>Caption position</span>
          </label>
          <div className="segmented" role="radiogroup" aria-label="Caption position">
            {[
              { value: 'auto', label: 'Auto' },
              { value: 'split_seam', label: 'On split line' },
              { value: 'lower_third', label: 'Lower third' },
              { value: 'center', label: 'Center' },
            ].map((opt) => (
              <button
                key={opt.value}
                type="button"
                role="radio"
                aria-checked={(style.anchor_mode || 'auto') === opt.value}
                className={(style.anchor_mode || 'auto') === opt.value ? 'active' : ''}
                onClick={() => update({ anchor_mode: opt.value })}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>
      )}

      <div className="field">
        <label className="field-label">
          <span>
            Highlight color <span className="field-hint">active spoken word</span>
          </span>
          <span className="field-value">{activeColor.toUpperCase()}</span>
        </label>
        <div className="swatch-row">
          {ACTIVE_WORD_SWATCHES.map((sw) => (
            <button
              key={sw.hex}
              type="button"
              className={`swatch ${activeColor.toUpperCase() === sw.hex ? 'active' : ''}`}
              style={{ background: sw.hex }}
              title={sw.label}
              onClick={() => update({ active_word_color: sw.hex })}
            />
          ))}
          <input
            type="color"
            aria-label="Custom active word color"
            value={activeColor}
            onChange={(e) => update({ active_word_color: e.target.value })}
            className="color-input"
          />
        </div>
      </div>

      <div className="caption-preview-box">
        <div className="caption-preview-label">
          <Type size={14} /> Live karaoke preview
        </div>
        <div
          style={{
            fontFamily: `"${style.font_name || 'Arial Black'}", "Arial Black", sans-serif`,
            fontWeight: 900,
            fontSize: `${Math.max(16, Math.min(30, (style.font_size ?? 76) * 0.29))}px`,
            letterSpacing: '0.01em',
            WebkitTextStroke: `${Math.max(0.5, (style.outline ?? 6.5) * 0.18)}px #000`,
            textShadow: '0 2px 6px rgba(0,0,0,0.85)',
            display: 'flex',
            flexWrap: 'wrap',
            justifyContent: 'center',
            gap: 8,
          }}
        >
          {previewWords.map((w, idx) => (
            <span
              key={w}
              style={{
                color: idx === 1 ? activeColor : '#FFFFFF',
                transform: idx === 1 ? 'scaleY(1.06)' : 'none',
                display: 'inline-block',
              }}
            >
              {displayWord(w)}
            </span>
          ))}
        </div>
      </div>
    </div>
  );
}
