import React, { useId } from 'react';

export const CROP_MODES = [
  {
    value: 'split_facecam_gameplay',
    label: 'Split Facecam',
    desc: 'Webcam on top, gameplay below. Best for streams with a facecam overlay.',
  },
  {
    value: 'facecam_punchin',
    label: 'Facecam Punch-In',
    desc: 'Zooms in on the speaker. Best for talking, reactions, and podcasts.',
  },
  {
    value: 'blurred_bg',
    label: 'Blurred BG',
    desc: 'Whole 16:9 frame in the middle over a blurred copy. Nothing gets cropped.',
  },
  {
    value: 'vertical_9_16',
    label: '9:16 Vertical',
    desc: 'Smart crop that follows the subject. Best for single-subject gameplay or IRL.',
  },
  {
    value: 'fullscreen',
    label: 'Fullscreen',
    desc: 'Original frame with black bars. Most faithful, least immersive.',
  },
];

function Person({ cx, cy, s = 1, fill = '#f2c6a0', shirt = '#c93012' }) {
  return (
    <g>
      <path
        d={`M${cx - 15 * s},${cy + 26 * s} Q${cx - 14 * s},${cy + 9 * s} ${cx},${cy + 9 * s} Q${cx + 14 * s},${cy + 9 * s} ${cx + 15 * s},${cy + 26 * s} Z`}
        fill={shirt}
      />
      <circle cx={cx} cy={cy} r={7 * s} fill={fill} />
      <path d={`M${cx - 7 * s},${cy - 1 * s} Q${cx},${cy - 11 * s} ${cx + 7 * s},${cy - 1 * s} Z`} fill="#20242c" />
    </g>
  );
}

function Game({ x, y, w, h }) {
  return (
    <g>
      <rect x={x} y={y} width={w} height={h} fill="#182738" />
      <circle cx={x + w * 0.78} cy={y + h * 0.28} r={Math.min(w, h) * 0.1} fill="#f59e0b" opacity="0.9" />
      <polygon
        points={`${x},${y + h} ${x + w * 0.28},${y + h * 0.45} ${x + w * 0.5},${y + h * 0.75} ${x + w * 0.7},${y + h * 0.5} ${x + w},${y + h}`}
        fill="#275645"
      />
      <rect x={x} y={y + h * 0.86} width={w} height={h * 0.14} fill="#1d4034" />
      <g stroke="#fff" strokeWidth="1" opacity="0.8">
        <line x1={x + w / 2 - 4} y1={y + h / 2} x2={x + w / 2 + 4} y2={y + h / 2} />
        <line x1={x + w / 2} y1={y + h / 2 - 4} x2={x + w / 2} y2={y + h / 2 + 4} />
      </g>
    </g>
  );
}

function Hook() {
  return (
    <g>
      <rect x="12" y="14" width="66" height="12" rx="3" fill="rgba(13,15,18,0.86)" stroke="#f59e0b" strokeWidth="1" />
      <rect x="22" y="18.5" width="46" height="3" rx="1.5" fill="#fff" />
    </g>
  );
}

function Caption({ y }) {
  return (
    <g>
      <rect x="17" y={y} width="20" height="5" rx="2" fill="#fff" />
      <rect x="39" y={y} width="16" height="5" rx="2" fill="#FFE600" />
      <rect x="57" y={y} width="16" height="5" rx="2" fill="#fff" />
    </g>
  );
}

export function FramingPreview({ mode, className = 'framing-svg' }) {
  const uid = useId().replace(/:/g, '');
  const clip = `fc-${uid}`;
  const blur = `fb-${uid}`;

  let body;
  let captionY = 120;
  switch (mode) {
    case 'split_facecam_gameplay':
      captionY = 53;
      body = (
        <>
          <rect x="0" y="0" width="90" height="58" fill="#232933" />
          <Person cx={45} cy={28} s={1} />
          <Game x={0} y={58} w={90} h={102} />
          <line x1="0" y1="58" x2="90" y2="58" stroke="#38bdf8" strokeWidth="1" strokeDasharray="3 2" />
        </>
      );
      break;
    case 'facecam_punchin':
      body = (
        <>
          <rect x="0" y="0" width="90" height="160" fill="#232933" />
          <Person cx={45} cy={70} s={2.6} />
        </>
      );
      break;
    case 'blurred_bg':
      body = (
        <>
          <g filter={`url(#${blur})`} opacity="0.75">
            <Game x={-60} y={0} w={210} h={160} />
          </g>
          <rect x="0" y="0" width="90" height="160" fill="rgba(0,0,0,0.35)" />
          <Game x={0} y={55} w={90} h={50.6} />
        </>
      );
      break;
    case 'vertical_9_16':
      body = (
        <>
          <Game x={-70} y={0} w={230} h={160} />
          <Person cx={45} cy={88} s={1.4} shirt="#c93012" />
          <g stroke="#34d399" strokeWidth="1.2" fill="none">
            <path d="M24,70 v-6 h6 M66,70 v-6 h-6 M24,128 v6 h6 M66,128 v6 h-6" />
          </g>
        </>
      );
      break;
    default:
      body = (
        <>
          <rect x="0" y="0" width="90" height="160" fill="#0d0f12" />
          <Game x={0} y={55} w={90} h={50.6} />
        </>
      );
  }

  return (
    <svg className={className} viewBox="0 0 90 160" role="img" aria-label={`${mode} framing example`}>
      <defs>
        <clipPath id={clip}>
          <rect width="90" height="160" rx="6" />
        </clipPath>
        <filter id={blur}>
          <feGaussianBlur stdDeviation="3.5" />
        </filter>
      </defs>
      <g clipPath={`url(#${clip})`}>
        {body}
        <Hook />
        <Caption y={captionY} />
      </g>
    </svg>
  );
}

export default function FramingPicker({ value, onChange, showDetail = true }) {
  const active = CROP_MODES.find((m) => m.value === value) || CROP_MODES[0];
  return (
    <div className="stack-sm">
      <div className="framing-grid" role="radiogroup" aria-label="Vertical framing">
        {CROP_MODES.map((m) => (
          <button
            key={m.value}
            type="button"
            role="radio"
            aria-checked={value === m.value}
            className={`framing-card ${value === m.value ? 'active' : ''}`}
            onClick={() => onChange(m.value)}
          >
            <FramingPreview mode={m.value} />
            {m.label}
          </button>
        ))}
      </div>
      {showDetail && (
        <p className="small muted" style={{ margin: 0 }}>
          <strong className="strong">{active.label}:</strong> {active.desc}
        </p>
      )}
    </div>
  );
}
