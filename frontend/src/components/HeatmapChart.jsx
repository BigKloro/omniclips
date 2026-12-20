import React from 'react';
import { formatSec } from '../api/client';

export default function HeatmapChart({
  points = [],
  durationSec = 0,
  windows = [],
  title = 'Most replayed',
}) {
  if (!points || points.length === 0) {
    return (
      <div className="empty-state small">
        No replay heatmap data for this video. The pipeline will find highlights from audio energy instead.
      </div>
    );
  }

  const maxT = Math.max(
    durationSec || 0,
    points[points.length - 1]?.end_time || 1,
  );
  const w = 800;
  const h = 110;

  const polyPoints = points
    .map((pt) => {
      const midX = (((pt.start_time + pt.end_time) * 0.5) / maxT) * w;
      const y = h - 10 - Math.max(0, Math.min(1, pt.value)) * (h - 22);
      return `${midX.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');

  const areaPoints = `0,${h - 10} ${polyPoints} ${w},${h - 10}`;

  return (
    <div className="stack-xs">
      <div className="row-between small muted">
        <span className="strong" style={{ color: 'var(--text)' }}>{title}</span>
        <span>
          {windows.length} peak{windows.length === 1 ? '' : 's'} · {formatSec(maxT)}
        </span>
      </div>
      <div className="heatmap-canvas">
        <svg viewBox={`0 0 ${w} ${h}`} style={{ width: '100%', height: 98, display: 'block' }}>
          <defs>
            <linearGradient id="hmGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#ef5335" stopOpacity="0.48" />
              <stop offset="100%" stopColor="#ef5335" stopOpacity="0.04" />
            </linearGradient>
          </defs>

          {windows.map((win, idx) => {
            const sx = (win.start_sec / maxT) * w;
            const sw = Math.max(4, ((win.end_sec - win.start_sec) / maxT) * w);
            return (
              <rect
                key={`${win.start_sec}-${idx}`}
                x={sx}
                y={0}
                width={sw}
                height={h - 10}
                fill="rgba(52, 211, 153, 0.18)"
                stroke="rgba(52, 211, 153, 0.6)"
                strokeWidth="1"
              />
            );
          })}

          <polygon points={areaPoints} fill="url(#hmGrad)" />
          <polyline
            fill="none"
            stroke="#f97352"
            strokeWidth="2.2"
            strokeLinejoin="round"
            points={polyPoints}
          />
          <line x1="0" y1={h - 10} x2={w} y2={h - 10} stroke="rgba(255,255,255,0.14)" strokeWidth="1" />
        </svg>
      </div>
    </div>
  );
}
