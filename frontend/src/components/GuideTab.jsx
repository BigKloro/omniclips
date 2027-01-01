import React, { useEffect } from 'react';
import { Lightbulb } from 'lucide-react';
import { CROP_MODES, FramingPreview } from './FramingPicker';
import { CURATION_MODES } from './HomeWorkspace';
import { PIPELINE_STAGES } from './ProgressBar';

const TOC = [
  ['quickstart', 'Quick start'],
  ['modes', 'Curation modes'],
  ['source', 'Source and Quick probe'],
  ['framing', 'Framing and clip settings'],
  ['captions', 'Captions'],
  ['advanced', 'Advanced options and OBS'],
  ['progress', 'Progress and quality grades'],
  ['studio', 'Clip Studio'],
  ['discovery', 'Discovery'],
  ['scoreboard', 'Scoreboard'],
  ['telemetry', 'Telemetry'],
  ['exports', 'Exports and settings'],
  ['connect', 'Connecting the backend'],
];

const MODE_DETAILS = {
  highlights: {
    when: 'Long streams or VODs where you want several short, punchy clips.',
    how: 'Set the clip count and shortest or longest duration in Clip settings.',
  },
  one_part_story: {
    when: 'One self-contained moment (a boss fight, story, or rant) spanning 15 to 120 seconds.',
    how: 'Enter a start and end time (such as 01:12:00 to 01:15:30), or leave both blank and describe the moment. Choose whether to keep everything, cut silences locally, or run an AI narrative edit.',
  },
  supercut_keywords: {
    when: 'Catchphrases, running jokes, and "every time they say..." reels. Runs locally with zero AI cost.',
    how: 'Type words or phrases and press Enter. Optionally select a saved lexicon or save yours for reuse. Choose hit ordering, a #1/#2 counter, and profanity bleeps.',
  },
  thematic_compilation: {
    when: 'A themed compilation reel pulled from several creators or videos.',
    how: 'Describe the theme, then provide multiple URLs, auto-discover videos from a topic search, or use a single video. Only matching chapters are downloaded.',
  },
};

function Section({ id, title, intro, children, goTo, onGoTo }) {
  return (
    <section id={id} className="guide-section stack-md">
      <div className="section-header">
        <div>
          <h2 className="section-heading">{title}</h2>
          {intro && <p className="section-desc">{intro}</p>}
        </div>
        {goTo && (
          <button type="button" className="btn btn-sm" onClick={() => onGoTo(goTo)}>
            Open
          </button>
        )}
      </div>
      {children}
    </section>
  );
}

function Steps({ items }) {
  return (
    <ol className="guide-steps">
      {items.map((s) => (
        <li key={s}>{s}</li>
      ))}
    </ol>
  );
}

function Tip({ children }) {
  return (
    <div className="guide-tip">
      <Lightbulb size={16} />
      <span>{children}</span>
    </div>
  );
}

function Terms({ items }) {
  return (
    <div className="guide-terms">
      {items.map(([name, text]) => (
        <div key={name} className="guide-term">
          <strong>{name}</strong>
          {text}
        </div>
      ))}
    </div>
  );
}

export default function GuideTab({ anchor, onGoTo }) {
  useEffect(() => {
    const el = anchor && document.getElementById(anchor);
    if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
    else window.scrollTo({ top: 0 });
  }, [anchor]);

  return (
    <div className="guide-layout">
      <nav className="guide-toc" aria-label="Guide contents">
        {TOC.map(([id, label]) => (
          <a
            key={id}
            href={`#${id}`}
            onClick={(e) => {
              e.preventDefault();
              document.getElementById(id)?.scrollIntoView({ behavior: 'smooth', block: 'start' });
            }}
          >
            {label}
          </a>
        ))}
      </nav>

      <div className="surface-sheet">
        <Section id="quickstart" title="Quick start" goTo="home" onGoTo={onGoTo}>
          <Steps
            items={[
              'Confirm the backend status dot in the top bar is green. If it is offline, follow Connecting the backend below.',
              'On Create, choose a curation mode. Auto Highlights is the fastest way to start.',
              'Paste a YouTube or Twitch URL (or choose a local file) and run Quick probe to preview replay peaks.',
              'Pick your clip count and vertical framing, then click Launch pipeline.',
              'Track live stage progress in the header or side rail. When finished, open any clip in Clip Studio to refine captions and safe zones.',
            ]}
          />
          <Tip>You can switch tabs while a pipeline runs. Progress stays visible in the top bar, and OS notifications alert you on completion.</Tip>
        </Section>

        <Section
          id="modes"
          title="Curation modes"
          intro="Choose how the pipeline selects and structures footage."
        >
          <div className="line-list">
            {CURATION_MODES.map((m) => {
              const d = MODE_DETAILS[m.id];
              return (
                <div key={m.id} id={m.id} className="line-row guide-section" style={{ padding: '16px 0' }}>
                  <h3 className="subheading">{m.label}</h3>
                  <p className="prose-copy">
                    <strong className="strong">Best for:</strong> {d.when}
                  </p>
                  <p className="prose-copy">
                    <strong className="strong">How it works:</strong> {d.how}
                  </p>
                </div>
              );
            })}
          </div>
        </Section>

        <Section
          id="source"
          title="Source and Quick probe"
          intro="Point OmniClips at a remote stream, VOD, or local video file."
        >
          <Steps
            items={[
              'Video link: paste a YouTube or Twitch VOD or livestream URL.',
              'Local file: choose a video already inside data/raw/, or enter a path directly.',
              'Quick probe reads title, duration, estimated size, and replay heatmap peaks without downloading the full video.',
            ]}
          />
          <Terms
            items={[
              ['Heatmap curve', 'Shows how often viewers replayed each part of the video. High peaks indicate strong clip moments.'],
              ['Green peak bands', 'Sections selected for two-pass downloading to avoid pulling unused hours of video.'],
              ['Already archived', 'Indicates this video was processed before. Enable Force re-download under Advanced options to redo it.'],
              ['No heatmap data', 'The pipeline automatically falls back to audio energy detection when YouTube has no replay graph.'],
            ]}
          />
        </Section>

        <Section
          id="framing"
          title="Framing and clip settings"
          intro="Control duration bounds, 9:16 crop geometry, and the opening hook banner."
        >
          <Terms
            items={[
              ['Number of clips', 'Maximum clip count for a run. You may receive fewer if the source has fewer strong moments.'],
              ['Shortest and Longest', 'Target length window for each cut in seconds.'],
              ['Opening hook', 'Top banner displayed during the first 3 seconds. Leave blank to auto-extract from the transcript.'],
              ['Creator credit', 'Your @handle, included in the social caption pack copied for uploads.'],
            ]}
          />
          <h3 className="subheading">Vertical framing layouts</h3>
          <p className="prose-copy">How a 16:9 frame maps onto a 9:16 mobile canvas. Yellow marks the active spoken caption word and amber marks the hook banner.</p>
          <div className="guide-terms">
            {CROP_MODES.map((m) => (
              <div key={m.value} className="guide-term row" style={{ alignItems: 'flex-start', gap: 12 }}>
                <FramingPreview mode={m.value} className="framing-svg" />
                <div>
                  <strong>{m.label}</strong>
                  {m.desc}
                </div>
              </div>
            ))}
          </div>
          <Tip>Split Facecam fits most gaming streams with a webcam overlay. Blurred BG preserves the full 16:9 frame without cropping anything out.</Tip>
        </Section>

        <Section id="captions" title="Captions" intro="Open Caption style on Create or the Style tab in Clip Studio.">
          <Terms
            items={[
              ['Font family', 'Pick any installed system font or point fonts_dir to a custom TTF/OTF folder and click sync.'],
              ['Size and outline', 'Larger text and stronger black outlines remain readable over fast gameplay.'],
              ['Uppercase captions', 'Converts karaoke captions to all caps for high-impact short-form edits.'],
              ['Highlight color', 'Color applied dynamically to the currently spoken word.'],
              ['Caption position', 'Available in Clip Studio: auto, on the split seam, lower third, or center.'],
            ]}
          />
          <Tip>The live preview monitor updates instantly. Apply changes to new jobs or re-render an existing clip in Clip Studio.</Tip>
        </Section>

        <Section id="advanced" title="Advanced options and OBS" intro="Collapsed by default. Adjust only when you need custom download, AI, or capture behavior.">
          <Terms
            items={[
              ['Download strategy', 'Auto downloads only peak sections when possible. Download full video is simplest but uses more bandwidth.'],
              ['Transcription engine', 'Whisper (stable-ts) is the default; whisper.cpp offers lower memory overhead.'],
              ['AI model', 'Select a Gemini preset or enter any Ollama or OpenAI-compatible model ID.'],
              ['Separate vocals', 'Uses Demucs to isolate speech from game audio for cleaner transcription.'],
              ['Denoise audio', 'Runs DeepFilterNet to clean background noise from voice tracks.'],
              ['Detect speakers', 'Enables pyannote diarization to separate speakers.'],
              ['AI upscale and 60 fps', 'Applies Real-ESRGAN upscaling and RIFE frame interpolation. Significantly slower.'],
              ['Build compilation reel', 'Stitches generated clips into one Editly reel.'],
              ['Only publish-ready clips', 'Drops clips that fall below Tier A quality thresholds.'],
              ['OBS auto-clipping', 'Connects to OBS WebSocket (port 4455) so every replay-buffer save triggers a clip automatically.'],
            ]}
          />
        </Section>

        <Section id="progress" title="Progress and quality grades" intro="Each launched job progresses through five stages.">
          <ol className="guide-steps">
            {PIPELINE_STAGES.map((s) => (
              <li key={s.id}>{s.label}</li>
            ))}
          </ol>
          <p className="prose-copy">
            When the run completes, a summary modal opens with an immediate 9:16 preview and a direct link into Clip Studio. If an error occurs, the same dialog exposes the failure reason and full logs.
          </p>
          <Terms
            items={[
              ['Tier A, B, and C', 'Publish readiness grade. Tier A passes 1080x1920 geometry, loudness, duration, and banned-phrase checks.'],
              ['Hook score', 'Measures the strength and pacing of the opening seconds.'],
              ['LUFS', 'Integrated loudness. Around -14 LUFS is ideal for TikTok, Reels, and Shorts.'],
              ['Copy caption', 'Copies a ready-to-paste social caption pack combining hook text and creator credit.'],
            ]}
          />
        </Section>

        <Section id="studio" title="Clip Studio" goTo="studio" onGoTo={onGoTo} intro="Refine individual cuts with a live 9:16 broadcast monitor.">
          <Steps
            items={[
              'Select any clip or the compilation reel from the horizontal strip at the top.',
              'Toggle TikTok, Reels, or Shorts safe zones to verify faces and captions stay clear of platform UI hazards.',
              'Switch preview sources between Rendered, Enhanced, Raw, Voice, and Game audio stems.',
              'Adjust title, hook banner, framing, watermark, outro, and caption style under Style, then click Re-render clip.',
              'Use Trim to nudge in/out points by 0.25s, snap to word boundaries, or cut dead air.',
              'Use Captions to click transcript words to seek, edit raw .ass files, or translate subtitles into other languages.',
            ]}
          />
          <Tip>Save metadata updates manifest.json only. Click Re-render clip to burn visual or timing edits into the MP4.</Tip>
        </Section>

        <Section id="discovery" title="Discovery" goTo="discovery" onGoTo={onGoTo} intro="Find trending uploads and active streams without API keys.">
          <Steps
            items={[
              'Switch between Trending videos (ranked by views per hour) and Live now (ranked by concurrent viewers).',
              'Enter a game, topic, or channel URL, choose a look-back window, and run Scan YouTube.',
              'Click Load in Create on any result to populate the launcher with its URL and creator handle.',
            ]}
          />
        </Section>

        <Section id="scoreboard" title="Scoreboard" goTo="scoreboard" onGoTo={onGoTo} intro="Track posted clip metrics and adapt highlight scoring automatically with Creator Taste.">
          <Steps
            items={[
              'Finished clips are added to the ledger automatically.',
              'After posting, click Log metrics to enter platform, URL, 24h and 72h views, watch %, and likes.',
              'Review the grouped breakdown by framing, quality tier, and hook presence.',
              'Once enough samples accumulate from Scoreboard metrics and Clip Studio edits, Creator Taste adjusts highlight weights within a bounded cap (toggle, recompute, or reset anytime).',
            ]}
          />
        </Section>

        <Section id="telemetry" title="Telemetry" goTo="telemetry" onGoTo={onGoTo} intro="Inspect ingest efficiency, facecam tracking, and re-run individual stages.">
          <Terms
            items={[
              ['Download efficiency', 'Total bytes downloaded compared against the full VOD estimate.'],
              ['Webcam calibration', 'Detected facecam corner, face presence percentage, and border clarity score.'],
              ['Re-run a stage', 'Execute a single pipeline stage again without restarting from Stage 1.'],
            ]}
          />
        </Section>

        <Section id="exports" title="Exports and settings" goTo="exports" onGoTo={onGoTo}>
          <Terms
            items={[
              ['Editor projects', 'Export DaVinci Resolve (.fcpxml), OpenTimelineIO (.otio), Premiere Pro (.xml), Kdenlive (.kdenlive), and Shotcut (.mlt) timelines plus .ass/.srt captions.'],
              ['OmniClips Packs', 'Bundle caption styles (.ass template), transcription dictionaries, supercut lexicons, and publish rules into portable .ocpack.zip/.json files with merge or replace apply modes.'],
              ['AI model configuration', 'Set provider, primary model, fallback chain, and custom base URL.'],
              ['System health', 'Check availability of FFmpeg, yt-dlp, Python environments, and local models.'],
              ['Transcription dictionary', 'Persist spelling overrides for proper nouns and gaming slang.'],
            ]}
          />
        </Section>

        <Section id="connect" title="Connecting the backend">
          <Steps
            items={[
              'Local workflow: run uvicorn web.bridge:app --port 8000 and open the studio in your browser.',
              'Hosted workflow: start a tunnel (such as cloudflared tunnel --url http://127.0.0.1:8000), click the connection button in the top bar, paste the HTTPS URL, and save.',
              'A green dot confirms an active API connection; a red dot means the backend is unreachable.',
            ]}
          />
        </Section>
      </div>
    </div>
  );
}
