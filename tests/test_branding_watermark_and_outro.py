"""Tests for optional PNG watermark overlay (cut before outro) & outro concatenation."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import yaml
from fastapi.testclient import TestClient
from pydantic import ValidationError

from assembly.captions import CaptionRenderer
from assembly.compilation_renderer import CompilationRenderer
from schemas import (
    AppConfig,
    BrandingConfig,
    ClipSpec,
    CompilationSegment,
    CompilationSpec,
    JobManifest,
    OutroConfig,
    TranscriptDocument,
    TranscriptSegment,
    WatermarkConfig,
    WordTimestamp,
)
from web.bridge import create_app


def _make_test_config(tmp_dir: Path) -> AppConfig:
    raw = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    raw["paths"]["data_dir"] = str(tmp_dir / "data")
    raw["paths"]["raw_dir"] = str(tmp_dir / "data" / "raw")
    raw["paths"]["work_dir"] = str(tmp_dir / "data" / "work")
    raw["paths"]["exports_dir"] = str(tmp_dir / "data" / "exports")
    raw["paths"]["vendor_dir"] = str(tmp_dir / "vendor")
    raw["paths"]["ytdlp_archive"] = str(tmp_dir / "data" / "raw" / "archive.txt")
    raw["paths"]["ytdlp_cookies"] = str(tmp_dir / "cookies.txt")
    raw["audio"]["vocab_overrides_path"] = str(tmp_dir / "vocab_overrides.json")
    raw["scoreboard"]["csv_path"] = str(tmp_dir / "data" / "scoreboard.csv")
    raw["assembly"]["branding"]["assets_dir"] = str(PROJECT_ROOT / "assets" / "branding")
    raw["assembly"]["branding"]["watermark"]["enabled"] = False
    raw["assembly"]["branding"]["watermark"]["scale"] = 1.0
    raw["assembly"]["branding"]["watermark"]["opacity"] = 1.0
    raw["assembly"]["branding"]["watermark"]["image_path"] = str(
        PROJECT_ROOT / "assets" / "branding" / "Watermark New Model MotionKlip.png"
    )
    raw["assembly"]["branding"]["outro"]["enabled"] = False
    raw["assembly"]["branding"]["outro"]["scale"] = 1.0
    raw["assembly"]["branding"]["outro"]["opacity"] = 1.0
    raw["assembly"]["branding"]["outro"]["video_path"] = str(
        PROJECT_ROOT / "assets" / "branding" / "GTAVI_OutroVideo.mov"
    )
    return AppConfig.model_validate(raw)


def _sample_transcript(media_path: Path) -> TranscriptDocument:
    words = [
        WordTimestamp(word="Look", start=0.2, end=0.5),
        WordTimestamp(word="at", start=0.55, end=0.8),
        WordTimestamp(word="that", start=0.85, end=1.2),
        WordTimestamp(word="clip!", start=1.25, end=1.7),
    ]
    seg = TranscriptSegment(
        segment_id=0,
        start=0.2,
        end=1.7,
        text="Look at that clip!",
        words=words,
    )
    return TranscriptDocument.from_segments(
        backend="whisper_stable",
        audio_path=media_path,
        segments=[seg],
        language="en",
    )


def _extract_fc(cmd: list[str]) -> str:
    idx = cmd.index("-filter_complex")
    return cmd[idx + 1]


class TestBrandingSchemasAndFiltergraphs(unittest.TestCase):
    def test_branding_assets_copied_and_schema_defaults_and_bounds(self) -> None:
        wm_asset = PROJECT_ROOT / "assets" / "branding" / "Watermark New Model MotionKlip.png"
        outro_asset = PROJECT_ROOT / "assets" / "branding" / "GTAVI_OutroVideo.mov"
        self.assertTrue(wm_asset.is_file(), f"Missing copied watermark asset: {wm_asset}")
        self.assertTrue(outro_asset.is_file(), f"Missing copied outro asset: {outro_asset}")

        schema_defaults = BrandingConfig()
        self.assertFalse(schema_defaults.watermark.enabled)
        self.assertFalse(schema_defaults.outro.enabled)

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_test_config(Path(tmp))
            brand = cfg.assembly.branding
            self.assertFalse(brand.watermark.enabled)
            self.assertEqual(brand.watermark.scale, 1.0)
            self.assertEqual(brand.watermark.opacity, 1.0)
            self.assertFalse(brand.outro.enabled)
            self.assertEqual(brand.outro.scale, 1.0)
            self.assertEqual(brand.outro.opacity, 1.0)

        with self.assertRaises(ValidationError):
            WatermarkConfig(scale=0.05)
        with self.assertRaises(ValidationError):
            WatermarkConfig(opacity=1.25)
        with self.assertRaises(ValidationError):
            OutroConfig(scale=2.5)
        with self.assertRaises(ValidationError):
            OutroConfig(opacity=-0.1)

        brand_custom = BrandingConfig(
            watermark=WatermarkConfig(enabled=True, scale=0.8, opacity=0.7, offset_x=12, offset_y=-20),
            outro=OutroConfig(enabled=True, scale=0.9, opacity=0.6),
        )
        self.assertTrue(brand_custom.watermark.enabled)
        self.assertTrue(brand_custom.outro.enabled)

    def test_caption_and_compilation_filtergraphs_cut_watermark_before_outro(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            vod = tmp_dir / "vod.mp4"
            vod.write_bytes(b"FAKE")
            ass = tmp_dir / "clip.ass"
            ass.write_text("[Script Info]\n", encoding="utf-8")
            clip = ClipSpec(
                clip_id="clip_001",
                start_sec=0.0,
                end_sec=4.0,
                title="Clip 1",
                crop_mode="fullscreen",
                subtitles_path=ass,
            )

            cmd_default = CaptionRenderer(cfg).build_render_command(
                vod, ass, tmp_dir / "out_def.mp4", clip, dry_run=True
            )
            fc_default = _extract_fc(cmd_default)
            self.assertNotIn("colorchannelmixer", fc_default)
            self.assertNotIn("Watermark New Model MotionKlip.png", " ".join(cmd_default))
            self.assertNotIn("GTAVI_OutroVideo.mov", " ".join(cmd_default))

            clip_branded = clip.model_copy(
                update={
                    "watermark": WatermarkConfig(
                        enabled=True,
                        image_path=PROJECT_ROOT / "assets" / "branding" / "Watermark New Model MotionKlip.png",
                        scale=0.75,
                        opacity=0.65,
                        offset_x=16,
                        offset_y=-24,
                    ),
                    "outro": OutroConfig(
                        enabled=True,
                        video_path=PROJECT_ROOT / "assets" / "branding" / "GTAVI_OutroVideo.mov",
                        scale=0.80,
                        opacity=0.50,
                    ),
                }
            )
            cmd_brand = CaptionRenderer(cfg).build_render_command(
                vod, ass, tmp_dir / "out_brand.mp4", clip_branded, dry_run=True
            )
            fc_brand = _extract_fc(cmd_brand)
            self.assertIn("colorchannelmixer=aa=0.6500", fc_brand)
            self.assertIn("overlay=x='(W-w)/2+16':y='(H-h)/2-24'", fc_brand)
            self.assertIn("[vmain_wm]", fc_brand)
            self.assertIn("colorchannelmixer=aa=0.5000", fc_brand)
            self.assertIn("[vmain_wm]setpts=PTS-STARTPTS", fc_brand)
            self.assertIn("[vmain_cat][amain_cat][voutro][aoutro]concat=n=2:v=1:a=1[vout_brand][aout_brand]", fc_brand)
            self.assertLess(fc_brand.index("[vmain_wm]"), fc_brand.index("concat=n=2:v=1:a=1"))

            cfg_comp = _make_test_config(tmp_dir)
            cfg_comp.assembly.branding.watermark.enabled = True
            cfg_comp.assembly.branding.watermark.scale = 0.85
            cfg_comp.assembly.branding.watermark.opacity = 0.70
            cfg_comp.assembly.branding.outro.enabled = True
            cfg_comp.assembly.branding.outro.scale = 0.90
            cfg_comp.assembly.branding.outro.opacity = 0.80

            comp = CompilationSpec(
                compilation_id="comp_brand",
                mode="supercut_keywords",
                title="Supercut",
                segments=[
                    CompilationSegment(segment_id="seg_01", start_sec=0.5, end_sec=3.0),
                ],
            )
            manifest = JobManifest(job_id="comp_job", source_path=vod, compilation=comp)
            comp_renderer = CompilationRenderer(cfg_comp)
            timeline = comp_renderer.build_timeline(manifest, comp, require_existing_stems=False)

            comp_cmd = comp_renderer._build_single_command_render(
                timeline,
                comp,
                ass,
                tmp_dir / "comp_out.mp4",
                dry_run=True,
            )
            comp_fc = _extract_fc(comp_cmd)
            self.assertIn("colorchannelmixer=aa=0.7000", comp_fc)
            self.assertIn("colorchannelmixer=aa=0.8000", comp_fc)
            self.assertIn("[vmain_wm]", comp_fc)
            self.assertIn("concat=n=2:v=1:a=1[vout_brand][aout_brand]", comp_fc)

            chunk_cmd = comp_renderer._build_concat_final_render(
                tmp_dir / "concat_list.txt",
                timeline,
                comp,
                ass,
                tmp_dir / "comp_chunked.mp4",
                dry_run=True,
            )
            chunk_fc = _extract_fc(chunk_cmd)
            self.assertIn("[vmain_wm]", chunk_fc)
            self.assertIn("concat=n=2:v=1:a=1[vout_brand][aout_brand]", chunk_fc)

    def test_real_ffmpeg_render_applies_watermark_and_cuts_cleanly_before_outro(self) -> None:
        ffmpeg_exe = shutil.which("ffmpeg")
        ffprobe_exe = shutil.which("ffprobe")
        if not ffmpeg_exe or not ffprobe_exe:
            self.skipTest("ffmpeg/ffprobe not installed on PATH")

        wm_path = PROJECT_ROOT / "assets" / "branding" / "Watermark New Model MotionKlip.png"
        outro_path = PROJECT_ROOT / "assets" / "branding" / "GTAVI_OutroVideo.mov"

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src_vid = tmp_dir / "input_solid.mp4"
            subprocess.run(
                [
                    ffmpeg_exe,
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=#083040:s=1080x1920:r=30:d=2.0",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:sample_rate=48000:duration=2.0",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-shortest",
                    str(src_vid),
                ],
                check=True,
                capture_output=True,
            )

            cfg = _make_test_config(tmp_dir)
            cfg.assembly.audio.loudnorm_mode = "off"
            transcript = _sample_transcript(src_vid)

            def _render_variant(name: str, *, wm_enabled: bool, wm_scale: float, wm_opacity: float) -> Path:
                clip = ClipSpec(
                    clip_id=name,
                    start_sec=0.0,
                    end_sec=2.0,
                    title=name,
                    crop_mode="fullscreen",
                    watermark=WatermarkConfig(
                        enabled=wm_enabled,
                        image_path=wm_path,
                        scale=wm_scale,
                        opacity=wm_opacity,
                    ),
                    outro=OutroConfig(
                        enabled=True,
                        video_path=outro_path,
                        scale=0.80,
                        opacity=0.85,
                    ),
                )
                ass_out = tmp_dir / f"{name}.ass"
                mp4_out = tmp_dir / f"{name}.mp4"
                renderer = CaptionRenderer(cfg)
                renderer.generate_clip_subtitles(clip, transcript, ass_out)
                return renderer.render_clip(
                    clip,
                    src_vid,
                    mp4_out,
                    source_fps=30.0,
                    source_width=1080,
                    use_single_pass=True,
                    has_audio=True,
                )

            no_wm_mp4 = _render_variant("no_wm_with_outro", wm_enabled=False, wm_scale=1.0, wm_opacity=1.0)
            with_wm_mp4 = _render_variant("wm_with_outro", wm_enabled=True, wm_scale=0.90, wm_opacity=0.85)

            probe = subprocess.run(
                [
                    ffprobe_exe,
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration:stream=codec_type,width,height",
                    "-of",
                    "json",
                    str(with_wm_mp4),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            pdata = json.loads(probe.stdout)
            vstreams = [s for s in pdata["streams"] if s["codec_type"] == "video"]
            astreams = [s for s in pdata["streams"] if s["codec_type"] == "audio"]
            self.assertEqual(vstreams[0]["width"], 1080)
            self.assertEqual(vstreams[0]["height"], 1920)
            self.assertEqual(len(astreams), 1)
            total_dur = float(pdata["format"]["duration"])
            self.assertGreaterEqual(total_dur, 5.7)
            self.assertLessEqual(total_dur, 6.4)

            def _read_frame(video_path: Path, timestamp: float) -> np.ndarray:
                png_out = video_path.with_name(f"{video_path.stem}_{timestamp:.1f}.png")
                subprocess.run(
                    [
                        ffmpeg_exe,
                        "-y",
                        "-ss",
                        f"{timestamp:.2f}",
                        "-i",
                        str(video_path),
                        "-frames:v",
                        "1",
                        str(png_out),
                    ],
                    check=True,
                    capture_output=True,
                )
                img = cv2.imread(str(png_out), cv2.IMREAD_COLOR)
                self.assertIsNotNone(img)
                return img

            main_no_wm = _read_frame(no_wm_mp4, 1.0)
            main_with_wm = _read_frame(with_wm_mp4, 1.0)
            main_diff = np.abs(main_with_wm.astype(np.float32) - main_no_wm.astype(np.float32))
            self.assertGreater(float(main_diff.max()), 50.0)

            outro_no_wm = _read_frame(no_wm_mp4, 4.2)
            outro_with_wm = _read_frame(with_wm_mp4, 4.2)
            outro_band_diff = np.abs(
                outro_with_wm[1350:1650].astype(np.float32) - outro_no_wm[1350:1650].astype(np.float32)
            )
            self.assertLess(float(outro_band_diff.mean()), 2.0)

            self.assertLess(float(outro_with_wm[:20, :20].mean()), 5.0)


class TestBrandingFastApiAndFrontendSync(unittest.TestCase):
    def test_branding_api_routes_overrides_and_frontend_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg = _make_test_config(tmp_dir)
            cfg.binaries.ffmpeg = str(tmp_dir / "missing_ffmpeg")
            cfg.paths.raw_dir.mkdir(parents=True, exist_ok=True)
            sample = cfg.paths.raw_dir / "demo.mp4"
            sample.write_bytes(b"DEMO")

            job_work = cfg.paths.work_dir / "brand_job"
            job_work.mkdir(parents=True, exist_ok=True)
            clip = ClipSpec(
                clip_id="clip_001",
                start_sec=0.0,
                end_sec=5.0,
                title="Test Clip",
                crop_mode="fullscreen",
            )
            comp = CompilationSpec(
                compilation_id="comp_brand",
                mode="supercut_keywords",
                title="Comp Brand",
                segments=[CompilationSegment(segment_id="seg_01", start_sec=0.5, end_sec=3.0)],
            )
            manifest = JobManifest(
                job_id="brand_job",
                source_path=sample,
                clips=[clip],
                compilation=comp,
            )
            manifest.save(job_work / "manifest.json")

            client = TestClient(create_app(cfg))

            r_assets = client.get("/api/branding/assets")
            self.assertEqual(r_assets.status_code, 200)
            assets_json = r_assets.json()
            wm_names = {w["name"] for w in assets_json["watermarks"]}
            outro_names = {o["name"] for o in assets_json["outros"]}
            self.assertIn("Watermark New Model MotionKlip.png", wm_names)
            self.assertIn("GTAVI_OutroVideo.mov", outro_names)

            r_file = client.get("/api/branding/file/Watermark%20New%20Model%20MotionKlip.png")
            self.assertEqual(r_file.status_code, 200)
            self.assertEqual(r_file.headers.get("content-type"), "image/png")

            r_bad = client.get("/api/branding/file/..%2F..%2Fconfig.yaml")
            self.assertIn(r_bad.status_code, (400, 403, 404))

            r_run = client.post(
                "/api/jobs/run",
                json={
                    "local_source": "demo.mp4",
                    "job_id": "brand_dry_run",
                    "watermark": {"enabled": True, "scale": 0.65, "opacity": 0.75},
                    "outro": {"enabled": True, "scale": 0.9, "opacity": 0.8},
                    "dry_run": True,
                },
            )
            self.assertEqual(r_run.status_code, 200, r_run.text)
            task_id = r_run.json()["task_id"]
            deadline = time.monotonic() + 5.0
            task_data = None
            while time.monotonic() < deadline:
                t_resp = client.get(f"/api/tasks/{task_id}")
                task_data = t_resp.json()
                if task_data["status"] in ("completed", "failed"):
                    break
                time.sleep(0.03)
            self.assertEqual(task_data["status"], "completed", task_data)
            applied = task_data["result"]["applied_overrides"]
            self.assertTrue(applied["watermark"]["enabled"])
            self.assertEqual(applied["watermark"]["scale"], 0.65)
            self.assertEqual(applied["watermark"]["opacity"], 0.75)
            self.assertTrue(applied["outro"]["enabled"])
            self.assertEqual(applied["outro"]["scale"], 0.9)
            self.assertEqual(applied["outro"]["opacity"], 0.8)

            r_patch = client.patch(
                "/api/jobs/brand_job/clips/clip_001",
                json={
                    "watermark": {"enabled": True, "scale": 0.55, "opacity": 0.5, "offset_x": 10},
                    "outro": {"enabled": True, "scale": 0.85, "opacity": 0.9},
                },
            )
            self.assertEqual(r_patch.status_code, 200)
            patched = r_patch.json()
            self.assertTrue(patched["watermark"]["enabled"])
            self.assertEqual(patched["watermark"]["scale"], 0.55)
            self.assertEqual(patched["watermark"]["offset_x"], 10)
            self.assertTrue(patched["outro"]["enabled"])
            self.assertEqual(patched["outro"]["opacity"], 0.9)

            r_rr_clip = client.post(
                "/api/jobs/brand_job/clips/clip_001/rerender",
                json={"watermark": {"scale": 0.8, "opacity": 0.7}},
            )
            self.assertEqual(r_rr_clip.status_code, 200)
            self.assertEqual(r_rr_clip.json()["clip"]["watermark"]["scale"], 0.8)
            self.assertEqual(r_rr_clip.json()["clip"]["watermark"]["opacity"], 0.7)

            r_rr_comp = client.post(
                "/api/jobs/brand_job/compilation/rerender",
                json={
                    "watermark": {"enabled": True, "scale": 0.7, "opacity": 0.65},
                    "outro": {"enabled": True, "scale": 0.95, "opacity": 0.75},
                },
            )
            self.assertEqual(r_rr_comp.status_code, 200)
            comp_res = r_rr_comp.json()["compilation"]
            self.assertTrue(comp_res["watermark"]["enabled"])
            self.assertEqual(comp_res["watermark"]["scale"], 0.7)
            self.assertEqual(comp_res["outro"]["opacity"], 0.75)

            r_root = client.get("/")
            self.assertEqual(r_root.status_code, 200)
            match = re.search(r'src="(/assets/[^"]+\.js)"', r_root.text)
            self.assertIsNotNone(match)
            js_text = client.get(match.group(1)).text
            for token in (
                "/api/branding/assets",
                "/compilation/rerender",
                "Watermark and outro branding",
                "Watermark PNG overlay",
                "Append outro video",
                "Preview watermark",
                "Preview outro",
            ):
                self.assertIn(token, js_text)


if __name__ == "__main__":
    unittest.main()
