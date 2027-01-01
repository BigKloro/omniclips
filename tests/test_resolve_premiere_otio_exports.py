"""Tests for DaVinci Resolve (FCPXML 1.10), OpenTimelineIO, Premiere Pro XML, and SRT exports."""

from __future__ import annotations

import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import pysubs2
import yaml
from fastapi.testclient import TestClient

from post.project_exporters import (
    ProjectExporter,
    _file_uri,
    _frames_to_fcpxml_time,
    build_fcpxml,
    build_kdenlive_xml,
    build_otio_json,
    build_premiere_xml,
    build_timeline_srt,
)
from schemas import (
    AppConfig,
    ClipAudioStats,
    ClipSpec,
    ClipTracking,
    CompilationSegment,
    CompilationSpec,
    CropBox,
    EditSegment,
    FrameTracking,
    JobManifest,
    JobStatus,
    LayoutSegment,
    SplitScreenLayout,
    TrackingDocument,
)
from web.bridge import create_app


def _make_cfg(root: Path) -> AppConfig:
    repo_root = Path(__file__).resolve().parent.parent
    raw = yaml.safe_load((repo_root / "config.yaml").read_text(encoding="utf-8"))
    data_dir = root / "data"
    for sub in ("raw", "work", "exports"):
        (data_dir / sub).mkdir(parents=True, exist_ok=True)
    raw["paths"]["data_dir"] = str(data_dir)
    raw["paths"]["raw_dir"] = str(data_dir / "raw")
    raw["paths"]["work_dir"] = str(data_dir / "work")
    raw["paths"]["exports_dir"] = str(data_dir / "exports")
    raw["paths"]["vendor_dir"] = str(root / "vendor")
    raw["paths"]["ytdlp_archive"] = str(data_dir / "raw" / "archive.txt")
    raw["paths"]["ytdlp_cookies"] = str(root / "cookies.txt")
    raw["audio"]["vocab_overrides_path"] = str(root / "vocab_overrides.json")
    raw["scoreboard"]["csv_path"] = str(data_dir / "scoreboard.csv")
    cfg_path = root / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return AppConfig.model_validate(raw)


def _write_karaoke_ass(path: Path) -> Path:
    doc = pysubs2.SSAFile()
    doc.info["PlayResX"] = "1080"
    doc.info["PlayResY"] = "1920"
    doc.styles["HookTitle"] = pysubs2.SSAStyle(fontname="Arial Black", fontsize=60)
    doc.append(
        pysubs2.SSAEvent(
            layer=1,
            start=0,
            end=2000,
            style="HookTitle",
            text=r"{\fad(120,180)}INSANE CLUTCH",
        )
    )
    doc.append(
        pysubs2.SSAEvent(
            layer=0,
            start=200,
            end=700,
            style="Default",
            text=r"{\c&H00E6FF&}No {\c&HFFFFFF&}way bro!",
        )
    )
    doc.append(
        pysubs2.SSAEvent(
            layer=0,
            start=700,
            end=1200,
            style="Default",
            text=r"{\c&HFFFFFF&}No {\c&H00E6FF&}way bro!",
        )
    )
    doc.append(
        pysubs2.SSAEvent(
            layer=0,
            start=1500,
            end=2600,
            style="Default",
            text=r"We just\Nwon that!",
        )
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(path), encoding="utf-8")
    return path


def _sample_split_manifest(root: Path) -> tuple[JobManifest, TrackingDocument]:
    raw_dir = root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    source = raw_dir / "stream with spaces.mp4"
    vocals = raw_dir / "vocals stem.wav"
    accomp = raw_dir / "accomp stem.wav"
    for p in (source, vocals, accomp):
        p.write_bytes(b"placeholder")

    ass1 = _write_karaoke_ass(root / "data" / "work" / "nle_job" / "clip_001.ass")
    ass2 = _write_karaoke_ass(root / "data" / "work" / "nle_job" / "clip_002.ass")

    split_layout = SplitScreenLayout(
        facecam_crop=CropBox(x=0, y=0, width=400, height=360),
        gameplay_crop=CropBox(x=400, y=0, width=1080, height=1080),
        facecam_corner="top_left",
        facecam_ratio=0.35,
        gameplay_ratio=0.65,
    )
    clip1 = ClipSpec(
        clip_id="clip_001",
        title="Split Clutch",
        start_sec=10.0,
        end_sec=20.0,
        crop_mode="split_facecam_gameplay",
        edit_segments=[
            EditSegment(start_sec=10.0, end_sec=14.0),
            EditSegment(start_sec=16.0, end_sec=20.0),
        ],
        subtitles_path=ass1,
        audio_stats=ClipAudioStats(input_lufs=-16.0, applied_gain_db=2.0),
    )
    clip2 = ClipSpec(
        clip_id="clip_002",
        title="Vertical Chase",
        start_sec=30.0,
        end_sec=35.0,
        crop_mode="vertical_9_16",
        subtitles_path=ass2,
        audio_stats=ClipAudioStats(input_lufs=-14.0, applied_gain_db=-1.5),
    )
    manifest = JobManifest(
        job_id="nle_job",
        source_path=source,
        vocals_path=vocals,
        accompaniment_path=accomp,
        status=JobStatus.COMPLETED,
        clips=[clip1, clip2],
    )
    tracking = TrackingDocument(
        source_path=source,
        frame_width=1920,
        frame_height=1080,
        fps=30.0,
        output_width=1080,
        output_height=1920,
        clips=[
            ClipTracking(
                clip_id="clip_001",
                start_sec=10.0,
                end_sec=20.0,
                crop_mode="split_facecam_gameplay",
                has_corner_webcam=True,
                facecam_corner="top_left",
                layout_segments=[
                    LayoutSegment(
                        start_sec=10.0,
                        end_sec=20.0,
                        crop_mode="split_facecam_gameplay",
                        facecam_ratio=0.35,
                        split_layout=split_layout,
                    )
                ],
                frames=[
                    FrameTracking(
                        frame_index=0,
                        timestamp_sec=10.0,
                        crop_mode="split_facecam_gameplay",
                        primary_crop=split_layout.gameplay_crop,
                        split_layout=split_layout,
                    )
                ],
            ),
            ClipTracking(
                clip_id="clip_002",
                start_sec=30.0,
                end_sec=35.0,
                crop_mode="vertical_9_16",
                frames=[
                    FrameTracking(
                        frame_index=0,
                        timestamp_sec=30.0,
                        crop_mode="vertical_9_16",
                        primary_crop=CropBox(x=420, y=0, width=608, height=1080),
                    )
                ],
            ),
        ],
    )
    return manifest, tracking


class TestResolvePremiereOtioExports(unittest.TestCase):
    def test_helpers_and_srt_karaoke_collapsing(self) -> None:
        self.assertEqual(_frames_to_fcpxml_time(0, 30, 1), "0s")
        self.assertEqual(_frames_to_fcpxml_time(60, 30, 1), "2s")
        self.assertEqual(_frames_to_fcpxml_time(1, 30000, 1001), "1001/30000s")
        self.assertIn("%20", _file_uri(Path("data/raw/stream with spaces.mp4"), use_absolute_paths=False))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, tracking = _sample_split_manifest(root)
            srt_path = root / "out" / "nle_job_timeline.srt"
            built = build_timeline_srt(manifest, srt_path, fps=30.0, tracking=tracking)
            self.assertEqual(built, srt_path)
            text = srt_path.read_text(encoding="utf-8")
            self.assertNotIn("{\\", text)
            self.assertNotIn("INSANE CLUTCH", text)
            # Duplicate active-word karaoke lines should collapse into one cue per clip
            self.assertEqual(text.count("No way bro!"), 2)
            self.assertIn("We just\nwon that!", text)
            self.assertIn("00:00:00,200 --> 00:00:01,200", text)

    def test_fcpxml_otio_and_premiere_xml_parity_and_geometry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_cfg(root)
            manifest, tracking = _sample_split_manifest(root)
            tracking_path = cfg.paths.work_dir / manifest.job_id / "tracking.json"
            tracking_path.parent.mkdir(parents=True, exist_ok=True)
            tracking.save(tracking_path)
            manifest.tracking_data_path = tracking_path

            exports = ProjectExporter(cfg).export_all(manifest, tracking=tracking)
            for key in ("kdenlive", "shotcut", "fcpxml", "otio", "premiere_xml"):
                self.assertIn(key, exports)
                self.assertTrue(exports[key].is_file())
            tl_srt = exports["fcpxml"].parent / "nle_job_timeline.srt"
            self.assertTrue(tl_srt.is_file())

            # FCPXML 1.10 checks
            fcpxml_raw = exports["fcpxml"].read_text(encoding="utf-8")
            self.assertIn("<!DOCTYPE fcpxml>", fcpxml_raw)
            self.assertIn("%20", fcpxml_raw)
            fcp_root = ET.fromstring(fcpxml_raw)
            self.assertEqual(fcp_root.tag, "fcpxml")
            self.assertEqual(fcp_root.attrib["version"], "1.10")
            spine_clips = fcp_root.findall(".//spine/asset-clip")
            self.assertEqual(len(spine_clips), 3)  # 2 jump-cut spans + 1 vertical clip
            self.assertTrue(fcp_root.findall(".//asset-clip[@lane='1']"))
            self.assertTrue(fcp_root.findall(".//asset-clip[@lane='-1']"))
            self.assertTrue(fcp_root.findall(".//asset-clip[@lane='-2']"))
            self.assertTrue(fcp_root.findall(".//adjust-crop/trim-rect"))
            self.assertTrue(fcp_root.findall(".//adjust-volume"))
            self.assertEqual(len(fcp_root.findall(".//marker")), 2)
            self.assertTrue(fcp_root.findall(".//caption[@lane='2']"))
            # Ensure text-style-def IDs are unique
            ts_ids = [el.attrib["id"] for el in fcp_root.findall(".//text-style-def")]
            self.assertEqual(len(ts_ids), len(set(ts_ids)))

            # OpenTimelineIO checks + frame duration parity against Kdenlive
            otio = json.loads(exports["otio"].read_text(encoding="utf-8"))
            self.assertEqual(otio["OTIO_SCHEMA"], "Timeline.1")
            self.assertEqual(otio["tracks"]["OTIO_SCHEMA"], "Stack.1")
            track_names = [t["name"] for t in otio["tracks"]["children"]]
            self.assertEqual(
                track_names,
                ["V1 Gameplay", "V2 Facecam", "A1 Vocals", "A2 Accompaniment"],
            )
            v1_total_frames = sum(
                item["source_range"]["duration"]["value"]
                for item in otio["tracks"]["children"][0]["children"]
            )
            v2_total_frames = sum(
                item["source_range"]["duration"]["value"]
                for item in otio["tracks"]["children"][1]["children"]
            )
            a1_total_frames = sum(
                item["source_range"]["duration"]["value"]
                for item in otio["tracks"]["children"][2]["children"]
            )
            self.assertEqual(v1_total_frames, 390.0)  # (4s + 4s + 5s) * 30fps
            self.assertEqual(v2_total_frames, 390.0)
            self.assertEqual(a1_total_frames, 390.0)
            k_root = ET.fromstring(build_kdenlive_xml(manifest, tracking=tracking, fps=30.0))
            k_tractor = k_root.find(".//tractor")
            assert k_tractor is not None
            self.assertEqual(int(k_tractor.attrib["out"]) + 1, int(v1_total_frames))

            # Premiere Pro xmeml v4 checks + deduplicated <file id>
            prem_raw = exports["premiere_xml"].read_text(encoding="utf-8")
            self.assertIn("<!DOCTYPE xmeml>", prem_raw)
            p_root = ET.fromstring(prem_raw)
            self.assertEqual(p_root.tag, "xmeml")
            self.assertEqual(p_root.attrib["version"], "4")
            self.assertEqual(p_root.findtext(".//sequence/duration"), "390")
            file_defs = [el for el in p_root.findall(".//file") if el.find("pathurl") is not None]
            file_def_ids = [el.attrib["id"] for el in file_defs]
            self.assertEqual(len(file_def_ids), len(set(file_def_ids)))
            # Source video, vocals, and accompaniment -> exactly 3 unique <file> definitions
            self.assertEqual(len(file_def_ids), 3)
            self.assertEqual(len(p_root.findall(".//sequence/marker")), 2)

            # 29.97fps NTSC rational time check
            fcp_ntsc = ET.fromstring(build_fcpxml(manifest, tracking=tracking, fps=29.97))
            fmt = fcp_ntsc.find(".//resources/format")
            assert fmt is not None
            self.assertEqual(fmt.attrib["frameDuration"], "1001/30000s")
            prem_ntsc = ET.fromstring(build_premiere_xml(manifest, tracking=tracking, fps=29.97))
            self.assertEqual(prem_ntsc.findtext(".//sequence/rate/ntsc"), "TRUE")

    def test_empty_manifest_and_compilation_multi_source_exports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_a = root / "a.mp4"
            src_b = root / "b.mp4"
            src_a.write_bytes(b"a")
            src_b.write_bytes(b"b")

            empty_manifest = JobManifest(job_id="empty_job", source_path=src_a)
            empty_fcp = ET.fromstring(build_fcpxml(empty_manifest))
            self.assertIsNotNone(empty_fcp.find(".//spine/gap"))
            empty_otio = json.loads(build_otio_json(empty_manifest))
            self.assertEqual(empty_otio["OTIO_SCHEMA"], "Timeline.1")

            comp_manifest = JobManifest(
                job_id="comp_job",
                source_path=src_a,
                compilation=CompilationSpec(
                    compilation_id="comp_1",
                    mode="thematic_compilation",
                    title="GTA Theories",
                    segments=[
                        CompilationSegment(
                            segment_id="seg_1",
                            start_sec=0.0,
                            end_sec=5.0,
                            clip_source_path=src_a,
                            chapter_label="Intro Theory",
                        ),
                        CompilationSegment(
                            segment_id="seg_2",
                            start_sec=10.0,
                            end_sec=16.0,
                            clip_source_path=src_b,
                            chapter_label="Map Clue",
                        ),
                    ],
                ),
            )
            fcp_comp = ET.fromstring(build_fcpxml(comp_manifest))
            self.assertEqual(len(fcp_comp.findall(".//spine/asset-clip")), 2)
            self.assertGreaterEqual(len(fcp_comp.findall(".//resources/asset")), 2)
            otio_comp = json.loads(build_otio_json(comp_manifest))
            self.assertEqual(len(otio_comp["tracks"]["children"][0]["children"]), 2)
            prem_comp = ET.fromstring(build_premiere_xml(comp_manifest))
            self.assertEqual(len(prem_comp.findall(".//video/track/clipitem")), 2)

    def test_bridge_nle_export_and_media_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_cfg(root)
            manifest, tracking = _sample_split_manifest(root)
            job_dir = cfg.paths.work_dir / manifest.job_id
            job_dir.mkdir(parents=True, exist_ok=True)
            tr_path = job_dir / "tracking.json"
            tracking.save(tr_path)
            manifest.tracking_data_path = tr_path
            manifest.save(job_dir / "manifest.json")

            app = create_app(cfg, config_path=root / "config.yaml")
            client = TestClient(app)

            res = client.post(f"/api/jobs/{manifest.job_id}/exports/nle")
            self.assertEqual(res.status_code, 200, res.text)
            payload = res.json()
            for key in ("fcpxml", "otio", "premiere_xml", "kdenlive", "shotcut", "timeline_srt"):
                self.assertIn(key, payload["media_urls"])

            r_fcp = client.get(f"/api/jobs/{manifest.job_id}/media/fcpxml")
            self.assertEqual(r_fcp.status_code, 200)
            self.assertIn("<fcpxml", r_fcp.text)

            r_otio = client.get(f"/api/jobs/{manifest.job_id}/media/otio")
            self.assertEqual(r_otio.status_code, 200)
            self.assertEqual(r_otio.json()["OTIO_SCHEMA"], "Timeline.1")

            r_prem = client.get(f"/api/jobs/{manifest.job_id}/media/premiere_xml")
            self.assertEqual(r_prem.status_code, 200)
            self.assertIn("<xmeml", r_prem.text)

            r_srt = client.get(f"/api/jobs/{manifest.job_id}/media/timeline_srt")
            self.assertEqual(r_srt.status_code, 200)
            self.assertIn("-->", r_srt.text)


if __name__ == "__main__":
    unittest.main()
