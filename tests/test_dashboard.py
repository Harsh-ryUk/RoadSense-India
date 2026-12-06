"""Offline workbench contracts. Synthetic fixtures are not model-accuracy evidence."""
import http.client
import json
import sys
import threading
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.serve_dashboard import MAX_UPLOAD, ROOT, Workbench, evidence, make_handler, percentile, select_demo_media


def test_default_demo_pair_never_mixes_with_custom_media(tmp_path):
    demo = tmp_path / "assets/demo"
    demo.mkdir(parents=True)
    source = demo / "jodhpur-input.mp4"
    recording = demo / "jodhpur-recorded.mp4"
    source.touch()
    assert select_demo_media(None, None, tmp_path) == (None, None)
    recording.touch()
    assert select_demo_media(None, None, tmp_path) == (source, recording)
    custom = tmp_path / "custom.mp4"
    assert select_demo_media(custom, None, tmp_path) == (custom, None)
    assert select_demo_media(None, custom, tmp_path) == (None, custom)


@pytest.fixture
def app(tmp_path):
    def idle(job_id):
        workbench.jobs[job_id]["public"]["state"] = "running"
    workbench = Workbench(storage=tmp_path / "session", worker=idle)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(workbench))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield workbench, server
    workbench.close()
    server.shutdown()
    server.server_close()
    thread.join(timeout=2)


def request(app, path, method="GET", body=None, headers=None):
    workbench, server = app
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)
    connection.request(method, path, body=body, headers=headers or {})
    response = connection.getresponse()
    status, metadata, payload = response.status, dict(response.getheaders()), response.read()
    connection.close()
    return status, metadata, payload


def auth(app):
    return {"X-RoadSense-Token": app[0].token, "Content-Type": "application/octet-stream"}


def test_evidence_is_read_from_preserved_reports():
    result = evidence()
    assert result["accuracy"]["images"] == 204
    assert result["accuracy"]["IoU"] == pytest.approx(.92257659674734)
    assert result["timing"]["optimized_fps"] == 11.05
    assert result["timing"]["optimized_p95"] == 132.349


@pytest.mark.parametrize("path,kind", [("/", "text/html"), ("/app.js", "text/javascript"), ("/style.css", "text/css"), ("/tokens.css", "text/css")])
def test_static_assets_and_security_headers(app, path, kind):
    status, headers, payload = request(app, path)
    assert status == 200 and payload
    assert headers["Content-Type"].startswith(kind)
    assert headers["Cache-Control"] == "no-store"
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]


def test_bootstrap_does_not_expose_local_paths(app):
    status, _, payload = request(app, "/api/bootstrap")
    data = json.loads(payload)
    assert status == 200
    assert data["token"] == app[0].token
    assert data["demo"]["source"] is False
    assert data["model"]["fine_tuned"] is False
    assert str(ROOT).encode() not in payload


@pytest.mark.parametrize("headers", [{}, {"X-RoadSense-Token": "wrong"}, {"Origin": "https://elsewhere.example"}, {"Sec-Fetch-Site": "cross-site"}])
def test_mutations_require_current_same_origin_token(app, headers):
    merged = auth(app)
    if not headers:
        merged.pop("X-RoadSense-Token")
    merged.update(headers)
    assert request(app, "/api/upload?frames=30", "POST", b"video", merged)[0] == 403
    assert not app[0].jobs


def test_reject_dns_rebinding_host(app):
    assert request(app, "/api/bootstrap", headers={"Host": "hostile.example"})[0] == 403


@pytest.mark.parametrize("path", ["/../../.env", "/jobs/unknown/input_0000.jpg", "/jobs/../configuration.yaml", "/media/other", "/api/jobs/unknown"])
def test_arbitrary_files_are_not_served(app, path):
    assert request(app, path)[0] == 404


def test_upload_limits_and_frame_allowlist(app):
    assert request(app, "/api/upload?frames=31", "POST", b"video", auth(app))[0] == 400
    assert request(app, "/api/upload", "POST", b"", auth(app))[0] == 400
    headers = auth(app) | {"Content-Length": str(MAX_UPLOAD + 1)}
    assert request(app, "/api/upload", "POST", b"", headers)[0] == 413
    assert not app[0].jobs


def test_upload_conflict_stop_and_private_file_boundary(app):
    status, _, payload = request(app, "/api/upload?frames=30", "POST", b"synthetic-video-fixture", auth(app))
    assert status == 202
    job_id = json.loads(payload)["id"]
    assert app[0].jobs[job_id]["input"].read_bytes() == b"synthetic-video-fixture"
    assert request(app, "/api/upload", "POST", b"other", auth(app))[0] == 409
    assert request(app, f"/jobs/{job_id}/input.mp4")[0] == 404
    assert request(app, f"/jobs/{job_id}/report.json")[0] == 404
    assert request(app, f"/api/cancel/{job_id}", "POST", headers=auth(app))[0] == 200
    assert app[0].jobs[job_id]["cancel"].is_set()


@pytest.mark.parametrize("span,expected", [("bytes=2-5", b"2345"), ("bytes=-3", b"789"), ("bytes=7-", b"789")])
def test_media_byte_ranges(app, tmp_path, span, expected):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"0123456789")
    app[0].recording = clip
    status, headers, payload = request(app, "/media/recording", headers={"Range": span})
    assert status == 206 and payload == expected
    assert headers["Accept-Ranges"] == "bytes"


@pytest.mark.parametrize("span", ["bytes=50-", "bytes=5-2", "bytes=0-1,3-4", "bytes=-0", "bytes=no"])
def test_invalid_ranges(app, tmp_path, span):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"0123456789")
    app[0].recording = clip
    assert request(app, "/media/recording", headers={"Range": span})[0] == 416


def test_snapshot_is_detached_and_completed_jobs_allow_next_run(tmp_path):
    workbench = Workbench(storage=tmp_path)
    job_id, job = workbench.reserve(30)
    snap = workbench.snapshot(job_id)
    snap["state"] = "changed"
    assert workbench.snapshot(job_id)["state"] == "uploading"
    workbench.fail(job_id, "fixture")
    next_id, _ = workbench.reserve(120)
    assert next_id != job_id
    workbench.close()
    assert job["cancel"].is_set()


def test_checkpoint_contract(tmp_path):
    with pytest.raises(ValueError, match="Checkpoint"):
        Workbench(storage=tmp_path / "jobs", checkpoint=tmp_path / "missing")
    best = tmp_path / "best"
    best.mkdir()
    for name in ("config.json", "model.safetensors", "preprocessor_config.json"):
        (best / name).write_text("synthetic fixture")
    workbench = Workbench(storage=tmp_path / "other", checkpoint=best)
    assert workbench.configuration()["segmentation"]["road_class_ids"] == [1]
    assert workbench.model_info()["fine_tuned"] is True


def test_percentile_interpolation():
    assert percentile([], .95) is None
    assert percentile([10, 30, 20], .95) == pytest.approx(29)


def test_worker_preserves_frame_pairing_and_exports_truthful_timing(tmp_path, monkeypatch):
    import cv2
    clip = tmp_path / "fixture.avi"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    assert writer.isOpened()
    for index in range(3):
        writer.write(np.full((48, 64, 3), index * 40, dtype=np.uint8))
    writer.release()
    closed = []

    class FixturePipeline:
        def __init__(self, *_args, **_kwargs):
            self.device = "cpu"

        def process_frame(self, frame):
            return frame.copy(), {"detections": 2, "tracks": 1, "anomalies": 0,
                                  "road_mask_coverage": .3, "road_status": "observed", "traffic_signal": "Unknown",
                                  "decision": {"action": "cruise", "reason": "synthetic test fixture"},
                                  "active_anomalies": [], "latency": {"detection_ms": 1, "total_ms": 2}}

        def close(self):
            closed.append(True)

    monkeypatch.setitem(sys.modules, "src.adas_pipeline_l4", SimpleNamespace(ADASPipelineL4=FixturePipeline))
    workbench = Workbench(storage=tmp_path / "jobs", device="cuda:0")
    job_id, job = workbench.reserve(30)
    job["input"] = clip
    workbench.run(job_id)
    snap = workbench.snapshot(job_id)
    assert snap["state"] == "complete" and snap["frames"] == 3
    assert snap["model"]["device"] == "cpu"
    report = json.loads((job["folder"] / "report.json").read_text())
    assert report["summary"]["accuracy"] is None
    assert report["summary"]["model"]["device"] == "cpu"
    assert report["summary"]["sampling_stride"] == 1
    assert report["summary"]["warmup_frames"] == 0
    assert report["summary"]["throughput_fps"] == pytest.approx(3000 / sum(r["wall_ms"] for r in report["frames"]))
    for index, row in enumerate(report["frames"]):
        assert row["index"] == row["source_frame"] == index
        assert np.array_equal(cv2.imread(str(job["folder"] / f"input_{index:04d}.jpg")), cv2.imread(str(job["folder"] / f"output_{index:04d}.jpg")))
    assert closed


def test_worker_decode_failure_is_recoverable(tmp_path):
    clip = tmp_path / "fixture.mp4"
    clip.write_bytes(b"not a video")
    workbench = Workbench(storage=tmp_path / "jobs")
    job_id, job = workbench.reserve(30)
    job["input"] = clip
    workbench.run(job_id)
    assert workbench.snapshot(job_id)["state"] == "failed"
    assert "decode" in workbench.snapshot(job_id)["error"]
    workbench.reserve(30)
