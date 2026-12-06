"""Loopback-only RoadSense workbench: recorded playback and bounded inference jobs."""
import argparse
import copy
import hashlib
import json
import math
import mimetypes
import secrets
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ASSETS = ROOT / "tools/dashboard"
MAX_UPLOAD = 128 * 1024 * 1024
MAX_STORAGE = 1024 * 1024 * 1024


def select_demo_media(source, recording, root=ROOT):
    """Connect the bundled pair only when neither user path was specified."""
    if source is None and recording is None:
        default_source = Path(root) / "assets/demo/jodhpur-input.mp4"
        default_recording = Path(root) / "assets/demo/jodhpur-recorded.mp4"
        if default_source.is_file() and default_recording.is_file():
            return default_source, default_recording
    return source, recording


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _digest(stream)


def _digest(stream):
    hasher = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        hasher.update(chunk)
    return hasher.hexdigest()


def percentile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return None
    point = (len(ordered) - 1) * fraction
    low = int(point)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (point - low)


def evidence(root=ROOT):
    accuracy = json.loads((root / "benchmarks/idd_lite_finetuned_20261004/official_val_result.json").read_text())
    baseline = json.loads((root / "benchmarks/colab_t4_video_20261001/baseline/configured.json").read_text())
    optimized = json.loads((root / "benchmarks/colab_t4_video_20261001/optimized/configured.json").read_text())
    return {"accuracy": {"images": accuracy["images"], **accuracy["binary_road"]},
            "timing": {"baseline_fps": baseline["throughput_fps"], "optimized_fps": optimized["throughput_fps"],
                       "baseline_p95": baseline["latency_ms"]["wall_ms"]["p95"],
                       "optimized_p95": optimized["latency_ms"]["wall_ms"]["p95"]},
            "scope": "Published IDD Lite pixel accuracy and a separate historical T4 video benchmark; not current-run metrics."}


class Workbench:
    def __init__(self, root=ROOT, storage=None, checkpoint=None, source=None, recording=None, device="cpu", worker=None):
        self.root = Path(root).resolve()
        self.storage = Path(storage or self.root / "runs/dashboard").resolve()
        self.storage.mkdir(parents=True, exist_ok=True)
        self.checkpoint = Path(checkpoint).resolve() if checkpoint else None
        if self.checkpoint and not all((self.checkpoint / name).is_file() for name in ("config.json", "model.safetensors", "preprocessor_config.json")):
            raise ValueError("Checkpoint must contain config.json, model.safetensors and preprocessor_config.json")
        self.source = Path(source).resolve() if source else None
        self.recording = Path(recording).resolve() if recording else None
        for path in (self.source, self.recording):
            if path and not path.is_file():
                raise ValueError("The selected demo media does not exist")
        self.device = device
        self.token = secrets.token_urlsafe(32)
        self.jobs = {}
        self.lock = threading.RLock()
        self.worker = worker or self.run
        self.thread = None

    def configuration(self):
        config = {"system": {"name": "RoadSense-India", "device": self.device, "profile_synchronize": True},
                  "detection": {"model_path": str(self.root / "yolov8n.pt") if (self.root / "yolov8n.pt").exists() else "yolov8n.pt",
                                "confidence_threshold": 0.35, "iou_threshold": 0.45, "input_size": [640, 640]},
                  "zero_shot": {"enabled": False},
                  "segmentation": {"model_name": str(self.checkpoint) if self.checkpoint else "nvidia/segformer-b0-finetuned-ade-512-512",
                                   "input_size": [512, 512], "road_class_ids": [1] if self.checkpoint else [6],
                                   "frame_roi": [0.0, 0.0, 1.0, 1.0]},
                  "tracking": {"max_age": 30, "min_hits": 3, "iou_threshold": 0.3}}
        return config

    def model_info(self):
        return {"name": "IDD Lite fine-tuned SegFormer-B0" if self.checkpoint else "ADE20K pretrained SegFormer-B0",
                "fine_tuned": bool(self.checkpoint), "device": self.device,
                "input": "512 × 512 RGB; full-frame segmentation", "owl_enabled": False}

    def snapshot(self, job_id):
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                raise KeyError("Unknown job")
            return copy.deepcopy(job["public"])

    def reserve(self, limit):
        if limit not in (30, 120, 300):
            raise ValueError("Choose 30, 120 or 300 frames")
        with self.lock:
            if any(j["public"]["state"] in ("uploading", "loading", "running", "stopping") for j in self.jobs.values()):
                raise RuntimeError("A run is already active. Stop it or wait for completion.")
            if len(self.jobs) >= 10 or sum(p.stat().st_size for p in self.storage.rglob("*") if p.is_file()) >= MAX_STORAGE:
                raise RuntimeError("Session storage limit reached. Restart with a fresh --storage directory.")
            job_id = uuid.uuid4().hex
            folder = self.storage / job_id
            folder.mkdir()
            job = {"folder": folder, "cancel": threading.Event(), "limit": limit,
                   "public": {"id": job_id, "state": "uploading", "frames": 0, "limit": limit,
                              "current": None, "history": [], "model": self.model_info(),
                              "updated_at": time.time(), "error": None, "summary": None}}
            self.jobs[job_id] = job
            return job_id, job

    def start(self, job_id, path):
        with self.lock:
            self.jobs[job_id]["input"] = Path(path)
            self.jobs[job_id]["public"].update(state="loading", updated_at=time.time())
            self.thread = threading.Thread(target=self.worker, args=(job_id,), daemon=True)
            self.thread.start()

    def fail(self, job_id, message):
        with self.lock:
            self.jobs[job_id]["public"].update(state="failed", error=message, updated_at=time.time())

    def cancel(self, job_id):
        with self.lock:
            job = self.jobs[job_id]
            job["cancel"].set()
            if job["public"]["state"] in ("loading", "running"):
                job["public"].update(state="stopping", updated_at=time.time())

    def close(self):
        with self.lock:
            for job in self.jobs.values():
                job["cancel"].set()

    def run(self, job_id):
        job = self.jobs[job_id]
        capture = pipeline = None
        try:
            import cv2
            import torch
            import yaml
            from src.adas_pipeline_l4 import ADASPipelineL4

            torch.set_num_threads(2)
            cv2.setNumThreads(1)
            capture = cv2.VideoCapture(str(job["input"]))
            if not capture.isOpened():
                raise ValueError("Cannot decode this video. Try an MP4 with H.264 video.")
            width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if width <= 0 or height <= 0 or width > 1920 or height > 1920 or width * height > 1920 * 1080:
                raise ValueError("Video dimensions must be at most 1920×1080 (landscape or portrait).")
            config_path = job["folder"] / "configuration.yaml"
            config_path.write_text(yaml.safe_dump(self.configuration()))
            init = time.perf_counter()
            pipeline = ADASPipelineL4(str(config_path), device=self.device)
            initialization = (time.perf_counter() - init) * 1000
            actual_model = self.model_info()
            actual_model["device"] = getattr(pipeline, "device", self.device)
            source_fps = capture.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(source_fps) or source_fps <= 0:
                source_fps = None
            with self.lock:
                job["public"].update(state="running", model=actual_model, initialization_ms=initialization,
                                     source_fps=source_fps, resolution=[width, height], updated_at=time.time())
            rows = []
            while len(rows) < job["limit"] and not job["cancel"].is_set():
                started = time.perf_counter()
                ok, frame = capture.read()
                if not ok:
                    break
                if frame.shape[:2] != (height, width):
                    raise ValueError("Video frame dimensions changed during decoding")
                rendered, metrics = pipeline.process_frame(frame)
                index = len(rows)
                for name, image in (("input", frame), ("output", rendered)):
                    scale = min(1.0, 960 / max(image.shape[:2]))
                    preview = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale)))) if scale < 1 else image
                    if not cv2.imwrite(str(job["folder"] / f"{name}_{index:04d}.jpg"), preview, [cv2.IMWRITE_JPEG_QUALITY, 80]):
                        raise RuntimeError("Cannot save preview image")
                wall_ms = (time.perf_counter() - started) * 1000
                row = {"index": index, "source_frame": index, "source_seconds": index / source_fps if source_fps else None,
                       "detections": metrics["detections"], "tracks": metrics["tracks"], "anomalies": metrics["anomalies"],
                       "road_coverage": metrics["road_mask_coverage"], "road_status": metrics["road_status"],
                       "signal": metrics["traffic_signal"], "decision": metrics["decision"],
                       "active_anomalies": metrics["active_anomalies"], "stages": metrics["latency"],
                       "wall_ms": wall_ms, "preview": {name: f"/jobs/{job_id}/{name}_{index:04d}.jpg" for name in ("input", "output")}}
                rows.append(row)
                with self.lock:
                    job["public"].update(frames=len(rows), current=row, processed_wall_ms=sum(r["wall_ms"] for r in rows),
                                         history=[r["wall_ms"] for r in rows[-60:]], updated_at=time.time())
            if not rows and not job["cancel"].is_set():
                raise ValueError("The video contains no decodable frames")
            elapsed = sum(row["wall_ms"] for row in rows)
            summary = {"frames": len(rows), "throughput_fps": len(rows) * 1000 / elapsed if elapsed else None,
                       "p95_wall_ms": percentile([row["wall_ms"] for row in rows], .95),
                       "warmup_frames": 0, "initialization_ms": initialization,
                       "timing_scope": "Decode + synchronized pipeline + JPEG resize/write. Excludes model loading, browser/network, polling and report export. Includes first-frame warmup; not the historical T4 protocol.",
                       "input_sha256": digest(job["input"]), "config_sha256": digest(config_path),
                       "checkpoint_sha256": digest(self.checkpoint / "model.safetensors") if self.checkpoint else None,
                       "model": actual_model, "accuracy": None, "sampling_stride": 1,
                       "stopped_early": job["cancel"].is_set(), "frame_limit": job["limit"]}
            report = {"schema_version": 1, "summary": summary, "frames": rows}
            (job["folder"] / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
            with self.lock:
                job["public"].update(state="cancelled" if job["cancel"].is_set() else "complete", summary=summary, updated_at=time.time())
        except Exception as exc:
            (job["folder"] / "error.txt").write_text(f"{type(exc).__name__}: {exc}")
            message = str(exc) if isinstance(exc, ValueError) else "Processing failed. Check this run’s error.txt; install requirements or verify model access, then retry."
            self.fail(job_id, message)
        finally:
            if capture is not None:
                capture.release()
            if pipeline is not None:
                pipeline.close()


def make_handler(workbench):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def trusted(self, mutation=False):
            authority = f"127.0.0.1:{self.server.server_port}"
            if self.headers.get("Host") != authority:
                self.send_error(403, "Use the displayed loopback IP URL")
                return False
            if mutation and (self.headers.get("X-RoadSense-Token") != workbench.token or
                             self.headers.get("Origin", f"http://{authority}") != f"http://{authority}" or
                             self.headers.get("Sec-Fetch-Site") == "cross-site"):
                self.send_error(403, "Same-origin session token required")
                return False
            return True

        def respond(self, payload, status=200):
            content = json.dumps(payload, allow_nan=False).encode()
            self.headers_for(status, "application/json", len(content))
            self.wfile.write(content)

        def headers_for(self, status, kind, size, extra=None):
            self.send_response(status)
            for name, value in {"Content-Type": kind, "Content-Length": str(size), "Cache-Control": "no-store",
                                "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer",
                                "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' blob:; media-src 'self' blob:; connect-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'", **(extra or {})}.items():
                self.send_header(name, value)
            self.end_headers()

        def file(self, path):
            if not path or not path.is_file():
                self.send_error(404)
                return
            size = path.stat().st_size
            start, end, status = 0, size - 1, 200
            range_header = self.headers.get("Range")
            if range_header:
                try:
                    unit, span = range_header.split("=", 1)
                    left, right = span.split("-", 1)
                    if unit != "bytes" or "," in span or size == 0:
                        raise ValueError()
                    start, end = (int(left), min(int(right), size - 1) if right else size - 1) if left else (max(0, size - int(right)), size - 1)
                    if start < 0 or start >= size or end < start or (not left and int(right) <= 0):
                        raise ValueError()
                    status = 206
                except ValueError:
                    self.headers_for(416, "text/plain", 0, {"Content-Range": f"bytes */{size}"})
                    return
            extra = {"Accept-Ranges": "bytes"}
            if status == 206:
                extra["Content-Range"] = f"bytes {start}-{end}/{size}"
            self.headers_for(status, mimetypes.guess_type(path.name)[0] or "application/octet-stream", max(0, end - start + 1), extra)
            with path.open("rb") as stream:
                stream.seek(start)
                remaining = end - start + 1
                while remaining > 0:
                    chunk = stream.read(min(256 * 1024, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

        def do_GET(self):
            if not self.trusted():
                return
            route = urlsplit(self.path).path
            assets = {"/": ASSETS / "index.html", "/app.js": ASSETS / "app.js", "/style.css": ASSETS / "style.css", "/tokens.css": workbench.root / "tokens.css"}
            if route in assets:
                self.file(assets[route])
            elif route == "/api/bootstrap":
                self.respond({"token": workbench.token, "evidence": evidence(workbench.root), "model": workbench.model_info(),
                              "demo": {"source": bool(workbench.source), "recording": bool(workbench.recording),
                                       "note": "Recorded output; playback is not live inference and has no attached per-frame telemetry. The current-run model may differ."},
                              "limits": {"upload_mb": MAX_UPLOAD // (1024 * 1024), "frames": [30, 120, 300]}})
            elif route in ("/media/source", "/media/recording"):
                self.file(workbench.source if route.endswith("source") else workbench.recording)
            elif route.startswith("/api/jobs/"):
                try:
                    self.respond(workbench.snapshot(route.removeprefix("/api/jobs/")))
                except KeyError:
                    self.send_error(404)
            elif route.startswith("/jobs/"):
                parts = route.split("/")
                if len(parts) != 4 or parts[2] not in workbench.jobs:
                    self.send_error(404)
                    return
                job = workbench.jobs[parts[2]]
                name = parts[3]
                public = workbench.snapshot(parts[2])
                if name == "report.json" and public["summary"] is not None:
                    self.file(job["folder"] / name)
                elif any(name == f"{kind}_{index:04d}.jpg" for kind in ("input", "output") for index in range(public["frames"])):
                    self.file(job["folder"] / name)
                else:
                    self.send_error(404)
            else:
                self.send_error(404)

        def do_POST(self):
            if not self.trusted(mutation=True):
                return
            route = urlsplit(self.path)
            if route.path.startswith("/api/cancel/"):
                try:
                    workbench.cancel(route.path.removeprefix("/api/cancel/"))
                    self.respond({"ok": True})
                except KeyError:
                    self.send_error(404)
                return
            if route.path not in ("/api/run-demo", "/api/upload"):
                self.send_error(404)
                return
            job_id = None
            try:
                limit = int(parse_qs(route.query).get("frames", ["30"])[0])
                length = int(self.headers.get("Content-Length", "0"))
                if self.headers.get("Transfer-Encoding") or length < 0 or length > MAX_UPLOAD:
                    self.respond({"error": "Upload exceeds 128 MB or uses unsupported transfer encoding"}, 413)
                    return
                if route.path == "/api/upload" and (length == 0 or self.headers.get("Content-Type") != "application/octet-stream"):
                    raise ValueError("Select a non-empty video file")
                if route.path == "/api/run-demo" and (not workbench.source or length):
                    raise ValueError("Start server with --source to process a local demo")
                job_id, job = workbench.reserve(limit)
                source = workbench.source
                if route.path == "/api/upload":
                    source = job["folder"] / "input.mp4"
                    self.connection.settimeout(30)
                    remaining = length
                    with source.open("xb") as stream:
                        while remaining:
                            chunk = self.rfile.read(min(256 * 1024, remaining))
                            if not chunk:
                                raise ValueError("Upload ended early. Select the video and retry.")
                            stream.write(chunk)
                            remaining -= len(chunk)
                workbench.start(job_id, source)
                self.respond({"id": job_id}, 202)
            except (ValueError, RuntimeError, OSError) as exc:
                if job_id:
                    workbench.fail(job_id, "Upload failed; retry with a complete video.")
                self.respond({"error": str(exc)}, 409 if isinstance(exc, RuntimeError) else 400)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8877)
    parser.add_argument("--storage", type=Path)
    parser.add_argument("--source", type=Path, help="Local demo video; never downloaded by the server")
    parser.add_argument("--recording", type=Path, help="Previously annotated demo video (no live telemetry)")
    parser.add_argument("--checkpoint", type=Path, help="Optional fine-tuned SegFormer best directory")
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("Choose a port between 1024 and 65535")
    args.source, args.recording = select_demo_media(args.source, args.recording)
    workbench = Workbench(storage=args.storage, checkpoint=args.checkpoint, source=args.source, recording=args.recording, device=args.device)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(workbench))
    print(f"RoadSense workbench: http://127.0.0.1:{args.port}/", flush=True)
    print("Local-only presentation app. Uploads stay in runs/dashboard; not a public hosting service.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        workbench.close()
        server.server_close()


if __name__ == "__main__":
    main()
