'use strict';
const $ = id => document.getElementById(id);
const state = {boot: null, mode: 'recorded', job: null, jobData: null, timer: null, rows: [], index: 0, replayTimer: null};
const stages = [['detection_ms', 'YOLOv8 detection'], ['segmentation_ms', 'SegFormer segmentation'], ['tracking_ms', 'Kalman + IoU tracking'], ['anomaly_ms', 'Surface / motion candidates'], ['decision_ms', 'Simulation rules'], ['signal_ms', 'Signal-colour heuristic'], ['visualization_ms', 'Rendering']];
for (const [key, label] of stages) {
  const row = document.createElement('div'); row.className = 'stage';
  const name = document.createElement('span'); name.textContent = label;
  const value = document.createElement('span'); value.id = `stage-${key}`; value.textContent = '—';
  row.append(name, value); $('stage-list').append(row);
}
const number = value => Number.isFinite(value) ? value.toFixed(2) : '—';
const percent = value => Number.isFinite(value) ? `${(value * 100).toFixed(2)}%` : '—';
const clock = value => Number.isFinite(value) ? `${String(Math.floor(value / 60)).padStart(2, '0')}:${String(Math.floor(value % 60)).padStart(2, '0')}` : '—';
function notice(text, error = false) { $('notice').textContent = text; $('notice').dataset.state = error ? 'error' : 'default'; }
function pause() {
  $('source-video').pause(); $('output-video').pause();
  clearInterval(state.replayTimer); state.replayTimer = null;
  $('play-replay').textContent = state.rows.length && state.mode === 'process' ? 'Replay run' : 'Play demo';
}
function resetStats() {
  $('live-fps').replaceChildren(document.createTextNode('—'), unit('FPS'));
  $('live-latency').replaceChildren(document.createTextNode('—'), unit('ms'));
  for (const id of ['live-counts', 'live-road', 'frame-id', 'decision-action']) $(id).textContent = '—';
  for (const [key] of stages) $(`stage-${key}`).textContent = '—';
  $('latency-line').setAttribute('d', ''); $('decision-reason').textContent = 'A rule output is not a safety clearance.';
}
function unit(text) { const node = document.createElement('small'); node.textContent = text; return node; }
function busy(active) {
  for (const id of ['run-upload', 'run-demo', 'video-file', 'frame-limit']) $(id).disabled = active || !state.boot;
  $('run-demo').disabled = active || !state.boot?.demo.source;
  $('stop-run').disabled = !active;
  $('run-upload').dataset.state = active ? 'loading' : 'default';
}
function mode(value) {
  pause(); state.mode = value;
  $('recorded-mode').setAttribute('aria-pressed', String(value === 'recorded'));
  $('process-mode').setAttribute('aria-pressed', String(value === 'process'));
  $('processing-controls').hidden = value !== 'process';
  $('source-video').hidden = $('output-video').hidden = value !== 'recorded';
  $('input-frame').hidden = $('output-frame').hidden = value !== 'process' || !state.jobData?.current;
  $('source-empty').hidden = value === 'recorded' ? Boolean(state.boot?.demo.source) : Boolean(state.jobData?.current);
  $('output-empty').hidden = value === 'recorded' ? Boolean(state.boot?.demo.recording) : Boolean(state.jobData?.current);
  $('replay-controls').hidden = value === 'process' && !state.rows.length;
  $('run-progress').hidden = value !== 'process';
  $('output-tag').textContent = value === 'recorded' ? 'Recorded' : 'Actual inference';
  $('mode-description').textContent = value === 'recorded' ? 'Previously processed footage · no live inference' : 'Actual local inference · bounded preview run';
  $('download-report').hidden = value !== 'process' || !state.jobData?.summary;
  if (value === 'recorded') {
    $('source-tag').textContent = 'Input';
    $('source-empty').querySelector('span').textContent = 'No demo source connected';
    $('source-empty').querySelector('p').textContent = 'Choose a video in Run pipeline, or launch with a local demo clip.';
    updateVideoTimeline();
    resetStats(); $('play-replay').disabled = !state.boot?.demo.recording;
    $('restart-replay').disabled = !state.boot?.demo.recording;
    $('replay-seek').disabled = !state.boot?.demo.recording;
    $('telemetry-scope').textContent = 'Recorded preview; no per-frame telemetry is attached. The current-run model may differ.';
    notice(state.boot?.demo.note || 'Connect a local clip or upload your own video.');
  } else if (state.jobData) {
    render(state.jobData);
    if (state.rows.length) {
      state.index = state.rows.length - 1;
      $('play-replay').disabled = $('restart-replay').disabled = $('replay-seek').disabled = false;
      $('play-replay').textContent = 'Replay run';
      $('replay-seek').value = 1000;
      $('replay-clock').textContent = `Frame ${state.rows.length} / ${state.rows.length}`;
    }
  }
  else {
    $('source-empty').querySelector('span').textContent = 'Awaiting input frame';
    $('source-empty').querySelector('p').textContent = 'Choose your road video or select Process demo to begin.';
    resetStats(); $('telemetry-scope').textContent = 'Statistics appear after the first processed frame. Accuracy needs ground-truth masks.';
    notice('Choose a clip or process the local demo. Model loading can take a minute on CPU.');
  }
}
async function api(path, options = {}) {
  const response = await fetch(path, {...options, headers: {...options.headers, 'X-RoadSense-Token': state.boot?.token || ''}});
  const data = await response.json().catch(() => ({error: `Request failed (${response.status})`}));
  if (!response.ok) throw new Error(data.error || `Request failed (${response.status})`);
  return data;
}
function plot(values) {
  if (!values?.length) { $('latency-line').setAttribute('d', ''); return; }
  const max = Math.max(...values, 1);
  const path = values.map((v, i) => `${i ? 'L' : 'M'}${4 + i * 292 / Math.max(1, values.length - 1)},${68 - v / max * 60}`).join(' ');
  $('latency-line').setAttribute('d', path);
  $('latency-chart').setAttribute('aria-label', `Last ${values.length} frame wall times. Maximum ${number(max)} milliseconds.`);
}
function frame(row, data, saved = false) {
  if (!row) return;
  $('source-empty').hidden = $('output-empty').hidden = true;
  $('input-frame').hidden = $('output-frame').hidden = false;
  for (const kind of ['input', 'output']) if ($(kind + '-frame').getAttribute('src') !== row.preview[kind]) $(kind + '-frame').src = row.preview[kind];
  const fps = data.summary?.throughput_fps ?? (data.processed_wall_ms ? data.frames * 1000 / data.processed_wall_ms : null);
  $('live-fps').replaceChildren(document.createTextNode(number(fps)), unit('FPS'));
  $('live-latency').replaceChildren(document.createTextNode(number(row.wall_ms)), unit('ms'));
  $('live-counts').textContent = `${row.detections} / ${row.tracks}`;
  $('live-road').textContent = row.road_status === 'observed' ? percent(row.road_coverage) : 'Unknown';
  $('frame-id').textContent = `Frame ${row.index + 1}`;
  $('source-tag').textContent = `${clock(row.source_seconds)} · source frame ${row.source_frame}`;
  $('decision-action').textContent = row.decision.action.replaceAll('_', ' ');
  $('decision-reason').textContent = row.decision.reason;
  for (const [key] of stages) $(`stage-${key}`).textContent = `${number(row.stages[key])} ms`;
  plot(saved ? state.rows.slice(Math.max(0, row.index - 59), row.index + 1).map(r => r.wall_ms) : data.history);
  $('telemetry-scope').textContent = saved ? 'Saved run telemetry. Playback speed is independent of inference throughput.' : 'Current run: decode + synchronized pipeline + JPEG preview save. Includes warmup; excludes model loading and browser delivery.';
}
function render(data) {
  const running = ['uploading', 'loading', 'running', 'stopping'].includes(data.state);
  $('connection').textContent = running ? `${data.state === 'running' ? 'Processing' : data.state} · ${data.model.device}` : `${data.state} · ${data.model.device}`;
  if (state.mode !== 'process') return;
  $('progress-text').textContent = `${data.frames} / ${data.limit} frames · ${data.state}`;
  $('last-update').textContent = `Updated ${new Date(data.updated_at * 1000).toLocaleTimeString()}`;
  $('progress-bar').max = data.limit;
  if (data.state === 'loading') $('progress-bar').removeAttribute('value'); else $('progress-bar').value = data.frames;
  busy(running);
  if (data.current) frame(data.current, data);
  if (data.error) { notice(data.error, true); $('run-upload').dataset.state = 'error'; }
  else if (data.summary) {
    notice(`${data.state === 'cancelled' ? 'Stopped' : 'Completed'}: ${data.frames} frames · ${number(data.summary.throughput_fps)} FPS · p95 ${number(data.summary.p95_wall_ms)} ms. This is a new preview run, not the historical T4 benchmark.`);
    $('run-upload').dataset.state = 'success';
    $('download-report').href = `/jobs/${data.id}/report.json`; $('download-report').hidden = false;
  } else notice(data.state === 'loading' ? 'Loading detection and segmentation models. First use may download pretrained weights; subsequent runs use the model cache.' : data.state === 'stopping' ? 'Stopping after the current frame finishes…' : 'Processing consecutive source frames. CPU processing may be slower than video playback.');
}
async function poll() {
  if (!state.job) return;
  try {
    const data = await api(`/api/jobs/${state.job}`); state.jobData = data; render(data);
    if (['complete', 'cancelled', 'failed'].includes(data.state)) {
      clearTimeout(state.timer);
      if (data.summary && data.frames) {
        const report = await api(`/jobs/${data.id}/report.json`); state.rows = report.frames; state.index = state.rows.length - 1;
        if (state.mode === 'process') {
          $('replay-seek').value = 1000;
          $('replay-clock').textContent = `Frame ${state.index + 1} / ${state.rows.length}`;
        }
        if (state.mode === 'process') { $('replay-controls').hidden = false; $('play-replay').disabled = $('restart-replay').disabled = $('replay-seek').disabled = false; $('play-replay').textContent = 'Replay run'; }
      }
      return;
    }
    state.timer = setTimeout(poll, document.hidden ? 2000 : 500);
  } catch (error) {
    notice(`Status connection lost: ${error.message}. Retrying in two seconds.`, true);
    state.timer = setTimeout(poll, 2000);
  }
}
async function start(upload) {
  const file = $('video-file').files[0];
  if (upload && (!file || file.size === 0 || file.size > 128 * 1024 * 1024)) {
    $('video-file').setAttribute('aria-invalid', 'true'); $('video-file').setAttribute('aria-describedby', 'file-help');
    $('file-help').textContent = 'Select a non-empty video no larger than 128 MB.'; $('video-file').focus(); return;
  }
  $('video-file').removeAttribute('aria-invalid');
  pause(); clearTimeout(state.timer); state.job = null; state.jobData = null;
  state.rows = []; state.index = 0; resetStats(); busy(true);
  $('source-tag').textContent = 'Input';
  $('replay-controls').hidden = true; $('input-frame').hidden = $('output-frame').hidden = true;
  $('source-empty').hidden = $('output-empty').hidden = false; $('download-report').hidden = true;
  notice(upload ? 'Uploading to this local server…' : 'Starting the local demo run…');
  try {
    const result = await api(`${upload ? '/api/upload' : '/api/run-demo'}?frames=${$('frame-limit').value}`, {method: 'POST', headers: upload ? {'Content-Type': 'application/octet-stream'} : {}, body: upload ? file : undefined});
    state.job = result.id; state.jobData = null; clearTimeout(state.timer); await poll();
  } catch (error) { busy(false); $('run-upload').dataset.state = 'error'; notice(error.message, true); }
}
$('recorded-mode').onclick = () => mode('recorded');
$('process-mode').onclick = () => mode('process');
$('run-upload').onclick = () => start(true);
$('run-demo').onclick = () => start(false);
$('video-file').onchange = () => { $('video-file').removeAttribute('aria-invalid'); $('file-help').textContent = 'MP4 recommended · up to 128 MB · max 1920×1080'; };
$('stop-run').onclick = async () => { try { await api(`/api/cancel/${state.job}`, {method: 'POST'}); notice('Stop requested. The current frame will finish first.'); } catch (error) { notice(error.message, true); } };
function savedFrame() {
  const row = state.rows[state.index]; if (!row) return;
  frame(row, state.jobData, true); $('replay-seek').value = Math.round(state.index / Math.max(1, state.rows.length - 1) * 1000);
  $('replay-clock').textContent = `Frame ${state.index + 1} / ${state.rows.length}`;
}
$('play-replay').onclick = async () => {
  if (state.mode === 'process') {
    if (state.replayTimer) { pause(); return; }
    if (state.index >= state.rows.length - 1) state.index = 0;
    $('play-replay').textContent = 'Pause'; $('output-tag').textContent = 'Saved run replay';
    savedFrame(); state.replayTimer = setInterval(() => { if (state.index >= state.rows.length - 1) { pause(); return; } state.index++; savedFrame(); }, 200);
    return;
  }
  const output = $('output-video'), input = $('source-video');
  if (!output.paused) { pause(); return; }
  try { await output.play(); if (state.boot.demo.source) { input.currentTime = output.currentTime; await input.play(); } $('play-replay').textContent = 'Pause'; }
  catch { pause(); notice('Video playback could not start. Try an H.264-encoded recording or use Run pipeline.', true); }
};
$('restart-replay').onclick = () => { pause(); if (state.mode === 'process') { state.index = 0; savedFrame(); } else { $('source-video').currentTime = $('output-video').currentTime = 0; } };
$('replay-seek').oninput = () => {
  if (state.mode === 'process') { state.index = Math.round(Number($('replay-seek').value) / 1000 * Math.max(0, state.rows.length - 1)); savedFrame(); }
  else { const time = Number($('replay-seek').value) / 1000 * $('output-video').duration; if (Number.isFinite(time)) { $('output-video').currentTime = time; if (state.boot.demo.source) $('source-video').currentTime = time; } }
};
function updateVideoTimeline() {
  if (state.mode !== 'recorded') return;
  const output = $('output-video'); if (Number.isFinite(output.duration)) $('replay-seek').value = Math.round(output.currentTime / output.duration * 1000);
  $('replay-clock').textContent = `${clock(output.currentTime)} / ${clock(output.duration)}`;
  if (state.boot?.demo.source && Math.abs($('source-video').currentTime - output.currentTime) > .3) $('source-video').currentTime = output.currentTime;
}
$('output-video').ontimeupdate = updateVideoTimeline;
$('output-video').onloadedmetadata = updateVideoTimeline;
$('output-video').onended = pause;
document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); });
for (const id of ['source-video', 'output-video']) $(id).onerror = () => { $(`${id === 'source-video' ? 'source' : 'output'}-empty`).hidden = false; notice('The connected recording could not be decoded by this browser. Use Run pipeline or supply an H.264 MP4.', true); };
async function boot() {
  busy(false);
  try {
    state.boot = await api('/api/bootstrap');
    $('connection').textContent = `Ready · ${state.boot.model.device}`; $('model-label').textContent = state.boot.model.name;
    const a = state.boot.evidence.accuracy, t = state.boot.evidence.timing;
    $('iou-score').textContent = percent(a.IoU); $('precision-score').textContent = percent(a.precision); $('recall-score').textContent = percent(a.recall);
    $('baseline-fps').textContent = `${number(t.baseline_fps)} FPS`; $('optimized-fps').textContent = `${number(t.optimized_fps)} FPS`;
    $('baseline-meter').value = t.baseline_fps; $('optimized-meter').value = t.optimized_fps;
    $('optimization-note').textContent = `+${((t.optimized_fps / t.baseline_fps - 1) * 100).toFixed(1)}% throughput · p95 ${number(t.baseline_p95)} → ${number(t.optimized_p95)} ms. Three replays, 1,782 measured frames per revision; earlier checkpoint, OWL disabled.`;
    if (state.boot.demo.source) $('source-video').src = '/media/source'; else $('source-video').hidden = true;
    if (state.boot.demo.recording) $('output-video').src = '/media/recording'; else $('output-video').hidden = true;
    busy(false); mode('recorded');
  } catch (error) { $('connection').textContent = 'Disconnected'; notice(`Cannot load the local session: ${error.message}. Restart the server and reload.`, true); }
}
boot();
