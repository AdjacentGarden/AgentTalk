// Real behavioral tests for web/app.js and web/audio-player.js (P1-9, P1-10, P2-1, P2-2)
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { AudioPlayer } from '../web/audio-player.js';

// ---------------------------------------------------------------------------
// 1. AudioPlayer P1-10: Odd-byte PCM frame isolated; next valid frame plays & queuedBytes settles!
// ---------------------------------------------------------------------------
async function testAudioPlayerOddByteIsolation() {
  let scheduledCount = 0;
  const sources = [];
  const fakeCtx = {
    state: 'running',
    currentTime: 0,
    destination: {},
    resume: async () => {},
    createBuffer: (ch, len, rate) => ({
      duration: len / rate,
      getChannelData: () => new Float32Array(len),
    }),
    createBufferSource: () => {
      const s = {
        buffer: null,
        onended: null,
        connect() {},
        disconnect() {},
        start() {
          scheduledCount++;
          sources.push(s);
        },
        stop() {},
      };
      return s;
    },
  };
  const player = new AudioPlayer(fakeCtx);
  // Odd-byte (3 bytes) base64 PCM -> must reject THAT frame only and leave pendingBytes/queuedBytes at 0
  const oddB64 = Buffer.from([1, 2, 3]).toString('base64');
  let errCaught = null;
  try {
    await player.enqueue({ data: oddB64, rate: 24000, turn: 1, ack: 1 });
  } catch (e) {
    errCaught = e;
  }
  assert.ok(errCaught, 'Odd-byte PCM frame should reject');
  assert.equal(player.pendingBytes, 0, 'pendingBytes leaked after odd-byte frame');
  assert.equal(player.queuedBytes, 0, 'queuedBytes leaked after odd-byte frame');

  // Immediately enqueue valid 4-byte PCM -> MUST succeed & schedule cleanly!
  const validB64 = Buffer.from([0, 16, 0, 16]).toString('base64');
  await player.enqueue({ data: validB64, rate: 24000, turn: 1, ack: 2 });
  assert.equal(scheduledCount, 1, 'Valid frame after odd-byte frame failed to schedule!');
  assert.equal(player.pendingBytes, 0);
  assert.equal(player.queuedBytes, 8); // Float32Array of 2 samples = 8 bytes
  sources[0].onended();
  assert.equal(player.queuedBytes, 0, 'queuedBytes not released after onended');
  // C-P1-16: AudioPlayer onended before start timer fires -> cancels timer and keeps playing===false
  let onStartCount = 0;
  const earlyPlayer = new AudioPlayer(fakeCtx, { lead: 0.04, onStart: () => { onStartCount++; } });
  const srcLenBefore = sources.length;
  await earlyPlayer.enqueue({ data: validB64, rate: 24000, turn: 2, ack: 3 });
  assert.equal(sources.length, srcLenBefore + 1);
  // Fire onended synchronously before the ~40ms UI start timer fires
  sources[sources.length - 1].onended();
  await new Promise(r => setTimeout(r, 70));
  assert.equal(earlyPlayer.playing, false, 'AudioPlayer playing became true after early onended!');
  assert.equal(onStartCount, 0, 'Delayed start timer fired after onended!');

  console.log('PASS testAudioPlayerOddByteIsolation');
}

async function testEmergencyAudioSurvivesMute() {
  const played = [];
  const sources = [];
  let releaseResume;
  let resumeEntered;
  const resumed = new Promise(resolve => { resumeEntered = resolve; });
  const fakeCtx = {
    state: 'running',
    currentTime: 0,
    destination: {},
    resume: () => new Promise(resolve => {
      releaseResume = resolve;
      resumeEntered();
    }),
    createBuffer: (_, length, rate) => ({
      duration: length / rate,
      getChannelData: () => new Float32Array(length),
    }),
    createBufferSource() {
      const source = {
        stopped: false,
        connect() {},
        disconnect() {},
        start() { sources.push(source); },
        stop() { source.stopped = true; },
      };
      return source;
    },
  };
  const player = new AudioPlayer(fakeCtx, { onPlayed: ack => played.push(ack) });
  const pcm = Buffer.from([0, 64, 0, 64]).toString('base64');
  await player.enqueue({ data: pcm, turn: 1, priority: 'P1', ack: 1 });
  await player.enqueue({ data: pcm, turn: 2, priority: 'P0', ack: 2 });
  const lateEnded = sources[0].onended;

  fakeCtx.state = 'suspended';
  const ordinaryPending = player.enqueue({ data: pcm, turn: 1, priority: 'P1', ack: 3 });
  const emergencyPending = player.enqueue({ data: pcm, turn: 2, priority: 'P0', ack: 4 });
  await resumed;
  player.setMuted(true);
  assert.equal(sources[0].stopped, true);
  assert.equal(sources[1].stopped, false);
  assert.equal(player.sources.size, 1);
  assert.equal(player.queuedBytes, 8);
  assert.equal(player.pending.size, 1);
  lateEnded();
  assert.deepEqual(played, []);

  const ordinaryDuringMute = player.enqueue({ data: pcm, turn: 3, priority: 'P1', ack: 5 });
  fakeCtx.state = 'running';
  releaseResume();
  await Promise.all([ordinaryPending, emergencyPending, ordinaryDuringMute]);
  assert.equal(player.pendingBytes, 0);
  assert.equal(sources.length, 3);
  sources[1].onended();
  sources[2].onended();
  assert.deepEqual(played, [2, 4]);
  assert.equal(player.queuedBytes, 0);
  await player.enqueue({ data: pcm, turn: 2, priority: 'P0', ack: 6 });
  player.clear();
  assert.equal(sources[3].stopped, true);
  assert.deepEqual(played, [2, 4]);
}

// ---------------------------------------------------------------------------
// 2. Full web/app.js behavioral harness in Node VM
//    Tests:
//      a) HTTP 500 reset shows error & does NOT claim success (P1-9)
//      b) HTTP 200 reset fences late WS text/audio until reset_ack (P1-9)
//      c) Delayed old AudioContext.close() does NOT null new call's context (P1-9)
//      d) Late camera.play() after endCall() does NOT restart videoTimer (P1-9)
//      e) WS bufferedAmount=640001 sends PCM audio & drops JPEG BEFORE drawImage/encode (P1-10)
//      f) Out-of-order HTTP polls in same reset epoch NEVER overwrite newer DAG/state (P2-1)
// ---------------------------------------------------------------------------
async function testAppJsBehavioralRaces() {
  const appPath = path.resolve(path.dirname(new URL(import.meta.url).pathname), '../web/app.js');
  let src = fs.readFileSync(appPath, 'utf-8');
  // Strip ESM import and expose internals for deterministic behavioral verification
  src = src.replace(/^import\s+\{[^}]+\}\s+from\s+['"][^'"]+['"];\s*/m, '');
  src += '\n;globalThis.__APP__ = { S, startCall, endCall, capture, startVideoLoop, pollState, pollConnection, renderRobotState, sendTextCommand, refreshPersons, refreshV9Memory, refreshDevices, acquireMediaStream, refreshBrowserAuth, snapCameraJpegBase64, clearPrivateView };\n';
  // Keep module state inside the harness closure.
  const wrapped = `(async () => {\n${src}\n})();`;

  // Build minimal DOM & browser API mocks
  const elements = new Map();
  function makeEl(id) {
    const cls = new Set();
    const listeners = new Map();
    return {
      id,
      textContent: '',
      innerHTML: '',
      value: '',
      hidden: false,
      checked: true,
      dataset: {},
      disabled: false,
      videoWidth: 640,
      videoHeight: 480,
      readyState: 2,
      presentedFrames: 0,
      getVideoPlaybackQuality() { return { totalVideoFrames: this.presentedFrames, droppedVideoFrames: 0 }; },
      srcObject: null,
      clientWidth: 0,
      clientHeight: 0,
      style: {},
      classList: {
        add: (...xs) => xs.forEach(x => cls.add(x)),
        remove: (...xs) => xs.forEach(x => cls.delete(x)),
        toggle: (x, f) => (f === undefined ? (cls.has(x) ? cls.delete(x) : cls.add(x)) : (f ? cls.add(x) : cls.delete(x))),
        contains: x => cls.has(x),
      },
      onclick: null,
      addEventListener(type, callback) { listeners.set(type, callback); },
      removeEventListener(type, callback) {
        if (listeners.get(type) === callback) listeners.delete(type);
      },
      dispatchEvent(event) { listeners.get(event.type)?.(event); },
      replaceChildren() { this.children = []; },
      append(...xs) { (this.children ||= []).push(...xs); },
      add() {},
      play: async () => {},
      getContext: () => ({ drawImage() {}, clearRect() {}, setTransform() {}, beginPath() {}, roundRect() {}, fill() {} }),
      toDataURL: () => 'data:image/jpeg;base64,AAAA',
    };
  }
  const getEl = id => {
    if (!elements.has(id)) elements.set(id, makeEl(id));
    return elements.get(id);
  };

  let drawImageCalls = 0;
  const intervals = new Map();
  const intervalDelays = new Map();
  const windowListeners = new Map();
  const localWrites = new Map();
  const sessionValues = new Map([['vl_emb_admin_token', 'previous debug input']]);
  let nextTimerId = 1;
  const createdContexts = [];
  const createdWs = [];
  const initialState = { ok: true, status: 200, json: async () => ({
    ok: true, state_version: 1, reset_generation: 0, dag: { task_state: 'IDLE', nodes: [] }, hardware: {}, iot_devices: [],
  }) };
  let startupStateReads = 0;
  let finishStartupState;
  let expireSnapshotImmediately = false;
  let fetchHandler = async url => {
    if (url !== '/api/state') return initialState;
    startupStateReads += 1;
    return new Promise(resolve => { finishStartupState = resolve; });
  };

  class FakeWS {
    constructor(url) {
      this.url = String(url);
      this.readyState = 1;
      this.bufferedAmount = 0;
      this.sent = [];
      createdWs.push(this);
    }
    send(d) { this.sent.push(d); }
    close() { this.readyState = 3; }
  }

  let delayNextClose = null;
  let addModuleFail = false;
  let stoppedTracks = 0;
  class FakeAudioContext {
    constructor() {
      this.state = 'running';
      this.currentTime = 0;
      this.destination = {};
      this.audioWorklet = { addModule: async () => { if (addModuleFail) throw new Error('worklet load fail'); } };
      this.closed = false;
      createdContexts.push(this);
    }
    async resume() {}
    createMediaStreamSource() { return { connect: () => ({ connect: () => ({ connect: () => {} }) }) }; }
    createGain() { return { gain: { value: 0 }, connect: () => {} }; }
    createBuffer(c, l, r) { return { duration: l / r, getChannelData: () => new Float32Array(l) }; }
    createBufferSource() { return { connect() {}, disconnect() {}, start() {}, stop() {} }; }
    close() {
      this.closed = true;
      if (delayNextClose) {
        const p = delayNextClose;
        delayNextClose = null;
        return p;
      }
      return Promise.resolve();
    }
  }
  class FakeWorkletNode {
    constructor(_context, _name, { processorOptions }) {
      this.processorOptions = processorOptions;
      this.controlMessages = [];
      this.port = { onmessage: null, postMessage: message => this.controlMessages.push(message) };
    }
    disconnect() {}
  }

  const sandbox = {
    AudioPlayer,
    rms: s => { let e = 0; for (const x of s) e += x * x; return Math.sqrt(e / Math.max(1, s.length)); },
    console,
    Map, Set, Array, Object, Number, String, Boolean, Date, Math, JSON, Error, Promise, URL, URLSearchParams, ArrayBuffer, DataView, Float32Array, Uint8Array,
    atob: s => Buffer.from(s, 'base64').toString('binary'),
    performance: { now: () => Date.now() },
    localStorage: { getItem: key => localWrites.get(key), setItem: (key, value) => localWrites.set(key, value) },
    sessionStorage: {
      getItem: key => sessionValues.get(key),
      setItem: (key, value) => sessionValues.set(key, value),
      removeItem: key => sessionValues.delete(key),
    },
    location: { href: 'https://10.249.187.90:18428/', protocol: 'https:' },
    window: { location: { search: '' }, addEventListener: (name, listener) => windowListeners.set(name, listener) },
    devicePixelRatio: 1,
    Option: function(t, v) { this.text = t; this.value = v; },
    navigator: {
      mediaDevices: {
        enumerateDevices: async () => [],
        getUserMedia: async () => {
          const audio = { label: 'Built-in', getSettings: () => ({}), stop() { stoppedTracks++; } };
          const video = {
            ...makeEl('track'), label: 'Built-in', readyState: 'live', getSettings: () => ({}),
            stop() { this.readyState = 'ended'; },
          };
          return { getAudioTracks: () => [audio], getVideoTracks: () => [video], getTracks: () => [audio, video] };
        },
      },
    },
    document: {
      getElementById: getEl,
      querySelectorAll: () => [],
      createElement: tag => {
        if (tag === 'canvas') {
          return {
            width: 0, height: 0,
            getContext: () => ({ drawImage() { drawImageCalls++; } }),
            toDataURL: () => 'data:image/jpeg;base64,/9j/4AAQ',
          };
        }
        return makeEl(tag);
      },
    },
    WebSocket: FakeWS,
    AbortController,
    AudioContext: FakeAudioContext,
    AudioWorkletNode: FakeWorkletNode,
    fetch: (u, opts) => fetchHandler(u, opts),
    setInterval: (fn, ms) => {
      const id = nextTimerId++;
      intervals.set(id, fn);
      intervalDelays.set(id, ms);
      return id;
    },
    clearInterval: id => { intervals.delete(id); },
    setTimeout: (callback, delay) => setTimeout(callback, expireSnapshotImmediately && delay === 5000 ? 0 : delay),
    clearTimeout,
    requestAnimationFrame: () => 0,
  };
  vm.createContext(sandbox);
  await vm.runInContext(wrapped, sandbox);
  const {
    S, startCall, endCall, capture, pollState, pollConnection, renderRobotState, sendTextCommand, refreshPersons,
    refreshV9Memory, refreshDevices, acquireMediaStream, refreshBrowserAuth, snapCameraJpegBase64, clearPrivateView,
  } = sandbox.__APP__;

  assert.equal(typeof getEl('btn-reg-face').onclick, 'function', 'Person controls must start before /api/state finishes');
  assert.ok([...intervals.values()].includes(pollConnection), 'Connection polling must start independently');
  pollConnection();
  pollConnection();
  assert.equal(startupStateReads, 1, 'Recurring state requests must not overlap');
  finishStartupState(initialState);
  await S.periodicStatePoll;

  let deadlineSignal;
  fetchHandler = async (_url, options) => {
    deadlineSignal = options.signal;
    return { ok: true, status: 200, json: () => new Promise(() => {}) };
  };
  expireSnapshotImmediately = true;
  pollConnection();
  await S.periodicStatePoll;
  expireSnapshotImmediately = false;
  assert.equal(deadlineSignal.aborted, true, 'State deadline must cover the response body and release the request');
  assert.equal(S.periodicStatePoll, null);
  fetchHandler = async () => initialState;

  // (a) HTTP 500 on reset (active ready session) MUST show error and NOT say reset succeeded!
  await startCall();
  const ws500 = createdWs[createdWs.length - 1];
  await ws500.onmessage({ data: JSON.stringify({ type: 'ready', session_id: 'ws_500', reset_generation: 0, input_rate: 16000, video: false }) });
  await sendTextCommand('底盘停下');
  const stopRequest = JSON.parse(ws500.sent.at(-1));
  await ws500.onmessage({ data: JSON.stringify({
    type: 'input_text', text: stopRequest.text, request_id: stopRequest.request_id, reset_generation: 0,
    stop: { brake_committed: true, cancellation: 'stop_superseded' },
  }) });
  assert.match(getEl('error').textContent, /已刹停.*更新的指令/);
  getEl('caption').textContent = '正在执行电影';
  S.voiceMuted = true;
  fetchHandler = async (u, opts) => {
    if (String(u).includes('/api/reset')) {
      const { reset_op_id } = JSON.parse(opts.body);
      await ws500.onmessage({ data: JSON.stringify({
        type: 'reset_ack', ok: false, error: 'reset_failed', reset_op_id, session_id: 'ws_500',
        reset_generation: 0, session_reset_gen: 1,
      }) });
      assert.equal(S.wsResetPending, false, 'Failed reset acknowledgement did not settle pending state');
      assert.equal(S.sessionResetGen, 1, 'Failed reset did not advance the local session fence');
      assert.equal(S.voiceMuted, false, 'Failed shared reset left the locally cleared session muted');
      assert.ok(getEl('error').textContent.includes('重置失败'));
      assert.equal(getEl('caption').textContent, '', 'Local cleanup left a stale caption after the failed reset');
      return { ok: false, status: 500, json: async () => ({ ok: false }) };
    }
    return { ok: true, status: 200, json: async () => ({ ok: true, state_version: 2, reset_generation: 0, dag: { task_state: 'IDLE', nodes: [] }, hardware: {}, iot_devices: [] }) };
  };
  await getEl('btn-reset').onclick();
  assert.match(getEl('error').textContent, /重置失败/, 'Failed authoritative acknowledgement was lost');
  assert.equal(getEl('caption').textContent, '', 'Failed HTTP reset published a success caption');
  assert.equal(S.wsResetTimer, null, 'HTTP 500 reset failed to clear wsResetTimer!');
  await endCall();

  // (b) Out-of-order HTTP polls in the SAME reset epoch MUST NOT overwrite newer DAG state (P2-1)!
  let resolveSlowPoll;
  let pollCallCount = 0;
  fetchHandler = async () => {
    pollCallCount++;
    if (pollCallCount === 1) {
      return new Promise(res => {
        resolveSlowPoll = () => res({
          ok: true, status: 200,
          json: async () => ({ ok: true, state_version: 5, reset_generation: 0, dag: { task_state: 'OLD_STALE', nodes: [] }, hardware: {}, iot_devices: [] }),
        });
      });
    }
    return {
      ok: true, status: 200,
      json: async () => ({ ok: true, state_version: 10, reset_generation: 0, dag: { task_state: 'NEW_FRESH', nodes: [] }, hardware: {}, iot_devices: [] }),
    };
  };
  const pSlow = pollState();
  const pFast = pollState();
  await pFast;
  assert.equal(getEl('dag-epoch').textContent, 'NEW_FRESH');
  resolveSlowPoll();
  await pSlow;
  assert.equal(getEl('dag-epoch').textContent, 'NEW_FRESH', 'Older out-of-order poll overwrote newer DAG state!');

  // (c) Delayed old AudioContext.close() MUST NOT null out new call's AudioContext!
  await startCall();
  const ctx1 = S.context;
  assert.ok(ctx1);
  let resolveOldClose;
  delayNextClose = new Promise(r => { resolveOldClose = r; });
  const endP = endCall();
  await startCall();
  const ctx2 = S.context;
  assert.ok(ctx2 && ctx2 !== ctx1);
  resolveOldClose();
  await endP;
  assert.equal(S.context, ctx2, 'Old AudioContext.close() clobbered new call context!');

  // (d) Late camera.play() resolving AFTER endCall() MUST NOT restart videoTimer!
  await endCall();
  let resolveCamPlay;
  getEl('camera').play = () => new Promise(r => { resolveCamPlay = r; });
  await startCall();
  const wsCall = createdWs[createdWs.length - 1];
  const readyP = wsCall.onmessage({ data: JSON.stringify({ type: 'ready', session_id: 'ws_1', reset_generation: 0, input_rate: 16000, video: true }) });
  await new Promise(r => setTimeout(r, 10));
  await endCall();
  resolveCamPlay();
  await readyP;
  assert.equal(S.videoTimer, null, 'Late camera.play() restarted videoTimer after endCall!');

  // (e) WS bufferedAmount=640001 -> PCM audio STILL sent, JPEG video dropped BEFORE drawImage/encode!
  getEl('camera').play = async () => {};
  await startCall();
  const wsBp = createdWs[createdWs.length - 1];
  await wsBp.onmessage({ data: JSON.stringify({ type: 'ready', session_id: 'ws_2', reset_generation: 0, input_rate: 16000, video: true }) });
  wsBp.sent.length = 0;
  drawImageCalls = 0;
  wsBp.bufferedAmount = 640001;
  capture({ samples: new Float32Array([0.1, -0.1, 0.2, -0.2]), sessionResetGen: 0 });
  const vidTick = intervals.get(S.videoTimer);
  assert.ok(vidTick, 'videoTimer callback missing');
  getEl('camera').presentedFrames++;
  vidTick();
  assert.equal(wsBp.sent.length, 1, `Expected 1 PCM frame sent & 0 video frames, got ${wsBp.sent.length}`);
  assert.ok(wsBp.sent[0] instanceof ArrayBuffer, 'Sent payload must be binary PCM ArrayBuffer');
  assert.equal(drawImageCalls, 0, 'Video frame should be dropped BEFORE canvas drawImage/encode under backpressure!');
  wsBp.bufferedAmount = 0;
  vidTick();
  assert.equal(drawImageCalls, 0, 'Dropped video was encoded without a newer presented frame');
  getEl('camera').presentedFrames++;
  vidTick();
  vidTick();
  assert.equal(drawImageCalls, 1, 'A presented frame should be encoded at most once');

  // (f) Reset HTTP 200 fences late pre-reset WS text/audio until reset_ack!
  fetchHandler = async (u) => {
    if (String(u).includes('/api/reset')) return { ok: true, status: 200, json: async () => ({ ok: true, reset_generation: 1, state_version: 20 }) };
    return { ok: true, status: 200, json: async () => ({ ok: true, reset_generation: 1, state_version: 21, dag: { task_state: 'IDLE', nodes: [] }, hardware: {}, iot_devices: [] }) };
  };
  await getEl('btn-reset').onclick();
  assert.ok(getEl('caption').textContent.includes('长期记忆已保留'));
  // Late WS text arrives BEFORE reset_ack -> MUST be dropped!
  await wsBp.onmessage({ data: JSON.stringify({ type: 'text', turn: 1, text: '迟到的旧字幕' }) });
  assert.ok(!getEl('caption').textContent.includes('迟到的旧字幕'), 'Late pre-reset WS text leaked into UI!');
  // After reset_ack arrives -> new turn text IS accepted!
  await wsBp.onmessage({ data: JSON.stringify({ type: 'reset_ack', reset_generation: 1, state_version: 22 }) });
  await wsBp.onmessage({ data: JSON.stringify({ type: 'text', turn: 2, text: '重置后的新字幕' }) });
  assert.equal(getEl('caption').textContent, '重置后的新字幕');
  const videoTrack = S.stream.getVideoTracks()[0];
  videoTrack.muted = true;
  videoTrack.dispatchEvent({ type: 'mute' });
  assert.equal(videoTrack.readyState, 'live');
  assert.equal(getEl('media-stage').classList.contains('cam-live'), false);
  assert.deepEqual(JSON.parse(wsBp.sent.at(-1)), { type: 'camera_source_paused', session_reset_gen: S.sessionResetGen });
  getEl('camera').presentedFrames++;
  vidTick();
  videoTrack.muted = false;
  videoTrack.dispatchEvent({ type: 'unmute' });
  vidTick();
  assert.equal(drawImageCalls, 1, 'Unmute reused a frame that was available during interruption');
  getEl('camera').presentedFrames++;
  vidTick();
  assert.equal(drawImageCalls, 2);
  assert.equal(getEl('media-stage').classList.contains('cam-live'), true);
  assert.equal(JSON.parse(wsBp.sent.at(-2)).type, 'camera_source_resumed');
  assert.equal(JSON.parse(wsBp.sent.at(-1)).type, 'video');
  videoTrack.dispatchEvent({ type: 'ended' });
  vidTick();
  assert.equal(S.phase, 'active', 'Camera loss should preserve the audio call');
  assert.equal(S.videoTimer, null);
  assert.equal(getEl('camera').srcObject, null);
  assert.equal(getEl('media-stage').classList.contains('cam-live'), false);
  assert.equal(drawImageCalls, 2);
  assert.deepEqual(JSON.parse(wsBp.sent.at(-1)), { type: 'camera_source_lost', session_reset_gen: S.sessionResetGen });
  await wsBp.onmessage({ data: JSON.stringify({ type: 'vision_status', cam_on: true, scene: 'Old frame' }) });
  assert.equal(getEl('vis-badge').hidden, true);
  // (g) Backend restart (instance_id change) resets lastResetGeneration & lastStateVersion so fresh snapshots are accepted
  await wsBp.onmessage({ data: JSON.stringify({ type: 'ready', session_id: 'ws_before_restart', instance_id: 'inst_a', reset_generation: 3, input_rate: 16000, video: false }) });
  assert.equal(S.serverInstanceId, 'inst_a');
  assert.equal(S.lastResetGeneration, 3);
  await wsBp.onmessage({ data: JSON.stringify({ type: 'ready', session_id: 'ws_restarted', instance_id: 'inst_b', reset_generation: 0, input_rate: 16000, video: false }) });
  assert.equal(S.serverInstanceId, 'inst_b');
  assert.equal(S.lastResetGeneration, 0);
  assert.equal(S.lastStateVersion, 0);
  await endCall();
  fetchHandler = async () => ({
    ok: true, status: 200,
    json: async () => ({ ok: true, instance_id: 'inst_c', reset_generation: 0, state_version: 2, dag: { task_state: 'AFTER_RESTART', nodes: [] }, hardware: {}, iot_devices: [] }),
  });
  await pollState();
  assert.equal(S.serverInstanceId, 'inst_c');
  assert.equal(getEl('dag-epoch').textContent, 'AFTER_RESTART');

  // (h) endCall() still closes CONNECTING WS even when oldWs.send() throws
  await endCall();
  await startCall();
  const wsThrow = createdWs[createdWs.length - 1];
  wsThrow.readyState = 0;
  let closedCalled = false;
  wsThrow.send = () => { throw new Error('send failed while CONNECTING'); };
  wsThrow.close = () => { closedCalled = true; wsThrow.readyState = 3; };
  await endCall();
  assert.equal(closedCalled, true, 'endCall() failed to close WS when send() threw!');

  // (i) WS media/caption frame with stale reset_generation < lastResetGeneration is dropped even after wsResetPending=false
  await startCall();
  const wsGen = createdWs[createdWs.length - 1];
  await wsGen.onmessage({ data: JSON.stringify({ type: 'ready', session_id: 'ws_gen_filter', instance_id: 'inst_c', reset_generation: 2, input_rate: 16000, video: false }) });
  getEl('caption').textContent = '当前最新字幕';
  S.wsResetPending = false;
  await wsGen.onmessage({ data: JSON.stringify({ type: 'text', instance_id: 'inst_c', reset_generation: 1, text: '跨代脏字幕' }) });
  assert.equal(getEl('caption').textContent, '当前最新字幕', 'Stale reset_generation frame was NOT dropped!');
  await endCall();

  // (j) C-P1-12: Stale inst_a HTTP /api/state cannot roll back newer inst_b; stale cancel & robot_event dropped
  await startCall();
  const wsC12 = createdWs[createdWs.length - 1];
  await wsC12.onmessage({ data: JSON.stringify({ type: 'ready', session_id: 'ws_inst_a', instance_id: 'inst_old_x', reset_generation: 5, input_rate: 16000, video: false }) });
  await wsC12.onmessage({ data: JSON.stringify({ type: 'ready', session_id: 'ws_inst_b', instance_id: 'inst_new_y', reset_generation: 2, input_rate: 16000, video: false }) });
  assert.equal(S.serverInstanceId, 'inst_new_y');
  getEl('dag-epoch').textContent = 'LIVE_Y';
  fetchHandler = async () => ({
    ok: true, status: 200,
    json: async () => ({ ok: true, instance_id: 'inst_old_x', reset_generation: 99, state_version: 999, dag: { task_state: 'STALE_X', nodes: [] }, hardware: {}, iot_devices: [] }),
  });
  await pollState();
  assert.equal(S.serverInstanceId, 'inst_new_y', 'Retired instance rolled back serverInstanceId!');
  assert.equal(getEl('dag-epoch').textContent, 'LIVE_Y', 'Retired instance overwrote DAG UI!');

  // Stale cancel & robot_event with old reset_generation < lastResetGeneration are dropped
  S.lastResetGeneration = 4;
  S.captions.set(7, '保留字幕');
  getEl('caption').textContent = '保留字幕';
  const drawerRowsBefore = (getEl('debug-log').children || []).length;
  await wsC12.onmessage({ data: JSON.stringify({ type: 'cancel', instance_id: 'inst_new_y', reset_generation: 3 }) });
  assert.equal(getEl('caption').textContent, '保留字幕', 'Stale cancel cleared newer generation caption!');
  assert.equal(S.captions.get(7), '保留字幕');
  await wsC12.onmessage({ data: JSON.stringify({ type: 'robot_event', instance_id: 'inst_new_y', reset_generation: 3, event: { priority: 'P1', kind: 'ACK', text: '旧代事件' } }) });
  assert.equal((getEl('debug-log').children || []).length, drawerRowsBefore, 'Stale robot_event was rendered!');

  // (k) A call admits one reset at a time. The previous HTTP result can still be in flight after its ACK.
  const resetRequests = [];
  const resetButton = getEl('btn-reset');
  fetchHandler = async (url, options) => {
    assert.equal(url, '/api/reset');
    return new Promise(resolve => resetRequests.push({ body: JSON.parse(options.body), resolve }));
  };
  const reset1P = resetButton.onclick();
  const timer1 = S.wsResetTimer;
  void resetButton.onclick();
  assert.equal(resetRequests.length, 1, 'A second click sent an overlapping reset');
  assert.equal(resetButton.disabled, true);
  assert.equal(S.wsResetTimer, timer1);
  const firstAck = {
    type: 'reset_ack', instance_id: 'inst_new_y', reset_generation: 5, session_reset_gen: 1,
    reset_op_id: resetRequests[0].body.reset_op_id, session_id: resetRequests[0].body.session_id,
  };
  await wsC12.onmessage({ data: JSON.stringify({ ...firstAck, reset_generation: 3 }) });
  assert.equal(S.wsResetPending, true, 'An old runtime generation settled reset');
  assert.equal(S.wsResetTimer, timer1);
  await wsC12.onmessage({ data: JSON.stringify(firstAck) });
  assert.equal(S.wsResetPending, false);
  assert.equal(resetButton.disabled, false);

  const reset2P = resetButton.onclick();
  assert.equal(resetRequests.length, 2);
  const timer2 = S.wsResetTimer;
  resetRequests[0].resolve({ ok: false, status: 500 });
  await reset1P;
  assert.equal(S.wsResetPending, true, 'An old HTTP result settled the newer reset');
  assert.equal(S.wsResetTimer, timer2);
  const secondAck = { ...firstAck, reset_op_id: resetRequests[1].body.reset_op_id, session_reset_gen: 2 };
  await wsC12.onmessage({ data: JSON.stringify({ ...secondAck, session_reset_gen: 0 }) });
  assert.equal(S.wsResetPending, true, 'An old media generation settled the newer reset');
  await wsC12.onmessage({ data: JSON.stringify(secondAck) });
  resetRequests[1].resolve({ ok: false, status: 502 });
  await reset2P;
  assert.equal(S.wsResetPending, false);
  assert.equal(S.wsResetTimer, null);
  assert.equal(S.sessionResetGen, 2);
  assert.equal(resetButton.disabled, false);

  // (l) C-P1-14: ready.voice_muted & voice_mute_status sync S.voiceMuted & #call-state
  await wsC12.onmessage({ data: JSON.stringify({ type: 'ready', session_id: 'ws_muted', instance_id: 'inst_new_y', reset_generation: 5, input_rate: 16000, video: false, voice_muted: true }) });
  assert.equal(S.voiceMuted, true);
  assert.ok(getEl('call-state').textContent.includes('免打扰'));
  await wsC12.onmessage({ data: JSON.stringify({ type: 'voice_mute_status', instance_id: 'inst_new_y', reset_generation: 5, muted: false }) });
  assert.equal(S.voiceMuted, false);
  assert.equal(getEl('call-state').textContent, '正在倾听');

  // (m) C-P1-16: turn_end removes entry from S.captions map
  await wsC12.onmessage({ data: JSON.stringify({ type: 'text', instance_id: 'inst_new_y', reset_generation: 5, turn: 88, text: '一句完整字幕' }) });
  assert.equal(S.captions.has(88), true);
  await wsC12.onmessage({ data: JSON.stringify({ type: 'turn_end', instance_id: 'inst_new_y', reset_generation: 5, turn: 88 }) });
  assert.equal(S.captions.has(88), false, 'turn_end did not delete S.captions entry!');
  await endCall();

  // (n) C-P1-15: audioWorklet.addModule failure inside ready tears down mic tracks and closes WS
  addModuleFail = true;
  const tracksBefore = stoppedTracks;
  await startCall();
  const wsFail = createdWs[createdWs.length - 1];
  await wsFail.onmessage({ data: JSON.stringify({ type: 'ready', session_id: 'ws_worklet_fail', instance_id: 'inst_new_y', reset_generation: 5, input_rate: 16000, video: false }) });
  addModuleFail = false;
  assert.ok(stoppedTracks > tracksBefore, 'Mic tracks were NOT stopped when addModule failed inside ready!');
  assert.equal(wsFail.readyState, 3, 'WS was NOT closed when addModule failed inside ready!');
  assert.equal(S.phase, 'idle');

  // (o) C-P1-12: Unseen HTTP instance rejected while live WS is active; sendTextCommand & refreshV9Memory guard; newer media frame advances gen & flushes playback
  await startCall();
  const wsLive = createdWs[createdWs.length - 1];
  await wsLive.onmessage({ data: JSON.stringify({ type: 'ready', session_id: 'ws_live_o', instance_id: 'inst_live', reset_generation: 1, input_rate: 16000, video: false }) });
  getEl('dag-epoch').textContent = 'LIVE_OK';
  getEl('caption').textContent = '实时字幕';
  getEl('v9-working-card').textContent = '正确记忆卡';
  S.lastStateVersion = 10;
  S.lastMemoryStateVersion = 10;
  fetchHandler = async (u) => {
    if (String(u).includes('/api/memory')) {
      return { ok: true, status: 200, json: async () => ({ ok: true, instance_id: 'inst_rogue', server_instance_id: 'inst_rogue', reset_generation: 99, state_version: 999, memory_daemon: { alive: true, pid: 1 }, v9_memory: { generation: 9 }, working_card: { text: '跨实例污染记忆' } }) };
    }
    return { ok: true, status: 200, json: async () => ({ ok: true, instance_id: 'inst_rogue', reset_generation: 99, state_version: 999, reply: '跨实例污染字幕', dag: { task_state: 'ROGUE', nodes: [] }, hardware: {}, iot_devices: [] }) };
  };
  await pollState();
  await refreshV9Memory();
  assert.equal(S.serverInstanceId, 'inst_live', 'Unseen HTTP instance overwrote live WS serverInstanceId!');
  assert.equal(S.retiredInstances.has('inst_live'), false, 'Unseen HTTP instance retired live WS instance!');
  assert.equal(getEl('dag-epoch').textContent, 'LIVE_OK');
  assert.equal(getEl('v9-working-card').textContent, '正确记忆卡', 'Unseen HTTP instance overwrote memory card!');
  // Stale state_version in same instance rejected by sendTextCommand (when WS idle) & refreshV9Memory
  fetchHandler = async (u) => {
    if (String(u).includes('/api/memory')) {
      return { ok: true, status: 200, json: async () => ({ ok: true, instance_id: 'inst_live', reset_generation: 1, state_version: 5, memory_daemon: { alive: true, pid: 1 }, v9_memory: { generation: 1 }, working_card: { text: '旧版本记忆' } }) };
    }
    return { ok: true, status: 200, json: async () => ({ ok: true, instance_id: 'inst_live', reset_generation: 1, state_version: 5, reply: '旧版本回复', dag: { task_state: 'STALE', nodes: [] }, hardware: {}, iot_devices: [] }) };
  };
  await refreshV9Memory();
  assert.equal(getEl('v9-working-card').textContent, '正确记忆卡', 'Stale state_version overwrote memory card!');
  // Advance reset_generation via newer media frame flushes old playback & captions
  let clearCalls = 0;
  const origClear = S.player.clear.bind(S.player);
  S.player.clear = () => { clearCalls++; origClear(); };
  S.captions.set(1, '旧代残留');
  await wsLive.onmessage({ data: JSON.stringify({ type: 'text', instance_id: 'inst_live', reset_generation: 2, turn: 2, text: '新代媒体首帧' }) });
  assert.equal(S.lastResetGeneration, 2, 'Newer media frame did not advance lastResetGeneration!');
  assert.ok(clearCalls >= 1, 'Newer media frame did not flush old playback!');
  assert.equal(S.captions.has(1), false, 'Newer media frame did not clear stale captions!');
  assert.equal(getEl('caption').textContent, '新代媒体首帧');

  // R7 P1-12: stale reset_generation sendTextCommand is rejected, while concurrent pollState higher state_version does NOT drop valid command reply
  await endCall();
  getEl('caption').textContent = '保持当前字幕';
  S.lastResetGeneration = 2;
  S.lastStateVersion = 10;
  fetchHandler = async () => ({ ok: true, status: 200, json: async () => ({ ok: true, instance_id: 'inst_live', reset_generation: 1, state_version: 99, reply: '旧重置代回复', dag: { task_state: 'OLD_GEN', nodes: [] }, hardware: {}, iot_devices: [] }) });
  await sendTextCommand('旧代查询');
  assert.equal(getEl('caption').textContent, '保持当前字幕', 'Stale reset_generation sendTextCommand mutated caption!');

  getEl('dag-epoch').textContent = 'NEW_POLL_10';
  fetchHandler = async () => ({ ok: true, status: 200, json: async () => ({ ok: true, instance_id: 'inst_live', reset_generation: 2, state_version: 3, route: 'HW_STATE_FAST_QUERY', reply: '电量 92%', dag: { task_state: 'STALE_UTT', nodes: [] }, hardware: {}, iot_devices: [] }) });
  await sendTextCommand('你还有多少电');
  assert.equal(getEl('caption').textContent, '电量 92%', 'Higher state_version pollState caused valid sendTextCommand reply to be dropped!');
  assert.equal(getEl('dag-epoch').textContent, 'NEW_POLL_10', 'Lower state_version command payload rolled back newer DAG snapshot!');

  // (p) C-P1-13: reset_op_id & session_id matched on reset_ack; equal-gen timeout poll without proof does NOT clear wsResetPending
  await startCall();
  const wsR13 = createdWs[createdWs.length - 1];
  await wsR13.onmessage({ data: JSON.stringify({ type: 'ready', session_id: 'ws_op_13', instance_id: 'inst_live', reset_generation: 2, input_rate: 16000, video: false }) });
  let postedResetBodies = [];
  fetchHandler = async (u, opts) => {
    if (String(u).includes('/api/reset')) {
      postedResetBodies.push(JSON.parse(opts.body));
      return { ok: true, status: 200, json: async () => ({ ok: true, instance_id: 'inst_live', reset_generation: 2, state_version: 11, reset_op_id: postedResetBodies[postedResetBodies.length - 1].reset_op_id }) };
    }
    return { ok: true, status: 200, json: async () => ({ ok: true, instance_id: 'inst_live', reset_generation: 2, state_version: 12, dag: { task_state: 'IDLE', nodes: [] }, hardware: {}, iot_devices: [] }) };
  };
  await getEl('btn-reset').onclick();
  assert.equal(postedResetBodies.length, 1);
  assert.equal(postedResetBodies[0].scope, 'session');
  assert.equal(postedResetBodies[0].session_id, 'ws_op_13');
  assert.ok(String(postedResetBodies[0].reset_op_id || '').startsWith('rst_'));
  assert.equal(S.wsResetPending, true);
  // Timeout fallback clears timer=null and polls with equal reset_generation -> MUST keep wsResetPending=true
  if (S.wsResetTimer) { clearTimeout(S.wsResetTimer); S.wsResetTimer = null; }
  await pollState();
  assert.equal(S.wsResetPending, true, 'Equal-gen timeout poll falsely cleared wsResetPending!');
  // A same-session reset advances media even when it does not settle the pending local request.
  const currentAck = {
    type: 'reset_ack', instance_id: 'inst_live', reset_generation: 2,
    state_version: 13, reset_op_id: postedResetBodies[0].reset_op_id, session_id: 'ws_op_13',
  };
  await wsR13.onmessage({ data: JSON.stringify({ ...currentAck, reset_op_id: 'rst_other', session_reset_gen: 1 }) });
  assert.equal(S.wsResetPending, true);
  assert.equal(S.sessionResetGen, 1);
  assert.equal(S.node.controlMessages.at(-1).sessionResetGen, 1);
  await wsR13.onmessage({ data: JSON.stringify({ ...currentAck, session_id: 'ws_other', session_reset_gen: 9 }) });
  assert.equal(S.wsResetPending, true);
  assert.equal(S.sessionResetGen, 1);
  await wsR13.onmessage({ data: JSON.stringify({ ...currentAck, session_reset_gen: 2 }) });
  assert.equal(S.wsResetPending, false);
  assert.equal(getEl('caption').textContent, '已重置当前会话（长期记忆已保留）。');
  const resetButtonHtml = fs.readFileSync(new URL('../web/index.html', import.meta.url), 'utf8');
  assert.match(resetButtonHtml, /id="btn-reset"[^>]+title="重置当前会话，保留长期记忆"/);

  // (q) C-P1-14 + C-Add-P1-2: cancel preserves muted pill; turn_end clears S.thinking when not playing
  await wsR13.onmessage({ data: JSON.stringify({ type: 'voice_mute_status', instance_id: 'inst_live', reset_generation: 2, muted: true }) });
  await wsR13.onmessage({ data: JSON.stringify({ type: 'state', state: 'thinking', instance_id: 'inst_live', reset_generation: 2, turn: 99, priority: 'P0' }) });
  assert.equal(S.thinking, true);
  await wsR13.onmessage({ data: JSON.stringify({ type: 'cancel', instance_id: 'inst_live', reset_generation: 2 }) });
  assert.equal(S.voiceMuted, true);
  assert.ok(getEl('call-state').textContent.includes('免打扰'), 'cancel overwrote muted status pill!');
  await wsR13.onmessage({ data: JSON.stringify({ type: 'state', state: 'thinking', instance_id: 'inst_live', reset_generation: 2, turn: 99, priority: 'P0' }) });
  await wsR13.onmessage({ data: JSON.stringify({ type: 'turn_end', instance_id: 'inst_live', reset_generation: 2, turn: 99 }) });
  assert.equal(S.thinking, false, 'turn_end did not clear S.thinking when idle!');
  assert.ok(getEl('call-state').textContent.includes('免打扰'));

  // A retired camera answer can still have audio queued after its terminal frame.
  const playbackEpoch = { instance_id: 'inst_live', reset_generation: 2, session_reset_gen: 2 };
  const receivePlayback = payload => wsR13.onmessage({ data: JSON.stringify({ ...playbackEpoch, ...payload }) });
  const playbackPcm = Buffer.from([0, 64, 0, 64]).toString('base64');
  await receivePlayback({ type: 'voice_mute_status', muted: false });
  await receivePlayback({ type: 'text', turn: 100, text: '刚才的画面。' });
  await receivePlayback({ type: 'audio', turn: 100, data: playbackPcm, ack: 100 });
  const visualSource = [...S.player.sources.keys()][0];
  const lateVisualEnd = visualSource.onended;

  let resumeEntered, finishResume;
  const waitingForResume = new Promise(resolve => { resumeEntered = resolve; });
  S.context.state = 'suspended';
  S.context.resume = () => new Promise(resolve => { finishResume = resolve; resumeEntered(); });
  const pendingVisual = receivePlayback({ type: 'audio', turn: 100, data: playbackPcm, ack: 101 });
  await waitingForResume;
  await receivePlayback({ type: 'turn_end', turn: 100, terminal: true });
  await receivePlayback({ type: 'state', turn: 101, state: 'thinking' });
  await receivePlayback({ type: 'text', turn: 101, text: '客厅灯已打开。' });
  const pendingFeedback = receivePlayback({ type: 'audio', turn: 101, data: playbackPcm, ack: 102 });
  const cameraCancel = { type: 'cancel', turn: 100, reason: 'camera_source_lost', terminal: true };
  await receivePlayback({ ...cameraCancel, session_reset_gen: 1 });
  assert.ok(S.player.sources.has(visualSource), 'Old session cancellation reached the player');
  await receivePlayback(cameraCancel);
  assert.equal(S.player.sources.size, 0);
  assert.deepEqual([...S.player.pending].map(item => item.message.turn), [101]);
  assert.equal(S.thinkingTurnId, 101);
  assert.equal(getEl('caption').textContent, '客厅灯已打开。');
  lateVisualEnd();
  S.context.state = 'running';
  finishResume();
  await Promise.all([pendingVisual, pendingFeedback]);
  assert.deepEqual([...S.player.sources.values()].map(item => item.turn), [101]);
  const feedbackSource = [...S.player.sources.keys()][0];
  feedbackSource.onended();
  assert.deepEqual(wsR13.sent.filter(item => typeof item === 'string').map(JSON.parse)
    .filter(frame => frame.type === 'played').map(frame => frame.ack), [102]);
  await endCall();

  // Empty-string reset_op_id: "" MUST NOT clear active pendingResetOpId
  await startCall();
  const wsEmptyOp = createdWs[createdWs.length - 1];
  await wsEmptyOp.onmessage({ data: JSON.stringify({ type: 'ready', session_id: 'ws_empty_op', instance_id: 'inst_live', reset_generation: 2, input_rate: 16000, video: false }) });
  fetchHandler = async (u, opts) => {
    if (String(u).includes('/api/reset')) {
      return { ok: true, status: 200, json: async () => ({ ok: true, instance_id: 'inst_live', reset_generation: 2, state_version: 20 }) };
    }
    return { ok: true, status: 200, json: async () => ({ ok: true, instance_id: 'inst_live', reset_generation: 2, state_version: 20, dag: { task_state: 'IDLE', nodes: [] }, hardware: {}, iot_devices: [] }) };
  };
  await getEl('btn-reset').onclick();
  assert.ok(S.wsResetPending === true && S.pendingResetOpId.startsWith('rst_'));
  await wsEmptyOp.onmessage({ data: JSON.stringify({ type: 'reset_ack', instance_id: 'inst_live', reset_generation: 2, state_version: 21, reset_op_id: '', session_id: 'ws_empty_op' }) });
  assert.equal(S.wsResetPending, true, 'Empty-string reset_op_id falsely cleared pendingResetOpId!');
  await wsEmptyOp.onmessage({ data: JSON.stringify({ type: 'reset_ack', instance_id: 'inst_live', reset_generation: 2, state_version: 21, reset_op_id: S.pendingResetOpId, session_id: 'ws_empty_op' }) });
  assert.equal(S.wsResetPending, false);
  await endCall();

  // Memory state_version isolation: higher state_version from /api/memory MUST NOT drop concurrent /api/state sv-1
  S.lastResetGeneration = 2;
  S.lastStateVersion = 10;
  S.lastMemoryStateVersion = 10;
  fetchHandler = async (u) => {
    if (String(u).includes('/api/memory')) {
      return { ok: true, status: 200, json: async () => ({ ok: true, instance_id: 'inst_live', reset_generation: 2, state_version: 50, memory_daemon: { alive: true, pid: 1 }, v9_memory: { generation: 2 }, working_card: { text: '隔离记忆卡50' } }) };
    }
    return { ok: true, status: 200, json: async () => ({ ok: true, instance_id: 'inst_live', reset_generation: 2, state_version: 11, dag: { task_state: 'DAG_11', nodes: [] }, hardware: {}, iot_devices: [] }) };
  };
  await refreshV9Memory();
  assert.equal(getEl('v9-working-card').textContent, '隔离记忆卡50');
  await pollState();
  assert.equal(getEl('dag-epoch').textContent, 'DAG_11', '/api/memory state_version polluted S.lastStateVersion and dropped /api/state!');

  // (r) C-P1-15: startupTimer armed during connecting & cleared on ready/endCall; S.stream assigned before trailing enumerateDevices
  let resolveTrailingEnum;
  let enumCalls = 0;
  const origEnum = sandbox.navigator.mediaDevices.enumerateDevices;
  sandbox.navigator.mediaDevices.enumerateDevices = () => {
    enumCalls++;
    if (enumCalls === 2) {
      return new Promise(res => { resolveTrailingEnum = () => res([]); });
    }
    return Promise.resolve([]);
  };
  const tracksBeforeHang = stoppedTracks;
  const startHangP = startCall();
  await new Promise(r => setTimeout(r, 15));
  assert.ok(S.stream !== null, 'S.stream was not assigned before trailing refreshDevices()!');
  await endCall();
  assert.ok(stoppedTracks > tracksBeforeHang, 'endCall() did not stop tracks acquired before hanging refreshDevices()!');
  if (resolveTrailingEnum) resolveTrailingEnum();
  await startHangP;
  sandbox.navigator.mediaDevices.enumerateDevices = origEnum;

  await startCall();
  assert.ok(S.startupTimer !== null, 'startupTimer was not armed during connecting');
  assert.equal(getEl('video').disabled, true, 'Camera checkbox not disabled while connecting!');
  const wsSt = createdWs[createdWs.length - 1];
  await wsSt.onmessage({ data: JSON.stringify({ type: 'ready', session_id: 'ws_st_ok', instance_id: 'inst_live', reset_generation: 2, input_rate: 16000, video: false }) });
  assert.equal(S.startupTimer, null, 'startupTimer was not cleared on ready');
  assert.equal(getEl('video').disabled, true, 'Camera checkbox re-enabled during active call!');
  await endCall();
  assert.equal(getEl('video').disabled, false, 'Camera checkbox stayed disabled after endCall!');

  // (s) R7 P1-13 & Add-P1-2 & New P1: ACK-before-HTTP idempotency, terminal error clears thinking, empty photo capture rejected
  await startCall();
  const wsIdem = createdWs[createdWs.length - 1];
  await wsIdem.onmessage({ data: JSON.stringify({ type: 'ready', session_id: 'ws_idem', instance_id: 'inst_live', reset_generation: 2, input_rate: 16000, video: false }) });
  // Turn error settles matching S.thinking
  await wsIdem.onmessage({ data: JSON.stringify({ type: 'state', state: 'thinking', turn: 71, instance_id: 'inst_live', reset_generation: 2 }) });
  assert.equal(S.thinking, true);
  await wsIdem.onmessage({ data: JSON.stringify({ type: 'error', turn: 71, terminal: true, error: 'upstream_err', instance_id: 'inst_live', reset_generation: 2 }) });
  assert.equal(S.thinking, false, 'Terminal turn error did not clear S.thinking!');

  // Unique rst_ tag + ACK before late HTTP 200 does NOT clear post-ACK playback a second time
  let resolveLateResetHttp;
  fetchHandler = async (u, opts) => {
    if (String(u).includes('/api/reset')) {
      const body = JSON.parse(opts.body);
      return new Promise(res => {
        resolveLateResetHttp = () => res({ ok: true, status: 200, json: async () => ({ ok: true, instance_id: 'inst_live', reset_generation: 3, state_version: 30, reset_op_id: body.reset_op_id }) });
      });
    }
    return { ok: true, status: 200, json: async () => ({ ok: true, instance_id: 'inst_live', reset_generation: 3, state_version: 30, dag: { task_state: 'IDLE', nodes: [] }, hardware: {}, iot_devices: [] }) };
  };
  const resetHttpP = getEl('btn-reset').onclick();
  await new Promise(r => setTimeout(r, 5));
  const opTag = S.pendingResetOpId;
  assert.ok(/^rst_[a-z0-9]+_[a-z0-9]+_\d+$/.test(opTag), `Expected per-tab unique resetOpTag, got ${opTag}`);
  await wsIdem.onmessage({ data: JSON.stringify({ type: 'reset_ack', instance_id: 'inst_live', reset_generation: 3, state_version: 29, reset_op_id: opTag, session_id: 'ws_idem' }) });
  assert.equal(S.wsResetPending, false);
  // Simulate post-ACK turn starting before late HTTP reset resolves
  S.captions.set(200, '新回合已开始');
  getEl('caption').textContent = '新回合已开始';
  let postAckClearCount = 0;
  const origPClr = S.player.clear.bind(S.player);
  S.player.clear = () => { postAckClearCount++; origPClr(); };
  resolveLateResetHttp();
  await resetHttpP;
  assert.equal(postAckClearCount, 0, 'Late HTTP reset 200 cleared post-ACK playback a second time!');
  assert.equal(getEl('caption').textContent, '新回合已开始', 'Late HTTP reset 200 overwrote post-ACK caption!');
  await endCall();

  // Empty photo capture rejected locally without posting /api/persons/register
  let regPosts = 0;
  fetchHandler = async (u) => { if (String(u).includes('/api/persons/register')) regPosts++; return { ok: true, status: 200, json: async () => ({ ok: true }) }; };
  getEl('reg-name').value = 'Alice';
  getEl('camera').videoWidth = 0;
  const origGUM = sandbox.navigator.mediaDevices.getUserMedia;
  sandbox.navigator.mediaDevices.getUserMedia = async () => { throw new Error('no cam'); };
  await getEl('btn-reg-face').onclick();
  assert.equal(regPosts, 0, 'Empty photo capture still posted /api/persons/register!');
  assert.ok(getEl('reg-msg').textContent.includes('未获取到摄像头画面'));
  sandbox.navigator.mediaDevices.getUserMedia = origGUM;
  getEl('camera').videoWidth = 640;

  // (t) R7 P0-05: 4000ms wsResetTimer timeout calls showError + endCall() and clears S.wsResetPending
  await startCall();
  const wsTimeoutCall = createdWs[createdWs.length - 1];
  await wsTimeoutCall.onmessage({ data: JSON.stringify({ type: 'ready', session_id: 'ws_to', instance_id: 'inst_live', reset_generation: 3, input_rate: 16000, video: false }) });
  let capturedReset4sCb = null;
  const origSandboxSetTimeout = sandbox.setTimeout;
  sandbox.setTimeout = (fn, ms, ...rest) => {
    if (ms === 4000) {
      capturedReset4sCb = fn;
      return 994000;
    }
    return origSandboxSetTimeout(fn, ms, ...rest);
  };
  fetchHandler = async (u, opts) => {
    if (String(u).includes('/api/reset')) {
      const body = JSON.parse(opts.body);
      return { ok: true, status: 200, json: async () => ({ ok: true, instance_id: 'inst_live', reset_generation: 4, state_version: 31, reset_op_id: body.reset_op_id }) };
    }
    return { ok: true, status: 200, json: async () => ({ ok: true, instance_id: 'inst_live', reset_generation: 4, state_version: 31, dag: { task_state: 'IDLE', nodes: [] }, hardware: {}, iot_devices: [] }) };
  };
  try {
    await getEl('btn-reset').onclick();
    assert.equal(S.wsResetPending, true, 'Expected S.wsResetPending=true before 4s timeout or ACK');
    assert.equal(typeof capturedReset4sCb, 'function', 'Expected 4000ms wsResetTimer callback to be scheduled');
    await capturedReset4sCb();
    await new Promise(r => origSandboxSetTimeout(r, 5));
    assert.equal(S.wsResetPending, false, '4000ms reset timeout did not clear S.wsResetPending');
    assert.equal(S.phase, 'idle', '4000ms reset timeout did not invoke endCall()');
    assert.equal(S.ws, null, '4000ms reset timeout left stale WS handle');
    assert.ok(getEl('error').textContent.includes('重置超时'), '4000ms reset timeout did not surface error feedback');
    assert.equal(getEl('error').hidden, false, '4000ms reset timeout error element remained hidden');
  } finally {
    sandbox.setTimeout = origSandboxSetTimeout;
    if (S.phase !== 'idle') await endCall();
  }

  // (u) R8 C-P1-02: Clicking btn-reset while idle or before ready (empty sessionId) MUST NOT POST /api/reset!
  let idleResetPosts = 0;
  fetchHandler = async (u) => {
    if (String(u).includes('/api/reset')) idleResetPosts++;
    return { ok: true, status: 200, json: async () => ({ ok: true }) };
  };
  await getEl('btn-reset').onclick();
  assert.equal(idleResetPosts, 0, 'Idle btn-reset still posted /api/reset!');
  assert.equal(getEl('error').hidden, false);
  await startCall();
  assert.equal(S.sessionId, '');
  await getEl('btn-reset').onclick();
  assert.equal(idleResetPosts, 0, 'Pre-ready btn-reset with empty sessionId posted /api/reset!');
  await endCall();

  // (v) R8 C-P1-03: WS reset_ack arriving before HTTP 200 clears caption/heard/route-badge once, late HTTP 200 skips double-cleanup
  await startCall();
  const wsAck1 = createdWs[createdWs.length - 1];
  await wsAck1.onmessage({ data: JSON.stringify({ type: 'ready', session_id: 'ws_ack1', instance_id: 'inst_live', reset_generation: 4, input_rate: 16000, video: false }) });
  getEl('caption').textContent = '旧任务字幕';
  getEl('heard').textContent = '旧识别';
  getEl('route-badge').hidden = false;
  let resolveLateHttpV;
  fetchHandler = async (u, opts) => {
    if (String(u).includes('/api/reset')) {
      const body = JSON.parse(opts.body);
      return new Promise(res => {
        resolveLateHttpV = () => res({ ok: true, status: 200, json: async () => ({ ok: true, instance_id: 'inst_live', reset_generation: 5, state_version: 41, reset_op_id: body.reset_op_id }) });
      });
    }
    return { ok: true, status: 200, json: async () => ({ ok: true, instance_id: 'inst_live', reset_generation: 5, state_version: 41, dag: { task_state: 'IDLE', nodes: [] }, hardware: {}, iot_devices: [] }) };
  };
  const resetVP = getEl('btn-reset').onclick();
  await new Promise(r => setTimeout(r, 5));
  await wsAck1.onmessage({ data: JSON.stringify({ type: 'reset_ack', instance_id: 'inst_live', reset_generation: 5, state_version: 40, reset_op_id: S.pendingResetOpId, session_id: 'ws_ack1' }) });
  assert.ok(getEl('caption').textContent.includes('长期记忆已保留'), 'WS-first reset_ack did not run visible cleanup!');
  assert.equal(getEl('heard').textContent, '', 'WS-first reset_ack left stale heard text!');
  assert.equal(getEl('route-badge').hidden, true, 'WS-first reset_ack left route-badge visible!');
  getEl('caption').textContent = '新对话已开始';
  resolveLateHttpV();
  await resetVP;
  assert.equal(getEl('caption').textContent, '新对话已开始', 'Late HTTP 200 clobbered caption after WS-first settle!');
  await endCall();

  // A matching WebSocket acknowledgement settles reset even if the HTTP response is lost.
  for (const transportRejected of [true, false]) {
    await startCall();
    const wsConfirmedReset = createdWs.at(-1);
    await wsConfirmedReset.onmessage({ data: JSON.stringify({
      type: 'ready', session_id: 'confirmed_reset', instance_id: 'inst_live',
      reset_generation: 5, input_rate: 16000, video: false,
    }) });
    fetchHandler = async (url, options) => {
      assert.equal(url, '/api/reset');
      const body = JSON.parse(options.body);
      await wsConfirmedReset.onmessage({ data: JSON.stringify({
        type: 'reset_ack', ok: true, reset_op_id: body.reset_op_id, session_id: body.session_id,
        instance_id: 'inst_live', reset_generation: 5, session_reset_gen: 1,
      }) });
      if (transportRejected) throw new TypeError('HTTP response interrupted');
      return { ok: false, status: 502 };
    };
    await getEl('btn-reset').onclick();
    assert.equal(S.wsResetPending, false);
    assert.equal(S.sessionResetGen, 1);
    assert.equal(S.phase, 'active');
    assert.equal(getEl('error').hidden, true);
    assert.match(getEl('caption').textContent, /已重置当前会话/);
    await endCall();
  }

  await startCall();
  const wsDelayedAck = createdWs.at(-1);
  await wsDelayedAck.onmessage({ data: JSON.stringify({
    type: 'ready', session_id: 'delayed_reset_ack', instance_id: 'inst_live',
    reset_generation: 5, input_rate: 16000, video: false,
  }) });
  let delayedResetBody;
  fetchHandler = async (url, options) => {
    assert.equal(url, '/api/reset');
    delayedResetBody = JSON.parse(options.body);
    throw new TypeError('HTTP response interrupted');
  };
  await getEl('btn-reset').onclick();
  assert.match(getEl('error').textContent, /重置请求失败/);
  await wsDelayedAck.onmessage({ data: JSON.stringify({
    type: 'reset_ack', ok: true, reset_op_id: delayedResetBody.reset_op_id, session_id: delayedResetBody.session_id,
    instance_id: 'inst_live', reset_generation: 5, session_reset_gen: 1,
  }) });
  assert.equal(getEl('error').hidden, true);
  assert.match(getEl('caption').textContent, /长期记忆已保留/);
  await endCall();

  // An acknowledgement for another operation advances its epoch without settling this operation.
  await startCall();
  const retryResetWs = createdWs.at(-1);
  await retryResetWs.onmessage({ data: JSON.stringify({
    type: 'ready', session_id: 'retry_reset', instance_id: 'inst_live',
    reset_generation: 5, session_reset_gen: 0, input_rate: 16000, video: false,
  }) });
  let rejectRetry;
  let currentReset;
  fetchHandler = async (url, options) => {
    assert.equal(url, '/api/reset');
    currentReset = JSON.parse(options.body);
    return new Promise((_, reject) => { rejectRetry = reject; });
  };
  const retryReset = resetButton.onclick();
  await retryResetWs.onmessage({ data: JSON.stringify({
    type: 'reset_ack', ok: true, instance_id: 'inst_live', reset_generation: 5, session_reset_gen: 1,
    session_id: 'retry_reset', reset_op_id: 'another-reset',
  }) });
  assert.equal(S.wsResetPending, true, 'The first ACK settled an unrelated retry');
  assert.equal(S.sessionResetGen, 1);
  rejectRetry(new TypeError('HTTP request interrupted'));
  await retryReset;
  assert.equal(S.phase, 'active');
  assert.equal(S.wsResetPending, true);
  assert.equal(resetButton.disabled, true);
  await retryResetWs.onmessage({ data: JSON.stringify({
    type: 'reset_ack', ok: true, instance_id: 'inst_live', reset_generation: 5, session_reset_gen: 2,
    ...currentReset,
  }) });
  assert.equal(S.wsResetPending, false);
  assert.equal(resetButton.disabled, false);
  const sentBeforeRetryPcm = retryResetWs.sent.length;
  const retryPcm = new Float32Array([0.1, -0.1]);
  capture({ samples: retryPcm, sessionResetGen: 0 });
  assert.equal(retryResetWs.sent.length, sentBeforeRetryPcm);
  capture({ samples: retryPcm, sessionResetGen: 2 });
  assert.equal(new DataView(retryResetWs.sent.at(-1)).getUint32(4, true), 2);
  await endCall();

  // An ambiguous HTTP transport error keeps media fenced until the confirmation deadline.
  await startCall();
  const wsNetErr = createdWs[createdWs.length - 1];
  await wsNetErr.onmessage({ data: JSON.stringify({ type: 'ready', session_id: 'ws_neterr', instance_id: 'inst_live', reset_generation: 5, input_rate: 16000, video: false }) });
  let capturedErrTimer = null;
  let clearedErrTimers = [];
  const origSetTO2 = sandbox.setTimeout;
  const origClrTO2 = sandbox.clearTimeout;
  sandbox.setTimeout = (fn, ms, ...rest) => {
    if (ms === 4000) { capturedErrTimer = fn; return 995001; }
    return origSetTO2(fn, ms, ...rest);
  };
  sandbox.clearTimeout = (id) => {
    if (id === 995001) clearedErrTimers.push(id);
    return origClrTO2(id);
  };
  fetchHandler = async (u) => {
    if (String(u).includes('/api/reset')) throw new Error('network reset lost');
    return { ok: true, status: 200, json: async () => ({ ok: true }) };
  };
  try {
    await getEl('btn-reset').onclick();
    assert.equal(S.wsResetPending, true);
    assert.equal(S.wsResetTimer, 995001);
    assert.equal(clearedErrTimers.length, 0);
    const beforeUnconfirmedPcm = wsNetErr.sent.length;
    capture({ samples: new Float32Array([0.1]), sessionResetGen: 0 });
    assert.equal(wsNetErr.sent.length, beforeUnconfirmedPcm);
    capturedErrTimer();
    assert.equal(S.phase, 'idle');
    assert.equal(wsNetErr.readyState, 3);
  } finally {
    sandbox.setTimeout = origSetTO2;
    sandbox.clearTimeout = origClrTO2;
    await endCall();
  }


  // (x) R9 C-P1-12: ready/reset_ack updates S.sessionResetGen and sendTextCommand stamps it on WS text_utterance
  await startCall();
  const wsSgen = createdWs[createdWs.length - 1];
  await wsSgen.onmessage({ data: JSON.stringify({ type: 'ready', session_id: 'ws_sgen', instance_id: 'inst_live', reset_generation: 5, session_reset_gen: 7, input_rate: 16000, video: false }) });
  assert.equal(S.sessionResetGen, 7);
  assert.equal(S.node.processorOptions.sessionResetGen, 7);
  await sendTextCommand('打开客厅灯');
  const sentU = JSON.parse(wsSgen.sent[wsSgen.sent.length - 1]);
  assert.equal(sentU.type, 'text_utterance');
  assert.equal(sentU.session_reset_gen, 7);
  assert.ok(Number.isSafeInteger(sentU.request_id) && sentU.request_id > 0);
  await wsSgen.onmessage({ data: JSON.stringify({ type: 'reset_ack', instance_id: 'inst_live', reset_generation: 6, session_reset_gen: 9, state_version: 50, session_id: 'ws_sgen' }) });
  assert.equal(S.sessionResetGen, 9);
  assert.equal(S.node.controlMessages.at(-1).sessionResetGen, 9);
  assert.equal(getEl('caption').textContent, '已重置当前会话。');
  const beforeLatePCM = wsSgen.sent.length;
  const pcm = new Float32Array([0.1, -0.1]);
  S.node.port.onmessage({ data: { samples: pcm, sessionResetGen: 7 } });
  assert.equal(wsSgen.sent.length, beforeLatePCM, 'Pre-reset PCM crossed the capture epoch');
  S.node.port.onmessage({ data: { samples: pcm, sessionResetGen: 9 } });
  assert.equal(new DataView(wsSgen.sent.at(-1)).getUint32(4, true), 9);
  await sendTextCommand('关掉客厅灯');
  const sentU2 = JSON.parse(wsSgen.sent[wsSgen.sent.length - 1]);
  assert.equal(sentU2.session_reset_gen, 9);
  assert.ok(sentU2.request_id > sentU.request_id);
  S.thinking = true;
  S.thinkingTurnId = 77;
  await wsSgen.onmessage({ data: JSON.stringify({
    type: 'error', request_id: sentU2.request_id, message: '指令未被接受',
    instance_id: 'inst_live', reset_generation: 6,
  }) });
  assert.equal(getEl('error').textContent, '指令未被接受');
  assert.equal(S.thinkingTurnId, 77, 'A typed command refusal must preserve an unrelated voice turn');
  await endCall();
  assert.equal(S.sessionResetGen, 0);

  // A reset-scoped command receipt settles even while conversation frames are fenced.
  await startCall();
  const wsTextReset = createdWs.at(-1);
  await wsTextReset.onmessage({ data: JSON.stringify({
    type: 'ready', session_id: 'ws_text_reset', instance_id: 'inst_live',
    reset_generation: 6, session_reset_gen: 0, input_rate: 16000, video: false,
  }) });
  const commandInput = getEl('txt-cmd');
  await sendTextCommand('查询电量');
  const resetRequest = JSON.parse(wsTextReset.sent.at(-1));
  S.wsResetPending = true;
  await wsTextReset.onmessage({ data: JSON.stringify({
    type: 'error', request_id: resetRequest.request_id, error: 'reset_in_progress', reset_generation: 6,
  }) });
  assert.equal(commandInput.value, '查询电量');
  assert.match(getEl('error').textContent, /指令未受理/);
  assert.equal(S.pendingWsText.size, 0);

  S.wsResetPending = false;
  await sendTextCommand('查询网络');
  const staleRequest = JSON.parse(wsTextReset.sent.at(-1));
  commandInput.value = '正在输入的新草稿';
  await wsTextReset.onmessage({ data: JSON.stringify({
    type: 'error', request_id: staleRequest.request_id, error: 'reset_during_dispatch', reset_generation: 6,
  }) });
  assert.equal(commandInput.value, '正在输入的新草稿');
  assert.equal(S.pendingWsText.size, 0);

  // A matching reset acknowledgement recovers missing receipts as unconfirmed.
  await sendTextCommand('查询位置');
  const pendingRequest = JSON.parse(wsTextReset.sent.at(-1));
  await wsTextReset.onmessage({ data: JSON.stringify({
    type: 'reset_ack', session_id: 'ws_text_reset', reset_generation: 7, session_reset_gen: 1,
  }) });
  assert.equal(commandInput.value, '查询位置');
  assert.match(getEl('error').textContent, /未收到指令确认/);
  assert.equal(S.pendingWsText.size, 0);
  await wsTextReset.onmessage({ data: JSON.stringify({
    type: 'input_text', request_id: pendingRequest.request_id, text: '查询位置', reset_generation: 6,
  }) });
  assert.equal(getEl('heard').textContent, '');
  assert.equal(commandInput.value, '查询位置');

  const realSetTimeout = sandbox.setTimeout;
  const previousFetchHandler = fetchHandler;
  let receiptTimeout;
  let resetDeadline;
  try {
    sandbox.setTimeout = (callback, delay, ...args) => {
      if (delay === 15000) {
        receiptTimeout = callback;
        return 0;
      }
      if (delay === 4000) {
        resetDeadline = callback;
        return -1;
      }
      return realSetTimeout(callback, delay, ...args);
    };
    await sendTextCommand('查询温度');
    const lateRequest = JSON.parse(wsTextReset.sent.at(-1));
    assert.equal(S.pendingWsText.size, 1);
    receiptTimeout();
    assert.equal(commandInput.value, '查询温度');
    assert.equal(S.pendingWsText.size, 0);
    await wsTextReset.onmessage({ data: JSON.stringify({
      type: 'input_text', request_id: lateRequest.request_id, text: '查询温度',
      reset_generation: 7, session_reset_gen: 1,
    }) });
    assert.match(getEl('heard').textContent, /查询温度/);
    assert.equal(commandInput.value, '', 'A late success must retire its untouched restored draft');

    await sendTextCommand('查询扬声器');
    const editedRequest = JSON.parse(wsTextReset.sent.at(-1));
    receiptTimeout();
    commandInput.value = '我正在编辑另一条';
    commandInput.dispatchEvent({ type: 'input' });
    commandInput.value = '查询扬声器';
    getEl('error').textContent = '另一项操作的提示';
    await wsTextReset.onmessage({ data: JSON.stringify({
      type: 'input_text', request_id: editedRequest.request_id, text: '查询扬声器',
      reset_generation: 7, session_reset_gen: 1,
    }) });
    assert.equal(commandInput.value, '查询扬声器', 'A user-edited draft belongs to the user even if its text matches');
    assert.equal(getEl('error').textContent, '另一项操作的提示');
    assert.match(getEl('heard').textContent, /查询扬声器/);

    await sendTextCommand('查询充电');
    const previousTimeout = receiptTimeout;
    await sendTextCommand('查询时间');
    const latestRequest = JSON.parse(wsTextReset.sent.at(-1));
    await wsTextReset.onmessage({ data: JSON.stringify({
      type: 'input_text', request_id: latestRequest.request_id, text: '查询时间',
      reset_generation: 7, session_reset_gen: 1,
    }) });
    previousTimeout();
    assert.equal(S.pendingWsText.size, 0);
    assert.equal(getEl('error').textContent, '');
    assert.match(getEl('heard').textContent, /查询时间/);
    assert.equal(getEl('error').hidden, true);

    // The command can reach its receipt deadline while a valid session reset is in progress.
    async function beginResetWithUnconfirmedCommand(text) {
      await sendTextCommand(text);
      const request = JSON.parse(wsTextReset.sent.at(-1));
      let body;
      let respond;
      fetchHandler = async (url, options) => {
        if (url !== '/api/reset') return initialState;
        body = JSON.parse(options.body);
        return new Promise(resolve => { respond = resolve; });
      };
      const reset = getEl('btn-reset').onclick();
      receiptTimeout();
      assert.equal(S.wsResetPending, true);
      assert.equal(S.pendingWsText.size, 1);
      assert.equal(commandInput.value, '');
      return { request, body, respond, reset };
    }
    const sendResetAck = (body, ok) => wsTextReset.onmessage({ data: JSON.stringify({
      type: 'reset_ack', instance_id: 'inst_live', reset_generation: 7,
      session_id: body.session_id, reset_op_id: body.reset_op_id, session_reset_gen: S.sessionResetGen + 1, ok,
    }) });
    const countSentCommands = () => wsTextReset.sent.filter(
      frame => typeof frame === 'string' && JSON.parse(frame).type === 'text_utterance',
    ).length;
    const priorCommands = countSentCommands();

    const succeeded = await beginResetWithUnconfirmedCommand('查询位置');
    await sendResetAck(succeeded.body, true);
    succeeded.respond({ ok: true, status: 200, json: async () => ({ ok: true }) });
    await succeeded.reset;
    assert.equal(S.pendingWsText.size, 0);
    assert.equal(commandInput.value, '查询位置');
    assert.match(getEl('error').textContent, /未收到指令确认/);

    const failed = await beginResetWithUnconfirmedCommand('查询温度');
    commandInput.value = '另一条正在编辑的草稿';
    commandInput.dispatchEvent({ type: 'input' });
    commandInput.value = '';
    commandInput.dispatchEvent({ type: 'input' });
    await sendResetAck(failed.body, false);
    failed.respond({ ok: false, status: 500 });
    await failed.reset;
    assert.equal(S.pendingWsText.size, 0);
    assert.equal(commandInput.value, '', 'A draft edited and cleared by the user must stay empty');
    assert.match(getEl('error').textContent, /重置失败.*未收到指令确认/);

    const refused = await beginResetWithUnconfirmedCommand('查询电量');
    refused.respond({ ok: false, status: 403 });
    await refused.reset;
    assert.equal(S.pendingWsText.size, 0);
    assert.equal(commandInput.value, '查询电量');
    assert.match(getEl('error').textContent, /HTTP 403.*未收到指令确认/);
    await wsTextReset.onmessage({ data: JSON.stringify({
      type: 'input_text', request_id: refused.request.request_id, text: '查询电量',
      reset_generation: 7, session_reset_gen: S.sessionResetGen,
    }) });
    assert.equal(commandInput.value, '');
    assert.match(getEl('error').textContent, /HTTP 403/);
    assert.doesNotMatch(getEl('error').textContent, /未收到指令确认/);

    const disconnected = await beginResetWithUnconfirmedCommand('查询时间');
    resetDeadline();
    disconnected.respond({ ok: false, status: 502 });
    await disconnected.reset;
    assert.equal(S.phase, 'idle');
    assert.equal(S.pendingWsText.size, 0);
    assert.equal(commandInput.value, '查询时间');
    assert.match(getEl('error').textContent, /重置超时.*未收到指令确认/);
    assert.equal(countSentCommands(), priorCommands + 4, 'Recovering drafts must never replay a command');
  } finally {
    sandbox.setTimeout = realSetTimeout;
    fetchHandler = previousFetchHandler;
    await endCall();
  }

  // (y) R9 C-P1-13: Mirrored preview left/right selection translates to raw JPEG right/left in /api/persons/register
  const regPayloads = [];
  fetchHandler = async (u, opts) => {
    if (String(u).includes('/api/persons/register')) {
      regPayloads.push(JSON.parse(opts.body));
      return { ok: true, status: 200, json: async () => ({ ok: true, person: { display_name: 'Alice' }, persons: [] }) };
    }
    return { ok: true, status: 200, json: async () => ({ ok: true }) };
  };
  getEl('camera').videoWidth = 640;
  getEl('reg-name').value = 'Alice';
  getEl('reg-side').value = '左';
  await getEl('btn-reg-face').onclick();
  assert.equal(regPayloads[0]?.side_hint, '右');
  getEl('reg-name').value = 'Bob';
  getEl('reg-side').value = '右';
  await getEl('btn-reg-face').onclick();
  assert.equal(regPayloads[1]?.side_hint, '左');
  getEl('reg-name').value = 'Carol';
  getEl('reg-side').value = '中';
  await getEl('btn-reg-face').onclick();
  assert.equal(regPayloads[2]?.side_hint, '中');

  // (z) R9 C-P1-14: Stale 401 from pre-login pollState/refreshV9Memory does not reopen auth-modal after login succeeds
  let relStale401, relMem401;
  fetchHandler = async (u) => {
    if (String(u).includes('/api/auth/login')) return { ok: true, status: 200, json: async () => ({ ok: true }) };
    if (String(u).includes('/api/state')) return new Promise(res => { relStale401 = () => res({ ok: false, status: 401, json: async () => ({}) }); });
    if (String(u).includes('/api/memory')) return new Promise(res => { relMem401 = () => res({ ok: false, status: 401, json: async () => ({}) }); });
    return { ok: true, status: 200, json: async () => ({ ok: true }) };
  };
  const pPrePoll = pollState();
  const pPreMem = refreshV9Memory();
  fetchHandler = async (u) => {
    if (String(u).includes('/api/auth/login')) return { ok: true, status: 200, json: async () => ({ ok: true }) };
    return { ok: true, status: 200, json: async () => ({ ok: true, instance_id: 'inst_live', reset_generation: 6, state_version: 51, dag: { task_state: 'IDLE', nodes: [] }, hardware: {}, iot_devices: [] }) };
  };
  getEl('auth-token-input').value = 'tok_ok';
  await getEl('auth-login-btn').onclick();
  assert.equal(getEl('auth-modal').style.display, 'none');
  relStale401();
  relMem401();
  await Promise.all([pPrePoll, pPreMem]);
  assert.equal(getEl('auth-modal').style.display, 'none', 'Stale 401 re-opened auth-modal after login!');


  // (aa) R10 C-P0-01: btn-proactive-pulse includes S.sessionId when active
  S.sessionId = 'ws_pulse_owner_1';
  let pulseSentBody = null;
  fetchHandler = async (u, opts) => {
    if (String(u).includes('/api/proactive/pulse')) {
      pulseSentBody = JSON.parse(opts.body);
      return { ok: true, status: 200, json: async () => ({ ok: true, decision: { decision: 'SILENT' }, result: { action: 'SILENT' } }) };
    }
    return { ok: true, status: 200, json: async () => ({ ok: true, instance_id: 'inst_live', reset_generation: 6, state_version: 52, v9_memory: {}, working_card: { text: '' } }) };
  };
  await getEl('btn-proactive-pulse').onclick();
  assert.equal(pulseSentBody?.session_id, 'ws_pulse_owner_1');
  S.sessionId = '';

  // (ab) R10 C-P1-07: capture sends PCM1+uint32(sgen) header and drops while wsResetPending
  await startCall();
  const wsPcmGen = createdWs[createdWs.length - 1];
  await wsPcmGen.onmessage({ data: JSON.stringify({ type: 'ready', session_id: 'ws_pg', instance_id: 'inst_live', reset_generation: 6, session_reset_gen: 4, input_rate: 16000, video: false }) });
  wsPcmGen.sent.length = 0;
  capture({ samples: new Float32Array([0.1, -0.1]), sessionResetGen: 4 }, S.generation);
  assert.equal(wsPcmGen.sent.length, 1);
  const dvH = new DataView(wsPcmGen.sent[0]);
  assert.equal(String.fromCharCode(dvH.getUint8(0), dvH.getUint8(1), dvH.getUint8(2), dvH.getUint8(3)), 'PCM1');
  assert.equal(dvH.getUint32(4, true), 4);
  S.wsResetPending = true;
  capture({ samples: new Float32Array([0.2, -0.2]), sessionResetGen: 4 }, S.generation);
  assert.equal(wsPcmGen.sent.length, 1, 'capture sent PCM during wsResetPending');
  getEl('txt-cmd').value = '还在听吗';
  await sendTextCommand(getEl('txt-cmd').value);
  assert.equal(getEl('txt-cmd').value, '还在听吗', 'Pending reset discarded the text draft');
  assert.equal(wsPcmGen.sent.length, 1, 'Pending reset sent a text command');
  S.wsResetPending = false;
  await endCall();

  // (ac) R10 C-P1-10: delayed initial HTTP response does NOT blacklist live backend established via concurrent /api/memory or WS ready
  S.serverInstanceId = '';
  S.wsAuthoritativeInstance = '';
  S.retiredInstances.clear();
  S.lastResetGeneration = -1;
  S.lastStateVersion = 0;
  let relOldState = null;
  fetchHandler = async (u) => {
    if (String(u).includes('/api/state')) {
      return new Promise(res => { relOldState = () => res({ ok: true, status: 200, json: async () => ({ ok: true, instance_id: 'inst_dead_old', reset_generation: 1, state_version: 1, dag: { task_state: 'STALE', nodes: [] }, hardware: {}, iot_devices: [] }) }); });
    }
    return { ok: true, status: 200, json: async () => ({ ok: true, instance_id: 'inst_fresh_new', reset_generation: 1, state_version: 2, memory_daemon: { alive: true, pid: 2 }, v9_memory: { generation: 1 }, working_card: { text: 'new' } }) };
  };
  const pLateState = pollState();
  await refreshV9Memory();
  assert.equal(S.serverInstanceId, 'inst_fresh_new');
  relOldState();
  await pLateState;
  assert.equal(S.retiredInstances.has('inst_fresh_new'), false, 'Delayed initial /api/state retired live inst_fresh_new!');
  assert.equal(S.serverInstanceId, 'inst_fresh_new');

  // (ad) R10 C-P1-11: voice_mute_status(muted=true) clears scheduled player queue and captions
  await startCall();
  const wsMuteClr = createdWs[createdWs.length - 1];
  await wsMuteClr.onmessage({ data: JSON.stringify({ type: 'ready', session_id: 'ws_mc', instance_id: 'inst_fresh_new', reset_generation: 2, input_rate: 16000, video: false }) });
  const epochBeforeMute = S.player.epoch;
  await wsMuteClr.onmessage({ data: JSON.stringify({ type: 'audio', instance_id: 'inst_fresh_new', reset_generation: 2, turn: 1, data: Buffer.from([0, 64, 0, 64]).toString('base64'), rate: 24000, ack: 1 }) });
  await new Promise(r => setTimeout(r, 15));
  assert.ok(S.player.pendingBytes > 0 || S.player.queuedBytes > 0 || S.player.sources.size > 0);
  await wsMuteClr.onmessage({ data: JSON.stringify({ type: 'voice_mute_status', instance_id: 'inst_fresh_new', reset_generation: 2, muted: true }) });
  assert.ok(S.player.epoch > epochBeforeMute);
  assert.equal(S.player.pendingBytes, 0);
  assert.equal(S.player.queuedBytes, 0);
  assert.equal(S.player.sources.size, 0);
  assert.equal(S.player.playing, false);

  await wsMuteClr.onmessage({ data: JSON.stringify({ type: 'voice_mute_status', instance_id: 'inst_fresh_new', reset_generation: 2, muted: false }) });
  const emergencyFrame = { instance_id: 'inst_fresh_new', reset_generation: 2, turn: 2, priority: 'P0' };
  await wsMuteClr.onmessage({ data: JSON.stringify({ ...emergencyFrame, type: 'state', state: 'thinking' }) });
  await wsMuteClr.onmessage({ data: JSON.stringify({ ...emergencyFrame, type: 'text', text: 'Emergency warning' }) });
  await wsMuteClr.onmessage({ data: JSON.stringify({ ...emergencyFrame, type: 'audio', data: Buffer.from([0, 64, 0, 64]).toString('base64'), rate: 24000, ack: 2 }) });
  await wsMuteClr.onmessage({ data: JSON.stringify({ type: 'voice_mute_status', instance_id: 'inst_fresh_new', reset_generation: 2, muted: true, emergency_turn: 2 }) });
  assert.equal(S.player.sources.size, 1);
  assert.equal(S.thinkingTurnId, 2);
  assert.equal(getEl('caption').textContent, 'Emergency warning');
  await endCall();

  // (ae) R10 C-P1-13: sendTextCommand surfaces refused pause/utterance errors when ok===false
  fetchHandler = async () => ({ ok: true, status: 200, json: async () => ({ ok: false, instance_id: 'inst_fresh_new', reset_generation: 2, state_version: 9, route: 'S_MOTION_REFLEX', pause: { ok: false, forbidden: true, error: '仅发起者可暂停', reply: '不能暂停他人任务' }, dag: { task_state: 'IDLE', nodes: [] }, hardware: {}, iot_devices: [] }) });
  await sendTextCommand('暂停');
  assert.equal(getEl('caption').textContent, '不能暂停他人任务');

  let resolveStalePersons;
  fetchHandler = async () => new Promise(resolve => { resolveStalePersons = resolve; });
  const stalePersons = refreshPersons();
  const personEpoch = { instance_id: S.serverInstanceId, reset_generation: S.lastResetGeneration };
  fetchHandler = async () => ({ ok: true, json: async () => ({ ...personEpoch, persons: [] }) });
  await refreshPersons();
  resolveStalePersons({ ok: true, json: async () => ({ ...personEpoch, persons: [{ display_name: 'Older entry' }] }) });
  await stalePersons;
  assert.equal(getEl('person-count').textContent, '0 人已注册', 'Older enrollment read restored a deleted row');

  // A lost acknowledgement can replay on a new socket without duplicating the caption.
  await startCall();
  const reminderWs = createdWs[createdWs.length - 1];
  await reminderWs.onmessage({ data: JSON.stringify({
    type: 'ready', session_id: 'notice_1', reset_generation: 2, input_rate: 16000, video: false,
  }) });
  const reminder = {
    type: 'text', text: 'Test reminder', session_reset_gen: 0,
    reminder_occurrence: 'mock-occurrence', reminder_delivery_id: 'mock-receipt-1',
  };
  await reminderWs.onmessage({ data: JSON.stringify(reminder) });
  assert.equal(getEl('caption').textContent, 'Test reminder');
  const playedReceipts = socket => socket.sent.filter(frame => typeof frame === 'string')
    .map(frame => JSON.parse(frame)).filter(frame => frame.type === 'reminder_seen');
  assert.equal(playedReceipts(reminderWs).length, 1);
  await endCall();

  await startCall();
  const reminderRetryWs = createdWs[createdWs.length - 1];
  await reminderRetryWs.onmessage({ data: JSON.stringify({
    type: 'ready', session_id: 'notice_2', reset_generation: 2, input_rate: 16000, video: false,
  }) });
  getEl('caption').textContent = 'Unrelated current caption';
  await reminderRetryWs.onmessage({ data: JSON.stringify({ ...reminder, reminder_delivery_id: 'mock-receipt-2' }) });
  assert.equal(getEl('caption').textContent, 'Unrelated current caption');
  assert.equal(playedReceipts(reminderRetryWs).length, 1);
  await endCall();

  // A login boundary removes the old view and fences outstanding requests.
  getEl('caption').textContent = 'Previous account caption';
  getEl('heard').textContent = 'Previous account input';
  getEl('txt-cmd').value = 'Previous account draft';
  getEl('debug-log').append({ textContent: 'Previous account diagnostic' });
  S.debugRows.push({ txt: 'Previous account diagnostic' });
  getEl('v9-working-card').textContent = 'Previous account memory';
  getEl('person-count').textContent = '9 人已注册';
  let finishOldAccountRead;
  fetchHandler = async () => new Promise(resolve => { finishOldAccountRead = resolve; });
  const oldAccountRead = refreshPersons();
  fetchHandler = async () => ({ ok: false, status: 401 });
  await pollState();
  assert.equal(getEl('auth-modal').hidden, false);
  assert.equal(getEl('caption').textContent, '');
  assert.equal(getEl('heard').textContent, '');
  assert.equal(getEl('txt-cmd').value, '');
  assert.equal(getEl('debug-log').children.length, 0);
  assert.equal(S.debugRows.length, 0);
  assert.equal(S.seenReminderOccurrences.size, 0);
  assert.equal(getEl('v9-working-card').textContent, '');
  assert.equal(getEl('person-count').textContent, '');

  getEl('auth-token-input').value = 'mock sign-in input';
  const refreshed = [];
  fetchHandler = async url => {
    const path = String(url);
    refreshed.push(path);
    return { ok: true, status: 200, json: async () => ({
      ok: true, instance_id: 'login_fixture', reset_generation: 0,
      persons: [], working_card: { text: 'Current account memory' },
      dag: { task_state: 'READY', nodes: [] }, hardware: {}, iot_devices: [],
    }) };
  };
  await getEl('auth-login-btn').onclick();
  await Promise.resolve();
  finishOldAccountRead({ ok: true, status: 200, json: async () => ({ persons: [{ display_name: 'Previous account person' }] }) });
  await oldAccountRead;
  assert.equal(getEl('auth-modal').hidden, true);
  assert.equal(getEl('person-count').textContent, '0 人已注册');
  assert.equal(getEl('v9-working-card').textContent, 'Current account memory');
  assert.ok(['/api/state', '/api/memory', '/api/persons'].every(path => refreshed.includes(path)));

  // An interrupted standby command retains its draft, and an old failure preserves newer input.
  let commandAttempts = 0;
  fetchHandler = async url => {
    assert.equal(String(url), '/api/utterance');
    commandAttempts++;
    throw new TypeError('network interrupted');
  };
  getEl('txt-cmd').value = '查询电量';
  await getEl('btn-send-txt').onclick();
  assert.equal(getEl('txt-cmd').value, '查询电量');
  assert.match(getEl('error').textContent, /未收到指令确认/);
  assert.equal(commandAttempts, 1);

  let rejectOldCommand;
  fetchHandler = async () => new Promise((_resolve, reject) => { rejectOldCommand = reject; });
  const oldCommand = sendTextCommand('查询温度');
  fetchHandler = async () => ({
    ok: true, status: 200, json: async () => ({ ok: true, reply: '电量 82%', snapshot_pending: true }),
  });
  await sendTextCommand('当前电量');
  getEl('txt-cmd').value = '下一条草稿';
  rejectOldCommand(new TypeError('network interrupted'));
  await oldCommand;
  assert.equal(getEl('txt-cmd').value, '下一条草稿');
  assert.equal(getEl('error').hidden, true);
  assert.equal(getEl('caption').textContent, '电量 82%');

  fetchHandler = async () => ({ ok: true, status: 200, json: async () => { throw new SyntaxError('incomplete response'); } });
  await sendTextCommand('查询位置');
  assert.equal(getEl('txt-cmd').value, '查询位置');
  assert.match(getEl('error').textContent, /未收到指令确认/);

  // A stale manual pulse and a transport error both reach the pulse error display.
  for (const [status, body, message] of [
    [409, { ok: false, error: 'stale_observation', result: { action: 'DROPPED_RESET' } }, /会话或画面已更新/],
    [503, { ok: false, error: 'authorization_retry' }, /authorization_retry/],
  ]) {
    fetchHandler = async url => {
      assert.equal(url, '/api/proactive/pulse');
      return { ok: false, status, json: async () => body };
    };
    await getEl('btn-proactive-pulse').onclick();
    assert.equal(getEl('proactive-msg').className, 'reg-msg err');
    assert.match(getEl('proactive-msg').textContent, message);
    assert.equal(getEl('auth-modal').hidden, true);
  }

  // A rejected capture from an ended call cannot start another request.
  let captureAttempts = 0;
  let rejectCapture;
  const captureRequested = new Promise(resolve => {
    sandbox.navigator.mediaDevices.getUserMedia = () => {
      captureAttempts += 1;
      return new Promise((_resolve, reject) => { rejectCapture = reject; resolve(); });
    };
  });
  try {
    const cancelledCall = startCall();
    await captureRequested;
    await endCall();
    rejectCapture(new Error('cancelled media request'));
    await cancelledCall;
    assert.equal(captureAttempts, 1);
  } finally {
    sandbox.navigator.mediaDevices.getUserMedia = origGUM;
  }

  // A late enumeration from an ended call cannot undo the next call's device selection.
  const availableDevices = [
    { kind: 'audioinput', deviceId: 'old-mic', label: 'Built-in microphone' },
    { kind: 'audioinput', deviceId: 'new-mic', label: 'USB microphone' },
    { kind: 'videoinput', deviceId: 'old-cam', label: 'Built-in camera' },
    { kind: 'videoinput', deviceId: 'new-cam', label: 'USB camera' },
  ];
  let releaseDeviceList;
  let enteredTrailingRefresh;
  const trailingRefresh = new Promise(resolve => { enteredTrailingRefresh = resolve; });
  const getMedia = sandbox.navigator.mediaDevices;
  let enumerationCount = 0;
  getMedia.enumerateDevices = () => {
    if (++enumerationCount !== 2) return Promise.resolve(availableDevices);
    return new Promise(resolve => {
      releaseDeviceList = () => resolve(availableDevices);
      enteredTrailingRefresh();
    });
  };
  const captureRequests = [];
  getMedia.getUserMedia = async ({ audio, video }) => {
    const mic = audio.deviceId.exact;
    const cam = video.deviceId.exact;
    captureRequests.push([mic, cam]);
    const track = deviceId => ({ label: deviceId, getSettings: () => ({ deviceId }), stop() {} });
    const microphone = track(mic);
    const camera = track(cam);
    return {
      getAudioTracks: () => [microphone],
      getVideoTracks: () => [camera],
      getTracks: () => [microphone, camera],
    };
  };
  try {
    getEl('video').checked = true;
    const previousCall = startCall();
    await trailingRefresh;
    assert.deepEqual(captureRequests, [['old-mic', 'old-cam']]);
    await endCall();
    for (const [id, value] of [['mic', 'new-mic'], ['cam', 'new-cam']]) {
      getEl(id).value = value;
      getEl(id).dispatchEvent({ type: 'change' });
    }
    releaseDeviceList();
    await previousCall;
    await startCall();
    assert.deepEqual(captureRequests.at(-1), ['new-mic', 'new-cam']);
  } finally {
    await endCall();
    getMedia.enumerateDevices = origEnum;
    getMedia.getUserMedia = origGUM;
  }

  // Capture fallback retains explicit selections and displays the tracks actually in use.
  const savedPreferences = { micId: S.micId, micManual: S.micManual, camId: S.camId, camManual: S.camManual };
  try {
    getEl('video').checked = true;
    getMedia.enumerateDevices = async () => availableDevices;
    S.micId = 'disconnected-mic';
    S.micManual = true;
    S.camId = 'new-cam';
    S.camManual = true;
    const deniedRequests = [];
    getMedia.getUserMedia = async ({ audio, video }) => {
      deniedRequests.push([audio.deviceId?.exact, video.deviceId?.exact]);
      throw new Error('Selected microphone is unavailable');
    };
    const callsBeforeFailure = createdWs.length;
    await startCall();
    assert.equal(createdWs.length, callsBeforeFailure);
    assert.equal(S.micId, 'disconnected-mic');
    assert.ok(deniedRequests.length > 0);
    assert.ok(deniedRequests.every(([mic, cam]) => mic === 'disconnected-mic' && cam === 'new-cam'));

    S.micManual = false;
    const fallbackRequests = [];
    getMedia.getUserMedia = async ({ audio, video }) => {
      fallbackRequests.push([audio.deviceId?.exact, video.deviceId?.exact]);
      if (audio.deviceId?.exact) throw new Error('Preferred microphone is busy');
      const track = deviceId => ({ label: deviceId, getSettings: () => ({ deviceId }), stop() {} });
      const microphone = track('new-mic');
      const camera = track('new-cam');
      return {
        getAudioTracks: () => [microphone],
        getVideoTracks: () => [camera],
        getTracks: () => [microphone, camera],
      };
    };
    await startCall();
    assert.deepEqual(fallbackRequests, [['old-mic', 'new-cam'], [undefined, 'new-cam']]);
    assert.equal(getEl('mic').value, 'new-mic');
    assert.equal(getEl('cam').value, 'new-cam');
    assert.equal(getEl('mic').disabled, true);
    assert.equal(getEl('cam').disabled, true);
    await endCall();
    assert.equal(getEl('mic').value, 'old-mic');
    assert.equal(getEl('mic').disabled, false);
  } finally {
    await endCall();
    Object.assign(S, savedPreferences);
    getMedia.enumerateDevices = origEnum;
    getMedia.getUserMedia = origGUM;
  }

  // A hardware-ended microphone closes its own call without touching a replacement.
  const microphoneHandlers = [];
  let nextTrackState = 'live';
  getMedia.getUserMedia = async () => {
    const track = {
      label: 'USB microphone',
      readyState: nextTrackState,
      getSettings: () => ({}),
      addEventListener(type, listener) {
        assert.equal(type, 'ended');
        microphoneHandlers.push(listener);
      },
      stop() { this.readyState = 'ended'; },
    };
    return {
      getAudioTracks: () => [track],
      getVideoTracks: () => [],
      getTracks: () => [track],
    };
  };
  try {
    getEl('video').checked = false;
    await startCall();
    const interrupted = createdWs.at(-1);
    await interrupted.onmessage({ data: JSON.stringify({ type: 'ready', session_id: 'interrupted', input_rate: 16000 }) });
    assert.equal(S.phase, 'active');
    microphoneHandlers[0]();
    assert.equal(S.phase, 'idle');
    assert.equal(interrupted.readyState, 3);
    assert.match(getEl('error').textContent, /麦克风已断开/);

    await startCall();
    const replacement = createdWs.at(-1);
    await replacement.onmessage({ data: JSON.stringify({ type: 'ready', session_id: 'replacement', input_rate: 16000 }) });
    microphoneHandlers[0]();
    assert.equal(S.ws, replacement);
    assert.equal(S.phase, 'active');
    await endCall();

    nextTrackState = 'ended';
    const socketCount = createdWs.length;
    await startCall();
    assert.equal(createdWs.length, socketCount, 'An already-ended track should not open a call');
    assert.equal(S.phase, 'idle');
  } finally {
    await endCall();
    getMedia.getUserMedia = origGUM;
  }

  // Call readiness does not discard a standby receipt or apply its older hardware snapshot.
  await startCall();
  const connectingSocket = createdWs.at(-1);
  let settleStandbyRequest;
  const standbyInstance = S.serverInstanceId || 'standby-instance';
  const standbyGeneration = Math.max(S.lastResetGeneration, 0);
  fetchHandler = async url => {
    assert.equal(url, '/api/utterance');
    return new Promise(resolve => { settleStandbyRequest = resolve; });
  };
  const standbyRequest = sendTextCommand('查询时间');
  await connectingSocket.onmessage({ data: JSON.stringify({
    type: 'ready', session_id: 'standby_receipt_call', instance_id: standbyInstance,
    reset_generation: standbyGeneration, input_rate: 16000, video: false,
  }) });
  const activeHardware = getEl('hw-mini').textContent;
  settleStandbyRequest({
    ok: true, status: 200, json: async () => ({
      ok: true, reply: '已接收待机指令', instance_id: standbyInstance, reset_generation: standbyGeneration,
      hardware: { power: { battery_pct: 12 } },
    }),
  });
  await standbyRequest;
  assert.equal(getEl('caption').textContent, '已接收待机指令');
  assert.equal(getEl('hw-mini').textContent, activeHardware);
  await endCall();

  // A ready socket can be reset while its audio worklet is still loading.
  await startCall();
  const resettingSocket = createdWs.at(-1);
  let finishWorklet;
  S.context.audioWorklet.addModule = () => new Promise(resolve => { finishWorklet = resolve; });
  const connectingReady = resettingSocket.onmessage({ data: JSON.stringify({
    type: 'ready', session_id: 'connecting_reset', instance_id: standbyInstance,
    reset_generation: standbyGeneration, session_reset_gen: 0, input_rate: 16000, video: false,
  }) });
  assert.equal(S.phase, 'connecting');
  let finishConnectingReset;
  let connectingResetId;
  let standbyCallsDuringReset = 0;
  fetchHandler = async (url, options) => {
    if (url === '/api/reset') {
      connectingResetId = JSON.parse(options.body).reset_op_id;
      return new Promise(resolve => { finishConnectingReset = resolve; });
    }
    if (url === '/api/utterance') standbyCallsDuringReset += 1;
    return initialState;
  };
  const connectingReset = getEl('btn-reset').onclick();
  assert.equal(S.wsResetPending, true);
  getEl('txt-cmd').value = '30分钟后提醒我喝水';
  await sendTextCommand(getEl('txt-cmd').value);
  assert.equal(standbyCallsDuringReset, 0);
  assert.equal(getEl('txt-cmd').value, '30分钟后提醒我喝水');
  await resettingSocket.onmessage({ data: JSON.stringify({
    type: 'reset_ack', reset_op_id: connectingResetId, session_id: 'connecting_reset',
    instance_id: standbyInstance, reset_generation: standbyGeneration, session_reset_gen: 1,
  }) });
  finishConnectingReset({
    ok: true, status: 200, json: async () => ({
      instance_id: standbyInstance, reset_generation: standbyGeneration, session_reset_gen: 1,
    }),
  });
  await connectingReset;
  finishWorklet();
  await connectingReady;
  await endCall();
  getEl('txt-cmd').value = '';

  // A standby receipt carries a command outcome independently of the hardware display.
  sandbox.__APP__.renderRobotState({ hardware: { power: { battery_pct: 82 } } });
  fetchHandler = async () => ({
    ok: false, status: 503, json: async () => ({ ok: false, error: 'reset_in_progress' }),
  });
  await sendTextCommand('查询状态');
  assert.match(getEl('hw-mini').textContent, /82%/);
  fetchHandler = async () => ({
    ok: true, status: 200, json: async () => ({
      ok: true, accepted: true, authentication_expired: true, snapshot_pending: true,
    }),
  });
  await sendTextCommand('打开书房的灯');
  assert.equal(getEl('auth-modal').hidden, false);
  assert.match(getEl('auth-error').textContent, /指令已受理.*会话已过期/);
  assert.equal(getEl('hw-mini').textContent, '');
  fetchHandler = async () => ({ ok: false, status: 401 });
  await pollState();
  assert.match(getEl('auth-error').textContent, /指令已受理/);

  // Polling observes a replacement login even when both accounts return HTTP 200.
  const scopeHeader = 'X-Embodied-Auth-Scope';
  const authSignal = 'vl_emb_auth_changed';
  const protectedResponse = (scope, data = {}) => ({
    ok: true,
    status: 200,
    headers: { get: name => name === scopeHeader ? scope : null },
    json: async () => data,
  });
  let browserScope = 'first-login-scope';
  let finishPriorPersons;
  let holdPersonRead = false;
  const debugHeaders = [];
  const rosterHeaders = [];
  fetchHandler = async (url, options) => {
    if (url === '/api/persons' && holdPersonRead) {
      return new Promise(resolve => { finishPriorPersons = resolve; });
    }
    if (url === '/api/persons') {
      rosterHeaders.push(options.headers);
      const persons = options.headers['X-Admin-Token'] ? [{ display_name: 'Managed profile' }] : [];
      return protectedResponse(browserScope, { instance_id: 'cookie_scope_instance', reset_generation: 0, persons });
    }
    if (url === '/api/proactive/pulse') debugHeaders.push(options.headers);
    return protectedResponse(browserScope, { instance_id: 'cookie_scope_instance', reset_generation: 0, persons: [] });
  };
  await pollState();
  assert.equal(S.authScope, browserScope);
  assert.equal(sessionValues.has('vl_emb_admin_token'), false);
  getEl('caption').textContent = 'Previous account caption';
  S.debugRows.push({ txt: 'Previous account debug history' });
  getEl('admin-token-input').value = 'temporary debug input';
  getEl('btn-save-admin-token').onclick();
  assert.equal(getEl('admin-token-input').value, '');
  assert.equal(sessionValues.size, 0);
  await getEl('btn-proactive-pulse').onclick();
  assert.equal(debugHeaders.at(-1)['X-Admin-Token'], 'temporary debug input');
  assert.equal(debugHeaders.at(-1)[scopeHeader], browserScope);
  await refreshPersons();
  assert.equal(rosterHeaders.at(-1)['X-Admin-Token'], 'temporary debug input');
  assert.equal(rosterHeaders.at(-1)[scopeHeader], browserScope);
  assert.equal(getEl('person-count').textContent, '1 人已注册');
  assert.equal(getEl('person-list').children[0].children[0].textContent, 'Managed profile');

  holdPersonRead = true;
  const oldManagementRoster = refreshPersons();
  holdPersonRead = false;
  getEl('btn-save-admin-token').onclick();
  assert.equal(getEl('person-list').children.length, 0, 'Clearing management credentials left a rendered protected row');
  finishPriorPersons(protectedResponse(browserScope, {
    instance_id: 'cookie_scope_instance', reset_generation: 0, persons: [{ display_name: 'Late managed profile' }],
  }));
  await oldManagementRoster;
  await refreshPersons();
  assert.equal(rosterHeaders.at(-1)['X-Admin-Token'], undefined);
  assert.equal(getEl('person-list').children.length, 0);
  getEl('admin-token-input').value = 'temporary debug input';
  getEl('btn-save-admin-token').onclick();

  holdPersonRead = true;
  const priorPersons = refreshPersons();
  holdPersonRead = false;
  const previousScope = browserScope;
  browserScope = 'replacement-login-scope';
  await pollState();
  finishPriorPersons(protectedResponse(previousScope, { persons: [{ display_name: 'Previous account person' }] }));
  await priorPersons;
  assert.equal(S.authScope, browserScope);
  assert.equal(S.debugRows.length, 0);
  assert.equal(getEl('caption').textContent, '');
  assert.equal(getEl('person-count').textContent, '0 人已注册');
  assert.equal(localWrites.get(authSignal), browserScope);
  await getEl('btn-proactive-pulse').onclick();
  assert.equal(debugHeaders.at(-1)['X-Admin-Token'], undefined);
  assert.equal(debugHeaders.at(-1)[scopeHeader], browserScope);

  // A cross-tab notification clears private state before a server refresh completes.
  getEl('caption').textContent = 'Current account caption';
  getEl('admin-token-input').value = 'current debug input';
  getEl('btn-save-admin-token').onclick();
  browserScope = 'third-login-scope';
  windowListeners.get('storage')({ key: authSignal, newValue: browserScope });
  assert.equal(S.authScope, '');
  assert.equal(getEl('caption').textContent, '');
  assert.equal(getEl('btn-save-admin-token').textContent, '保存');
  await pollState();
  assert.equal(S.authScope, browserScope);

  // An active call closes when the browser observes the replacement cookie.
  await startCall();
  const replacedCall = createdWs.at(-1);
  await replacedCall.onmessage({ data: JSON.stringify({
    type: 'ready', session_id: 'scope_bound_call', browser_auth_scope: browserScope,
    reset_generation: 0, input_rate: 16000, video: false,
  }) });
  assert.equal(S.phase, 'active');
  browserScope = 'replacement-during-call';
  await refreshBrowserAuth();
  assert.equal(S.authScope, browserScope);
  assert.equal(S.phase, 'idle');
  assert.equal(replacedCall.readyState, 3);

  // A shared reset clears the registry, supersedes the outstanding read and refreshes it.
  clearPrivateView('reset-test-login');
  const registryResponse = (generation, persons) => ({
    ok: true, status: 200, json: async () => ({ instance_id: 'registry-instance', reset_generation: generation, persons }),
  });
  fetchHandler = async () => registryResponse(1, [{ display_name: 'Person before reset' }]);
  await refreshPersons();
  assert.equal(getEl('person-count').textContent, '1 人已注册');
  let finishPreResetPersons;
  fetchHandler = async () => new Promise(resolve => { finishPreResetPersons = resolve; });
  const preResetPersons = refreshPersons();
  fetchHandler = async () => registryResponse(2, []);
  renderRobotState({ instance_id: 'registry-instance', reset_generation: 2, hardware: {}, dag: { nodes: [] } });
  assert.equal(getEl('person-count').textContent, '');
  assert.equal(getEl('person-list').children.length, 0);
  finishPreResetPersons(registryResponse(1, [{ display_name: 'Stale person' }]));
  await preResetPersons;
  await new Promise(resolve => setTimeout(resolve, 0));
  assert.equal(getEl('person-count').textContent, '0 人已注册');

  const memoryResponse = (instance, generation, text) => ({
    ok: true, status: 200, json: async () => ({
      instance_id: instance, reset_generation: generation, working_card: { text },
    }),
  });
  fetchHandler = async () => memoryResponse('registry-instance', 2, 'Memory before reset');
  await refreshV9Memory();
  const memoryCard = getEl('v9-working-card');
  assert.equal(memoryCard.textContent, 'Memory before reset');
  let settleOldMemory;
  fetchHandler = async () => new Promise(resolve => { settleOldMemory = resolve; });
  const oldMemory = refreshV9Memory();
  fetchHandler = async () => registryResponse(3, []);
  renderRobotState({ instance_id: 'registry-instance', reset_generation: 3, hardware: {}, dag: { nodes: [] } });
  assert.equal(memoryCard.textContent, '');
  settleOldMemory(memoryResponse('registry-instance', 2, 'Stale memory'));
  await oldMemory;
  assert.equal(memoryCard.textContent, '');
  fetchHandler = async () => memoryResponse('registry-instance', 3, 'Current memory');
  await refreshV9Memory();
  assert.equal(memoryCard.textContent, 'Current memory');
  getEl('debug-drawer').hidden = false;
  const memoryInterval = [...intervalDelays].find(([, delay]) => delay === 4000)[0];
  const periodicMemory = intervals.get(memoryInterval);
  let memoryPollCount = 0;
  let settlePeriodicMemory;
  fetchHandler = async url => {
    if (url !== '/api/memory') return registryResponse(3, []);
    memoryPollCount++;
    return new Promise(resolve => { settlePeriodicMemory = resolve; });
  };
  periodicMemory();
  periodicMemory();
  assert.equal(memoryPollCount, 1);
  settlePeriodicMemory(memoryResponse('registry-instance', 3, 'Slow successful memory'));
  await S.periodicMemoryPoll;
  assert.equal(memoryCard.textContent, 'Slow successful memory');
  periodicMemory();
  assert.equal(memoryPollCount, 2);
  settlePeriodicMemory(memoryResponse('registry-instance', 3, 'Next memory'));
  await S.periodicMemoryPoll;
  assert.equal(memoryCard.textContent, 'Next memory');
  renderRobotState({ instance_id: 'replacement-instance', reset_generation: 0, hardware: {}, dag: { nodes: [] } });
  assert.equal(memoryCard.textContent, '');

  // Permission and playback work may finish after logout without leaving any live tracks.
  getEl('camera').videoWidth = 0;
  const originalGetMedia = sandbox.navigator.mediaDevices.getUserMedia;
  const originalCreateElement = sandbox.document.createElement;
  let snapshotTracksStopped = 0;
  const snapshotStream = { getTracks: () => [{ stop: () => { snapshotTracksStopped++; } }] };
  let grantLatePermission;
  sandbox.navigator.mediaDevices.getUserMedia = () => new Promise(resolve => { grantLatePermission = resolve; });
  const pendingPermission = snapCameraJpegBase64();
  clearPrivateView('changed-during-permission');
  grantLatePermission(snapshotStream);
  assert.equal(await pendingPermission, '');
  assert.equal(snapshotTracksStopped, 1);

  let resumePlay;
  let notifyPlayEntered;
  const playEntered = new Promise(resolve => { notifyPlayEntered = resolve; });
  const tempVideo = makeEl('temporary snapshot video');
  tempVideo.play = () => {
    notifyPlayEntered();
    return new Promise(resolve => { resumePlay = resolve; });
  };
  sandbox.document.createElement = tag => tag === 'video' ? tempVideo : originalCreateElement(tag);
  sandbox.navigator.mediaDevices.getUserMedia = async () => snapshotStream;
  const pendingPlayback = snapCameraJpegBase64();
  await playEntered;
  clearPrivateView('changed-during-playback');
  assert.equal(tempVideo.srcObject, null);
  assert.equal(snapshotTracksStopped, 2);
  resumePlay();
  assert.equal(await pendingPlayback, '');
  sandbox.navigator.mediaDevices.getUserMedia = originalGetMedia;
  sandbox.document.createElement = originalCreateElement;

  console.log('PASS testAppJsBehavioralRaces');
}

await testAudioPlayerOddByteIsolation();
await testEmergencyAudioSurvivesMute();
await testAppJsBehavioralRaces();

function testCaptureWorkletDropsPartialFramesAtEpochChange() {
  let Capture;
  const emitted = [];
  const src = fs.readFileSync(new URL('../web/capture-worklet.js', import.meta.url), 'utf8');
  vm.runInNewContext(src, {
    AudioWorkletProcessor: class {
      constructor() { this.port = { postMessage: message => emitted.push(message) }; }
    },
    sampleRate: 16000,
    registerProcessor: (_name, processor) => { Capture = processor; },
  });
  const worklet = new Capture({ processorOptions: { rate: 16000, sessionResetGen: 2 } });
  worklet.process([[new Float32Array(100).fill(0.75)]]);
  worklet.port.onmessage({ data: { sessionResetGen: 3 } });
  worklet.process([[new Float32Array(220).fill(-0.5)]]);
  assert.equal(emitted.length, 0, 'The pre-reset partial frame must be discarded');
  worklet.process([[new Float32Array(100).fill(-0.5)]]);
  assert.equal(emitted.length, 1);
  assert.equal(emitted[0].sessionResetGen, 3);
  assert.ok(emitted[0].samples.every(sample => sample === -0.5));
}

testCaptureWorkletDropsPartialFramesAtEpochChange();
console.log('ALL_FRONTEND_BEHAVIORAL_TESTS_PASSED');
