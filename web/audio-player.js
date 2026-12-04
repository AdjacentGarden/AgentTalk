export function pcmBytesToFloat(bytes) {
  if (bytes.byteLength % 2) throw Error('音频数据不完整');
  const out = new Float32Array(bytes.byteLength / 2);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let i = 0; i < out.length; i++) out[i] = view.getInt16(i * 2, true) / 32768;
  return out;
}
export function rms(samples) {
  let e = 0;
  for (const x of samples) e += x * x;
  return Math.sqrt(e / Math.max(1, samples.length));
}
export class AudioPlayer {
  constructor(context, { onStart, onEnd, onCaption, onPlayed, onRaw, onGap } = {}) {
    this.context = context;
    Object.assign(this, { onStart, onEnd, onCaption, onPlayed, onRaw, onGap });
    this.cursor = 0;
    this.sources = new Map();
    this.epoch = 0;
    this.active = new Set();
    this.lastVoiceEnd = 0;
    this.lead = 0.06;
    this.lastTurn = null;
    this.queuedBytes = 0;
    this.pendingBytes = 0;
    this.chain = Promise.resolve();
    this.pending = new Set();
    this.muted = false;
  }
  enqueue(message) {
    if (!message || typeof message.data !== 'string' || !message.data.length) {
      return Promise.reject(Error('音频帧为空'));
    }
    if (this.muted && message.priority !== 'P0') return Promise.resolve();
    const bytes = Math.ceil(message.data.length * 1.5);
    if (this.pendingBytes + this.queuedBytes + bytes > 32 * 1024 * 1024)
      return Promise.reject(Error('音频缓存过大，请重新开始通话。'));
    const pending = { message, bytes };
    this.pending.add(pending);
    this.pendingBytes += bytes;
    const step = this.chain.then(async () => {
      try {
        if (!pending.message) return;
        if (this.context.state === 'suspended' || this.context.state === 'interrupted')
          await this.context.resume();
        if (pending.message) this.schedule(pending.message);
      } finally {
        this.dropPending(pending);
      }
    });
    // Isolate per-frame failures so one malformed/odd-byte PCM frame NEVER wedges subsequent frames!
    this.chain = step.catch(() => {});
    return step;
  }
  dropPending(pending) {
    if (!this.pending.delete(pending)) return;
    this.pendingBytes = Math.max(0, this.pendingBytes - pending.bytes);
    pending.message = null;
  }
  schedule(message) {
    let raw;
    try {
      raw = Uint8Array.from(atob(message.data), c => c.charCodeAt(0));
    } catch {
      throw Error('音频 Base64 编码损坏');
    }
    if (!raw.byteLength || raw.byteLength % 2 !== 0) {
      throw Error('音频数据不完整');
    }
    const samples = pcmBytesToFloat(raw), level = rms(samples);
    const rate = Number(message.rate) || 24000;
    this.onRaw?.(samples, rate);
    const buffer = this.context.createBuffer(1, samples.length, rate);
    buffer.getChannelData(0).set(samples);
    const now = this.context.currentTime;
    if (message.turn_policy === 'replace_stale' && this.lastTurn !== null && message.turn !== this.lastTurn && this.cursor - now > 1.5)
      this.clear(false);
    if (message.turn_policy === 'replace_on_new_turn' && this.lastTurn !== null && message.turn !== this.lastTurn)
      this.clear(false);
    this.lastTurn = message.turn;
    if (this.queuedBytes + samples.byteLength > 32 * 1024 * 1024)
      throw Error('音频缓存过大，请重新开始通话。');
    const at = Math.max(this.cursor, now + this.lead);
    const source = this.context.createBufferSource();
    source.buffer = buffer;
    source.connect(this.context.destination);
    const audible = level > 0.002;
    const stamp = performance.now() + (at - now) * 1000;
    const endTime = at + buffer.duration;
    let ended = false;
    this.queuedBytes += samples.byteLength;
    if (this.cursor && this.cursor < now - 0.1) this.onGap?.((now - this.cursor) * 1000);
    const timer = setTimeout(() => {
      if (ended) return;
      if (audible) {
        this.active.add(source);
        this.onStart?.(stamp, level, message);
      }
      if (message.text) this.onCaption?.(message.text, message.turn);
    }, Math.max(0, (at - now) * 1000));
    const dispose = stop => {
      if (ended) return;
      ended = true;
      clearTimeout(timer);
      this.sources.delete(source);
      this.active.delete(source);
      this.queuedBytes = Math.max(0, this.queuedBytes - samples.byteLength);
      source.onended = null;
      if (stop) {
        try { source.stop(); } catch {}
      }
      try { source.disconnect(); } catch {}
    };
    this.sources.set(source, {
      turn: message.turn, priority: message.priority, endTime, stop: () => dispose(true),
    });
    source.onended = () => {
      if (ended) return;
      dispose(false);
      this.onPlayed?.(message.ack);
      if (audible) {
        this.lastVoiceEnd = performance.now();
        this.onEnd?.(this.lastVoiceEnd, this.active.size > 0);
      }
    };
    try {
      source.start(at);
      this.cursor = endTime;
    } catch (err) {
      dispose(false);
      throw err;
    }
  }
  setMuted(muted) {
    this.muted = muted;
    if (!muted) return;
    const hasEmergencyAudio =
      [...this.pending].some(item => item.message.priority === 'P0') ||
      [...this.sources.values()].some(item => item.priority === 'P0');
    if (!hasEmergencyAudio) {
      this.clear();
      return;
    }
    this.discardMatchingAudio(item => item.priority !== 'P0');
  }
  clearTurn(turn) {
    this.discardMatchingAudio(item => item.turn === turn);
  }
  discardMatchingAudio(matches) {
    for (const item of this.pending) {
      if (matches(item.message)) this.dropPending(item);
    }
    if (!this.pending.size) this.chain = Promise.resolve();

    this.cursor = 0;
    this.lastTurn = null;
    for (const item of this.sources.values()) {
      if (matches(item)) {
        item.stop();
      } else if (item.endTime > this.cursor) {
        this.cursor = item.endTime;
        this.lastTurn = item.turn;
      }
    }
  }
  clear(cancelPending = true) {
    this.epoch++;
    if (cancelPending) {
      for (const item of this.pending) this.dropPending(item);
      this.chain = Promise.resolve();
    }
    for (const item of this.sources.values()) item.stop();
    this.cursor = 0;
    this.lastTurn = null;
  }
  get playing() {
    return this.active.size > 0;
  }
}
