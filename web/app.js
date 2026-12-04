import { AudioPlayer, rms } from './audio-player.js';

const $ = id => document.getElementById(id);
const WS_VIDEO_BACKPRESSURE_BYTES = 128000;
const VIDEO_FRAME_TIMEOUT_MS = 2500;
const WS_AUDIO_HARD_CAP_BYTES = 1024000;
const WS_TEXT_RECEIPT_TIMEOUT_MS = 15000;
const SNAPSHOT_TIMEOUT_MS = 5000;
const TEXT_COMMAND_UNCONFIRMED = '未收到指令确认，请查看当前状态后再决定是否重发';
const BROWSER_AUTH_SCOPE_HEADER = 'X-Embodied-Auth-Scope';
const AUTH_CHANGE_STORAGE_KEY = 'vl_emb_auth_changed';
const TAB_ID = (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function')
  ? crypto.randomUUID().replace(/-/g, '').slice(0, 8)
  : Math.random().toString(36).slice(2, 10);
const S = {
  phase: 'idle',
  generation: 0,
  ws: null,
  sessionId: '',
  context: null,
  stream: null,
  node: null,
  player: null,
  videoTimer: null,
  videoCapture: null,
  cameraSourceState: 'active',
  started: 0,
  input: 0,
  output: 0,
  lastAudioEnd: 0,
  captions: new Map(),
  captionTurnId: null,
  seenReminderOccurrences: new Set(),
  micId: localStorage.getItem('vl_emb_mic_id') || '',
  micManual: localStorage.getItem('vl_emb_mic_manual') === '1',
  camId: localStorage.getItem('vl_emb_cam_id') || '',
  camManual: localStorage.getItem('vl_emb_cam_manual') === '1',
  activeMicLabel: '',
  lastVoiceTs: 0,
  thinking: false,
  thinkingTurnId: null,
  commandSeq: 0,
  commandDraftRevision: 0,
  pendingWsText: new Map(),
  unconfirmedWsText: null,
  debugRows: [],
  lastEventSeq: -1,
  stateFetchEpoch: 0,
  pollSeq: 0,
  lastAppliedPollSeq: 0,
  periodicStatePoll: null,
  periodicMemoryPoll: null,
  serverInstanceId: '',
  wsAuthoritativeInstance: '',
  retiredInstances: new Set(),
  lastStateVersion: 0,
  lastMemoryStateVersion: 0,
  lastResetGeneration: -1,
  wsResetPending: false,
  wsResetTimer: null,
  resetOpId: 0,
  pendingResetOpId: '',
  localReset: null,
  settledResetOpIds: new Set(),
  startupTimer: null,
  refreshMemorySeq: 0,
  refreshPersonsSeq: 0,
  refreshPersonsTimer: null,
  cameraSnapshot: null,
  voiceMuted: false,
  sessionResetGen: 0,
  authEpoch: 0,
  authScope: '',
  authProbePending: false,
  authRequired: false,
  loginInFlight: false,
  pendingPollTimers: [],
};

function callStateIdleLabel() {
  return S.voiceMuted ? '免打扰中（说“理想同学”唤醒）' : '正在倾听';
}

function setCaption(text, turn = null) {
  $('caption').textContent = text;
  S.captionTurnId = turn;
}

function withTimeout(promise, ms, label = 'timeout') {
  let tid = null;
  return Promise.race([
    Promise.resolve(promise),
    new Promise((_, reject) => { tid = setTimeout(() => reject(new Error(label)), ms); }),
  ]).finally(() => { if (tid) clearTimeout(tid); });
}

function invalidatePersonRegistry() {
  S.refreshPersonsSeq += 1;
  $('person-list')?.replaceChildren();
  if ($('person-count')) $('person-count').textContent = '';
  if (S.refreshPersonsTimer !== null) return;
  S.refreshPersonsTimer = setTimeout(() => {
    S.refreshPersonsTimer = null;
    void refreshPersons();
  }, 0);
}

function clearRenderedMemory() {
  const card = $('v9-working-card');
  if (card) card.textContent = '';
}

function advanceSharedResetGeneration(generation, refreshRegistry = true) {
  if (!Number.isFinite(generation) || generation <= S.lastResetGeneration) return false;
  const wasEstablished = S.lastResetGeneration >= 0;
  S.lastResetGeneration = generation;
  S.lastStateVersion = 0;
  S.lastMemoryStateVersion = 0;
  if (wasEstablished) {
    clearRenderedMemory();
    if (refreshRegistry) invalidatePersonRegistry();
  }
  return true;
}

function syncServerInstance(instId, fromWs = false, expectedInitialInst = null) {
  const id = String(instId || '').trim();
  if (!id) return true;
  if (fromWs) {
    S.wsAuthoritativeInstance = id;
    S.retiredInstances.delete(id);
  } else {
    if (S.wsAuthoritativeInstance && S.wsAuthoritativeInstance !== id) return false;
    if (S.retiredInstances.has(id)) return false;
    if (expectedInitialInst !== null && expectedInitialInst === '' && S.serverInstanceId && S.serverInstanceId !== id) {
      return false;
    }
    if ((S.phase === 'active' || S.ws?.readyState === 1) && S.serverInstanceId && S.serverInstanceId !== id) {
      return false;
    }
  }
  if (S.serverInstanceId && S.serverInstanceId !== id) {
    if (!S.wsAuthoritativeInstance || S.serverInstanceId !== S.wsAuthoritativeInstance) {
      S.retiredInstances.add(S.serverInstanceId);
      if (S.retiredInstances.size > 16) {
        const first = S.retiredInstances.values().next().value;
        if (first) S.retiredInstances.delete(first);
      }
    }
    S.lastResetGeneration = -1;
    S.lastStateVersion = 0;
    S.lastMemoryStateVersion = 0;
    S.lastEventSeq = -1;
    clearRenderedMemory();
    invalidatePersonRegistry();
  }
  S.serverInstanceId = id;
  return true;
}

function acceptHttpSnapshot(d) {
  if (!d || typeof d !== 'object') return false;
  const instId = d.instance_id || d.server_instance_id;
  if (instId && !syncServerInstance(instId, false)) return false;
  if (d.reset_generation != null && Number.isFinite(Number(d.reset_generation))) {
    const rg = Number(d.reset_generation);
    if (rg < S.lastResetGeneration) return false;
    advanceSharedResetGeneration(rg);
  }
  if (d.state_version != null && Number.isFinite(Number(d.state_version))) {
    const sv = Number(d.state_version);
    if (sv < S.lastStateVersion) return false;
    S.lastStateVersion = sv;
  }
  return true;
}

function syncWsMediaEpoch(m, localPlayer) {
  const prevInst = S.serverInstanceId;
  if (m.instance_id && !syncServerInstance(m.instance_id, true)) return false;
  const instChanged = Boolean(m.instance_id && prevInst && String(m.instance_id).trim() !== prevInst);
  let genAdvanced = false;
  if (m.reset_generation != null && Number.isFinite(Number(m.reset_generation))) {
    const rg = Number(m.reset_generation);
    if (rg < S.lastResetGeneration) return false;
    genAdvanced = advanceSharedResetGeneration(rg);
  }
  if (instChanged || genAdvanced) {
    localPlayer?.clear();
    S.captions.clear();
    S.output = 0;
    S.lastAudioEnd = 0;
  }
  return true;
}

function acceptWsFrame(m) {
  if (!m || typeof m !== 'object') return false;
  if (m.instance_id && S.retiredInstances.has(String(m.instance_id).trim())) return false;
  if (m.type === 'ready' || m.type === 'reset_ack') return true;
  if (S.wsResetPending && ['audio', 'text', 'turn_end', 'input_text', 'gate_debug', 'route_debug', 'state', 'cancel', 'vision_status', 'robot_event', 'robot_state', 'voice_mute_status', 'error'].includes(m.type)) {
    return false;
  }
  if (m.reset_generation != null && Number.isFinite(Number(m.reset_generation)) && Number(m.reset_generation) < S.lastResetGeneration) {
    return false;
  }
  return true;
}

let adminCredential = null;
try { globalThis.sessionStorage?.removeItem('vl_emb_admin_token'); } catch {}

function getAdminHeaders(extra = {}) {
  const headers = { ...extra };
  if (adminCredential && adminCredential.scope === S.authScope) headers['X-Admin-Token'] = adminCredential.token;
  return headers;
}

if ($('btn-save-admin-token')) {
  $('btn-save-admin-token').onclick = () => {
    const input = $('admin-token-input');
    const token = (input?.value || '').trim();
    if (token && !S.authScope) {
      showError('请先登录再保存管理员口令');
      return;
    }
    adminCredential = token ? { scope: S.authScope, token } : null;
    if (input) input.value = '';
    $('btn-save-admin-token').textContent = token ? '已保存' : '保存';
    showError('');
    invalidatePersonRegistry();
  };
}

const isContinuity = l => /iphone|ipad|continuity|连续互通/i.test(l || '');
const isBuiltin = l => /macbook|built-in|facetime|内建|内置/i.test(l || '');
const isVirtualAlias = id => id === 'default' || id === 'communications';

function pickPreferredDevice(devs, savedId, manual) {
  if (manual && savedId) return savedId;
  if (!devs.length) return '';
  const builtin = devs.find(d => !isVirtualAlias(d.deviceId) && isBuiltin(d.label) && !isContinuity(d.label));
  if (builtin) return builtin.deviceId;
  const nonCont = devs.find(d => !isVirtualAlias(d.deviceId) && !isContinuity(d.label) && d.label);
  if (nonCont) return nonCont.deviceId;
  const nonContAny = devs.find(d => !isContinuity(d.label));
  if (nonContAny) return nonContAny.deviceId;
  return devs[0].deviceId || '';
}

function showError(msg) {
  $('error').textContent = msg || '';
  $('error').hidden = !msg;
}

function finishWsTextRequest(requestId) {
  const pending = S.pendingWsText.get(requestId);
  if (pending) {
    clearTimeout(pending.timer);
    S.pendingWsText.delete(requestId);
  }
  return pending;
}

function clearPendingWsText(beforeSessionGen = Infinity, includeTimedOut = false) {
  let latest;
  for (const [requestId, pending] of S.pendingWsText) {
    if (pending.sessionResetGen < beforeSessionGen || (includeTimedOut && pending.timedOut)) {
      finishWsTextRequest(requestId);
      if (requestId === S.commandSeq) latest = pending;
    }
  }
  return latest;
}

function restoreCommandDraft({ text, requestId, draftRevision }) {
  const input = $('txt-cmd');
  if (requestId !== S.commandSeq || draftRevision !== S.commandDraftRevision || input.value) return false;
  input.value = text;
  return true;
}

function markWsTextUnconfirmed(pending) {
  if (!pending || pending.requestId !== S.commandSeq) return false;
  S.unconfirmedWsText = {
    requestId: pending.requestId,
    sessionResetGen: pending.sessionResetGen,
    restoredDraft: restoreCommandDraft(pending) ? pending.text : null,
  };
  return true;
}

function appendUnconfirmedCommandNotice(message) {
  return message ? message + '。' + TEXT_COMMAND_UNCONFIRMED : TEXT_COMMAND_UNCONFIRMED;
}

function clearPrivateView(nextAuthScope = '') {
  S.authEpoch += 1;
  cancelCameraSnapshot();
  if (S.refreshPersonsTimer !== null) {
    clearTimeout(S.refreshPersonsTimer);
    S.refreshPersonsTimer = null;
  }
  S.authScope = nextAuthScope || '';
  S.stateFetchEpoch += 1;
  S.lastAppliedPollSeq = S.pollSeq;
  S.lastEventSeq = -1;
  S.lastResetGeneration = -1;
  S.lastStateVersion = 0;
  S.lastMemoryStateVersion = 0;
  S.serverInstanceId = '';
  S.retiredInstances.clear();
  S.captions.clear();
  S.seenReminderOccurrences.clear();
  S.debugRows.length = 0;
  S.settledResetOpIds.clear();
  S.localReset = null;
  for (const timer of S.pendingPollTimers) clearTimeout(timer);
  S.pendingPollTimers = [];
  clearPendingWsText();
  S.unconfirmedWsText = null;
  if (S.phase !== 'idle' || S.ws || S.stream || S.context) void endCall();
  adminCredential = null;
  if ($('btn-save-admin-token')) $('btn-save-admin-token').textContent = '保存';
  for (const id of ['txt-cmd', 'reg-name', 'reg-side', 'proactive-input', 'admin-token-input']) {
    const field = $(id);
    if (field) field.value = '';
  }
  for (const id of ['caption', 'vis-badge', 'spk-badge', 'route-badge', 'person-count', 'reg-msg', 'proactive-msg',
    'dag-rejected', 'dag-epoch', 'hw-mini', 'hw-overall', 'hw-bat', 'hw-mob', 'hw-pos', 'hw-lock',
    'hw-act', 'hw-temp', 'v9-daemon-badge', 'v9-working-card']) {
    const field = $(id);
    if (field) field.textContent = '';
  }
  for (const id of ['active-strip', 'iot-row', 'dag-nodes', 'person-list', 'debug-log']) {
    $(id)?.replaceChildren();
  }
  for (const id of ['route-badge', 'vis-badge', 'spk-badge', 'dag-rejected']) {
    const badge = $(id);
    if (badge) badge.hidden = true;
  }
  setHeard('', false);
  setDrawerOpen(false);
  showError('');
  $('conn-dot')?.classList.add('offline');
}

function showAuthModal(msg = '') {
  if (!S.authRequired) {
    S.authRequired = true;
    clearPrivateView();
  }
  const modal = $('auth-modal');
  if (!modal) return;
  modal.hidden = false;
  if (modal.style) modal.style.display = 'flex';
  if ($('auth-error')) $('auth-error').textContent = msg || '';
}

function clearResetMediaView() {
  S.voiceMuted = false;
  S.player?.setMuted(false);
  S.player?.clear();
  S.captions.clear();
  S.output = 0;
  S.lastAudioEnd = 0;
  S.thinking = false;
  S.thinkingTurnId = null;
  if ($('call-state')) $('call-state').textContent = callStateIdleLabel();
}

function settleResetOp({ opId = '', clearPending = false, clearTimer = false, applyVisibleCleanup = false, showSuccess = true } = {}) {
  const samePending = !opId || !S.pendingResetOpId || S.pendingResetOpId === opId;
  const localSessionReset = Boolean(opId && (S.pendingResetOpId === opId || S.localReset?.id === opId));
  if (clearTimer && samePending && S.wsResetTimer) {
    clearTimeout(S.wsResetTimer);
    S.wsResetTimer = null;
  }
  if (clearPending && samePending) {
    S.wsResetPending = false;
    S.pendingResetOpId = '';
    $('btn-reset').disabled = false;
  }
  if (applyVisibleCleanup && (!opId || !S.settledResetOpIds.has(opId))) {
    if (opId) {
      S.settledResetOpIds.add(opId);
      if (S.settledResetOpIds.size > 32) {
        S.settledResetOpIds.delete(S.settledResetOpIds.values().next().value);
      }
    }
    clearResetMediaView();
    if ($('caption')) {
      const resetCaption = localSessionReset ? '已重置当前会话（长期记忆已保留）。' : '已重置当前会话。';
      setCaption(showSuccess ? resetCaption : '');
    }
    setHeard('', false);
    if ($('route-badge')) $('route-badge').hidden = true;
  }
}

function hideAuthModal() {
  S.authRequired = false;
  const modal = $('auth-modal');
  if (!modal) return;
  modal.hidden = true;
  if (modal.style) modal.style.display = 'none';
  if ($('auth-error')) $('auth-error').textContent = '';
}

function refreshProtectedViews() {
  void pollState();
  void refreshV9Memory();
  void refreshPersons();
}

function signalBrowserAuthChange() {
  if (!S.authScope) return;
  try { localStorage.setItem(AUTH_CHANGE_STORAGE_KEY, S.authScope); } catch {}
}

function observeBrowserAuthScope(scope) {
  if (!scope || scope === S.authScope) return true;
  if (!S.authScope) {
    S.authScope = scope;
    return true;
  }
  clearPrivateView(scope);
  hideAuthModal();
  signalBrowserAuthChange();
  refreshProtectedViews();
  return false;
}

async function requestBrowserApi(url, options) {
  const authEpoch = S.authEpoch;
  if (S.authScope && (options?.headers?.['X-Admin-Token'] || (options?.method && options.method !== 'GET'))) {
    options = { ...options, headers: { ...options.headers, [BROWSER_AUTH_SCOPE_HEADER]: S.authScope } };
  }
  const response = await fetch(url, options);
  if (authEpoch === S.authEpoch && !options?.signal?.aborted) {
    observeBrowserAuthScope(response.headers?.get(BROWSER_AUTH_SCOPE_HEADER));
  }
  return response;
}

async function requestBrowserSnapshot(path, headers = {}) {
  const abort = new AbortController();
  try {
    const read = async () => {
      const response = await requestBrowserApi(path, { cache: 'no-store', headers, signal: abort.signal });
      return { response, data: response.ok ? await response.json() : null };
    };
    return await withTimeout(read(), SNAPSHOT_TIMEOUT_MS, 'snapshot timeout');
  } finally {
    abort.abort();
  }
}

async function refreshBrowserAuth() {
  if (S.authProbePending) return;
  S.authProbePending = true;
  const authEpoch = S.authEpoch;
  const options = { cache: 'no-store' };
  if (typeof AbortSignal !== 'undefined' && AbortSignal.timeout) options.signal = AbortSignal.timeout(4000);
  try {
    const response = await requestBrowserApi('/api/auth/me', options);
    if (authEpoch !== S.authEpoch || !response.ok) return;
    const data = await response.json();
    if (authEpoch === S.authEpoch && data.authenticated === false && !S.authRequired)
      showAuthModal('会话已过期，请重新登录');
  } catch {
  } finally {
    S.authProbePending = false;
  }
}

window.addEventListener?.('storage', event => {
  if (event.key !== AUTH_CHANGE_STORAGE_KEY || !event.newValue || event.newValue === S.authScope) return;
  clearPrivateView();
  refreshProtectedViews();
});
window.addEventListener?.('focus', () => void refreshBrowserAuth());

async function submitAuthLogin() {
  if (S.loginInFlight) return;
  const inp = $('auth-token-input');
  const errEl = $('auth-error');
  const token = (inp?.value || '').trim();
  if (!token) {
    if (errEl) errEl.textContent = '请输入访问令牌';
    return;
  }
  S.loginInFlight = true;
  try {
    const r = await fetch('/api/auth/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ token }),
    });
    const d = await r.json().catch(() => ({}));
    if (!r.ok || !d.ok) {
      if (errEl) errEl.textContent = `认证失败 (HTTP ${r.status})`;
      return;
    }
    if (inp) inp.value = '';
    clearPrivateView(r.headers?.get(BROWSER_AUTH_SCOPE_HEADER));
    hideAuthModal();
    signalBrowserAuthChange();
    refreshProtectedViews();
  } catch (e) {
    if (errEl) errEl.textContent = `认证请求失败: ${e?.message || e}`;
  } finally {
    S.loginInFlight = false;
  }
}
if ($('auth-login-btn')) $('auth-login-btn').onclick = submitAuthLogin;
if ($('auth-token-input')) {
  $('auth-token-input').onkeydown = e => { if (e.key === 'Enter') void submitAuthLogin(); };
}

function setHeard(text, muted = false) {
  $('heard').textContent = text || '';
  $('heard').classList.toggle('muted', muted);
}

function setMicMeter(text, warn = false, show = false) {
  const el = $('mic-meter');
  el.textContent = text;
  el.classList.toggle('warn', warn);
  el.hidden = !show;
}

function nowStr() {
  const d = new Date();
  return [d.getHours(), d.getMinutes(), d.getSeconds()].map(n => String(n).padStart(2, '0')).join(':');
}

function pushDebugRow(tagClass, tagText, txt, meta) {
  S.debugRows.unshift({ ts: nowStr(), tagClass, tagText, txt, meta });
  if (S.debugRows.length > 24) S.debugRows.pop();
  const box = $('debug-log');
  box.replaceChildren();
  for (const r of S.debugRows) {
    const row = document.createElement('div');
    row.className = 'log-row';
    const tag = document.createElement('span');
    tag.className = `tag ${r.tagClass}`;
    tag.textContent = `${r.ts} ${r.tagText}`;
    const body = document.createElement('span');
    body.textContent = r.txt;
    const m = document.createElement('span');
    m.className = 'log-meta';
    m.textContent = r.meta || '';
    row.append(tag, body, m);
    box.append(row);
  }
}

const ROUTE_LABEL = {
  CHAT_OR_LIVE_VISION: '对话',
  HW_STATE_FAST_QUERY: '硬件状态',
  EMBODIED_SKILL_DAG: '技能执行',
  S_MOTION_REFLEX: '急停/反射',
};

// --- Drawer toggle (hidden by default for clean minimal UI) ---
function setDrawerOpen(open) {
  $('debug-drawer').hidden = !open;
  $('btn-drawer').classList.toggle('active', open);
}
$('btn-drawer').onclick = () => setDrawerOpen($('debug-drawer').hidden);
$('btn-close-drawer').onclick = () => setDrawerOpen(false);

// --- Render Hardware, IoT & Active Skills ---
function renderRobotState(data, fromWs = false, expectedInitialInst = null) {
  if (!data) return;
  if (data.instance_id && !syncServerInstance(data.instance_id, fromWs, expectedInitialInst)) return;
  if (data.reset_generation != null) {
    const rg = Number(data.reset_generation);
    if (Number.isFinite(rg)) {
      if (rg < S.lastResetGeneration) return;
      advanceSharedResetGeneration(rg);
    }
  }
  if (data.state_version != null) {
    const sv = Number(data.state_version);
    if (Number.isFinite(sv)) {
      if (sv < S.lastStateVersion) return;
      S.lastStateVersion = sv;
    }
  }
  const hw = data.hardware || {};
  const pwr = hw.power || {};
  const mob = hw.mobility || {};
  const act = hw.actuators || {};
  const sens = hw.sensors_and_compute || {};
  const conn = hw.connectivity || {};
  const pose = mob.pose || {};
  const pct = Math.round(pwr.battery_pct ?? 0);
  const room = pose.known_room || '未知';

  const faults = [];
  if (mob.wheels_inhibited) faults.push('底轮锁止');
  if (mob.nav_stack_state === 'SAFE_STOP' || mob.nav_stack_state === 'FAULT') faults.push('急停保护');
  if (pct <= 10 && !pwr.charging) faults.push('极低电');
  if ((sens.npu_main_temp_c ?? 50) >= 85) faults.push('过热');
  if (sens.front_cam_ok === false) faults.push('前摄离线');
  if (sens.lidar_ok === false) faults.push('雷达离线');

  // Calm single-line top status pill
  const mini = $('hw-mini');
  const dot = $('conn-dot');
  dot.classList.remove('offline', 'alert');
  if (faults.length) {
    mini.textContent = `${room} · 电量 ${pct}% · ${faults.join(' / ')}`;
    mini.classList.add('alert');
    dot.classList.add('alert');
  } else {
    mini.textContent = `${room} · 电量 ${pct}% · 正常`;
    mini.classList.remove('alert');
  }

  // Drawer hardware details
  const overall = $('hw-overall');
  if (faults.length) {
    overall.textContent = faults.join(' · ');
    overall.className = 'badge badge-danger';
  } else if (pct <= 20 || conn.mijia_iot_ok === false || (sens.disk_free_gb ?? 10) < 2) {
    overall.textContent = '轻微提醒';
    overall.className = 'badge badge-warn';
  } else {
    overall.textContent = '健康就绪';
    overall.className = 'badge badge-ok';
  }

  $('hw-bat').textContent = `${pct}% · ${pwr.voltage_v ?? 0}V${pwr.charging ? ' (充电中)' : ''}`;
  $('hw-mob').textContent = `${mob.nav_stack_state || 'NAVIGATION'} · ${mob.motion_mode || 'IDLE'}`;
  $('hw-pos').textContent = `${room} (${pose.x ?? 0}, ${pose.y ?? 0})`;
  $('hw-lock').textContent = mob.wheels_inhibited ? '已锁定' : '未锁定';
  $('hw-act').textContent = `头 ${act.head_pitch_deg ?? 0}° · 投影 ${act.projector_power || 'off'}`;
  $('hw-temp').textContent = `NPU ${sens.npu_main_temp_c ?? 50}℃ · 磁盘 ${sens.disk_free_gb ?? 0}GB`;

  // Compact active strip under caption (only clean room + lights + running tasks)
  const strip = $('active-strip');
  strip.replaceChildren();
  const dag = data.dag || {};
  const nodes = dag.nodes || [];
  for (const n of nodes) {
    if (n.status === 'RUNNING' || n.status === 'PENDING') {
      const ch = document.createElement('span');
      ch.className = 'status-chip running';
      ch.textContent = `执行中 · ${n.title || n.tool}`;
      strip.append(ch);
    }
  }
  const iotBox = $('iot-row');
  iotBox.replaceChildren();
  for (const d of (data.iot_devices || [])) {
    const highRisk = !d.reversible || d.risk_level !== 'low';
    const el = document.createElement('span');
    el.className = `iot-pill ${highRisk ? 'risk' : (d.power === 'on' ? 'on' : '')}`;
    el.textContent = highRisk ? `${d.display_name} (禁控)` : `${d.display_name}: ${d.power === 'on' ? '开' : '关'}`;
    iotBox.append(el);

    if (!highRisk) {
      const ch = document.createElement('span');
      ch.className = `status-chip ${d.power === 'on' ? 'on' : ''}`;
      ch.textContent = `${d.display_name} ${d.power === 'on' ? '开' : '关'}`;
      strip.append(ch);
    }
  }

  // Drawer DAG list
  $('dag-epoch').textContent = dag.task_state || 'IDLE';
  const nodesBox = $('dag-nodes');
  nodesBox.replaceChildren();
  if (!nodes.length) {
    nodesBox.innerHTML = '<div class="empty">暂无运行中任务</div>';
  } else {
    for (const n of nodes) {
      const item = document.createElement('div');
      item.className = `dag-item st-${n.status}`;
      const tl = document.createElement('span');
      tl.textContent = n.title || n.tool;
      const st = document.createElement('span');
      st.className = 'dag-st';
      st.textContent = n.status;
      item.append(tl, st);
      nodesBox.append(item);
    }
  }

  // Safety / Hardware rejection banner
  const rej = dag.rejected || [];
  const rejBox = $('dag-rejected');
  if (rej.length) {
    rejBox.hidden = false;
    rejBox.textContent = '安全限制：' + rej.map(r => r.reason).join('；');
  } else {
    rejBox.hidden = true;
  }

  // Sync standby caption from newly emitted server events (ACK / FINAL_SUMMARY / PROACTIVE_SPEAK / HW_ALERT)
  const evs = Array.isArray(data.events) ? data.events : [];
  if (evs.length) {
    const maxSeq = Math.max(...evs.map(e => Number(e.seq || 0)));
    if (S.lastEventSeq < 0) {
      // Initial page-load sync: preserve welcome caption while recording baseline watermark
      S.lastEventSeq = maxSeq;
    } else if (maxSeq > S.lastEventSeq) {
      const fresh = evs.filter(e => Number(e.seq || 0) > S.lastEventSeq);
      S.lastEventSeq = maxSeq;
      if (S.phase !== 'active') {
        const pick = [...fresh].reverse().find(e => e.text && ['FINAL_SUMMARY', 'PROACTIVE_SPEAK', 'HW_ALERT'].includes(e.kind))
          || [...fresh].reverse().find(e => e.text && e.kind === 'ACK');
        if (pick) setCaption(pick.text);
      }
    }
  } else if (S.lastEventSeq < 0) {
    S.lastEventSeq = 0;
  }
}

async function pollState() {
  const myAuthEpoch = S.authEpoch;
  const myEpoch = S.stateFetchEpoch;
  const startInst = S.serverInstanceId;
  const mySeq = ++S.pollSeq;
  try {
    const { response: r, data } = await requestBrowserSnapshot('/api/state');
    if (myAuthEpoch !== S.authEpoch || mySeq < S.lastAppliedPollSeq) return;
    if (r.status === 401) {
      if (!S.authRequired) showAuthModal('需要访问令牌，请输入 API 或 Admin Token 登录');
      return;
    }
    if (!r.ok || myEpoch !== S.stateFetchEpoch || mySeq < S.lastAppliedPollSeq) return;
    hideAuthModal();
    S.lastAppliedPollSeq = mySeq;
    renderRobotState(data, false, startInst);
  } catch {
    if (myEpoch !== S.stateFetchEpoch || mySeq < S.lastAppliedPollSeq) return;
    $('conn-dot').classList.add('offline');
    $('hw-mini').textContent = '未连接服务';
  }
}

function pollConnection() {
  if (S.phase === 'active') {
    void refreshBrowserAuth();
  } else if (!S.periodicStatePoll) {
    S.periodicStatePoll = pollState().finally(() => { S.periodicStatePoll = null; });
  }
}

// --- Device Picker (MacBook Built-in Priority) ---
function renderDevicePicker(select, devices, preferredId, activeId, label) {
  const shownId = activeId || preferredId;
  select.replaceChildren();
  devices.forEach((device, i) => select.add(new Option(device.label || `${label} ${i + 1}`, device.deviceId)));
  if (shownId && !devices.some(device => device.deviceId === shownId)) {
    select.add(new Option(activeId ? `当前${label}` : `所选${label}不可用`, shownId));
  }
  if (shownId) select.value = shownId;
}

async function refreshDevices({ callGen = S.generation, activeAudioId = '', activeVideoId = '' } = {}) {
  if (!navigator.mediaDevices?.enumerateDevices) return;
  try {
    const all = await withTimeout(navigator.mediaDevices.enumerateDevices(), 3000, 'enumerateDevices timeout');
    if (callGen !== S.generation) return;
    const mics = all.filter(d => d.kind === 'audioinput');
    const cams = all.filter(d => d.kind === 'videoinput');
    const chosenMic = pickPreferredDevice(mics, S.micId, S.micManual);
    renderDevicePicker($('mic'), mics, chosenMic, activeAudioId, '麦克风');
    if (chosenMic) S.micId = chosenMic;

    const chosenCam = pickPreferredDevice(cams, S.camId, S.camManual);
    renderDevicePicker($('cam'), cams, chosenCam, activeVideoId, '摄像头');
    if (chosenCam) S.camId = chosenCam;
  } catch {}
}

$('mic').addEventListener('change', () => {
  S.micId = $('mic').value; S.micManual = true;
  localStorage.setItem('vl_emb_mic_id', S.micId); localStorage.setItem('vl_emb_mic_manual', '1');
});
$('cam').addEventListener('change', () => {
  S.camId = $('cam').value; S.camManual = true;
  localStorage.setItem('vl_emb_cam_id', S.camId); localStorage.setItem('vl_emb_cam_manual', '1');
});

async function acquireMediaStream(wantVideo, callGen = S.generation) {
  await refreshDevices({ callGen });
  if (callGen !== S.generation) return null;
  const qp = new URLSearchParams(window.location.search || '');
  const enableAgc = qp.get('agc') === '1';
  const enableNs = qp.get('ns') !== '0';
  const baseAudio = {
    channelCount: 1,
    echoCancellation: true,
    noiseSuppression: enableNs,
    autoGainControl: enableAgc,
  };
  const makeAudio = id => id ? { ...baseAudio, deviceId: { exact: id } } : baseAudio;
  const hdVideo = { width: { ideal: 1280 }, height: { ideal: 720 } };
  const makeVideo = (id, resolution = hdVideo) => wantVideo
    ? (id ? { ...resolution, deviceId: { exact: id } } : resolution)
    : false;
  const preferredMic = S.micId, preferredCam = S.camId;
  const manualMic = S.micManual ? preferredMic : '';
  const manualCam = S.camManual ? preferredCam : '';
  const constraints = [{ audio: makeAudio(preferredMic), video: makeVideo(preferredCam) }];
  if (preferredMic !== manualMic || (wantVideo && preferredCam !== manualCam)) {
    constraints.push({ audio: makeAudio(manualMic), video: makeVideo(manualCam) });
  }
  if (wantVideo) {
    constraints.push({ audio: makeAudio(manualMic), video: makeVideo(manualCam, { width: { ideal: 640 }, height: { ideal: 480 } }) });
  }
  let stream;
  for (const [attempt, request] of constraints.entries()) {
    try {
      stream = await navigator.mediaDevices.getUserMedia(request);
      break;
    } catch (error) {
      if (callGen !== S.generation) return null;
      if (attempt === constraints.length - 1) throw error;
    }
  }
  if (callGen !== S.generation) {
    stream.getTracks().forEach(t => t.stop());
    return null;
  }
  S.stream = stream;
  const aTrack = stream.getAudioTracks()[0], vTrack = stream.getVideoTracks()[0];
  const needMicSwap = !S.micManual && aTrack && isContinuity(aTrack.label);
  const needCamSwap = wantVideo && !S.camManual && vTrack && isContinuity(vTrack.label);
  if (needMicSwap || needCamSwap) {
    try {
      const all = await withTimeout(navigator.mediaDevices.enumerateDevices(), 3000, 'enumerateDevices timeout');
      if (callGen !== S.generation) {
        stream.getTracks().forEach(t => t.stop());
        if (S.stream === stream) S.stream = null;
        return null;
      }
      const betterMic = needMicSwap ? pickPreferredDevice(all.filter(d => d.kind === 'audioinput'), '', false) : (manualMic || aTrack?.getSettings?.().deviceId || preferredMic);
      const betterCam = needCamSwap ? pickPreferredDevice(all.filter(d => d.kind === 'videoinput'), '', false) : (manualCam || vTrack?.getSettings?.().deviceId || preferredCam);
      stream.getTracks().forEach(t => t.stop());
      if (S.stream === stream) S.stream = null;
      stream = await navigator.mediaDevices.getUserMedia({ audio: makeAudio(betterMic), video: wantVideo ? makeVideo(betterCam) : false });
      if (callGen !== S.generation) {
        stream.getTracks().forEach(t => t.stop());
        return null;
      }
      S.stream = stream;
    } catch (swapErr) {
      stream.getTracks().forEach(t => t.stop());
      if (S.stream === stream) S.stream = null;
      throw swapErr;
    }
  }
  const fa = stream.getAudioTracks()[0], fv = stream.getVideoTracks()[0];
  S.activeMicLabel = fa?.label || '麦克风';
  await refreshDevices({
    callGen,
    activeAudioId: fa?.getSettings?.().deviceId || '',
    activeVideoId: fv?.getSettings?.().deviceId || '',
  });
  if (callGen !== S.generation) {
    stream.getTracks().forEach(t => t.stop());
    if (S.stream === stream) S.stream = null;
    return null;
  }
  return stream;
}

// --- Full-Duplex Call Lifecycle ---
function advanceCaptureEpoch(value) {
  if (value == null) return false;
  const next = Number(value);
  if (!Number.isSafeInteger(next) || next <= S.sessionResetGen || next > 0xffffffff) return false;
  S.sessionResetGen = next;
  if (S.videoCapture) S.videoCapture.lastFrame = S.videoCapture.readFrame();
  S.node?.port.postMessage({ sessionResetGen: next });
  return true;
}

function capture(message, g = S.generation) {
  if (g !== S.generation || S.phase !== 'active' || S.wsResetPending || S.ws?.readyState !== 1) return;
  const samples = message?.samples;
  const sourceEpoch = message?.sessionResetGen;
  if (!samples?.length || sourceEpoch !== S.sessionResetGen) return;
  const level = rms(samples);
  S.input = level;
  if (level > 0.0005) S.lastVoiceTs = performance.now();
  // Audio ALWAYS takes strict priority over video JPEG frames; only shed PCM at extreme ceiling
  if (S.ws.bufferedAmount > WS_AUDIO_HARD_CAP_BYTES) return;
  const b = new ArrayBuffer(8 + samples.length * 2), hdr = new Uint8Array(b, 0, 8), v = new DataView(b);
  hdr[0] = 0x50; hdr[1] = 0x43; hdr[2] = 0x4d; hdr[3] = 0x31;
  v.setUint32(4, sourceEpoch, true);
  for (let i = 0; i < samples.length; i++) v.setInt16(8 + i * 2, Math.round(Math.max(-1, Math.min(1, samples[i])) * 32767), true);
  S.ws.send(b);
}

function stopVideoLoop() {
  clearInterval(S.videoTimer);
  S.videoTimer = null;
  S.videoCapture?.dispose();
  S.videoCapture = null;
}

function syncCameraSourceState() {
  if (S.wsResetPending || !S.sessionId || S.ws?.readyState !== 1) return;
  const state = S.cameraSourceState;
  if (state === 'active' && !S.videoCapture) return;
  const transition = state === 'active' ? 'resumed' : state;
  try { S.ws.send(JSON.stringify({ type: `camera_source_${transition}`, session_reset_gen: S.sessionResetGen })); } catch {}
}

function startVideoLoop(g, stream, track) {
  stopVideoLoop();
  const v = $('camera');
  const isCurrent = () => g === S.generation && S.stream === stream;
  const hideCamera = () => {
    $('media-stage').classList.remove('cam-live');
    $('live-wave-bar').hidden = true;
    $('vis-badge').hidden = true;
    if ($('spk-badge')) $('spk-badge').hidden = true;
  };
  const lost = () => {
    if (!isCurrent() || S.cameraSourceState === 'lost') return;
    S.cameraSourceState = 'lost';
    stopVideoLoop();
    if (v.srcObject === stream) v.srcObject = null;
    $('media-stage').classList.remove('cam-buffering');
    hideCamera();
    track?.stop();
    syncCameraSourceState();
    showError('摄像头已断开，语音通话仍在继续');
  };
  if (!track || track.readyState !== 'live') {
    lost();
    return;
  }
  const pausedMessage = '摄像头暂时无画面，语音通话仍在继续';
  const pause = () => {
    if (!isCurrent() || S.videoCapture !== captureState || S.cameraSourceState !== 'active') return;
    S.cameraSourceState = 'paused';
    captureState.lastFrame = captureState.readFrame();
    captureState.frameEpoch = null;
    $('media-stage').classList.add('cam-buffering');
    hideCamera();
    syncCameraSourceState();
    if ($('error').hidden) showError(pausedMessage);
  };
  let callbackId = null;
  let presentedFrames = 0;
  const rendered = () => {
    if (!isCurrent() || S.videoCapture !== captureState) return;
    presentedFrames += 1;
    callbackId = v.requestVideoFrameCallback(rendered);
  };
  const readFrame = typeof v.requestVideoFrameCallback === 'function' ? () => presentedFrames : () => {
    const quality = v.getVideoPlaybackQuality?.();
    return quality ? quality.totalVideoFrames - quality.droppedVideoFrames : 0;
  };
  const waitForFreshFrame = () => { captureState.lastFrame = readFrame(); };
  const captureState = S.videoCapture = {
    readFrame,
    lastFrame: readFrame(),
    lastFreshAt: performance.now(),
    frameEpoch: null,
    dispose() {
      if (callbackId !== null) v.cancelVideoFrameCallback?.(callbackId);
      track.removeEventListener?.('ended', lost);
      track.removeEventListener?.('mute', pause);
      track.removeEventListener?.('unmute', waitForFreshFrame);
    },
  };
  if (typeof v.requestVideoFrameCallback === 'function') callbackId = v.requestVideoFrameCallback(rendered);
  track.addEventListener?.('ended', lost);
  track.addEventListener?.('mute', pause);
  track.addEventListener?.('unmute', waitForFreshFrame);
  if (track.muted) pause();
  const c = document.createElement('canvas');
  S.videoTimer = setInterval(() => {
    if (!isCurrent() || S.videoCapture !== captureState) return;
    if (track.readyState !== 'live' || v.srcObject !== stream) {
      lost();
      return;
    }
    if (track.muted) {
      pause();
      waitForFreshFrame();
      return;
    }
    const frame = readFrame();
    const now = performance.now();
    if (frame === captureState.lastFrame || !v.videoWidth || v.readyState < 2) {
      if (now - captureState.lastFreshAt >= VIDEO_FRAME_TIMEOUT_MS) pause();
      return;
    }
    captureState.lastFrame = frame;
    captureState.lastFreshAt = now;
    if (S.phase !== 'active' || S.wsResetPending || S.ws?.readyState !== 1) return;
    if (S.cameraSourceState === 'paused') {
      S.cameraSourceState = 'active';
      syncCameraSourceState();
      if ($('error').textContent === pausedMessage) showError('');
    }
    $('media-stage').classList.remove('cam-buffering');
    $('media-stage').classList.add('cam-live');
    $('live-wave-bar').hidden = false;
    captureState.frameEpoch = S.sessionResetGen;
    // Drop video BEFORE canvas draw/JPEG encoding whenever WS buffer exceeds audio-reservation budget!
    if (S.ws.bufferedAmount > WS_VIDEO_BACKPRESSURE_BYTES) return;
    c.width = Math.min(1280, v.videoWidth);
    c.height = Math.round(c.width * v.videoHeight / v.videoWidth);
    c.getContext('2d').drawImage(v, 0, 0, c.width, c.height);
    const data = c.toDataURL('image/jpeg', 0.78).split(',')[1];
    if (data && data.length < 450000) S.ws.send(JSON.stringify({ type: 'video', data, session_reset_gen: S.sessionResetGen }));
  }, 165);
}

async function startCall() {
  showError('');
  const wantVideo = Boolean($('video').checked);
  if ($('video')) $('video').disabled = true;
  $('mic').disabled = true;
  $('cam').disabled = true;
  S.phase = 'connecting';
  S.thinking = false;
  S.thinkingTurnId = null;
  S.voiceMuted = false;
  S.cameraSourceState = 'active';
  settleResetOp({ clearPending: true, clearTimer: true });
  if (S.startupTimer) { clearTimeout(S.startupTimer); S.startupTimer = null; }
  const g = ++S.generation;
  S.startupTimer = setTimeout(() => {
    if (g === S.generation && S.phase === 'connecting') {
      S.startupTimer = null;
      showError('连接超时，请检查网络或重试');
      void endCall();
    }
  }, 15000);
  S.started = performance.now();
  S.lastVoiceTs = performance.now();
  S.captions.clear();
  $('call').textContent = '结束对话';
  $('call').classList.add('ending');
  $('call-state').textContent = '正在连接…';
  $('idle-hint').textContent = '正在打开麦克风与摄像头…';
  setCaption('');
  setHeard('', false);
  let localCtx = null;
  let localStream = null;
  let localWs = null;
  let localPlayer = null;
  try {
    localCtx = new AudioContext();
    S.context = localCtx;
    await localCtx.resume();
    if (g !== S.generation) {
      await localCtx.close().catch(() => {});
      return;
    }
    localStream = await acquireMediaStream(wantVideo, g);
    if (!localStream || g !== S.generation) {
      localStream?.getTracks().forEach(t => t.stop());
      await localCtx.close().catch(() => {});
      return;
    }
    S.stream = localStream;
    const microphoneTrack = localStream.getAudioTracks()[0];
    const microphoneEnded = () => {
      if (g !== S.generation || S.stream !== localStream) return;
      showError('麦克风已断开，请重新开始通话');
      void endCall();
    };
    if (!microphoneTrack || microphoneTrack.readyState === 'ended') {
      microphoneEnded();
      return;
    }
    microphoneTrack.addEventListener?.('ended', microphoneEnded, { once: true });
    localPlayer = new AudioPlayer(localCtx, {
      onStart: (_, level) => { if (g !== S.generation || S.wsResetPending) return; S.thinking = false; S.output = level; S.lastAudioEnd = 0; $('call-state').textContent = '正在回答'; },
      onEnd: (at, still) => { if (g !== S.generation) return; if (!still) { S.output = 0; S.lastAudioEnd = at; } },
      onPlayed: ack => { if (g === S.generation && ack && localWs?.readyState === 1) localWs.send(JSON.stringify({ type: 'played', ack })); },
    });
    S.player = localPlayer;
    const url = new URL('/ws', location.href);
    url.protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
    url.searchParams.set('video', wantVideo ? '1' : '0');
    url.searchParams.set('reminder_receipts', '1');
    localWs = new WebSocket(url);
    S.ws = localWs;
    localWs.onmessage = async e => {
      if (g !== S.generation) return;
      let m;
      try { m = JSON.parse(e.data); } catch { return; }
      if (Number.isSafeInteger(m?.request_id) && (m.type === 'input_text' || m.type === 'error')) {
        // Command results settle independently of the reset fence on conversation frames.
        if (m.instance_id && S.retiredInstances.has(String(m.instance_id).trim())) return;
        const pending = finishWsTextRequest(m.request_id);
        const unconfirmed = S.unconfirmedWsText;
        const late = !pending && unconfirmed?.requestId === m.request_id
          && unconfirmed.sessionResetGen === m.session_reset_gen && m.session_reset_gen === S.sessionResetGen
          && acceptWsFrame(m);
        if (m.request_id !== S.commandSeq || (!pending && !late)) return;
        if (late) S.unconfirmedWsText = null;
        if (m.type === 'error') {
          const resetMessage = {
            reset_in_progress: '会话正在重置，指令未受理',
            reset_during_dispatch: '会话已重置，指令未受理',
          }[m.error];
          if (resetMessage && pending) restoreCommandDraft(pending);
          showError(m.message || resetMessage || m.error);
          return;
        }
        if (late) {
          const input = $('txt-cmd');
          if (unconfirmed.restoredDraft !== null && input.value === unconfirmed.restoredDraft) input.value = '';
          const message = $('error').textContent;
          const notice = '。' + TEXT_COMMAND_UNCONFIRMED;
          if (message === TEXT_COMMAND_UNCONFIRMED) showError('');
          else if (message.endsWith(notice)) showError(message.slice(0, -notice.length));
        }
      }
      if (!acceptWsFrame(m)) return;
      if (m.type === 'reset_ack') {
        if (m.session_id != null && String(m.session_id) !== S.sessionId) return;
        if (m.session_reset_gen != null && Number(m.session_reset_gen) < S.sessionResetGen) return;
        if (m.reset_generation != null && Number.isFinite(Number(m.reset_generation)) && Number(m.reset_generation) < S.lastResetGeneration) {
          return;
        }
        if (m.instance_id && !syncServerInstance(m.instance_id, true)) return;
        const ackOpId = Object.prototype.hasOwnProperty.call(m, 'reset_op_id')
          ? String(m.reset_op_id || '') : S.pendingResetOpId;
        const matchesPending = !S.pendingResetOpId || ackOpId === S.pendingResetOpId;
        // A reset from another request can advance this socket's authoritative media epoch.
        const epochAdvanced = advanceCaptureEpoch(m.session_reset_gen);
        if (m.reset_generation != null) advanceSharedResetGeneration(Number(m.reset_generation));
        if (m.state_version != null && Number.isFinite(Number(m.state_version))) {
          S.lastStateVersion = Math.max(S.lastStateVersion, Number(m.state_version));
        }
        if ((matchesPending || epochAdvanced) && localWs.readyState === 1) {
          try { localWs.send(JSON.stringify({ type: 'media_epoch', session_reset_gen: S.sessionResetGen })); } catch {}
        }
        if (!matchesPending) {
          if (epochAdvanced) clearResetMediaView();
          return;
        }
        const resetSucceeded = m.ok !== false;
        const localReset = S.localReset;
        if (resetSucceeded && localReset && localReset.id === ackOpId) {
          if (localReset.error && $('error').textContent === localReset.error) showError('');
        }
        settleResetOp({
          opId: ackOpId, clearPending: true, clearTimer: true, applyVisibleCleanup: true, showSuccess: resetSucceeded,
        });
        syncCameraSourceState();
        const unconfirmed = markWsTextUnconfirmed(clearPendingWsText(S.sessionResetGen, true));
        if (!resetSucceeded) {
          const error = '重置失败，请重试';
          showError(unconfirmed ? appendUnconfirmedCommandNotice(error) : error);
        } else if (unconfirmed) {
          showError(TEXT_COMMAND_UNCONFIRMED);
        }
        $('call-state').textContent = callStateIdleLabel();
        return;
      }
      if (m.type === 'ready') {
        if (!observeBrowserAuthScope(m.browser_auth_scope)) return;
        try {
          S.sessionId = m.session_id || '';
          S.stateFetchEpoch += 1;
          S.lastAppliedPollSeq = S.pollSeq;
          S.voiceMuted = Boolean(m.voice_muted);
          localPlayer.setMuted(S.voiceMuted);
          syncServerInstance(m.instance_id, true);
          if (m.reset_generation != null) advanceSharedResetGeneration(Number(m.reset_generation));
          advanceCaptureEpoch(m.session_reset_gen);
          await localCtx.audioWorklet.addModule('/assets/capture-worklet.js');
          if (g !== S.generation) return;
          if (S.startupTimer) { clearTimeout(S.startupTimer); S.startupTimer = null; }
          const src = localCtx.createMediaStreamSource(localStream);
          const node = new AudioWorkletNode(localCtx, 'voice-lab-capture', {
            processorOptions: { rate: m.input_rate, sessionResetGen: S.sessionResetGen },
          });
          const zero = localCtx.createGain();
          zero.gain.value = 0;
          src.connect(node).connect(zero).connect(localCtx.destination);
          node.port.onmessage = ({ data }) => capture(data, g);
          S.node = node;
          S.phase = 'active';
          $('call-state').textContent = callStateIdleLabel();
          $('idle-hint').textContent = '直接开口说话即可，支持随时打断';
          $('clock').hidden = false;
          if (m.video && S.cameraSourceState !== 'lost') {
            const camEl = $('camera');
            const track = localStream.getVideoTracks()[0];
            $('media-stage').classList.add('cam-buffering');
            camEl.srcObject = localStream;
            if (track?.readyState === 'live') {
              try { await withTimeout(camEl.play(), VIDEO_FRAME_TIMEOUT_MS, 'camera playback timeout'); }
              catch { /* The frame monitor will pause until the track can present video. */ }
            }
            // Re-verify generation AFTER async camera.play() so a stopped/replaced call NEVER restarts videoTimer!
            if (g !== S.generation) {
              if (camEl.srcObject === localStream) camEl.srcObject = null;
              return;
            }
            startVideoLoop(g, localStream, track);
          }
        } catch (readyErr) {
          if (g === S.generation) {
            showError(readyErr?.message || String(readyErr));
            await endCall();
          } else {
            localStream?.getTracks().forEach(t => t.stop());
            try { localWs?.close(); } catch {}
            localPlayer?.clear();
            await localCtx?.close().catch(() => {});
          }
        }
      } else if (m.type === 'voice_mute_status') {
        if (!syncWsMediaEpoch(m, localPlayer)) return;
        S.voiceMuted = Boolean(m.muted);
        localPlayer.setMuted(S.voiceMuted);
        if (S.voiceMuted) {
          const emergencyTurn = m.emergency_turn;
          for (const turn of S.captions.keys()) {
            if (emergencyTurn == null || turn !== emergencyTurn) S.captions.delete(turn);
          }
          setCaption((S.captions.get(emergencyTurn) || '').slice(-140), emergencyTurn ?? null);
          if (emergencyTurn == null || S.thinkingTurnId !== emergencyTurn) {
            S.thinking = false;
            S.thinkingTurnId = null;
          }
          if (!localPlayer.playing) {
            S.output = 0;
            S.lastAudioEnd = 0;
          }
          setHeard('语音已进入免打扰模式', true);
        }
        if (!localPlayer.playing && !S.thinking) $('call-state').textContent = callStateIdleLabel();
      } else if (m.type === 'audio') {
        try {
          if (!syncWsMediaEpoch(m, localPlayer)) return;
          await localPlayer.enqueue(m);
        } catch (audioErr) {
          console.warn('Dropped malformed audio frame:', audioErr);
        }
      } else if (m.type === 'text') {
        if (!syncWsMediaEpoch(m, localPlayer)) return;
        if (m.reminder_occurrence && m.reminder_delivery_id) {
          if (m.session_reset_gen !== S.sessionResetGen) return;
          if (!S.seenReminderOccurrences.has(m.reminder_occurrence)) {
            S.seenReminderOccurrences.add(m.reminder_occurrence);
            if (S.seenReminderOccurrences.size > 128) {
              S.seenReminderOccurrences.delete(S.seenReminderOccurrences.values().next().value);
            }
            setCaption(m.text || '');
          }
          if (localWs.readyState === 1) {
            try {
              localWs.send(JSON.stringify({
                type: 'reminder_seen',
                reminder_occurrence: m.reminder_occurrence,
                reminder_delivery_id: m.reminder_delivery_id,
                session_reset_gen: S.sessionResetGen,
              }));
            } catch {}
          }
          return;
        }
        if (S.voiceMuted && m.priority !== 'P0') return;
        const prev = S.captions.get(m.turn) || '';
        const next = (prev + (m.text || '')).slice(-2000);
        S.captions.set(m.turn, next);
        while (S.captions.size > 16) {
          const oldest = S.captions.keys().next().value;
          if (oldest === undefined) break;
          S.captions.delete(oldest);
        }
        setCaption(next.slice(-140), m.turn ?? null);
      } else if (m.type === 'turn_end') {
        if (!syncWsMediaEpoch(m, localPlayer)) return;
        if (m.turn != null) S.captions.delete(m.turn);
        if (m.turn == null || S.thinkingTurnId == null || m.turn === S.thinkingTurnId) {
          S.thinking = false;
          S.thinkingTurnId = null;
        }
        if (!localPlayer.playing) {
          $('call-state').textContent = callStateIdleLabel();
        }
      } else if (m.type === 'state' && m.state === 'thinking') {
        if (!syncWsMediaEpoch(m, localPlayer) || (S.voiceMuted && m.priority !== 'P0')) return;
        S.thinking = true;
        S.thinkingTurnId = m.turn ?? null;
        $('call-state').textContent = '思考中…';
      } else if (m.type === 'input_text') {
        setHeard(`你说：${m.text}`, false);
        if (m.stop?.brake_committed && m.stop.cancellation !== 'cancelled') {
          const message = {
            stop_superseded: '已刹停，更新的指令已取代任务取消',
            stale_or_reset: '已刹停，任务取消已失效',
            cancel_forbidden: '已刹停，无权取消当前任务',
          }[m.stop.cancellation];
          showError(message || '已刹停，后续任务未能取消');
        }
      } else if (m.type === 'gate_debug') {
        const v = m.vision || {};
        const vb = $('vis-badge');
        const sb = $('spk-badge');
        if (v.cam_on === false) {
          vb.hidden = true;
          if (sb) sb.hidden = true;
        } else if (v.pose || v.scene) {
          vb.hidden = false;
          const tierTag = v.vis_tier && v.vis_tier !== 'HIGH' ? ` · ${v.vis_tier}` : '';
          vb.textContent = `${v.scene || ''} · ${v.pose || ''}${tierTag}`.replace(/^ · | · $/g, '');
          if (sb) {
            const spk = v.active_speaker;
            if (spk && (spk.display_name || spk.anon_id)) {
              sb.hidden = false;
              const nm = spk.display_name || spk.anon_id;
              sb.textContent = `★ ${nm}${spk.side ? ' (' + spk.side + ')' : ''}`;
            } else {
              sb.hidden = true;
            }
          }
        }
        const sc = m.scores || {};
        const probStr = ('C' in sc || 'K' in sc)
          ? `C=${(sc.C ?? 0).toFixed(2)} K=${(sc.K ?? 0).toFixed(2)} R=${(sc.R ?? 0).toFixed(2)}`
          : `A=${(sc.A ?? 0).toFixed(2)} R=${(sc.R ?? 0).toFixed(2)}`;
        const tsStr = m.task_state && m.task_state !== '无' ? `任务:${m.task_state}` : '';
        const meta = [probStr, tsStr, m.cls_ms ? `${m.cls_ms}ms` : ''].filter(Boolean).join(' | ');
        const tagCls = (m.label === 'C' || m.label === 'A') ? 'tag-A' : (m.label === 'K' ? 'tag-ROUTE' : `tag-${m.label || 'R'}`);
        pushDebugRow(tagCls, m.label || m.decision, `「${m.text || ''}」`, meta);
        if (m.decision === 'A_PURE_STOP_SILENT') {
          S.thinking = false;
          $('call-state').textContent = '正在倾听';
          setHeard(`已停播：${m.text}`, true);
        } else if (!m.probe && m.label === 'R' && m.text) {
          setHeard(`已忽略旁白：${m.text}`, true);
        }
      } else if (m.type === 'vision_status') {
        const vb = $('vis-badge');
        const sb = $('spk-badge');
        if (S.cameraSourceState !== 'active' || m.cam_on === false) {
          vb.hidden = true;
          if (sb) sb.hidden = true;
        } else {
          vb.hidden = false;
          const tierTag = m.vis_tier && m.vis_tier !== 'HIGH' ? ` · ${m.vis_tier}` : '';
          const mutTag = m.mutual_chat ? ' · 互聊' : '';
          vb.textContent = `${m.scene || ''} · ${m.pose || ''}${tierTag}${mutTag}`.replace(/^ · | · $/g, '');
          if (sb) {
            const ppl = m.people || [];
            const spk = m.active_speaker || ppl.find(x => x.registered) || ppl[0];
            if (spk && (spk.display_name || spk.anon_id)) {
              sb.hidden = false;
              const nm = spk.display_name || spk.anon_id;
              const mark = spk.is_active_speaker ? '★ ' : '';
              const cnt = ppl.length > 1 ? ` · 共${ppl.length}人` : '';
              sb.textContent = `${mark}${nm}${spk.side ? ' (' + spk.side + ')' : ''}${cnt}`;
            } else {
              sb.hidden = true;
            }
          }
        }
      } else if (m.type === 'route_debug') {
        const rb = $('route-badge');
        rb.hidden = false;
        rb.textContent = ROUTE_LABEL[m.route] || m.route;
        pushDebugRow('tag-ROUTE', ROUTE_LABEL[m.route] || m.route, `「${m.text}」`, m.reason);
        if (m.route === 'PERSON_MEMORY') void refreshPersons();
      } else if (m.type === 'robot_event') {
        const ev = m.event || {};
        pushDebugRow(ev.priority === 'P0' ? 'tag-P0' : 'tag-ROUTE', `${ev.priority || 'P1'} ${ev.kind}`, ev.text || '', '');
      } else if (m.type === 'robot_state') {
        renderRobotState(m, true);
      } else if (m.type === 'cancel') {
        if (m.reason === 'camera_source_lost') {
          if (m.turn == null || (m.session_reset_gen != null && m.session_reset_gen !== S.sessionResetGen)) return;
          if (!syncWsMediaEpoch(m, localPlayer)) return;
          localPlayer.clearTurn(m.turn);
          S.captions.delete(m.turn);
          if (S.captionTurnId === m.turn) setCaption('');
          if (m.turn === S.thinkingTurnId) {
            S.thinking = false;
            S.thinkingTurnId = null;
          }
          if (!localPlayer.playing) {
            S.output = 0;
            S.lastAudioEnd = 0;
            if (!S.thinking) $('call-state').textContent = callStateIdleLabel();
          }
          return;
        }
        if (!syncWsMediaEpoch(m, localPlayer)) return;
        if (m.turn == null || S.thinkingTurnId == null || m.turn === S.thinkingTurnId) {
          S.thinking = false;
          S.thinkingTurnId = null;
        }
        localPlayer.clear();
        S.captions.clear();
        S.output = 0;
        S.lastAudioEnd = 0;
        $('call-state').textContent = callStateIdleLabel();
        setCaption('');
      } else if (m.type === 'error') {
        showError(m.message || m.error);
        if (m.request_id != null) return;
        const errTurnOk = (m.turn == null || S.thinkingTurnId == null || m.turn === S.thinkingTurnId);
        if ((m.terminal || m.turn != null || S.thinking) && errTurnOk) {
          S.thinking = false;
          S.thinkingTurnId = null;
          if (!localPlayer.playing) {
            $('call-state').textContent = callStateIdleLabel();
          }
        }
      }
    };
    localWs.onclose = event => {
      if (g !== S.generation || S.phase === 'idle') return;
      if (event?.code === 4401) showAuthModal('会话已过期，请重新登录');
      else void endCall();
    };
    localWs.onerror = () => { if (g === S.generation) showError('连接失败，请刷新页面重试'); };
  } catch (err) {
    if (g === S.generation) {
      showError(err?.message || String(err));
      await endCall();
    } else {
      // Stale call failed: clean up ONLY its own local resources!
      localStream?.getTracks().forEach(t => t.stop());
      try { localWs?.close(); } catch {}
      localPlayer?.clear();
      if (localCtx) await localCtx.close().catch(() => {});
    }
  }
}

async function endCall() {
  const unconfirmed = clearPendingWsText();
  if (unconfirmed) {
    restoreCommandDraft(unconfirmed);
    const message = $('error').textContent;
    if (!message || unconfirmed.timedOut) showError(appendUnconfirmedCommandNotice(message));
  }
  S.generation++;
  S.unconfirmedWsText = null;
  S.phase = 'idle';
  S.thinking = false;
  S.thinkingTurnId = null;
  if ($('video')) $('video').disabled = false;
  for (const [id, preferredId] of [['mic', S.micId], ['cam', S.camId]]) {
    $(id).disabled = false;
    if (preferredId) $(id).value = preferredId;
  }
  S.voiceMuted = false;
  settleResetOp({ clearPending: true, clearTimer: true });
  S.localReset = null;
  if (S.startupTimer) { clearTimeout(S.startupTimer); S.startupTimer = null; }
  S.sessionId = '';
  S.sessionResetGen = 0;
  S.wsAuthoritativeInstance = '';
  stopVideoLoop();
  // Detach ALL current call resources synchronously BEFORE any await so a new startCall() is NEVER clobbered!
  const oldStream = S.stream; S.stream = null;
  const oldNode = S.node; S.node = null;
  const oldPlayer = S.player; S.player = null;
  const oldWs = S.ws; S.ws = null;
  const oldCtx = S.context; S.context = null;

  oldStream?.getTracks().forEach(t => t.stop());
  oldNode?.disconnect();
  oldPlayer?.clear();
  if (oldWs) {
    try { oldWs.send(JSON.stringify({ type: 'stop' })); } catch {}
    try { oldWs.close(); } catch {}
  }
  $('camera').srcObject = null;
  $('media-stage').classList.remove('cam-live', 'cam-buffering');
  $('live-wave-bar').hidden = true;
  $('vis-badge').hidden = true;
  if ($('spk-badge')) $('spk-badge').hidden = true;
  $('route-badge').hidden = true;
  $('clock').hidden = true;
  $('call').textContent = '开始对话';
  $('call').classList.remove('ending');
  $('call-state').textContent = '准备就绪';
  $('idle-hint').textContent = '点击下方开始视听对话';
  setMicMeter('', false, false);
  if (oldCtx) { await oldCtx.close().catch(() => {}); }
}

$('call').onclick = () => (S.phase === 'idle' ? startCall() : endCall());

// --- Text Command ---
async function sendTextCommand(text) {
  const clean = (text || '').trim();
  if (!clean) return;
  if (S.wsResetPending) {
    showError('会话正在重置，请稍后再发送');
    return;
  }
  const input = $('txt-cmd');
  S.unconfirmedWsText = null;
  input.value = '';
  showError('');
  setHeard(`你说：${clean}`, false);
  const myCmdSeq = ++S.commandSeq;
  const command = { text: clean, requestId: myCmdSeq, draftRevision: S.commandDraftRevision };
  const myAuthEpoch = S.authEpoch;
  const myEpoch = S.stateFetchEpoch;
  const myResetOpId = S.resetOpId;
  const isCurrent = () => myAuthEpoch === S.authEpoch && myCmdSeq === S.commandSeq && myResetOpId === S.resetOpId;
  const showUnconfirmed = () => {
    if (!isCurrent()) return;
    restoreCommandDraft(command);
    showError(TEXT_COMMAND_UNCONFIRMED);
  };
  if (S.phase === 'active' && S.ws?.readyState === 1) {
    const sessionResetGen = S.sessionResetGen;
    const pending = { ...command, sessionResetGen, timedOut: false, timer: null };
    pending.timer = setTimeout(() => {
      if (!S.pendingWsText.has(myCmdSeq)) return;
      if (S.wsResetPending) {
        pending.timedOut = true;
        return;
      }
      if (markWsTextUnconfirmed(finishWsTextRequest(myCmdSeq))) showError(TEXT_COMMAND_UNCONFIRMED);
    }, WS_TEXT_RECEIPT_TIMEOUT_MS);
    S.pendingWsText.set(myCmdSeq, pending);
    try {
      S.ws.send(JSON.stringify({
        type: 'text_utterance', text: clean, session_reset_gen: sessionResetGen, request_id: myCmdSeq,
      }));
    } catch {
      if (markWsTextUnconfirmed(finishWsTextRequest(myCmdSeq))) showError(TEXT_COMMAND_UNCONFIRMED);
    }
    return;
  }
  if (S.lastEventSeq < 0) S.lastEventSeq = 0;
  const startInst = S.serverInstanceId;
  let r;
  let d;
  try {
    r = await requestBrowserApi('/api/utterance', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: clean, async_mode: true }),
    });
    if (!isCurrent()) return;
    if (r.status === 401) {
      showAuthModal('会话已过期，请重新登录');
      return;
    }
    d = await r.json();
    if (!d || typeof d !== 'object' || Array.isArray(d)) throw new TypeError('invalid command response');
  } catch {
    showUnconfirmed();
    return;
  }
  if (!isCurrent()) return;
  if (d.authentication_expired) {
    showAuthModal(d.accepted || d.committed
      ? '指令已受理，会话已过期，请重新登录'
      : '会话已过期，请重新登录');
    return;
  }
  const cmdInst = d?.instance_id || d?.server_instance_id;
  const snapshotIsCurrent = myEpoch === S.stateFetchEpoch;
  if (cmdInst) {
    if (snapshotIsCurrent && !syncServerInstance(cmdInst, false, startInst)) return;
    if (!snapshotIsCurrent && S.serverInstanceId && String(cmdInst).trim() !== S.serverInstanceId) return;
  }
  if (d?.reset_generation != null && Number.isFinite(Number(d.reset_generation))) {
    const rg = Number(d.reset_generation);
    if (rg < S.lastResetGeneration) return;
    if (snapshotIsCurrent) advanceSharedResetGeneration(rg);
  }
  const opErr = d.pause?.error || d.reflex?.error || d.cancel?.error || d.proposal?.error || d.result?.error || d.error;
  const opReply = d.reply || d.pause?.reply || d.result?.reply || '';
  const opFailed = !r.ok || d.ok === false || d.pause?.ok === false || d.reflex?.ok === false || d.cancel?.ok === false || d.proposal?.ok === false || d.result?.ok === false;
  if (opReply) setCaption(opReply);
  else if (opFailed && opErr) setCaption(String(opErr));
  else if (d.route === 'EMBODIED_SKILL_DAG' && !opFailed) setCaption('收到，正在为您执行指令…');
  if (opFailed) showError(String(opErr || opReply || '操作未能执行'));
  if (d.route) {
    const rb = $('route-badge');
    rb.hidden = false;
    rb.textContent = ROUTE_LABEL[d.route] || d.route;
  }
  if (snapshotIsCurrent && !d.snapshot_pending && d.hardware) renderRobotState(d);
  if (S.phase !== 'active') {
    for (const tid of S.pendingPollTimers) clearTimeout(tid);
    S.pendingPollTimers = [450, 1500, 3200].map(ms => setTimeout(() => void pollState(), ms));
  }
}

$('btn-send-txt').onclick = () => sendTextCommand($('txt-cmd').value);
$('txt-cmd').addEventListener('keydown', e => { if (e.key === 'Enter') sendTextCommand($('txt-cmd').value); });
$('txt-cmd').addEventListener('input', () => {
  S.commandDraftRevision += 1;
  if (S.unconfirmedWsText) S.unconfirmedWsText.restoredDraft = null;
});

// --- Fault Injection & Reset ---
for (const btn of document.querySelectorAll('.fbtn')) {
  btn.onclick = async () => {
    const preset = btn.dataset.fault;
    const authEpoch = S.authEpoch;
    const r = await requestBrowserApi('/api/hw/inject', {
      method: 'POST',
      headers: getAdminHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ preset }),
    });
    if (authEpoch !== S.authEpoch) return;
    if (r.status === 401) {
      showAuthModal('会话已过期，请重新登录');
      return;
    }
    if (!r.ok) {
      showError(r.status === 403 ? '故障注入需要管理员口令（请在调试面板填入）' : `故障注入失败 (HTTP ${r.status})`);
      return;
    }
    const d = await r.json();
    if (authEpoch !== S.authEpoch) return;
    if (d.event) pushDebugRow(d.event.priority === 'P0' ? 'tag-P0' : 'tag-ROUTE', preset, d.event.message, '');
    await pollState();
  };
}

$('btn-reset').onclick = async () => {
  if (S.wsResetPending) return;
  showError('');
  const myCallGen = S.generation;
  const myWs = S.ws;
  const mySessionId = S.sessionId || '';
  const hadActiveWs = S.ws?.readyState === 1;
  if (!hadActiveWs || !mySessionId) {
    showError('请先接通通话并等待会话就绪后再重置当前会话');
    return;
  }
  const myResetId = ++S.resetOpId;
  const resetOpTag = `rst_${TAB_ID}_${Date.now().toString(36)}_${myResetId}`;
  const reset = S.localReset = { id: resetOpTag, error: '' };
  const reportResetFailure = message => {
    reset.error = message;
    showError(message);
  };
  S.stateFetchEpoch += 1;
  S.pollSeq += 1;
  S.lastAppliedPollSeq = S.pollSeq;
  for (const tid of S.pendingPollTimers) clearTimeout(tid);
  S.pendingPollTimers = [];
  S.wsResetPending = true;
  S.pendingResetOpId = resetOpTag;
  $('btn-reset').disabled = true;
  if (S.wsResetTimer) clearTimeout(S.wsResetTimer);
  S.wsResetTimer = setTimeout(() => {
    if (myResetId !== S.resetOpId || myCallGen !== S.generation || S.ws !== myWs) return;
    settleResetOp({ opId: resetOpTag, clearPending: true, clearTimer: true, applyVisibleCleanup: false });
    showError('重置超时未收到确认，已断开通话请重连');
    void endCall();
  }, 4000);
  S.player?.clear();
  S.captions.clear();
  S.thinking = false;
  try {
    const r = await requestBrowserApi('/api/reset', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ scope: 'session', session_id: mySessionId, reset_op_id: resetOpTag }),
    });
    if (myResetId !== S.resetOpId || myCallGen !== S.generation || S.ws !== myWs) return;
    if (r.status === 401) {
      settleResetOp({ opId: resetOpTag, clearPending: true, clearTimer: true, applyVisibleCleanup: false });
      const error = '需要访问令牌以执行重置';
      showAuthModal(
        S.pendingWsText.get(S.commandSeq)?.timedOut ? appendUnconfirmedCommandNotice(error) : error,
      );
      return;
    }
    if (!r.ok) {
      if (!S.wsResetPending || S.pendingResetOpId !== resetOpTag) return;
      if (r.status === 400 || r.status === 403) {
        settleResetOp({ opId: resetOpTag, clearPending: true, clearTimer: true });
        syncCameraSourceState();
        const unconfirmed = markWsTextUnconfirmed(clearPendingWsText(S.sessionResetGen, true));
        const error = `重置失败 (HTTP ${r.status})，请重试`;
        reportResetFailure(unconfirmed ? appendUnconfirmedCommandNotice(error) : error);
      } else {
        reportResetFailure(`重置结果未确认 (HTTP ${r.status})，正在等待会话确认`);
      }
      return;
    }
    const d = await r.json().catch(() => ({}));
    if (myResetId !== S.resetOpId || myCallGen !== S.generation || S.ws !== myWs) return;
    if (d.instance_id && !syncServerInstance(d.instance_id, false)) return;
    if (d.reset_generation != null && Number.isFinite(Number(d.reset_generation))) {
      const rg = Number(d.reset_generation);
      if (rg < S.lastResetGeneration) return;
      advanceSharedResetGeneration(rg);
    }
    advanceCaptureEpoch(d.session_reset_gen);
    if (d.state_version != null && Number.isFinite(Number(d.state_version))) {
      S.lastStateVersion = Math.max(S.lastStateVersion, Number(d.state_version));
    }
    S.stateFetchEpoch += 1;
    settleResetOp({ opId: resetOpTag, clearPending: false, clearTimer: false, applyVisibleCleanup: true });
    await pollState();
  } catch (err) {
    if (S.wsResetPending && S.pendingResetOpId === resetOpTag && myCallGen === S.generation && S.ws === myWs) {
      reportResetFailure(`重置请求失败，正在等待会话确认（${err?.message || err}）`);
    }
  }
};

// --- Smooth Waveform Animation ---
function drawBars(canvas, bars, maxAmp, colorA, colorB, level, t) {
  if (!canvas || !canvas.clientWidth) return;
  const d = devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== w * d || canvas.height !== h * d) { canvas.width = w * d; canvas.height = h * d; }
  const x = canvas.getContext('2d');
  x.setTransform(d, 0, 0, d, 0, 0);
  x.clearRect(0, 0, w, h);
  for (let i = 0; i < bars; i++) {
    const u = i / (bars - 1) - 0.5;
    const a = 3 + level * maxAmp * Math.exp(-u * u * 9) * (0.4 + 0.6 * Math.abs(Math.sin(i * 0.65 + t)));
    x.fillStyle = i % 2 ? colorB : colorA;
    x.beginPath();
    x.roundRect(w / 2 + u * (w * 0.84) - 1.8, h / 2 - a / 2, 3.6, a, 2);
    x.fill();
  }
}

function animate() {
  const level = Math.min(1, (S.input + S.output) * 7);
  const t = performance.now() / 850;
  if ($('media-stage').classList.contains('cam-live')) {
    drawBars($('wave-mini'), 19, 16, '#34d399', '#a7f3d0', level, t);
  } else {
    drawBars($('wave'), 31, 52, '#16795e', '#7bc4ad', level, t);
  }
  if (S.phase === 'active') {
    const now = performance.now();
    const sec = Math.floor((now - S.started) / 1000);
    $('clock').textContent = `${String(Math.floor(sec / 60)).padStart(2, '0')}:${String(sec % 60).padStart(2, '0')}`;
    if (S.lastAudioEnd && now - S.lastAudioEnd > 450 && !S.player?.playing && !S.thinking) {
      $('call-state').textContent = S.voiceMuted ? '免打扰中（说“理想同学”唤醒）' : '正在倾听';
      S.lastAudioEnd = 0;
    }
    const silentWarn = (now - S.lastVoiceTs) > 4000 && S.input < 0.0005;
    if (silentWarn) {
      setMicMeter('麦克风无声音输入', true, true);
    } else {
      setMicMeter('', false, false);
    }
  }
  requestAnimationFrame(animate);
}

// --- Face Identity Registration & Person Memory Management (v8) ---
function renderPersons(persons) {
  const list = $('person-list');
  const cnt = $('person-count');
  if (!list || !cnt) return;
  const arr = persons || [];
  cnt.textContent = `${arr.length} 人已注册`;
  list.replaceChildren();
  if (!arr.length) {
    list.innerHTML = '<div class="empty">暂无已注册人脸（可拍照注册或语音说“记住我叫XX”）</div>';
    return;
  }
  for (const p of arr) {
    const chip = document.createElement('span');
    chip.className = 'person-chip';
    const lbl = document.createElement('span');
    lbl.textContent = p.display_name || p.person_id;
    const del = document.createElement('button');
    del.type = 'button';
    del.title = '删除';
    del.textContent = '✕';
    del.onclick = async () => {
      const authEpoch = S.authEpoch;
      const r = await requestBrowserApi(`/api/persons/${encodeURIComponent(p.person_id || p.display_name)}`, {
        method: 'DELETE',
        headers: getAdminHeaders(),
      });
      if (authEpoch !== S.authEpoch) return;
      if (r.status === 401) {
        showAuthModal('会话已过期，请重新登录');
        return;
      }
      if (!r.ok && r.status === 403) {
        showError('删除人脸记忆需要管理员口令（请在调试面板填入）');
        return;
      }
      await refreshPersons();
    };
    chip.append(lbl, del);
    list.append(chip);
  }
}

async function refreshPersons() {
  const authEpoch = S.authEpoch;
  const startInst = S.serverInstanceId;
  const requestSeq = ++S.refreshPersonsSeq;
  try {
    const { response: r, data } = await requestBrowserSnapshot('/api/persons', getAdminHeaders());
    if (authEpoch !== S.authEpoch || requestSeq !== S.refreshPersonsSeq) return;
    if (r.status === 401) {
      showAuthModal('会话已过期，请重新登录');
      return;
    }
    if (!r.ok || !Array.isArray(data?.persons)) return;
    const instanceId = String(data.instance_id || '').trim();
    const resetGeneration = data.reset_generation;
    if (!instanceId || !Number.isSafeInteger(resetGeneration)) return;
    if (!syncServerInstance(instanceId, false, startInst) || resetGeneration < S.lastResetGeneration) return;
    advanceSharedResetGeneration(resetGeneration, false);
    renderPersons(data.persons);
  } catch {}
}

function cancelCameraSnapshot() {
  const snapshot = S.cameraSnapshot;
  S.cameraSnapshot = null;
  if (!snapshot) return;
  snapshot.stream?.getTracks().forEach(track => track.stop());
  if (snapshot.video) snapshot.video.srcObject = null;
}

async function snapCameraJpegBase64() {
  if (S.authRequired || S.wsResetPending) return '';
  const v = $('camera');
  if (v?.srcObject && S.videoCapture?.frameEpoch === S.sessionResetGen && v.videoWidth > 0
      && performance.now() - S.videoCapture.lastFreshAt < VIDEO_FRAME_TIMEOUT_MS) {
    const c = document.createElement('canvas');
    c.width = Math.min(1280, v.videoWidth);
    c.height = Math.round(c.width * v.videoHeight / v.videoWidth);
    c.getContext('2d').drawImage(v, 0, 0, c.width, c.height);
    return c.toDataURL('image/jpeg', 0.85).split(',')[1] || '';
  }
  if (!navigator.mediaDevices?.getUserMedia || S.cameraSnapshot) return '';
  const authEpoch = S.authEpoch;
  const snapshot = { stream: null, video: null };
  S.cameraSnapshot = snapshot;
  const isCurrent = () => snapshot === S.cameraSnapshot && authEpoch === S.authEpoch;
  try {
    const media = navigator.mediaDevices.getUserMedia({
      video: S.camId ? { deviceId: { exact: S.camId }, width: { ideal: 1280 }, height: { ideal: 720 } } : { width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    }).then(stream => {
      if (!isCurrent()) {
        stream.getTracks().forEach(track => track.stop());
        return null;
      }
      snapshot.stream = stream;
      return stream;
    });
    const stream = await withTimeout(media, 10000, 'camera permission timeout');
    if (!stream || !isCurrent()) return '';
    const tv = snapshot.video = document.createElement('video');
    tv.muted = true;
    tv.playsInline = true;
    tv.srcObject = stream;
    await withTimeout(tv.play(), 2500, 'camera playback timeout');
    if (!isCurrent()) return '';
    await new Promise(res => setTimeout(res, 350));
    if (!isCurrent() || !tv.videoWidth) return '';
    const c = document.createElement('canvas');
    c.width = Math.min(1280, tv.videoWidth);
    c.height = Math.round(c.width * tv.videoHeight / tv.videoWidth);
    c.getContext('2d').drawImage(tv, 0, 0, c.width, c.height);
    return c.toDataURL('image/jpeg', 0.85).split(',')[1] || '';
  } catch {
    return '';
  } finally {
    if (isCurrent()) cancelCameraSnapshot();
  }
}

if ($('btn-reg-face')) {
  $('btn-reg-face').onclick = async () => {
    if (S.cameraSnapshot) return;
    const authEpoch = S.authEpoch;
    const name = ($('reg-name')?.value || '').trim();
    const uiSideHint = $('reg-side')?.value || '';
    const side_hint = uiSideHint === '左' ? '右' : (uiSideHint === '右' ? '左' : uiSideHint);
    const msg = $('reg-msg');
    if (!name) {
      if (msg) { msg.className = 'reg-msg err'; msg.textContent = '请先输入姓名'; }
      return;
    }
    if (msg) { msg.className = 'reg-msg'; msg.textContent = '正在抓拍画面并提取人脸特征…'; }
    const image_b64 = await snapCameraJpegBase64();
    if (authEpoch !== S.authEpoch) return;
    if (!image_b64) {
      if (msg) { msg.className = 'reg-msg err'; msg.textContent = '未获取到摄像头画面，请确认摄像头权限后重试'; }
      return;
    }
    if (msg) { msg.className = 'reg-msg'; msg.textContent = '正在提取人脸特征并注册…'; }
    try {
      const r = await requestBrowserApi('/api/persons/register', {
        method: 'POST',
        headers: getAdminHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ name, side_hint, image_b64 }),
      });
      if (authEpoch !== S.authEpoch) return;
      if (r.status === 401) {
        showAuthModal('会话已过期，请重新登录');
        return;
      }
      const d = await r.json().catch(() => ({}));
      if (authEpoch !== S.authEpoch) return;
      if (r.ok && d.ok) {
        if (msg) { msg.className = 'reg-msg ok'; msg.textContent = `已注册「${d.person?.display_name || name}」`; }
        if ($('reg-name')) $('reg-name').value = '';
        await refreshPersons();
      } else {
        if (msg) { msg.className = 'reg-msg err'; msg.textContent = r.status === 403 ? '需要管理员口令' : (d.error || `注册失败 (HTTP ${r.status})`); }
      }
    } catch (e) {
      if (authEpoch === S.authEpoch && msg) { msg.className = 'reg-msg err'; msg.textContent = `请求失败: ${e}`; }
    }
  };
}
void refreshPersons();
setInterval(() => { if (!$('debug-drawer')?.hidden) void refreshPersons(); }, 5000);

// --- v9 AsyncMemoryDaemon & ProactiveAgent Console ---
async function refreshV9Memory() {
  const badge = $('v9-daemon-badge');
  const card = $('v9-working-card');
  if (!badge || !card) return;
  try {
    const myAuthEpoch = S.authEpoch;
    const myEpoch = S.stateFetchEpoch;
    const startInst = S.serverInstanceId;
    const myMemSeq = ++S.refreshMemorySeq;
    const { response: r, data: d } = await requestBrowserSnapshot('/api/memory');
    if (myAuthEpoch !== S.authEpoch) return;
    if (r.status === 401) {
      showAuthModal('需要访问令牌以查看记忆与状态');
      return;
    }
    if (!r.ok || !d || myEpoch !== S.stateFetchEpoch || myMemSeq < S.refreshMemorySeq) return;
    const memInst = d.instance_id || d.server_instance_id;
    const rg = d.reset_generation;
    if (!memInst || !Number.isSafeInteger(rg) || rg < 0 || !syncServerInstance(memInst, false, startInst)) return;
    if (rg < S.lastResetGeneration) return;
    advanceSharedResetGeneration(rg);
    if (d.state_version != null && Number.isFinite(Number(d.state_version))) {
      const msv = Number(d.state_version);
      if (msv < S.lastMemoryStateVersion) return;
      S.lastMemoryStateVersion = msv;
    }
    const md = d.memory_daemon || {};
    const gen = d.v9_memory?.generation ?? 0;
    const pend = d.v9_memory?.pending_inbox ?? 0;
    badge.textContent = md.alive ? `Daemon PID ${md.pid} · gen ${gen}${pend ? ` · 待处理 ${pend}` : ''}` : `离线 · gen ${gen}`;
    badge.className = md.alive ? 'badge badge-ok' : 'badge';
    const txt = (d.working_card?.text || '').trim();
    card.textContent = txt || '（暂无长期记忆，可在对话中提及偏好、宠物、物品位置或提醒）';
  } catch {}
}

if ($('btn-proactive-pulse')) {
  $('btn-proactive-pulse').onclick = async () => {
    const authEpoch = S.authEpoch;
    const summary = ($('proactive-input')?.value || '').trim() || '常规环境巡视，结合当前画面与记忆判断是否需要主动提醒';
    const msg = $('proactive-msg');
    if (msg) { msg.className = 'reg-msg'; msg.textContent = 'ProactiveAgent (DeepSeek-Flash) 自主决策中…'; }
    try {
      const v = $('camera');
      const image_b64 = (S.cameraSourceState === 'active' && v?.srcObject && v.videoWidth > 0) ? await snapCameraJpegBase64() : '';
      if (authEpoch !== S.authEpoch) return;
      const r = await requestBrowserApi('/api/proactive/pulse', {
        method: 'POST',
        headers: getAdminHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ source: 'context_event', summary, image_b64, session_id: S.sessionId || '' }),
      });
      if (authEpoch !== S.authEpoch) return;
      if (r.status === 401) {
        showAuthModal('需要访问令牌以继续操作');
        return;
      }
      if (r.status === 403) {
        if (msg) { msg.className = 'reg-msg err'; msg.textContent = '需要管理员令牌才能手动触发主动脉冲'; }
        return;
      }
      const d = await r.json().catch(() => null);
      if (authEpoch !== S.authEpoch) return;
      if (d?.authentication_expired) {
        showAuthModal(d.accepted || d.committed ? '主动脉冲已受理，会话已过期，请重新登录' : '会话已过期，请重新登录');
        return;
      }
      if (!r.ok || d?.ok !== true) {
        if (msg) {
          msg.className = 'reg-msg err';
          msg.textContent = d?.result?.action === 'DROPPED_RESET'
            ? '会话或画面已更新，请重试主动脉冲'
            : `主动脉冲失败（${d?.error || `HTTP ${r.status}`}）`;
        }
        return;
      }
      const dec = d.decision || {};
      const act = d.result?.action || '';
      if (msg) {
        msg.className = 'reg-msg ok';
        msg.textContent = `[${dec.decision || 'SILENT'} / ${act}] ${dec.utterance || dec.note_summary || dec.thought || ''}`;
      }
      void refreshV9Memory();
    } catch (e) {
      if (authEpoch === S.authEpoch && msg) { msg.className = 'reg-msg err'; msg.textContent = `脉冲失败: ${e}`; }
    }
  };
}
function pollV9Memory() {
  if (!S.periodicMemoryPoll) {
    S.periodicMemoryPoll = refreshV9Memory().finally(() => { S.periodicMemoryPoll = null; });
  }
}

pollV9Memory();
setInterval(() => { if (!$('debug-drawer')?.hidden) pollV9Memory(); }, 4000);
void refreshDevices();
pollConnection();
setInterval(pollConnection, 2000);
requestAnimationFrame(animate);
