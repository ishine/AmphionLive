import {DuplexSession, VOICES, defaultServerUrl, probeHealth, FAILURES, redact, offeredProtocols, networkUnstable,
  UNSTABLE_TEXT} from './client.js';
import {AudioIO, audioSupport} from './audio.js';
import {OpusDownlink, OpusUplink, opusSupported} from './opus.js';
import {Auth} from './auth.js';
import {Waveform} from './waveform.js';
import {AdminView} from './admin.js';
import {MemoryView} from './memory.js';
import {ControlApi, ControlView, takeControlToken} from './control.js';
import {VoiceprintView} from './voiceprint.js';
import {attachActivity, hasSummary, renderActivity} from './task-card.js';
import {icon, mountIcons} from './ui-icons.js';
import {WorkspacePreview, answerFromSite, demoAutoApproves, demoHasPageTools, demoIsGame, demoRank, demoSessionTools,
  demoVoiceInstructions, demoWorkspace, demoWorkspaces, loadDemoWorkspaces, runDemoTool, siteAnswerAlreadySpoken}
  from './workspace-preview.js';
import {MAX_SECONDS as CLONE_MAX_SECONDS, cloneWavUrl, forgetClone, loadClone, prepareSample, recordSample, saveClone}
  from './voice-clone.js';
import {KIND_TITLE, SERVICE_WITHOUT_TOOLS, ServiceBackend, loadServiceCalls, renderPromptView, renderStoreCard,
  renderStoreDetails, serviceStore, serviceStores} from './service-calls.js';
import {rememberMode, restoreMode} from './mode-prefs.js';
import {startI18n} from './i18n.js';

const $ = id => document.getElementById(id);
const VIEWS = ['login', 'ready', 'talking', 'busy', 'tokens', 'keys', 'admin', 'agents', 'memory', 'voiceprint', 'control', 'guide'];
const PREFS = {promptLanguage: 'livecode.app.promptLanguage', voice: 'livecode.app.voice', server: 'livecode.app.server', codec: 'livecode.app.codec',
  mode: 'livecode.app.mode', agent: 'livecode.app.agent', labs: 'livecode.app.labs', details: 'livecode.app.details',
  voiceprint: 'livecode.app.voiceprint', execution: 'livecode.app.execution', serverAgent: 'livecode.app.serverAgent',
  demoDelegate: 'livecode.app.demoDelegate', liveCaptions: 'livecode.app.liveCaptions',
  serviceTab: 'livecode.app.serviceTab', serviceLang: 'livecode.app.serviceLang', serviceStore: 'livecode.app.serviceStore'};
const LOGIN_ERRORS = {
  expired: '登录已过期，请重新登录。',
  identity: '没能确认你的飞书身份，请重试，或使用邀请码。',
  unavailable: '飞书登录暂时不可用，请稍后再试，或使用邀请码。',
  account: '你的账号还未开通或已被停用，请联系管理员。',
  busy: '登录的人有点多，请稍后再试。',
};
const theme = getComputedStyle(document.documentElement);
const COLORS = {accent: theme.getPropertyValue('--accent').trim(), userWave: theme.getPropertyValue('--user-wave').trim(),
  userLoud: theme.getPropertyValue('--text-2').trim()};
// The user is talking: microphone level (RMS, 50 ms readings) above the waveform's "loud" mark for a while.
// Drives the "正在听你说话" status and the placeholder for speech the caption model did not write out.
const VOICE_RMS = 0.02;
const VOICE_MIN_MS = 250;
const REQUEST_MIN_MS = 600;
const VOICE_HOLD_MS = 700;
const QUEUE_LIMIT_MS = 10 * 60 * 1000;

const pref = {
  get(key) {
    try {
      return localStorage.getItem(key) ?? '';
    } catch {
      return '';
    }
  },
  set(key, value) {
    try {
      if (value) localStorage.setItem(key, value);
      else localStorage.removeItem(key);
    } catch {
      // storage blocked: the setting lasts for this visit
    }
  },
};

const auth = new Auth();
let view = 'login';
let call; // the conversation in progress, if any
let methods = {feishu: false, invite: true};
let voice = pref.get(PREFS.voice) || 'serena';
let waves;
let waveLoop = false;
let adminView;
let memoryView;
let voiceprintView;
let controlView; // 本机配置: only with serve.mjs on this computer and its #control=<token> link
const controlFresh = /(?:^#|&)control=/.test(location.hash); // opened from the link serve.mjs printed
const controlToken = takeControlToken();
let controlBack = 'ready';
let guideBack = 'ready'; // the view 使用说明 was opened from
let preview; // the demo workspace view in a call (workspace-preview.js); shows nothing outside a demo server
let readyPreview; // the same on the start screen, for the workspace picked there
let voiceprintsOn = false; // the gateway has the service and this credential is an account
let mode = 'qa'; // 'qa' | 'delegation' (remote delegation, shown only when the gateway has /auth/agents)
let agents = [];
let agentsAvailable = false;
let execution = pref.get(PREFS.execution) === 'server' ? 'server' : 'computer';
let hosted = {enabled: false, state: 'stopped'};
let hostedPending = false;
let hostedDownloadPending = false;
let hostedError = '';
let agentsLoading = false;
let agentsError = '';
let agentsEpoch = 0;
let authEpoch = 0;
let keysEpoch = 0;
// Memories and voiceprints are experimental: hidden until switched on in
// 访问凭证 → 高级设置, a row that itself appears after tapping the 访问凭证 title five times.
let labsOn = pref.get(PREFS.labs) === '1';
let detailsOn = pref.get(PREFS.details) === '1'; // engineering numbers under the captions: off unless asked for
let liveCaptionsOn = pref.get(PREFS.liveCaptions) === '1'; // the user's own words as captions: off unless asked for
let agentId = pref.get(PREFS.agent);
let sheetResolve;
let sheetFocus;
let toastTimer;
let captionsFollow = true;
const params = new URLSearchParams(location.search);

// ---------------------------------------------------------------- views

function show(next) {
  if (view === 'keys' && next !== 'keys') {
    keysEpoch++;
    hideKey();
    $('keyName').value = '';
  }
  if (view === 'admin' && next !== 'admin') adminView?.close(); // drops any invite code still on screen
  if (view !== next) {
    const callViews = ['talking', 'busy'];
    $(`view-${next}`).classList.toggle('call-transition', callViews.includes(view) || callViews.includes(next));
  }
  view = next;
  document.querySelector('.app').dataset.view = next;
  for (const name of VIEWS) $(`view-${name}`).hidden = name !== next;
  if (next === 'talking') startWaves();
  window.scrollTo(0, 0);
}

function toast(text, ms = 3200) {
  const el = $('toast');
  el.textContent = text;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (el.hidden = true), ms);
}

function readyNotice(text, level = 'info') {
  const el = $('readyNotice');
  el.hidden = !text;
  el.textContent = text ?? '';
  el.dataset.level = level;
}

function loginError(text) {
  $('loginError').hidden = !text;
  $('loginError').textContent = text ?? '';
}

// ---------------------------------------------------------------- boot

async function boot() {
  mountIcons();
  startI18n();
  wireLogin();
  wireReady();
  wireTalking();
  wireTokens();
  preview = new WorkspacePreview($('previewPane'), {sourcePane: $('sourcesPane'), confirmReset: confirmWorkspaceReset, icon,
    // The page is a tab of its own in a call: bring it up when a page opens.
    onNavigate: () => selectWorkspacePane('preview')});
  readyPreview = new WorkspacePreview($('readyPreview'), {confirmReset: confirmWorkspaceReset, icon});
  loadDemoWorkspaces().then(() => {
    if (!call) setMode(mode);
    if (view === 'agents') renderAgentList();
  });
  loadServiceCalls().then(() => !call && renderServicePicker());

  // an invite link (#invite=CODE, from an admin's QR code): prefill, then drop it from the address bar
  const invite = new URLSearchParams(location.hash.slice(1)).get('invite');
  if (invite) {
    history.replaceState(null, '', `${location.pathname}${location.search}`);
    $('invite').value = invite;
    $('nameRow').hidden = false;
  }

  // back from the company SSO with an error code: say it once, then drop it from the address bar
  const ssoError = params.get('loginError');
  if (ssoError !== null) {
    params.delete('loginError');
    const rest = params.toString();
    history.replaceState(null, '', `${location.pathname}${rest ? `?${rest}` : ''}${location.hash}`);
  }

  const methodsLoaded = auth.methods().then(m => {
    methods = m;
    applyMethods();
  });
  let restored = 'none';
  await methodsLoaded;
  if (methods.local) {
    auth.useLocal(); // serve.mjs: no gateway, no accounts
    restored = 'local';
  } else {
    try {
      restored = await auth.restore();
    } catch (error) {
      loginError(error.message);
    }
  }
  if (ssoError !== null && !auth.signedIn) loginError(LOGIN_ERRORS[ssoError] ?? '登录没有完成，请重试。');
  if (restored === 'none') {
    await methodsLoaded;
    show('login');
    if (invite) $('inviteName').focus();
  } else {
    afterLogin();
    if (restored === 'local') setupControl();
    if (invite) toast('你已经登录了，这个邀请码可以留给别人使用。', 5000);
  }

  const unsupported = audioSupport();
  if (unsupported) {
    readyNotice(unsupported, 'error');
    $('start').disabled = true;
  }
  if ('serviceWorker' in navigator && isSecureContext) {
    navigator.serviceWorker.register('sw.js', {scope: './'}).catch(() => undefined);
  }
}

/** serve.mjs on this computer: show 本机配置 once the token checks out; opened from the startup link, go straight there. */
async function setupControl() {
  if (!methods.control) return;
  if (!controlToken) {
    $('controlHint').textContent = '本机配置（一键装插件、共用的语音设置）：请用启动 serve.mjs 时终端里打印的「本机配置」链接打开这个页面。';
    $('controlHint').hidden = false;
    return;
  }
  controlView = new ControlView($('controlRoot'), new ControlApi(controlToken), {
    toast, icon, copy: text => copy(text, '已复制命令'),
    confirm: ({title, body, action, note}) => confirmSheet({title, body, action, note}),
  });
  const ok = await controlView.available();
  $('openControl').hidden = !ok;
  $('controlHint').hidden = ok;
  if (!ok) $('controlHint').textContent = controlView.sessionError?.message ?? '本机配置暂时打不开。';
  if (ok && controlFresh && !call) openControl('ready');
}

// 使用说明: how to start and stop voice in each host. Not offered during a call (the header hides the button).
function openGuide() {
  if (view === 'guide' || view === 'talking' || view === 'busy') return;
  guideBack = view;
  show('guide');
}

function openControl(back = 'tokens') {
  controlBack = back;
  show('control');
  controlView.open();
}

function applyMethods() {
  $('feishu').hidden = !methods.feishu;
  $('feishu').dataset.soon = String(!methods.feishu);
  $('feishuLabel').textContent = '使用飞书登录';
  $('inviteForm').hidden = methods.invite === false;
  $('inviteDivider').hidden = !methods.feishu || methods.invite === false;
}

function afterLogin() {
  authEpoch++;
  agentsEpoch++;
  agentsLoading = true;
  hostedPending = false;
  hostedDownloadPending = false;
  hostedError = '';
  $('hostedExportStatus').hidden = true;
  agents = [];
  agentsAvailable = false;
  agentsError = '';
  hosted = {enabled: false, state: 'stopped'};
  ({mode, execution} = restoreMode(pref, PREFS));
  loginError('');
  if (params.get('return') === 'device') {
    const code = params.get('code');
    location.replace(`device/${code ? `?code=${encodeURIComponent(code)}` : ''}`);
    return;
  }
  const name = auth.displayName || '已登录';
  $('userName').textContent = name;
  $('avatar').textContent = [...name.replace(/\s+/g, '')][0] ?? '用';
  show('ready');
  setMode(mode);
  refreshStatus();
  const epoch = authEpoch;
  refreshAgents().then(() => {
    if (epoch === authEpoch && auth.signedIn && mode === 'delegation' && execution === 'server'
        && agentsAvailable && hosted.enabled && !selectedAgent()?.online)
      return hostedAction('POST', {automatic: true});
  });
  refreshVoiceprintEntry();
}

// ---------------------------------------------------------------- remote delegation: pick a computer

/** GET /auth/agents decides whether the mode exists at all: a gateway without it (404) hides the mode. */
async function refreshAgents({registrationOnly = false} = {}) {
  if (!auth.signedIn) return;
  const epoch = ++agentsEpoch;
  agentsLoading = true;
  if (view === 'agents') renderAgentList();
  try {
    const data = await auth.api('GET', '/auth/agents');
    if (epoch !== agentsEpoch || !auth.signedIn) return;
    const listed = Array.isArray(data.agents) ? data.agents : [];
    const online = listed.find(agent => agent.kind === 'server' && agent.online);
    // The authenticated gateway registry proves readiness; Docker status adds no evidence for a live Agent.
    const server = online ? {enabled: true, state: 'running', agent_id: online.agent_id}
      : registrationOnly ? hosted : await auth.api('GET', '/auth/hosted').catch(error => ({enabled: false,
        state: 'disabled', error: [403, 404, 405].includes(error.status) ? '' : error.message}));
    if (epoch !== agentsEpoch || !auth.signedIn) return;
    agents = listed;
    hosted = server;
    agentsAvailable = true;
    agentsError = '';
  } catch (error) {
    if (epoch !== agentsEpoch || !auth.signedIn) return;
    agentsError = error.message;
    if ([401, 403, 404, 405].includes(error.status)) {
      agentsAvailable = false;
      agents = [];
    }
  }
  if (epoch !== agentsEpoch) return;
  agentsLoading = false;
  $('modeBlock').hidden = !agentsAvailable;
  if (!agentsAvailable && mode === 'delegation') setMode('qa');
  else setMode(mode);
  if (view === 'agents') renderAgentList();
}

/**
 * No computer has turned remote on yet. A computer that already finished /live login shows up among the signed-in
 * devices, so say it is half way there instead of asking for the sign-in again.
 */
async function showSignedInComputers() {
  const note = $('agentLoggedIn');
  note.hidden = true;
  if (auth.mode !== 'account') return;
  const devices = await auth.devices().catch(() => []);
  const computers = devices.filter(d => d.client === 'pi');
  if (!computers.length || agents.some(a => a.kind !== 'server')) return;
  const names = computers.map(d => d.label && d.label !== d.client ? d.label : 'Pi').slice(0, 3).join('、');
  note.textContent = `已登录的电脑：${names}。第 1 步已完成，还差第 2 步：在那台电脑的 Pi 或 DSH 中输入 /live remote on，再点右上角刷新。`;
  note.hidden = false;
}

function selectedAgent() {
  const id = execution === 'server' ? hosted.agent_id : agentId;
  return agents.find(a => a.agent_id === id && (a.kind === 'server') === (execution === 'server'));
}

function agentState(a) {
  if (!a.online) {
    const seen = Number(a.last_seen);
    const ago = Number.isFinite(seen) && seen > 0 ? Math.round(Date.now() / 1000 - seen) : undefined;
    const text = ago === undefined ? '' : ago < 3600 ? ` · ${Math.max(1, Math.round(ago / 60))} 分钟前在线` : ago < 86400 ? ` · ${Math.round(ago / 3600)} 小时前在线` : ` · ${Math.round(ago / 86400)} 天前在线`;
    return {state: 'offline', text: `离线${text}`};
  }
  if (a.busy) return {state: 'busy', text: '在线 · 正在被另一个通话使用'};
  return {state: 'online', text: '在线 · 空闲'};
}

/**
 * Shows the mode on the start screen and in settings. `remember` only for the user's own choice: the renders while
 * things load (service-call stores before sign-in, a gateway without delegation) must not overwrite it (mode-prefs.js).
 */
function setMode(next, target = execution, {remember = false} = {}) {
  if (call) return;
  execution = target;
  mode = next === 'delegation' && (agentsAvailable || agentsLoading) ? 'delegation' : 'qa';
  if (remember) rememberMode(pref, PREFS, mode, execution);
  $('serverAgent').checked = mode === 'delegation' && execution === 'server';
  $('modeBlock').hidden = !agentsAvailable && !agentsLoading;
  $('serverAgent').disabled = hostedPending || agentsLoading;
  $('modeQa').hidden = mode !== 'delegation';
  const agent = selectedAgent();
  $('agentCard').hidden = mode !== 'delegation' || execution !== 'computer';
  $('hostedControls').hidden = mode !== 'delegation' || execution !== 'server';
  $('agentError').hidden = !agentsError;
  $('agentError').textContent = agentsError;
  const running = hosted.state === 'running';
  $('hostedStatus').textContent = hostedPending || agentsLoading ? '正在连接服务端 Agent…' : !hosted.enabled
    ? hosted.error || '服务器执行暂不可用，请稍后重试。' : agent?.online
      ? agent.busy ? '工作区正在被另一通对话使用' : '工作区已连接' : hostedError ? '工作区未连接'
        : running ? '工作区启动中…' : '工作区已停止，文件仍保留';
  $('startHosted').disabled = !hosted.enabled;
  $('startHosted').hidden = agentsLoading || hostedPending || !!agent?.online;
  $('hostedError').textContent = hostedError;
  $('hostedError').hidden = !hostedError;
  $('downloadHosted').hidden = !hosted.agent_id;
  $('downloadHosted').disabled = hostedPending || hostedDownloadPending;
  $('downloadHosted').textContent = hostedDownloadPending ? '正在导出…' : '导出工作区文件（ZIP）';
  $('agentName').textContent = agent ? agentTitle(agent) : '未选择电脑';
  $('agentSub').textContent = agent ? agentState(agent).text : '点这里选择一台电脑';
  renderHostedConnection();
  renderDemoPicker();
}

function renderHostedConnection() {
  const server = mode === 'delegation' && execution === 'server';
  const waiting = server && (agentsLoading || hostedPending);
  const status = $('agentReadyStatus');
  status.textContent = waiting ? '正在连接服务端 Agent…' : server ? hostedError : '';
  status.hidden = !status.textContent;
  status.className = waiting ? 'note' : 'error-text';
  $('start').disabled = !!audioSupport() || waiting;
}

function openAgents() {
  show('agents');
  renderAgentList();
  refreshAgents();
}

/** "Computer · folder", or "Demo title · computer" for a demo workspace. */
function agentTitle(agent) {
  const demo = demoWorkspace(agent);
  if (demo) return `${demo.title} · ${agent.name || agent.agent_id}`;
  return `${agent.name || agent.agent_id}${agent.workspace ? ` · ${agent.workspace}` : ''}`;
}

function confirmWorkspaceReset(workspace) {
  return confirmSheet({title: `重置「${workspace.title}」？`, body: '工作区里的文件会恢复成最初的版本，之后做的修改都会丢失。',
    action: '重置', danger: true});
}

/** Whether a site demo's calls delegate to the computer (the start-screen switch; off: the page tools alone). */
function demoDelegating() {
  return pref.get(PREFS.demoDelegate) === '1';
}

function selectQaMode() {
  pref.set(PREFS.serverAgent, 'off');
  setMode('qa', execution, {remember: true});
}

/** On the start screen of a demo server: pick a regular call or the computer for a workspace. */
function renderDemoPicker() {
  const list = demoWorkspaces();
  $('demoPicker').hidden = !list.length || !agentsAvailable || serviceTabOn();
  if ($('demoPicker').hidden) {
    if (serviceTabOn()) return;
    readyPreview.hide();
    $('view-ready').classList.remove('with-preview');
    return;
  }
  const computers = agents.filter(a => a.kind !== 'server');
  const qaChip = document.createElement('button');
  qaChip.type = 'button';
  qaChip.className = 'chip';
  qaChip.setAttribute('role', 'radio');
  qaChip.setAttribute('aria-checked', String(mode === 'qa'));
  qaChip.textContent = '普通通话';
  qaChip.addEventListener('click', selectQaMode);
  $('demoWorkspaces').replaceChildren(qaChip, ...list.map(workspace => {
    const agent = computers.find(a => a.workspace === workspace.name && a.online)
      ?? computers.find(a => a.workspace === workspace.name);
    const chip = document.createElement('button');
    chip.type = 'button';
    chip.className = 'chip';
    chip.setAttribute('role', 'radio');
    chip.textContent = workspace.title;
    chip.disabled = !agent?.online || agent.busy;
    chip.title = agent ? agentState(agent).text : '这个工作区的电脑没有连接';
    chip.setAttribute('aria-checked', String(mode === 'delegation' && execution === 'computer' && agent?.agent_id === agentId));
    chip.addEventListener('click', () => {
      agentId = agent.agent_id;
      pref.set(PREFS.agent, agentId);
      pref.set(PREFS.serverAgent, 'off');
      setMode('delegation', 'computer', {remember: true});
    });
    return chip;
  }));
  const sites = mode === 'delegation' && execution === 'computer' && demoHasPageTools(selectedAgent())
    && !demoIsGame(selectedAgent());
  $('demoDelegateRow').hidden = !sites;
  $('demoDelegateNote').hidden = !sites;
  $('demoDelegate').checked = demoDelegating();
  $('demoDelegateNote').textContent = demoDelegating()
    ? '开：语音助手把请求委派给后端模型（电脑上的 Agent），由它打开页面并回答，较慢。'
    : '关：语音助手自己用页面工具 show_page / read_page 打开和读取网页，不委派，更快。';
  const picked = mode === 'delegation' && execution === 'computer' && !call && readyPreview.show(selectedAgent());
  if (!picked) readyPreview.hide();
  $('view-ready').classList.toggle('with-preview', picked);
}

/** The start screen's 服务电话 tab (a demo server with GET /demo/service-calls): whether it is the one showing. */
function serviceTabOn() {
  return pref.get(PREFS.serviceTab) === '1' && serviceStores('en').length + serviceStores('zh').length > 0;
}

/** The store a service call would dial, when the 服务电话 tab is showing. */
function selectedService() {
  return serviceTabOn() ? serviceStore(pref.get(PREFS.serviceStore)) : undefined;
}

/** 服务电话: the trained stores by language, then ordering and returns; the picked one's prompt and tools beside. */
function renderServicePicker() {
  const available = serviceStores('en').length + serviceStores('zh').length > 0;
  $('readyTabs').hidden = !available;
  const on = serviceTabOn();
  $('readyTabVoice').setAttribute('aria-selected', String(!on));
  $('readyTabService').setAttribute('aria-selected', String(on));
  $('servicePicker').hidden = !on;
  $('promptLanguageRow').hidden = on;
  if (!on) {
    $('serviceDetails').hidden = true;
    setMode(mode);
    return;
  }
  renderDemoPicker();
  readyPreview.hide();
  const lang = pref.get(PREFS.serviceLang) === 'en' ? 'en' : 'zh';
  $('serviceLangs').replaceChildren(...[['zh', '中文'], ['en', 'English']].map(([id, label]) => {
    const chip = document.createElement('button');
    chip.type = 'button';
    chip.className = 'chip';
    chip.setAttribute('role', 'radio');
    chip.setAttribute('aria-checked', String(id === lang));
    chip.textContent = `${label} · ${serviceStores(id).length}`;
    chip.addEventListener('click', () => {
      pref.set(PREFS.serviceLang, id);
      renderServicePicker();
    });
    return chip;
  }));
  let store = selectedService();
  if (store?.lang !== lang) {
    store = serviceStores(lang)[0];
    pref.set(PREFS.serviceStore, store.id);
  }
  $('serviceGroups').replaceChildren(...['order', 'returns'].map(kind => {
    const group = document.createElement('div');
    group.className = 'stack-8 service-group';
    const stores = serviceStores(lang, kind);
    const label = document.createElement('div');
    label.className = 'label';
    label.textContent = `${KIND_TITLE[kind].zh} ${KIND_TITLE[kind].en} · ${stores.length} 家`
      + `（训练 ${stores.filter(s => s.split === 'train').length}，测试 ${stores.filter(s => s.split === 'test').length}）`;
    const chips = document.createElement('div');
    chips.className = 'chips chips-sm';
    chips.setAttribute('role', 'radiogroup');
    chips.setAttribute('aria-label', KIND_TITLE[kind].zh);
    chips.append(...stores.map(item => {
      const chip = document.createElement('button');
      chip.type = 'button';
      chip.className = `chip${item.split === 'test' ? ' chip-test' : ''}`;
      chip.setAttribute('role', 'radio');
      chip.setAttribute('aria-checked', String(item.id === store.id));
      chip.textContent = item.name;
      chip.title = item.split === 'test' ? '测试集：训练时没见过这家店' : '训练集';
      chip.addEventListener('click', () => {
        pref.set(PREFS.serviceStore, item.id);
        renderServicePicker();
      });
      return chip;
    }));
    group.append(label, chips);
    return group;
  }));
  renderStoreDetails($('serviceDetails'), store);
  $('serviceDetails').hidden = false;
  $('view-ready').classList.add('with-preview');
  $('start').disabled = !!audioSupport();
}

function renderAgentList() {
  const box = $('agentList');
  box.replaceChildren();
  const computers = agents.filter(a => a.kind !== 'server');
  $('agentSteps').open = computers.length === 0;
  $('agentListStatus').hidden = !agentsLoading && !agentsError;
  $('agentListStatus').textContent = agentsLoading ? '正在刷新…' : agentsError;
  $('agentsRefresh').disabled = agentsLoading;
  box.hidden = computers.length === 0;
  if (!computers.length) showSignedInComputers();
  const order = {online: 0, busy: 1, offline: 2};
  for (const a of computers.sort((x, y) => demoRank(x) - demoRank(y) || order[agentState(x).state] - order[agentState(y).state])) {
    const {state, text} = agentState(a);
    const item = document.createElement('button');
    item.type = 'button';
    item.className = 'item agent-item';
    item.disabled = state !== 'online' || agentsLoading || !!agentsError;
    item.setAttribute('aria-checked', String(a.agent_id === agentId));
    const icon = document.createElement('span');
    icon.className = 'item-icon';
    icon.innerHTML = ICONS.laptop; // static markup only
    const body = document.createElement('span');
    body.className = 'item-text';
    const title = document.createElement('span');
    title.className = 'item-title';
    title.textContent = agentTitle(a);
    const sub = document.createElement('span');
    sub.className = 'item-sub';
    const dot = document.createElement('span');
    dot.className = 'state-dot';
    dot.dataset.state = state;
    sub.append(dot, text);
    body.append(title, sub);
    item.append(icon, body);
    item.addEventListener('click', () => {
      agentId = a.agent_id;
      pref.set(PREFS.agent, agentId);
      pref.set(PREFS.serverAgent, 'off');
      setMode('delegation', 'computer', {remember: true});
      show('ready');
    });
    box.append(item);
  }
}

async function hostedAction(method, {automatic = false} = {}) {
  if (hostedPending || call) return;
  const server = agents.find(agent => agent.agent_id === hosted.agent_id);
  if (method === 'POST' && server?.busy) {
    hostedError = '工作区正在被另一通对话使用，请结束后重试。';
    setMode('delegation', 'server', {remember: true});
    return;
  }
  if (method === 'DELETE' && !(await confirmSheet({title: '停止服务器工作区？',
    body: '正在执行的任务会停止，工作区文件会保留。', action: '停止', danger: true}))) return;
  hostedPending = true;
  hostedError = '';
  const epoch = authEpoch;
  setMode('delegation', 'server', {remember: true});
  try {
    if (method === 'POST' && !automatic && hosted.state === 'running' && !server?.online) {
      await auth.api('DELETE', '/auth/hosted');
      if (epoch !== authEpoch || !auth.signedIn) return;
    }
    const result = await auth.api(method, '/auth/hosted');
    if (epoch !== authEpoch || !auth.signedIn) return;
    hosted = result;
    const deadline = Date.now() + 20000;
    for (let i = 0; ; i++) {
      await refreshAgents({registrationOnly: method === 'POST' && i < 8});
      if (method === 'DELETE' || selectedAgent()?.online || hosted.state !== 'running' || Date.now() >= deadline) break;
      await new Promise(resolve => setTimeout(resolve, Math.min(i < 8 ? 250 : 1000, deadline - Date.now())));
      if (epoch !== authEpoch || !auth.signedIn) return;
    }
    if (method === 'POST' && !selectedAgent()?.online)
      hostedError = '工作区未能连接，请点击「重新连接」重试。';
    if (method === 'DELETE') setMode('qa', 'server', {remember: true});
  } catch (error) {
    if (epoch === authEpoch) hostedError = error.message;
  } finally {
    if (epoch === authEpoch) {
      hostedPending = false;
      if (auth.signedIn) setMode(mode);
    }
  }
}

async function downloadHosted() {
  if (call || hostedPending || hostedDownloadPending) return;
  const epoch = authEpoch;
  const status = $('hostedExportStatus');
  hostedDownloadPending = true;
  status.textContent = '正在生成导出文件…';
  status.className = 'note';
  status.hidden = false;
  setMode(mode);
  try {
    const response = await fetch('/auth/hosted/archive', {headers: {Authorization: `Bearer ${await auth.bearer()}`}});
    if (epoch !== authEpoch || !auth.signedIn) return;
    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      throw new Error(data.error === 'hosted_busy' ? '请先结束使用该工作区的通话。'
        : data.error === 'hosted_archive_large' ? '文件超过下载上限，请先清理工作区。' : '文件下载失败，请重试。');
    }
    const blob = await response.blob();
    if (epoch !== authEpoch || !auth.signedIn) return;
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = 'AmphionLive-1-workspace.zip';
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    status.textContent = '已生成导出文件。';
  } catch (error) {
    if (epoch === authEpoch) {
      status.textContent = error.message;
      status.className = 'error-text';
    }
  } finally {
    if (epoch === authEpoch) {
      hostedDownloadPending = false;
      setMode(mode);
    }
  }
}

async function refreshStatus() {
  const dot = $('statusDot');
  const text = $('statusText');
  dot.dataset.state = '';
  text.textContent = '检查服务中…';
  const bearer = await auth.bearer().catch(() => undefined);
  const health = await probeHealth(serverUrl(), bearer ?? '');
  if (health === 'ok') {
    dot.dataset.state = 'ok';
    text.textContent = '服务在线';
  } else if (health === 'unavailable') {
    dot.dataset.state = 'down';
    text.textContent = '模型维护中';
  } else {
    text.textContent = auth.mode === 'key' ? '使用访问密钥' : '已登录';
  }
}

// ---------------------------------------------------------------- login

function wireLogin() {
  $('feishu').addEventListener('click', () => {
    if (!methods.feishu) return toast('飞书登录即将开放，请先使用邀请码。');
    location.assign('/auth/feishu/start'); // full page: the company SSO brings us back with the refresh cookie
  });
  $('invite').addEventListener('input', () => {
    if ($('invite').value.trim().length >= 4) $('nameRow').hidden = false;
  });
  $('inviteForm').addEventListener('submit', async event => {
    event.preventDefault();
    const code = $('invite').value.trim();
    const name = $('inviteName').value.trim();
    if (!code) return loginError('请输入邀请码。');
    if (!name) {
      $('nameRow').hidden = false;
      $('inviteName').focus();
      return loginError('再填一个显示名，方便你在设备列表里认出自己。');
    }
    $('redeem').disabled = true;
    try {
      await auth.redeemInvite(code, name);
      afterLogin();
    } catch (error) {
      loginError(error.code === 'invalid_invite' || error.status === 404 || error.status === 401 ? '邀请码无效、已过期或已用完。'
        : error.message);
    } finally {
      $('redeem').disabled = false;
    }
  });
  $('keyForm').addEventListener('submit', event => {
    event.preventDefault();
    const key = $('key').value.trim();
    if (key.length < 16) return loginError('访问密钥格式不对，请完整粘贴。');
    auth.useKey(key, $('rememberKey').checked);
    $('key').value = '';
    afterLogin();
  });
}

// ---------------------------------------------------------------- ready

function wireReady() {
  const chips = $('voices');
  for (const v of VOICES) {
    const chip = document.createElement('button');
    chip.type = 'button';
    chip.className = 'chip';
    chip.setAttribute('role', 'radio');
    chip.dataset.voice = v.id;
    chip.textContent = v.label.replace(/（.*）/, '');
    chip.addEventListener('click', () => selectVoice(v.id));
    chips.append(chip);
  }
  // 声音克隆: the replies in the user's own voice sample (voice-clone.js), beside the preset voices.
  const cloneChip = document.createElement('button');
  cloneChip.type = 'button';
  cloneChip.className = 'chip';
  cloneChip.setAttribute('role', 'radio');
  cloneChip.dataset.voice = 'clone';
  cloneChip.textContent = '声音克隆';
  cloneChip.addEventListener('click', () => selectVoice('clone'));
  chips.append(cloneChip);
  wireClone();
  selectVoice(VOICES.some(v => v.id === voice) || voice === 'clone' ? voice : 'serena');
  $('modeQa').addEventListener('click', selectQaMode);
  $('serverAgent').addEventListener('change', async () => {
    if ($('serverAgent').checked) await hostedAction('POST');
    else if (hosted.state === 'running') await hostedAction('DELETE');
    else setMode('qa', 'server', {remember: true});
    setMode(mode, execution, {remember: true});
    pref.set(PREFS.serverAgent, mode === 'delegation' && execution === 'server' ? 'on' : 'off');
  });
  $('connectComputer').addEventListener('click', openAgents);
  $('startHosted').addEventListener('click', () => hostedAction('POST'));
  $('downloadHosted').addEventListener('click', downloadHosted);
  $('agentCard').addEventListener('click', openAgents);
  $('demoDelegate').addEventListener('change', event => {
    pref.set(PREFS.demoDelegate, event.target.checked ? '1' : '');
    renderDemoPicker();
  });
  $('agentsBack').addEventListener('click', () => show('ready'));
  $('agentsRefresh').addEventListener('click', () => refreshAgents());
  setInterval(() => {
    if (auth.signedIn && !call && !agentsLoading && !hostedPending && !document.hidden
      && (view === 'agents' || (view === 'ready' || view === 'tokens') && mode === 'delegation')) refreshAgents();
  }, 5000);
  $('copyLogin2').addEventListener('click', () => copy('/live login', '已复制命令'));
  $('copyRemote').addEventListener('click', () => copy('/live remote on', '已复制命令'));
  $('copyRemoteOff').addEventListener('click', () => copy('/live remote off', '已复制命令'));
  $('openSettings').addEventListener('click', openTokens);
  $('openVoiceprint').addEventListener('click', openVoiceprint);
  $('voiceprintBack').addEventListener('click', () => {
    voiceprintView?.close();
    show('ready');
    refreshVoiceprintEntry();
  });
  $('start').addEventListener('click', () => startCall());
  $('readyTabVoice').addEventListener('click', () => {
    pref.set(PREFS.serviceTab, '');
    renderServicePicker();
  });
  $('readyTabService').addEventListener('click', () => {
    pref.set(PREFS.serviceTab, '1');
    renderServicePicker();
  });

  // iOS pauses the microphone (the model's clock) in the background: end cleanly instead of stalling
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'hidden' && call)
      endCall('页面切到后台或锁屏，通话已自动结束（浏览器会在后台暂停麦克风）。回到页面后可以重新开始。', 'warn');
  });
  window.addEventListener('pagehide', () => call && endCall(''));
}

function selectVoice(id) {
  voice = id;
  pref.set(PREFS.voice, id);
  for (const chip of $('voices').children) chip.setAttribute('aria-checked', String(chip.dataset.voice === id));
  $('clonePanel').hidden = id !== 'clone';
  renderClone();
}

let clone = loadClone(); // {pcm, seconds, source, warning}: the 声音克隆 sample, or null
let cloneRecording = null;
let clonePreviewUrl = '';

function renderClone(message = '', kind = 'note') {
  $('cloneRemove').hidden = !clone || !!cloneRecording;
  $('cloneRecord').textContent = cloneRecording ? '停止录音' : clone ? '重新录音' : '录音';
  $('cloneScript').hidden = !cloneRecording;
  if (clonePreviewUrl) URL.revokeObjectURL(clonePreviewUrl);
  clonePreviewUrl = clone && !cloneRecording ? cloneWavUrl(clone) : '';
  $('clonePreview').hidden = !clonePreviewUrl;
  if (clonePreviewUrl) $('clonePreview').src = clonePreviewUrl;
  const status = $('cloneStatus');
  status.className = kind === 'error' ? 'error-text' : 'note';
  status.textContent = message || (clone
    ? `已保存声音样本：${clone.seconds} 秒（${clone.source === 'record' ? '录音' : '上传'}${clone.trimmed ? `，取前 ${CLONE_MAX_SECONDS} 秒` : ''}）。${clone.warning || ''}`
    : '还没有声音样本：上传一段音频或直接录音。');
}

async function useCloneSample(blob, source) {
  renderClone('正在处理样本…');
  try {
    clone = await prepareSample(blob, source);
    saveClone(clone);
    renderClone();
  } catch (error) {
    renderClone(error.message || '无法处理这段音频。', 'error');
  }
}

function wireClone() {
  $('cloneFile').addEventListener('change', event => {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (file) useCloneSample(file, 'upload');
  });
  $('cloneRecord').addEventListener('click', async () => {
    if (cloneRecording) return cloneRecording.stop();
    try {
      cloneRecording = await recordSample(seconds => renderClone(
        `录音中 ${Math.min(seconds, CLONE_MAX_SECONDS).toFixed(1)} / ${CLONE_MAX_SECONDS} 秒，读完后点「停止录音」。`));
      renderClone(`录音中 0.0 / ${CLONE_MAX_SECONDS} 秒，读完后点「停止录音」。`);
      const blob = await cloneRecording.done;
      cloneRecording = null;
      await useCloneSample(blob, 'record');
    } catch (error) {
      cloneRecording = null;
      renderClone(error?.name === 'NotAllowedError' ? '没有麦克风权限，无法录音。' : '录音失败，请重试或改为上传音频。', 'error');
    }
  });
  $('cloneRemove').addEventListener('click', () => {
    clone = null;
    forgetClone();
    renderClone();
  });
}

/**
 * Opus costs gateway CPU, so it is for links where bandwidth matters: cellular, slow, or Data Saver.
 * Without the Network Information API (iOS Safari, Firefox) "auto" stays on PCM; the setting can force Opus.
 */
function wantOpus() {
  const choice = pref.get(PREFS.codec) || 'auto';
  if (choice !== 'auto') return choice === 'opus';
  const c = navigator.connection;
  if (!c) return false;
  return c.type === 'cellular' || c.saveData === true || ['slow-2g', '2g', '3g'].includes(c.effectiveType);
}

function serverUrl() {
  const typed = pref.get(PREFS.server);
  if (!typed) return defaultServerUrl(location);
  try {
    const url = new URL(typed);
    if (!['ws:', 'wss:', 'http:', 'https:'].includes(url.protocol)) throw new Error('scheme');
    url.search = '';
    return url.toString();
  } catch {
    return defaultServerUrl(location);
  }
}

// ---------------------------------------------------------------- the call

function startCall() {
  if (call) return;
  if (voice === 'clone' && !clone) {
    renderClone('先上传或录一段声音样本，再开始对话。', 'error');
    return readyNotice('声音克隆需要先上传或录一段声音样本。', 'error');
  }
  const service = selectedService();
  if (service) return startCallWith('delegation', undefined, service);
  if (mode === 'delegation' && (agentsLoading || agentsError)) {
    refreshAgents();
    return readyNotice('正在刷新执行位置，请稍后重试。');
  }
  if (mode === 'delegation' && !selectedAgent()) {
    if (execution === 'server') {
      hostedError = '工作区尚未连接，请点击「重新连接」。';
      setMode(mode);
      openTokens();
      return;
    }
    openAgents();
    return toast('先选择一台电脑。');
  }
  if (mode === 'delegation' && execution === 'server' && !selectedAgent().online && !selectedAgent().busy) {
    hostedError = '工作区已离线，请点击「重新连接」。';
    setMode(mode);
    openTokens();
    return;
  }
  if (mode === 'delegation' && (!selectedAgent().online || selectedAgent().busy))
    return readyNotice(selectedAgent().busy ? '执行位置正在被另一通对话使用。' : '执行位置已离线，请重新连接。', 'error');
  startCallWith(mode, mode === 'delegation' ? selectedAgent() : undefined);
}

/** A call in ``callMode`` with that computer, or (``service``) to a store on no computer, its backend this page. */
function startCallWith(callMode, agent, service) {
  // Audio must start inside this tap (iOS), before any await.
  const audio = new AudioIO();
  try {
    audio.unlock();
  } catch {
    readyNotice('无法启动音频，请刷新页面后重试。', 'error');
    return;
  }
  const current = {audio, voice, promptLanguage: service ? undefined : $('promptLanguage').value || undefined, attempt: 0,
    queuedSince: 0, captions: 0, mode: callMode, agent, service, tasks: new Map(), confirms: []};
  call = current;
  readyPreview.hide();
  readyNotice('');
  resetTalking();
  setPill('connecting', '正在连接…');
  show('talking');
  begin(current).catch(error => call === current && endCall(describeStartError(error), 'error'));
}

async function begin(current) {
  if (current.opus === undefined) current.opus = wantOpus() && (await opusSupported());
  if (!current.micStarted) {
    try {
      await current.audio.start();
    } catch (error) {
      if (call === current) endCall(describeStartError(error), 'error');
      return;
    }
    current.micStarted = true;
    wireAudio(current);
  }
  if (call !== current) return;
  let credential;
  try {
    credential = await auth.socketCredential();
  } catch (error) {
    if (call !== current) return;
    if (error.kind === 'auth') {
      endCall('');
      await auth.logout();
      show('login');
      loginError('登录已失效，请重新登录。');
    } else endCall(error.message, 'error');
    return;
  }
  if (call !== current) return;
  connect(current, credential);
}

function wireAudio(current) {
  const {audio} = current;
  audio.onPcm = pcm => {
    if (current.uplink) current.uplink.encode(pcm);
    else current.session?.sendAudio(pcm);
  };
  audio.onLevel = rms => {
    waves?.user.push(audio.muted ? 0 : rms);
    noteVoice(current, audio.muted ? 0 : rms);
  };
  audio.onPlayback = status => {
    current.playback = status;
    waves?.bot.push(status.rms ?? 0);
    current.botActive = status.playing && (status.rms ?? 0) > 0.003;
    updatePill(current);
  };
  audio.onInterrupted = message => call === current && endCall(`${message}通话已结束，可以重新开始。`, 'warn');
}

function connect(current, credential) {
  closeCodecs(current);
  current.queuePosition = undefined; // a new socket has no place in the gateway's queue yet
  if (current.voiceprint === undefined) current.voiceprint = callVoiceprint() ?? null; // fixed for the whole call
  // voiceprint captions: pending until the gateway says on; off (service gone) and fallback (never heard you) show
  // the usual captions and stay so when the call reconnects
  if (current.voiceprint && !['off', 'fallback'].includes(current.focus?.state))
    current.focus = {state: 'pending', heard: false, misses: 0};
  current.focusLine = undefined;
  // A site demo either delegates to its computer (no page tools) or runs on the page tools alone, with no computer
  // attached, so nothing can be handed off; other workspaces delegate as always.
  const pageToolsOnly = current.mode === 'delegation' && demoHasPageTools(current.agent)
    && (demoIsGame(current.agent) || !demoDelegating());   // a game always plays on its own tools
  // A service call: the store's rules and tools, as in training (no memories, no pre-rendered greeting: the
  // assistant opens as the store's staff), and this page as the store's backend.
  const {service} = current;
  if (service) current.serviceBackend = new ServiceBackend(service);
  const url = new URL(serverUrl());
  if (service) url.searchParams.set('call', 'service');
  const cloning = current.voice === 'clone' && clone;
  const session = new DuplexSession({url: url.href, credential, voice: cloning ? 'serena' : current.voice, mode: current.mode, promptLanguage: current.promptLanguage,
    voiceSample: cloning ? clone.pcm : '',
    agentId: pageToolsOnly || service ? undefined : current.agent?.agent_id, voiceprint: focusActive(current) ? current.voiceprint.id : undefined, protocols: offeredProtocols(current.opus),
    memories: current.mode === 'delegation' && !service ? demoVoiceInstructions(current.agent, !pageToolsOnly) : [],
    tools: service ? service.tools : pageToolsOnly ? demoSessionTools(current.agent) : [],
    instructions: service?.instructions ?? '', basePrompt: !service, withoutTools: service ? SERVICE_WITHOUT_TOOLS : [],
    greeting: !service});
  current.pageToolsOnly = pageToolsOnly;
  current.session = session;
  const mine = () => call === current && current.session === session;
  const codecFailed = message => {
    if (!mine()) return;
    pref.set(PREFS.codec, 'pcm'); // the next attempt goes uncompressed
    $('codecPref').value = 'pcm';
    endCall(`${message}。已切换为不压缩的 PCM 音频，请重新开始。`, 'error');
  };

  session.on('transport', ({transport}) => {
    if (transport === 'opus') {
      current.uplink = new OpusUplink(packet => session.sendAudio(packet), codecFailed);
      current.downlink = new OpusDownlink(samples => current.audio.playFloat(samples), codecFailed);
    }
    // A gateway holding a full house keeps the socket open before session.ready: that is the queue. This fallback
    // only covers a gateway that never says the position; once {"type":"queue"} arrives it is cancelled for good.
    clearTimeout(current.queueTimer);
    if (!Number.isFinite(current.queuePosition))
      current.queueTimer = setTimeout(() => mine() && session.state === 'starting' &&
        !Number.isFinite(current.queuePosition) && enterQueue(current), 1500);
  });
  session.on('queue', ({position}) => {
    if (!mine()) return;
    clearTimeout(current.queueTimer);
    current.queuePosition = Number(position);
    enterQueue(current, current.queuePosition);
  });
  session.on('ready', info => {
    if (!mine()) return;
    current.userCaptions = info.user_asr !== false;
    current.audio.setPrime?.(info.audio_prime_ms);
    clearTimeout(current.queueTimer);
    clearTimeout(current.retryTimer);
    if (current.queuedSince && $('vibrate').checked) navigator.vibrate?.([120, 80, 120]);
    current.queuedSince = 0;
    current.readyAt = Date.now();
    show('talking');
    setMuted(false);
    renderCallPrompt(current, info);
    if (current.voice === 'clone' && info.voice !== 'clone')
      toast('这个模型服务器不支持声音克隆，本次通话使用默认音色。');
    if (!current.captions) addCaption('system', current.service
      ? `已接通「${current.service.name}」，你是顾客，可以等客服开口，也可以直接说` : '已接通，可以直接说话，随时打断');
    updatePill(current);
    requestWakeLock(current);
  });
  session.on('greeting', buffer => { if (mine()) current.audio.playGreeting(buffer); });
  session.on('audio', buffer => (current.downlink ? current.downlink.decode(buffer) : current.audio.play(buffer)));
  session.on('flush', () => {
    current.downlink?.flush(); // packets still decoding belong to the interrupted line
    current.audio.flush();
  });
  session.on('reply.started', () => {
    if (mine()) focusActive(current) ? checkFocus(current) : markUnrecognized(current);
    startBotCaption(current);
  });
  session.on('reply.text', ({delta}) => {
    heard(current, delta);
    if (!current.bot) startBotCaption(current);
    clearTimeout(current.previewCaptionTimer);
    if (preview.active) preview.caption(`${current.bot.text.textContent}${delta}`);
    current.bot.text.textContent += delta;
    scrollCaptions();
  });
  session.on('yield', () => interruptBot(current));
  session.on('reply.done', ({reason}) => {
    if (reason === 'yield') interruptBot(current);
    finishBot(current);
    // The line stays on the page a little after it is said, then clears.
    current.previewCaptionTimer = setTimeout(() => mine() && preview.caption(''), 6000);
  });
  session.on('stats', stats => {
    current.stats = stats;
  });
  session.on('user.text', ({delta, final, text}) => {
    if (!mine()) return;
    if (current.pageToolsOnly && final && text) current.lastSiteQuestion = text;
    heard(current, delta, text);
    if (focusActive(current)) return; // with a voiceprint, user.focus is the caption
    if (delta || text) clearVoice(current, true);
    userCaption(current, delta, final, text);
  });
  session.on('focus.state', ({state, reason}) => mine() && focusState(current, state, reason));
  session.on('user.focus', ({turn, text, final}) => {
    if (!mine() || !focusActive(current)) return;
    if (text) {
      current.focus.heard = true;
      clearVoice(current, true);
    }
    focusCaption(current, turn, text, final);
  });
  session.on('session.continued', () => {
    if (!mine()) return;
    finishBot(current);
    const divider = addCaption('system', '对话已自动续接');
    divider.el.classList.add('divider');
  });
  session.on('task.update', task => mine() && renderTask(current, task));
  session.on('tool_call', frame => mine() && runClientTool(current, session, frame));
  session.on('confirm.request', req => mine() && askConfirm(current, req));
  session.on('agent.reconnecting', () => mine() && agentReconnecting(current, true));
  session.on('agent.online', () => mine() && agentReconnecting(current, false));
  session.on('agent.offline', () => mine() && agentOffline(current));
  session.on('warning', ({message}) => toast(`服务器提示：${message}`));
  session.on('closed', info => mine() && closed(current, session, info));
  session.start();
}

async function closed(current, session, info) {
  let {kind, message} = info;
  if (kind === 'busy') return enterQueue(current, undefined, true);
  // the gateway gave up after its queue timeout: say so, and leave retrying to the user
  if (kind === 'queue_timeout' || kind === 'timeout') return endCall(message, 'warn');
  if (kind === 'network' && !session.opened) {
    // a refused handshake (401/429/503) looks like a network error to a browser: ask /healthz
    const bearer = await auth.bearer().catch(() => undefined);
    const health = await probeHealth(serverUrl(), bearer ?? '');
    if (call !== current) return;
    if (health === 'busy') return enterQueue(current, undefined, true);
    if (health === 'unavailable' || (health === 'auth' && auth.mode === 'key')) ({message} = FAILURES[(kind = health)]);
    else message = '无法建立连接（网络不稳定或服务繁忙），请稍后再试。';
  }
  if (kind.startsWith('agent_')) {
    endCall(message, 'error');
    refreshAgents();
    return;
  }
  if (kind === 'auth') {
    endCall('');
    if (auth.mode === 'key') auth.forgetKey();
    else await auth.logout();
    show('login');
    loginError(message);
    return;
  }
  endCall(kind === 'ended' ? '' : message, kind === 'ended' ? 'info' : 'error');
}

/** Full house: show the queue; refused sockets retry with a fresh ticket while the page stays open. */
function enterQueue(current, position, refused = false) {
  if (call !== current) return;
  if (!current.queuedSince) current.queuedSince = Date.now();
  show('busy');
  // keep the gateway's last reported position on screen; a refused socket has none until the retry is queued
  if (refused) current.queuePosition = undefined;
  const shown = Number.isFinite(position) ? position : current.queuePosition;
  $('queuePos').textContent = Number.isFinite(shown) ? String(shown) : '–';
  if (!refused) {
    $('busyRetry').textContent = '';
    return;
  }
  if (Date.now() - current.queuedSince > QUEUE_LIMIT_MS)
    return endCall('排队超过 10 分钟仍未接通，请稍后再试。', 'warn');
  closeCodecs(current);
  current.session = undefined;
  let wait = Math.min(30, 6 + 4 * current.attempt);
  const tick = () => {
    if (call !== current) return;
    if (wait <= 0) {
      current.attempt += 1;
      $('busyRetry').textContent = '正在重试…';
      begin(current).catch(error => call === current && endCall(describeStartError(error), 'error'));
      return;
    }
    $('busyRetry').textContent = `${wait} 秒后自动重试 · 已等待 ${formatTime(Date.now() - current.queuedSince)}`;
    wait -= 1;
    current.retryTimer = setTimeout(tick, 1000);
  };
  tick();
}

function describeStartError(error) {
  const name = error?.name ?? '';
  if (name === 'NotAllowedError' || name === 'SecurityError')
    return '没有麦克风权限。请在浏览器设置中允许本网站使用麦克风后重试（iOS：设置 → Safari → 麦克风）。';
  if (name === 'NotFoundError' || name === 'OverconstrainedError') return '没有找到可用的麦克风。';
  if (name === 'NotReadableError') return '麦克风正被其他应用占用（例如通话或录音），请关闭后重试。';
  return `无法开始通话：${redact(error?.message ?? error)}`;
}

function closeCodecs(current) {
  current.uplink?.close();
  current.downlink?.close();
  current.uplink = current.downlink = undefined;
}

function endCall(message, level = 'info') {
  const current = call;
  call = undefined;
  if (current) {
    if (current.confirming) closeSheet(null);
    clearInterval(current.statusTimer);
    clearTimeout(current.queueTimer);
    clearTimeout(current.retryTimer);
    current.session?.stop();
    closeCodecs(current);
    current.audio.stop();
    current.wakeLock?.release().catch(() => undefined);
  }
  preview.hide();
  stopWaves();
  if (view === 'talking' || view === 'busy') show('ready');
  renderDemoPicker();
  readyNotice(message, level);
}

async function requestWakeLock(current) {
  try {
    current.wakeLock = await navigator.wakeLock?.request('screen');
  } catch {
    // unsupported or denied: the visibility handler still ends the call cleanly
  }
}

// ---------------------------------------------------------------- talking view

function wireTalking() {
  $('captions').addEventListener('scroll', () => {
    const box = $('captions');
    captionsFollow = box.scrollHeight - box.scrollTop - box.clientHeight < 80;
    $('latestCaption').hidden = captionsFollow;
  }, {passive: true});
  $('latestCaption').addEventListener('click', () => {
    captionsFollow = true;
    scrollCaptions();
  });
  for (const [id, pane] of PANE_TABS) {
    $(id).addEventListener('click', () => selectWorkspacePane(pane));
    $(id).addEventListener('keydown', event => {
      if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
      event.preventDefault();
      const shown = PANE_TABS.filter(([tab]) => !$(tab).hidden);
      const at = shown.findIndex(([tab]) => tab === id);
      const step = event.key === 'ArrowRight' ? 1 : event.key === 'ArrowLeft' ? -1 : 0;
      const [nextTab, next] = event.key === 'Home' ? shown[0] : event.key === 'End' ? shown.at(-1)
        : shown[(at + step + shown.length) % shown.length];
      selectWorkspacePane(next);
      $(nextTab).focus();
    });
  }
  $('end').addEventListener('click', () => endCall(''));
  $('mute').addEventListener('click', () => setMuted(!call?.audio.muted));
  $('typeToggle').addEventListener('click', () => {
    const open = $('textForm').hidden;
    $('textForm').hidden = !open;
    $('typeToggle').setAttribute('aria-pressed', String(open));
    if (open) {
      selectWorkspacePane('conversation');
      $('text').focus();
    }
  });
  $('textForm').addEventListener('submit', event => {
    event.preventDefault();
    const text = $('text').value.trim();
    if (text && call?.session?.sendText(text)) {
      const cap = addCaption('user', text);
      cap.head.firstChild.textContent = '你 · 附加文字';
      cap.el.classList.add('attached');
      $('text').value = '';
      $('textForm').hidden = true;
      $('typeToggle').setAttribute('aria-pressed', 'false');
      toast('已附加。现在用语音说要怎么处理，例如「按我贴的内容……」。', 4500);
    }
  });
  // iOS Safari has no vibration API: do not offer what cannot happen
  if (typeof navigator.vibrate !== 'function') $('vibrate').closest('.toggle-row').hidden = true;
  $('busyBack').addEventListener('click', () => endCall('已取消排队。'));
  $('busyCancel').addEventListener('click', () => endCall('已取消排队。'));
  window.addEventListener('resize', () => {
    syncWorkspaceAccessibility();
    waves?.bot.resize();
    waves?.user.resize();
  });
}

function resetTalking() {
  // Attached text (delegation only): the model reads it as pasted material ([USER TEXT #n]) and acts when the user
  // refers to it by voice; typed text alone never starts a task (verified with the real model), and the qa model
  // ignores it, so it is offered only as an attachment in delegation mode.
  const callMode = call?.mode ?? mode;
  $('typeToggle').closest('.ctl').hidden = callMode !== 'delegation' || !!call?.service;
  $('captions').replaceChildren();
  captionsFollow = true;
  $('tasks').replaceChildren();
  $('tasks').hidden = true;
  $('taskPane').hidden = callMode !== 'delegation';
  $('workspaceTabs').hidden = callMode !== 'delegation';
  $('conversationLayout').dataset.mode = callMode;
  $('promptDetails').hidden = true;
  $('promptView').replaceChildren();
  // A demo workspace (demos/server.mjs) fills the call area with its page, reloading as files change; the
  // conversation and the tasks are tabs beside it.
  const previewing = callMode === 'delegation' && preview.show(call?.agent);
  $('previewTab').hidden = !previewing;
  $('sourcesTab').hidden = !previewing;
  $('conversationLayout').dataset.preview = previewing ? 'on' : 'off';
  $('taskConnection').hidden = true;
  $('latestCaption').hidden = true;
  selectWorkspacePane(previewing ? 'preview' : 'conversation');
  updateTaskOverview(call);
  $('timer').textContent = '00:00';
  $('statsLine').textContent = '输入延迟 – · 帧耗时 –';
  $('statsLine').hidden = !detailsOn;
  $('netHint').hidden = true;
  $('textForm').hidden = true;
  $('typeToggle').setAttribute('aria-pressed', 'false');
  setMuted(false);
}

function setMuted(muted) {
  call?.audio.setMuted(muted);
  $('mute').setAttribute('aria-pressed', String(muted));
  $('mute').setAttribute('aria-label', muted ? '取消静音' : '静音麦克风');
  $('muteLabel').textContent = muted ? '已静音' : '静音';
  if (call) updatePill(call);
}

function setPill(state, text) {
  $('pill').dataset.state = state;
  $('pillText').textContent = text;
}

function updatePill(current) {
  if (!current.readyAt) return;
  const on = current.service ? ` · ${current.service.name}` : current.pageToolsOnly ? ' · 页面工具（未委派）' : current.agent && current.agent.kind !== 'server'
    ? ` · ${current.agentOffline ? 'Agent 已离线' : current.agentReconnecting ? 'Agent 重连中' : `指挥 ${current.agent.name}`}`
    : '';
  if (current.botActive) setPill('speaking', `助手正在说 · 你可以随时打断${on}`);
  else if (current.audio.muted) setPill('muted', `麦克风已静音 · 模型听不到你${on}`);
  else if (current.hearing) setPill('listening', `正在听你说话…${on}`);
  else setPill('listening', current.agent || current.service ? `正在听${on}` : '正在听 · 请直接说话');
}

function startWaves() {
  if (!waves) {
    waves = {
      bot: new Waveform($('waveBot'), {color: COLORS.accent}),
      user: new Waveform($('waveUser'), {color: COLORS.userWave, loudColor: COLORS.userLoud}),
    };
  }
  waves.bot.resize();
  waves.user.resize();
  const current = call;
  if (current && !current.statusTimer) current.statusTimer = setInterval(() => tickTalking(current), 500);
  if (waveLoop) return;
  waveLoop = true;
  const frame = () => {
    if (view !== 'talking' || !waves) {
      waveLoop = false;
      return;
    }
    waves.bot.draw();
    waves.user.draw();
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}

function stopWaves() {
  waves?.bot.clear();
  waves?.user.clear();
}

function addCaption(role, text) {
  const box = $('captions');
  const el = document.createElement('div');
  el.className = `cap ${role}`;
  const head = document.createElement('div');
  head.className = 'cap-head';
  const who = document.createElement('span');
  who.textContent = role === 'bot' ? '助手' : role === 'user' ? '你' : '';
  head.append(who);
  const body = document.createElement('div');
  body.className = 'cap-text';
  body.textContent = text;
  if (role !== 'system') el.append(head);
  el.append(body);
  box.append(el);
  while (box.children.length > 60) box.firstChild.remove();
  if (call) call.captions += 1;
  scrollCaptions();
  return {el, head, text: body};
}

/** The user's own words (when the server sends user.text): one line grows by deltas until final. */
function userCaption(current, delta, final, text) {
  if (!liveCaptionsOn) return; // live transcription off: the user's words are not shown
  if (!current.userLine) {
    if (!delta && !text) return;
    current.userLine = addCaption('user', '');
    current.userLine.el.classList.add('live');
  }
  if (text !== undefined && final) current.userLine.text.textContent = text;
  else current.userLine.text.textContent += delta;
  scrollCaptions();
  if (final) {
    current.userLine.el.classList.remove('live');
    if (!current.userLine.text.textContent.trim()) current.userLine.el.remove();
    current.userLine = undefined;
  }
}

/** Microphone level -> whether the user is talking now (status pill) and has said something since the last caption. */
function noteVoice(current, rms) {
  if (call !== current || !current.readyAt) return;
  const now = Date.now();
  if (rms > VOICE_RMS) {
    if (!current.voiceMs) current.voiceStartAt = now;
    current.voiceMs = (current.voiceMs ?? 0) + 50;
    current.lastVoiceAt = now;
    if (current.voiceMs >= VOICE_MIN_MS) current.spokeAt = current.lastSpokeAt = current.voiceStartAt;
    // A request, not a blip: echo and short sounds pass VOICE_MIN_MS but not this (game turns use it).
    if (current.voiceMs >= REQUEST_MIN_MS) current.lastRequestAt = current.voiceStartAt;
  }
  const hearing = current.voiceMs >= VOICE_MIN_MS && now - (current.lastVoiceAt ?? 0) < VOICE_HOLD_MS;
  if (!hearing && now - (current.lastVoiceAt ?? 0) >= VOICE_HOLD_MS) current.voiceMs = 0;
  if (hearing !== !!current.hearing) {
    current.hearing = hearing;
    updatePill(current);
  }
}

/** A caption arrived: speech that started before it is written out; a recent placeholder is no longer needed. */
function clearVoice(current, captioned) {
  current.captionAt = Date.now();
  if (captioned && current.unrecognized && current.captionAt - current.unrecognized.at < 3000) current.unrecognized.el.remove();
  current.unrecognized = undefined;
}

/** The model answers speech the caption model wrote nothing for: say so instead of showing nothing. */
function markUnrecognized(current) {
  if (current.userCaptions === false || !liveCaptionsOn) return;
  const spokeAt = current.spokeAt;
  current.spokeAt = undefined;
  // only speech no caption has come for since it started (a caption mid-speech counts for the whole stretch)
  if (!spokeAt || current.userLine || (current.captionAt ?? 0) >= spokeAt) return;
  const line = addCaption('user', '这句没识别出文字');
  line.el.classList.add('unrecognized');
  current.unrecognized = {el: line.el, at: Date.now()};
}

// ---------------------------------------------------------------- voiceprint captions (labs)

function focusActive(current) {
  return current.focus?.state === 'pending' || current.focus?.state === 'on';
}

function focusState(current, state, reason) {
  const focus = current.focus;
  if (!focus || focus.state === 'off' || focus.state === 'fallback') return;
  if (state === 'on') {
    if (focus.state === 'on') return;
    focus.state = 'on';
    addCaption('system', `已开启声纹「${current.voiceprint.name}」：字幕只显示你的话`);
    return;
  }
  focus.state = 'off';
  finishFocusLine(current);
  addCaption('system', reason === 'voiceprint_not_found' ? '这个声纹已被删除，本次通话的字幕改为显示所有人的话。'
    : '声纹识别暂时不可用，本次通话的字幕改为显示所有人的话。');
  if (reason === 'voiceprint_not_found') {
    pref.set(PREFS.voiceprint, '');
    refreshVoiceprintEntry();
  }
}

/** The model keeps answering speech the voiceprint never matched: likely another device's voiceprint. */
function checkFocus(current) {
  const spokeAt = current.spokeAt;
  current.spokeAt = undefined;
  if (current.focus.heard || !spokeAt) return;
  current.focus.misses += 1;
  if (current.focus.misses < 3) return;
  current.focus.state = 'fallback';
  finishFocusLine(current);
  addCaption('system', '一直没认出你的声音，字幕已改为显示所有人的话。这个声纹可能是在别的设备上注册的，' +
    '可以在主页右上角「声纹」里为这台设备重新注册。');
}

/** The voiceprint's words: one line per turn, replaced by each snapshot; a final "" drops it. */
function focusCaption(current, turn, text, final) {
  if (!liveCaptionsOn) return; // live transcription off: the user's words are not shown
  let line = current.focusLine;
  if (line && line.turn !== turn) line = finishFocusLine(current);
  if (!line) {
    if (!text) return;
    line = current.focusLine = {...addCaption('user', ''), turn};
    line.el.classList.add('live');
  }
  line.text.textContent = text;
  scrollCaptions();
  if (final) finishFocusLine(current);
}

function finishFocusLine(current) {
  const line = current.focusLine;
  current.focusLine = undefined;
  if (!line) return undefined;
  line.el.classList.remove('live');
  if (!line.text.textContent.trim()) line.el.remove();
  return undefined;
}

function startBotCaption(current) {
  finishBot(current);
  for (const old of $('captions').querySelectorAll('.cap.now')) old.classList.remove('now');
  current.bot = addCaption('bot', '');
  current.bot.userTurn = current.lastSpokeAt;
  current.bot.el.classList.add('now', 'speaking');
}

function interruptBot(current) {
  const bot = current.bot;
  if (!bot || bot.head.querySelector('.tag')) return;
  const tag = document.createElement('span');
  tag.className = 'tag';
  tag.textContent = '已被打断';
  bot.head.append(tag);
  bot.el.classList.remove('now');
  finishBot(current);
}

function finishBot(current) {
  const bot = current.bot;
  if (!bot) return;
  bot.el.classList.remove('speaking');
  if (!bot.text.textContent && !bot.head.querySelector('.tag')) bot.el.remove();
  current.bot = undefined;
}

function scrollCaptions() {
  const box = $('captions');
  if (captionsFollow) box.scrollTop = box.scrollHeight;
  $('latestCaption').hidden = captionsFollow || !box.children.length;
}

const PANE_TABS = [['conversationTab', 'conversation'], ['tasksTab', 'tasks'], ['previewTab', 'preview'], ['sourcesTab', 'sources']];

function selectWorkspacePane(pane) {
  $('conversationLayout').dataset.pane = pane;
  preview?.showSources(pane === 'sources');
  for (const [id, value] of PANE_TABS) {
    $(id).setAttribute('aria-selected', String(value === pane));
    $(id).tabIndex = value === pane ? 0 : -1;
  }
  syncWorkspaceAccessibility();
  waves?.bot.resize();
  waves?.user.resize();
}

function syncWorkspaceAccessibility() {
  // Tabs on a phone, and at any width while a demo page fills the call area.
  const mobile = (matchMedia('(max-width: 759px)').matches || $('conversationLayout').dataset.preview === 'on')
    && mode === 'delegation';
  const selected = $('conversationLayout').dataset.pane;
  $('conversationPane').inert = mobile && selected !== 'conversation';
  $('taskPane').inert = mobile && selected !== 'tasks';
  $('previewPane').inert = mobile && selected !== 'preview';
  const panes = [['conversationPane', '对话记录', 'conversationTab'], ['taskPane', '任务进展', 'tasksTab'],
    ['previewPane', '预览', 'previewTab']];
  for (const [id, label, tab] of panes) {
    $(id).setAttribute('role', mobile ? 'tabpanel' : 'region');
    if (mobile) {
      $(id).removeAttribute('aria-label');
      $(id).setAttribute('aria-labelledby', tab);
    } else {
      $(id).removeAttribute('aria-labelledby');
      $(id).setAttribute('aria-label', label);
    }
  }
}

function updateTaskOverview(current) {
  const tasks = [...(current?.tasks.values() ?? [])];
  const pending = tasks.filter(t => t.status === 'needs_confirm').length;
  const running = tasks.filter(t => t.status === 'running').length;
  const last = tasks.at(-1);
  const text = pending ? '等待确认' : running ? `${running} 个进行中` : tasks.length ? TASK_STATUS[last.status] : '等待任务';
  $('tasksEmpty').hidden = tasks.length > 0;
  $('taskCount').textContent = String(tasks.length);
  $('taskOverview').textContent = text;
  $('taskOverview').dataset.state = pending ? 'needs_confirm' : running ? 'running' : last?.status ?? 'empty';
  $('taskTabStatus').textContent = pending ? '待确认' : running ? '进行中' : tasks.length ? String(tasks.length) : '等待中';
  $('taskTabStatus').dataset.state = pending ? 'needs_confirm' : running ? 'running' : last?.status ?? 'empty';
  $('tasksTab').setAttribute('aria-label', `任务，${tasks.length} 个，${text}`);
}

function formatTime(ms) {
  const s = Math.max(0, Math.floor(ms / 1000));
  return `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;
}

function tickTalking(current) {
  if (call !== current) return;
  const {session} = current;
  const now = Date.now();
  if (current.readyAt) $('timer').textContent = formatTime(now - current.readyAt);
  if (!session) return;
  if (!current.rateAt || now - current.rateAt >= 1900) {
    if (current.rateAt && current.rateSession === session) {
      const s = (now - current.rateAt) / 1000;
      current.kbps = {up: ((session.sentBytes - current.rateSent) * 8) / s / 1000,
        down: ((session.receivedBytes - current.rateReceived) * 8) / s / 1000};
    }
    Object.assign(current, {rateAt: now, rateSession: session, rateSent: session.sentBytes,
      rateReceived: session.receivedBytes});
  }
  const parts = [];
  const st = current.stats;
  const grade = (v, good, warn) => (v <= good ? '' : v <= warn ? 'warn' : 'bad');
  parts.push([`输入延迟 ${st?.input_lag_ms ?? '–'} ms`, st ? grade(st.input_lag_ms ?? 0, 200, 500) : '']);
  parts.push([`帧耗时 ${st?.frame_ms_p50 != null ? Math.round(st.frame_ms_p50) : '–'} ms`,
    st ? grade(st.frame_ms_p50 ?? 0, 60, 80) : '']);
  if (st?.backlog_frames > 1) parts.push([`积压 ${st.backlog_frames} 帧`, grade(st.backlog_frames, 1, 3)]);
  const codec = session.transport === 'opus' ? 'Opus' : 'PCM';
  parts.push([current.kbps ? `${codec} ↑${Math.round(current.kbps.up)} ↓${Math.round(current.kbps.down)} kbps` : codec, '']);
  const underruns = current.playback?.underruns ?? 0;
  if (underruns) parts.push([`卡顿 ${underruns}`, 'warn']);
  const upMs = Math.round(session.bufferedAmount / (session.transport === 'opus' ? 3 : 32));
  // everyone gets one plain sentence when the audio is visibly suffering (rule: client.js networkUnstable)
  current.gaps ??= [];
  for (let n = current.seenUnderruns ?? 0; n < underruns; n += 1) current.gaps.push(now);
  current.seenUnderruns = underruns;
  current.gaps = current.gaps.filter(t => now - t <= 60000);
  const triggered = networkUnstable({gaps: current.gaps, uploadBacklogMs: upMs, now});
  if (triggered) current.unstableAt = now;
  const unstable = triggered || networkUnstable({now, lastShownAt: current.unstableAt});
  $('netHint').textContent = UNSTABLE_TEXT;
  $('netHint').hidden = detailsOn || !unstable;
  $('statsLine').hidden = !detailsOn;
  if (upMs > 300) parts.push([`上行积压 ${upMs} ms`, upMs > 1000 ? 'bad' : 'warn']);
  const line = $('statsLine');
  line.replaceChildren();
  parts.forEach(([text, level], i) => {
    if (i) line.append(document.createTextNode('·'));
    const span = document.createElement('span');
    span.textContent = text;
    if (level) span.className = level;
    line.append(span);
  });
  if (upMs > 3000 && !current.slowWarned) {
    current.slowWarned = true;
    toast('网络上行太慢，语音在本机积压，对话会有明显延迟。');
  }
}

// ---------------------------------------------------------------- remote delegation: tasks during the call

const TASK_STATUS = {running: '进行中', needs_confirm: '等待确认', done: '已完成', failed: '失败', stopped: '已停止'};

function renderTask(current, t) {
  if (t.presentation === 'dialogue' && t.status !== 'needs_confirm') return;
  const box = $('tasks');
  const follow = box.scrollHeight - box.scrollTop - box.clientHeight < 80;
  let card = current.tasks.get(t.task_id);
  if (!card) {
    const el = document.createElement('details');
    el.className = 'task';
    el.open = true;
    const disclosure = document.createElement('summary');
    const head = document.createElement('div');
    head.className = 'task-head';
    const badge = document.createElement('span');
    badge.className = 'badge';
    const title = document.createElement('span');
    title.className = 'task-title';
    const stop = document.createElement('button');
    stop.type = 'button';
    stop.className = 'pill-btn danger-text';
    stop.append(icon('square'), document.createTextNode('停止'));
    stop.addEventListener('click', event => {
      event.preventDefault();
      event.stopPropagation();
      if (current.session?.cancelTask(t.task_id)) {
        stop.disabled = true;
        stop.textContent = '停止中…';
      }
    });
    const detail = document.createElement('div');
    detail.className = 'task-detail';
    head.append(badge, title, stop);
    card = {el, badge, title, stop, detail};
    disclosure.append(head);
    el.append(disclosure, detail, ...attachActivity(card));
    card.expanded = true;
    box.append(el);
    current.tasks.set(t.task_id, card);
  }
  let status = TASK_STATUS[t.status] ? t.status : 'running';
  if (current.agentOffline && (status === 'running' || status === 'needs_confirm')) status = 'failed';
  card.status = status;
  card.el.dataset.status = status;
  card.badge.dataset.state = status;
  card.badge.textContent = TASK_STATUS[status];
  if (t.title) card.title.textContent = t.title;
  if (typeof t.detail === 'string') card.detail.textContent = t.detail.slice(0, 2000);
  renderActivity(card, t);
  // a card with the computer's own conclusion shows that instead of the plain detail (usually the same text)
  card.detail.hidden = !card.detail.textContent || hasSummary(card);
  const live = status === 'running' || status === 'needs_confirm';
  card.stop.hidden = !live;
  if (live && !card.stop.textContent.startsWith('停止中')) card.stop.disabled = false;
  // the computer moved on (approved elsewhere, timed out, stopped): drop a confirmation still on screen
  if (current.confirming?.task_id === t.task_id && status !== 'needs_confirm') closeSheet(null);
  box.hidden = false;
  updateTaskOverview(current);
  if (follow) box.scrollTop = box.scrollHeight;
}

const PAGE_TOOL_NAMES = new Set(['show_page', 'read_page', 'search_site']);
const TOOL_STATES = {done: '已完成', failed: '失败', skipped: '已忽略', refused: '已拒绝', delegated: '已委派', forwarded: '已转交',
  answered: '已由页面回答'};

/**
 * One line in the conversation per tool the voice model called on this page: its name and arguments, how it went,
 * and, opened, the full result it was given.
 */
function toolCaption(frame, {state, result, ms, note}) {
  const args = Object.entries(frame.arguments ?? {}).map(([k, v]) => `${k}: ${v}`).join(', ');
  const el = document.createElement('details');
  el.className = `cap tool tool-${state}`;
  const summary = document.createElement('summary');
  const name = document.createElement('code');
  name.textContent = `${frame.name}(${args})`;
  const status = document.createElement('span');
  status.className = 'tool-state';
  status.textContent = `${TOOL_STATES[state]}${ms !== undefined ? ` · ${Math.round(ms)} ms` : ''}`;
  summary.append('工具调用 ', name, status);
  el.append(summary);
  const lines = [];
  if (note) lines.push(note);
  if (typeof result === 'string') lines.push(result);
  else if (result) {
    const {text, ...rest} = result;
    lines.push(JSON.stringify(rest));
    if (text) lines.push(`text（${text.length} 字）:\n${text}`);
  }
  const body = document.createElement('pre');
  body.className = 'tool-detail';
  body.textContent = lines.join('\n');
  el.append(body);
  $('captions').append(el);
  scrollCaptions();
}

/** The conversation's last words, the user's captions and the model's replies: they tell a client tool the language. */
function heard(current, delta, text) {
  current.heard = (text ?? `${current.heard ?? ''}${delta ?? ''}`).slice(-60);
}

/**
 * The voice model called one of this page's own tools (a demo workspace's show_page / read_page): run it here and give
 * the model the result, as compact JSON. The model sometimes repeats a call on the next frames; one run is enough.
 */
async function runClientTool(current, session, frame) {
  if (current.service) return runServiceTool(current, session, frame);
  if (current.pageToolsOnly && demoIsGame(current.agent)) return runGameTool(current, session, frame);
  if (frame.name === 'delegate' && current.pageToolsOnly) {
    // The model sometimes ends its answer to a page tool with a delegate call for the same request: a result would
    // start another reply that says the answer again. As for the page tools below: none until the user speaks.
    if (current.clientToolAt && !((current.lastSpokeAt ?? 0) > current.clientToolAt)) {
      toolCaption(frame, {state: 'skipped', note: '刚用页面工具回答过，用户还没有再提问，未执行，也不回结果'});
      return;
    }
    // No computer on this call: answer the request from the site (search, open the best page) as a finished task,
    // so the model has something to say; only when nothing matches is it told this cannot be done here.
    const started = performance.now();
    const request = String(frame.arguments?.text ?? '');
    const turn = current.lastSpokeAt;
    const spoken = current.bot && current.bot.userTurn === turn ? current.bot.text.textContent : '';
    const question = current.lastSiteQuestion;
    const answer = await answerFromSite(current.agent, request, current.heard ?? '')
      .catch(() => null);
    if (call !== current || current.session !== session) return;
    if (current.lastSpokeAt === turn && siteAnswerAlreadySpoken(question, request, spoken, answer?.text)) {
      current.clientToolAt = Date.now();
      toolCaption(frame, {state: 'answered', result: answer.text, ms: performance.now() - started,
        note: '已回答同一问题，页面已打开'});
      return;
    }
    const text = answer?.text
      ?? 'result failed\nDelegation is off for this call and nothing on the site matches. Tell the user briefly.';
    session.sendToolResult(text);
    current.clientToolAt = Date.now();
    toolCaption(frame, answer
      ? {state: 'answered', result: text, ms: performance.now() - started, note: `委派已关闭：已从网站找到答案并打开 ${answer.page}`}
      : {state: 'refused', result: text, note: '委派已关闭，网站上也没有找到相关内容'});
    return;
  }
  const key = `${frame.name} ${JSON.stringify(frame.arguments ?? {})}`;
  if (current.lastClientTool?.key === key && Date.now() - current.lastClientTool.at < 3000) return;
  current.lastClientTool = {key, at: Date.now()};
  // One page per request: after a result, the model tends to tour the site on its own, each result prompting the
  // next call and reply. A call before the user has spoken again (microphone, noteVoice) is not run and gets no
  // result: any answer, even a refusal, starts another turn, while none lets the model fall quiet.
  // lastSpokeAt, not spokeAt: the caption placeholder (markUnrecognized) clears spokeAt as each reply starts.
  if (PAGE_TOOL_NAMES.has(frame.name) && current.clientToolAt && !((current.lastSpokeAt ?? 0) > current.clientToolAt)) {
    toolCaption(frame, {state: 'skipped', note: '用户还没有再提问，未执行，也不回结果'});
    return;
  }
  const started = performance.now();
  const result = await runDemoTool(current.agent, frame, current.heard ?? '').catch(error => ({error: error.message}));
  if (call !== current || current.session !== session) return;
  if (!result) {
    // Not one of this page's tools: delegate and memory go to the gateway and the computer as always.
    toolCaption(frame, frame.name === 'delegate'
      ? {state: 'delegated', note: '已委派给后端模型，进展见「任务」'}
      : {state: 'forwarded', note: '由网关处理'});
    return;
  }
  current.clientToolAt = Date.now();
  const text = JSON.stringify(result);
  session.sendToolResult(text);
  // No task card for these (nothing is delegated): the conversation shows the call and what it returned.
  toolCaption(frame, {state: result.error ? 'failed' : 'done', result, ms: performance.now() - started});
}

/** A service call's tools: this page is the store's backend; nothing is delegated (no computer on the line). */
function runServiceTool(current, session, frame) {
  if (frame.name === 'memory') {
    toolCaption(frame, {state: 'forwarded', note: '由网关处理'});
    return;
  }
  const key = `${frame.name} ${JSON.stringify(frame.arguments ?? {})}`;
  if (current.lastClientTool?.key === key && Date.now() - current.lastClientTool.at < 3000) return;
  current.lastClientTool = {key, at: Date.now()};
  const result = frame.name === 'delegate' ? undefined : current.serviceBackend.run(frame.name, frame.arguments ?? {});
  if (!result) {
    const names = current.service.tools.map(tool => tool.name).join(', ');
    const text = `result failed\nThere is no computer on this call. Use the store's tools (${names}), `
      + 'or tell the caller briefly that this cannot be done on the phone.';
    session.sendToolResult(text);
    toolCaption(frame, {state: 'refused', result: text, note: '服务电话不委派，请模型用店铺工具'});
    return;
  }
  const text = JSON.stringify(result);
  session.sendToolResult(text);
  toolCaption(frame, {state: 'done', result, note: '店铺后台（本页面模拟）'});
}

/** 任务 › 提示词与工具: what this call's model reads, as the server reports it (session.ready, show_prompt). */
function renderCallPrompt(current, info) {
  if (current.mode !== 'delegation') return;
  const tools = Array.isArray(info.tools) ? info.tools : [];
  $('promptDetails').hidden = false;
  $('promptDetails').open = !!current.service;   // a store's prompt is the point of the call; a workspace's a detail
  if (typeof info.system_prompt !== 'string') {
    $('promptSummary').textContent = '';
    $('promptView').replaceChildren();
    const note = document.createElement('p');
    note.className = 'prompt-note';
    note.textContent = '这个模型服务器没有返回提示词（较早的版本不支持 show_prompt）。';
    $('promptView').append(note);
    return;
  }
  $('promptSummary').textContent = `${info.system_prompt.length} 字符 · ${tools.length} 个工具`;
  const where = current.service ? `系统消息只有「${current.service.name}」自己的说明，没有编程助手提示词，工具里没有 memory`
    : current.pageToolsOnly ? '工作区的语音说明在「saved memories」里，页面工具在通用工具之后'
      : '工作区的语音说明与账户记忆在「saved memories」里';
  renderPromptView($('promptView'), {systemPrompt: info.system_prompt, tools,
    note: `模型服务器回报的本次对话系统消息（模型 ${info.model ?? '—'}）。${where}。`});
  // A caller orders from the menu (or asks about an order): keep it at the top while the call goes on.
  if (current.service) $('promptView').prepend(renderStoreCard(current.service));
}

// One spoken request, one change to the game: the model otherwise plays on by itself, every result prompting a reply
// with the next call (a finished challenge, then the next, its stars...). So per request (REQUEST_MIN_MS of speech)
// it may look at the board, and make one call that changes it (several moves go in one move_robot); later calls get
// no result until the user speaks again, which lets the model fall quiet.
const GAME_LOOKS_PER_REQUEST = 3;
const GAME_READ_TOOLS = new Set(['look']);

/** A game call (demoIsGame): the game page in the call's preview runs it; its JSON result goes back to the model. */
async function runGameTool(current, session, frame) {
  if (frame.name === 'delegate') {
    const names = demoSessionTools(current.agent).map(tool => tool.name).join(', ');
    const text = `result failed\nThere is no computer on this call. Use the game tools (${names}), `
      + 'or tell the user briefly that the game cannot do that.';
    session.sendToolResult(text);
    toolCaption(frame, {state: 'refused', result: text, note: '游戏里不委派，请模型用游戏工具'});
    return;
  }
  if ((current.lastRequestAt ?? 0) > (current.gameTurnAt ?? 0)) {
    current.gameTurnAt = Date.now();
    current.gameActed = false;
    current.gameLooks = 0;
    current.gameRetries = 0;
  }
  // Not run, and no result: any result starts another reply, while none lets the model fall quiet.
  const reading = GAME_READ_TOOLS.has(frame.name);
  const skip = current.gameActed ? '这次请求已经执行过一步，等用户再说话，未执行，也不回结果'
    : reading && current.gameLooks >= GAME_LOOKS_PER_REQUEST ? '已经看过棋盘了，未执行，也不回结果' : '';
  if (skip) {
    toolCaption(frame, {state: 'skipped', note: skip});
    return;
  }
  if (reading) current.gameLooks = (current.gameLooks ?? 0) + 1;
  else current.gameActed = true;
  const started = performance.now();
  const result = await runDemoTool(current.agent, frame, current.heard ?? '', preview.frame)
    .catch(error => ({ok: false, error: error.message}));
  if (call !== current || current.session !== session) return;
  if (!result) {
    toolCaption(frame, {state: 'forwarded', note: '由网关处理'});   // memory: the gateway's
    return;
  }
  // A call the game refused (bad arguments, no path) changed nothing: the model may try again, twice.
  if (!reading && result.ok === false && (current.gameRetries = (current.gameRetries ?? 0) + 1) <= 2) current.gameActed = false;
  session.sendToolResult(JSON.stringify(result));
  toolCaption(frame, {state: result.ok === false ? 'failed' : 'done', result, ms: performance.now() - started});
}

/** The computer asks before a risky step; one sheet at a time, 120 s, no answer = refused by the computer. */
function askConfirm(current, req) {
  if (demoAutoApproves(current.agent)) {
    current.session?.confirm(req.confirm_id, true);
    toast(`已自动批准：${req.summary || '一个需要确认的操作'}`);
    return;
  }
  current.confirms.push(req);
  if (!current.confirming) nextConfirm(current);
}

async function nextConfirm(current) {
  const req = current.confirms.shift();
  current.confirming = req;
  if (!req || call !== current) {
    current.confirming = undefined;
    return;
  }
  navigator.vibrate?.(80);
  const timer = setTimeout(() => current.confirming === req && closeSheet(null), 120000);
  const result = await confirmSheet({title: 'Agent 请求确认', body: req.summary || 'Agent 要执行一个需要确认的操作。',
    action: '批准', cancel: '拒绝', danger: true, dismissable: false,
    note: `来自 ${current.agent?.name ?? 'Agent'}。120 秒内不处理视为拒绝。`});
  clearTimeout(timer);
  if (call === current && result !== null) {
    current.session?.confirm(req.confirm_id, result);
    toast(result ? '已批准。' : '已拒绝。');
  }
  current.confirming = undefined;
  if (call === current) nextConfirm(current);
}

/**
 * The computer dropped: every task still running or waiting for a confirmation is closed as failed, and an open
 * confirmation sheet goes away. The gateway also sends task.update failed for them; applying either first is fine
 * (renderTask is idempotent), and a repeated agent.offline changes nothing.
 */
/**
 * The computer's connection dropped and the gateway waits for it (45 s): its tasks keep running and their cards stay.
 * Approvals it had asked were denied by the gateway, so an open confirmation sheet goes away. `false`: it is back.
 */
function agentReconnecting(current, waiting) {
  if (current.agentOffline || Boolean(current.agentReconnecting) === waiting) return;
  current.agentReconnecting = waiting;
  if (waiting) {
    current.confirms = [];
    if (current.confirming) closeSheet(null);
    toast(`${current.agent?.name ?? 'Agent'} 网络中断，正在等它重连，任务会继续。`);
  } else {
    toast(`${current.agent?.name ?? 'Agent'} 已重新连上。`);
  }
  updatePill(current);
  $('taskConnection').hidden = !waiting;
  $('taskConnection').textContent = waiting ? '连接暂时中断，正在重连。任务仍在继续。' : '';
}

function agentOffline(current) {
  for (const [taskId, card] of current.tasks) {
    if (card.status === 'running' || card.status === 'needs_confirm')
      renderTask(current, {task_id: taskId, status: 'failed', detail: '任务连接已断开'});
  }
  current.confirms = [];
  if (current.confirming) closeSheet(null);
  if (current.agentOffline) return;
  current.agentOffline = true;
  current.agentReconnecting = false;
  $('taskConnection').hidden = false;
  $('taskConnection').textContent = '任务连接已断开，语音对话仍可继续。结束通话后可在设置中重新连接。';
  toast('Agent 已离线。');
  updatePill(current);
}

// ---------------------------------------------------------------- tokens view

function wireLiveCaptions() {
  const box = $('liveCaptions');
  box.checked = liveCaptionsOn;
  box.addEventListener('change', () => {
    liveCaptionsOn = box.checked;
    pref.set(PREFS.liveCaptions, liveCaptionsOn ? '1' : '');
    toast(liveCaptionsOn ? '通话时会显示你说的话。' : '已关闭实时字幕，只显示助手的话。');
  });
}

function wireDetails() {
  const box = $('showDetails');
  box.checked = detailsOn;
  box.addEventListener('change', () => {
    detailsOn = box.checked;
    pref.set(PREFS.details, detailsOn ? '1' : '');
    $('statsLine').hidden = !detailsOn;
    if (detailsOn) $('netHint').hidden = true;
    toast(detailsOn ? '通话时会显示连接详情。' : '已隐藏连接详情。');
  });
}

function wireLabs() {
  const row = $('labsRow');
  const box = $('labsDelegation');
  row.hidden = !labsOn;
  box.checked = labsOn;
  let taps = 0;
  let tapTimer;
  $('tokensTitle').addEventListener('click', () => {
    clearTimeout(tapTimer);
    tapTimer = setTimeout(() => (taps = 0), 1500);
    if (++taps < 5 || !row.hidden) return;
    row.hidden = false;
    row.closest('details').open = true;
    toast('已显示实验功能开关（在高级设置里）。');
  });
  box.addEventListener('change', () => {
    labsOn = box.checked;
    pref.set(PREFS.labs, labsOn ? '1' : '');
    refreshAgents();
    refreshMemoryEntry();
    refreshVoiceprintEntry();
    toast(labsOn ? '已开启实验功能：我的记忆、声纹字幕。' : '已关闭实验功能。');
  });
}


function wireTokens() {
  $('tokensBack').addEventListener('click', () => show('ready'));
  $('openAdmin').addEventListener('click', openAdmin);
  $('openMemory').addEventListener('click', openMemory);
  $('memoryBack').addEventListener('click', openTokens);
  $('openControl').addEventListener('click', () => openControl('tokens'));
  $('controlBack').addEventListener('click', () => (controlBack === 'tokens' ? openTokens() : show('ready')));
  $('openGuide').addEventListener('click', () => openGuide());
  $('controlGuide').addEventListener('click', () => openGuide());
  $('guideBack').addEventListener('click', () => show(guideBack));
  $('adminBack').addEventListener('click', openTokens);
  window.addEventListener('pagehide', () => adminView?.close());
  $('copyLogin').addEventListener('click', () => copy('/live login', '已复制命令'));
  wireLabs();
  wireDetails();
  wireLiveCaptions();
  $('copyKey').addEventListener('click', () => copy($('newKeyText').textContent, '已复制密钥，请妥善保存'));
  $('openKeys').addEventListener('click', openKeys);
  $('keysBack').addEventListener('click', openTokens);
  $('keysRefresh').addEventListener('click', refreshKeys);
  $('skForm').addEventListener('submit', event => { event.preventDefault(); createKey(); });
  $('hideKey').addEventListener('click', hideKey);
  $('copyBase').addEventListener('click', () => copy($('modelBase').textContent, '已复制 Base URL'));
  $('copyEndpoint').addEventListener('click', () => copy($('modelEndpoint').textContent, '已复制模型接口'));
  window.addEventListener('pagehide', () => { keysEpoch++; hideKey(); });
  $('logout').addEventListener('click', async () => {
    const all = auth.mode === 'account';
    if (all && !(await confirmSheet({title: '退出登录？', body: '同时撤销你在所有设备上的授权（网页、Pi）。个人密钥不受影响。',
      action: '退出并撤销', danger: true}))) return;
    await auth.logout(all);
    authEpoch++;
    agentsEpoch++;
    agents = [];
    agentsAvailable = false;
    mode = 'qa';
    $('newKey').hidden = true;
    $('newKeyText').textContent = '';
    show('login');
    loginError('');
    toast(all ? '已退出并撤销所有设备。' : '已清除本机保存的密钥。');
  });
  $('server').placeholder = defaultServerUrl(location);
  $('server').value = pref.get(PREFS.server);
  $('server').addEventListener('change', () => {
    const value = $('server').value.trim();
    pref.set(PREFS.server, value);
    if (value) toast('服务器地址已保存，下次通话生效。');
  });
  const promptLanguage = pref.get(PREFS.promptLanguage);
  $('promptLanguage').value = promptLanguage === 'en' || promptLanguage === 'zh' ? promptLanguage : '';
  $('promptLanguage').addEventListener('change', () => pref.set(PREFS.promptLanguage, $('promptLanguage').value));
  $('codecPref').value = pref.get(PREFS.codec) || 'auto';
  $('codecPref').addEventListener('change', () => pref.set(PREFS.codec, $('codecPref').value === 'auto' ? '' : $('codecPref').value));
}

const ICONS = {
  phone: '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="5" y="2" width="14" height="20" rx="2"/><path d="M11 18h2"/></svg>',
  laptop: '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="2" y="4" width="20" height="13" rx="2"/><path d="M8 21h8M12 17v4"/></svg>',
  key: '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="7.5" cy="15.5" r="4.5"/><path d="M10.7 12.3L21 2M16 7l3 3M14 9l2 2"/></svg>',
};

function deviceItem({icon, title, sub, onRevoke, confirm, action = '撤销', done = '已撤销。'}) {
  const item = document.createElement('div');
  item.className = 'item';
  const ic = document.createElement('div');
  ic.className = 'item-icon';
  ic.innerHTML = ICONS[icon]; // static markup from ICONS only, never server data
  const text = document.createElement('div');
  text.className = 'item-text';
  const t = document.createElement('div');
  t.className = 'item-title';
  t.textContent = title;
  text.append(t);
  for (const line of [sub].flat()) { // one line per entry, so a long detail breaks where it reads well
    const s = document.createElement('div');
    s.className = 'item-sub';
    s.textContent = line;
    text.append(s);
  }
  item.append(ic, text);
  if (onRevoke) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'pill-btn';
    button.textContent = action;
    button.addEventListener('click', async () => {
      if (confirm && !(await confirmSheet(confirm))) return;
      button.disabled = true;
      try {
        await onRevoke();
        item.remove();
        toast(done);
      } catch (error) {
        button.disabled = false;
        toast(error.message);
      }
    });
    item.append(button);
  }
  return item;
}

function daysLeft(expires) {
  const t = typeof expires === 'number' ? expires * (expires < 1e12 ? 1000 : 1) : Date.parse(expires ?? '');
  if (!Number.isFinite(t)) return '';
  const days = Math.ceil((t - Date.now()) / 86400000);
  return days > 0 ? `${days} 天后过期` : '即将过期';
}

const CLIENT_NAMES = {web: '网页登录', app: 'App', pi: 'Pi'};

function isAdmin() {
  return auth.mode === 'account' && auth.user?.role === 'admin';
}

/**
 * A bottom sheet in place of window.confirm. Resolves true (action) / false (cancel); closeSheet(null) dismisses it
 * from code (a timeout, or the task it asked about changed).
 */
function confirmSheet({title, body, action = '确定', cancel = '取消', danger = false, note = '', dismissable = true}) {
  closeSheet(null);
  sheetFocus = document.activeElement;
  const sheet = $('sheet');
  $('sheetTitle').textContent = title;
  $('sheetBody').textContent = body ?? '';
  $('sheetOk').textContent = action;
  $('sheetOk').dataset.danger = String(danger);
  $('sheetCancel').textContent = cancel;
  $('sheetNote').textContent = note;
  $('sheetNote').hidden = !note;
  sheet.hidden = false;
  $('sheetCancel').focus();
  return new Promise(resolve => {
    sheetResolve = resolve;
    $('sheetOk').onclick = () => closeSheet(true);
    $('sheetCancel').onclick = () => closeSheet(false);
    sheet.onclick = event => dismissable && event.target === sheet && closeSheet(false);
    document.onkeydown = event => {
      if (event.key === 'Escape' && dismissable) closeSheet(false);
      if (event.key === 'Tab') {
        event.preventDefault();
        (document.activeElement === $('sheetOk') ? $('sheetCancel') : $('sheetOk')).focus();
      }
    };
  });
}

function closeSheet(result) {
  const resolve = sheetResolve;
  if (!resolve) return;
  sheetResolve = undefined;
  $('sheet').hidden = true;
  $('sheetOk').onclick = $('sheetCancel').onclick = $('sheet').onclick = document.onkeydown = null;
  if (sheetFocus?.isConnected) sheetFocus.focus();
  sheetFocus = undefined;
  resolve(result);
}

function openAdmin() {
  if (!isAdmin()) return toast('需要管理员权限。');
  show('admin');
  adminView ??= new AdminView($('adminRoot'), auth, {toast, confirm: confirmSheet});
  adminView.open();
}

/** 我的记忆 is offered only when GET /auth/memories works for this credential (not on a legacy token). */
async function refreshMemoryEntry() {
  memoryView ??= new MemoryView($('memoryRoot'), auth, {toast, confirm: confirmSheet});
  const ok = await memoryView.available();
  $('openMemory').hidden = !ok || !labsOn;
  if (ok) $('memorySub').textContent = memoryView.memories.length ? `${memoryView.memories.length} 条 · 在委派任务时生效` : '让模型记住你的偏好';
}

/** 声纹 (labs) sits top right of the start page when the gateway offers it; the choice is this device's. */
async function refreshVoiceprintEntry() {
  voiceprintView ??= new VoiceprintView($('voiceprintRoot'), auth, {toast, confirm: confirmSheet,
    selected: () => pref.get(PREFS.voiceprint) || '', select: id => pref.set(PREFS.voiceprint, id),
    changed: () => updateVoiceprintChip()});
  voiceprintsOn = labsOn && auth.signedIn && (await voiceprintView.available());
  updateVoiceprintChip();
}

function updateVoiceprintChip() {
  const name = voiceprintsOn ? voiceprintView.selectedName() : '';
  $('openVoiceprint').hidden = !voiceprintsOn;
  $('openVoiceprint').dataset.on = name ? 'true' : 'false';
  $('voiceprintLabel').textContent = name ? `声纹 · ${name}` : '声纹';
  $('openVoiceprint').setAttribute('aria-label', name ? `声纹：只显示「${name}」的字幕` : '声纹：未使用');
}

/** The voiceprint this call asks for: only with labs on and the service there. */
function callVoiceprint() {
  const id = voiceprintsOn ? pref.get(PREFS.voiceprint) || '' : '';
  return id ? {id, name: voiceprintView.selectedName() || '声纹'} : undefined;
}

function openVoiceprint() {
  show('voiceprint');
  voiceprintView.open();
}

function openMemory() {
  show('memory');
  memoryView.open();
}

/** Shown at the bottom of 访问凭证; keep in step with CACHE in sw.js. */
const WEB_VERSION = 'v50';

/** "网页 v18", plus the Android shell version from its User-Agent ("LiveCodeAndroid/1.0.3"). */
function versionText(ua = navigator.userAgent) {
  const app = /LiveCodeAndroid(?:\/([\d.]+))?/.exec(ua);
  const parts = [];
  if (app) parts.push(app[1] ? `安卓 App ${app[1]}` : '安卓 App 1.0.2 或更早');
  parts.push(`网页 ${WEB_VERSION}`);
  return parts.join(' · ');
}

async function openTokens() {
  $('versionLine').textContent = versionText();
  show('tokens');
  $('openAdmin').hidden = !isAdmin();
  refreshMemoryEntry();
  if (auth.mode === 'account')
    auth.loadMe().then(() => ($('openAdmin').hidden = !isAdmin())).catch(() => undefined); // the role may have changed
  $('newKey').hidden = true;
  const list = $('devices');
  list.replaceChildren();
  $('logout').textContent = auth.mode === 'key' ? '清除本机保存的密钥并退出' : '退出登录并撤销所有设备';
  $('devicesNote').hidden = auth.mode !== 'account';
  if (auth.mode === 'key') {
    list.append(deviceItem({icon: 'key', title: '这台设备', sub: '使用访问密钥 · 管理设备需要登录账号'}));
    return;
  }
  list.append(deviceItem({icon: 'phone', title: '这台设备', sub: '当前会话 · 自动续期'}));
  let devices;
  try {
    devices = await auth.devices();
  } catch (error) {
    list.append(deviceItem({icon: 'laptop', title: '其他设备', sub: error.message}));
    return;
  }
  // the gateway does not say which web login is this browser, so every login is listed and revocable
  for (const d of devices) {
    const pi = d.client === 'pi';
    list.append(deviceItem({
      icon: pi ? 'laptop' : 'phone',
      title: `${CLIENT_NAMES[d.client] ?? d.client ?? '设备'}${d.label && d.label !== d.client ? ` · ${d.label}` : ''}`,
      sub: daysLeft(d.expires) || '已授权',
      onRevoke: () => auth.api('DELETE', `/auth/sessions/${encodeURIComponent(d.id)}`),
    }));
  }
}

function hideKey() {
  $('newKey').hidden = true;
  $('newKeyText').textContent = '';
}

function openKeys() {
  show('keys');
  hideKey();
  $('skForm').hidden = auth.mode !== 'account';
  $('keysAccount').textContent = auth.mode === 'account'
    ? `${auth.displayName} · 每个 SK 归属当前账号，共享账号的并发和每日额度。`
    : '请退出密钥登录，并使用飞书或邀请码登录账号后管理自己的 SK。';
  $('keyError').hidden = true;
  refreshKeys();
}

async function refreshKeys() {
  const epoch = ++keysEpoch;
  $('keysRefresh').disabled = true;
  $('modelInfo').hidden = true;
  $('modelError').hidden = true;
  await Promise.all([loadKeys(epoch), (async () => {
    try {
      const data = await auth.api('GET', '/v1/models');
      if (epoch !== keysEpoch || view !== 'keys') return;
      const model = data.data?.[0];
      if (!model?.endpoint || !data.base_url) throw new Error('模型接口信息不完整，请刷新重试。');
      $('modelBase').textContent = data.base_url;
      $('modelId').textContent = model.id;
      $('modelEndpoint').textContent = model.endpoint;
      $('modelInfo').hidden = false;
    } catch (error) {
      if (epoch !== keysEpoch || view !== 'keys') return;
      $('modelError').textContent = `无法读取模型接口：${error.message}。请点击右上角刷新重试。`;
      $('modelError').hidden = false;
    }
  })()]);
  if (epoch === keysEpoch) $('keysRefresh').disabled = false;
}

/** Personal keys, listed without plaintext and guarded against late account/view responses. */
async function loadKeys(epoch = keysEpoch) {
  const box = $('keyList');
  const note = text => box.replaceChildren(deviceItem({icon: 'key', title: '个人密钥', sub: text}));
  if (auth.mode !== 'account') return note('用访问密钥登录时不能查看或撤销个人密钥。请用飞书或邀请码登录后在这里管理。');
  let keys;
  note('正在读取…');
  try {
    keys = await auth.keys();
  } catch (error) {
    if (epoch !== keysEpoch || view !== 'keys') return;
    return note(error.status === 404 ? '个人密钥列表暂未开放。' : `无法读取个人密钥：${error.message}`);
  }
  if (epoch !== keysEpoch || view !== 'keys') return;
  keys = keys.filter(k => k.state !== 'revoked'); // revoked keys no longer work; the gateway keeps them for audit
  if (!keys.length) return box.replaceChildren(deviceItem({icon: 'key', title: '还没有个人密钥', sub: '创建后会显示在这里'}));
  box.replaceChildren(...keys.map(k => {
    const name = k.name || '个人密钥';
    const expired = k.state === 'expired';
    return deviceItem({
      icon: 'key',
      title: expired ? `${name}（已过期）` : name,
      sub: [`创建 ${stamp(k.created)} · ${expired ? `已于 ${stamp(k.expires, false)} 过期` : `到期 ${stamp(k.expires, false)}`}`,
        `最后使用 ${k.lastUsed ? stamp(k.lastUsed) : '从未使用'}`],
      action: expired ? '移除' : '撤销',
      done: expired ? '已移除。' : '已撤销，这个密钥不能再使用。',
      confirm: expired
        ? {title: '移除过期的密钥？', body: `「${name}」已经过期，移除后不再显示。`, action: '移除'}
        : {title: '撤销这个个人密钥？', body: `「${name}」撤销后立即失效，正在用它的脚本会无法再连接。撤销不能恢复，需要时请重新创建。`,
          action: '撤销', danger: true},
      onRevoke: async () => {
        await auth.revokeKey(k.id);
        setTimeout(loadKeys, 0); // re-read: the list (or its empty state) follows the gateway
      },
    });
  }));
}

/** 10-22 20:51 (or 2027-01-20 without the time); the year only when it is not this year. */
function stamp(seconds, withTime = true) {
  const t = Number(seconds) * (Number(seconds) < 1e12 ? 1000 : 1);
  if (!Number.isFinite(t) || !seconds) return '—';
  const d = new Date(t);
  const pad = n => String(n).padStart(2, '0');
  const date = `${d.getFullYear() === new Date().getFullYear() ? '' : `${d.getFullYear()}-`}${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
  return withTime ? `${date} ${pad(d.getHours())}:${pad(d.getMinutes())}` : date;
}

async function createKey() {
  if ($('createKey').disabled || !$('skForm').reportValidity()) return;
  const epoch = authEpoch;
  const pageEpoch = keysEpoch;
  $('createKey').disabled = true;
  $('keyError').hidden = true;
  hideKey();
  try {
    if (auth.mode !== 'account') throw Object.assign(new Error('创建个人密钥需要登录账号（邀请码或飞书登录）。'), {kind: 'auth'});
    const data = await auth.api('POST', '/auth/keys', {name: $('keyName').value.trim(),
      expires_days: Number($('keyDays').value)});
    if (epoch !== authEpoch || pageEpoch !== keysEpoch || view !== 'keys') return;
    const key = data.key ?? data.api_key ?? data.secret;
    if (!key) throw new Error('服务器没有返回密钥。');
    $('newKeyText').textContent = key;
    $('newKey').hidden = false;
    $('keyName').value = '';
    toast('密钥只显示这一次，请立即复制保存。', 5000);
    loadKeys();
  } catch (error) {
    if (epoch !== authEpoch || pageEpoch !== keysEpoch || view !== 'keys') return;
    $('keyError').textContent = error.status === 404 ? '个人密钥功能暂未开放。' : error.message;
    $('keyError').hidden = false;
  } finally {
    $('createKey').disabled = false;
  }
}

async function copy(text, done) {
  try {
    await navigator.clipboard.writeText(text);
    toast(done);
  } catch {
    toast('无法自动复制，请长按选择后复制。');
  }
}

boot();
