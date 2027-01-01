const fs = require('fs');
const path = require('path');
const vm = require('vm');
const assert = require('assert');

class Element {
  constructor(tag = 'div') {
    this.tag = tag;
    this.children = [];
    this.parent = null;
    this.className = '';
    this.dataset = {};
    this.style = {};
    this.attributes = {};
    this.value = '';
    this.textContent = '';
    this.disabled = false;
    this.selected = false;
    this.scrollHeight = 80;
    this.listeners = {};
    this._html = '';
    this.classList = {
      add: name => this._class(name, true),
      remove: name => this._class(name, false),
      toggle: (name, force) => this._class(name, force === undefined ? !this.classList.contains(name) : force),
      contains: name => this.className.split(/\s+/).includes(name),
    };
  }
  _class(name, enabled) {
    const names = new Set(this.className.split(/\s+/).filter(Boolean));
    enabled ? names.add(name) : names.delete(name);
    this.className = [...names].join(' ');
    return enabled;
  }
  set innerHTML(value) {
    this._html = String(value);
    for (const child of this.children) child.parent = null;
    this.children = [];
    const classes = [
      'load-model', 'default-model', 'conv-main', 'rename', 'delete',
      'tool-head', 'drawer-panel', 'icon',
    ];
    for (const className of classes) {
      if (new RegExp("class=[\"'][^\"']*\\b" + className + "\\b").test(this._html)) {
        const child = new Element(className.includes('model') || className.includes('main') || className === 'tool-head' ? 'button' : 'span');
        child.className = className;
        this.appendChild(child);
      }
    }
  }
  get innerHTML() { return this._html; }
  appendChild(child) { child.parent = this; this.children.push(child); return child; }
  querySelector(selector) {
    const wanted = selector.startsWith('.') ? selector.slice(1) : null;
    for (const child of this.children) {
      if (wanted && child.classList.contains(wanted)) return child;
      if (!wanted && selector.split(',').includes(child.tag)) return child;
      const nested = child.querySelector(selector);
      if (nested) return nested;
    }
    return null;
  }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  addEventListener(name, callback) { (this.listeners[name] ||= []).push(callback); }
  dispatch(name, event = {}) {
    for (const callback of this.listeners[name] || []) callback({...event, target: this, preventDefault: event.preventDefault || (() => {})});
  }
  focus() { this.focused = true; }
  requestSubmit() { return this.onsubmit?.({preventDefault() {}}); }
}

const ids = [
  'log', 'query', 'send', 'dot', 'notice', 'status', 'modelSelect', 'modelsDir',
  'modelInfo', 'modelStatus', 'modelList', 'convs', 'context', 'nav', 'newChat',
  'navButton', 'modelsButton', 'infoButton', 'modelsDrawer', 'infoDrawer',
  'pickFolder', 'saveFolder', 'rescanModels', 'slash', 'palette', 'chatForm',
  'ragMin', 'ragK', 'keepTurns', 'temperature', 'minP', 'maxTokens', 'repeatPenalty', 'thinkMode', 'webSearchToggle', 'conversationSearch',
];
const elements = new Map(ids.map(id => ['#' + id, new Element(
  id === 'query' ? 'textarea' : (id === 'modelSelect' || id === 'thinkMode') ? 'select' : id === 'chatForm' ? 'form' : 'div'
)]));
const tools = ['calc', 'clock', 'search'].map(name => {
  const element = new Element('button');
  element.dataset.tool = name;
  return element;
});
const settings = [
  ['ragMin', 'rag_min'], ['ragK', 'rag_k'], ['keepTurns', 'keep_turns'],
  ['temperature', 'temp'], ['minP', 'min_p'], ['maxTokens', 'n'], ['repeatPenalty', 'rep'],
].map(([id, setting]) => {
  const element = elements.get('#' + id);
  element.dataset.setting = setting;
  return element;
});
const closes = ['modelsDrawer', 'modelsDrawer', 'infoDrawer', 'infoDrawer'].map(target => {
  const element = new Element('button');
  element.dataset.close = target;
  return element;
});
const document = {
  querySelector(selector) {
    if (!elements.has(selector)) elements.set(selector, new Element());
    return elements.get(selector);
  },
  querySelectorAll(selector) {
    if (selector === '[data-tool]') return tools;
    if (selector === '[data-setting]') return settings;
    if (selector === '[data-close]') return closes;
    if (selector === '.drawer.show') return [elements.get('#modelsDrawer'), elements.get('#infoDrawer')].filter(item => item.classList.contains('show'));
    return [];
  },
  createElement: tag => new Element(tag),
};

const readyState = {
  ready: true, status: 'ready', loading: false, load_error: null,
  model: 'review · 1M', ckpt: '/models/review/best.pt', mode: 'forced',
  models: ['/models/review/best.pt'], commands: [
    ['help','','명령 목록'],['new','','새 대화'],['resume','','대화 열기'],['rename','','이름 변경'],
    ['export','','내보내기'],['context','','입력과 토큰'],['model','','모델 선택'],['clear','','내용 지우기']],
  tools: {calc: true, clock: true, search: false}, rag_min: 25, rag_k: 1, web_search: true,
  keep_turns: 1, block: 1024, temp: .3, min_p: .08, n: 12, rep: 1.2,
  models_dir: '/models', index_dir: '/index', default_ckpt: '/models/review/best.pt',
};
const server = {
  state: {...readyState, ready: false, model: null, ckpt: null, models: []},
  conversations: [],
  items: new Map(),
  requests: [],
};
let sequence = 0;
let fetchOverride = null;
let nativeExport = null;
function json(data, status = 200) {
  return {ok: status >= 200 && status < 300, status, statusText: String(status), json: async () => data};
}
async function defaultFetch(url, options = {}) {
  const body = options.body ? JSON.parse(options.body) : undefined;
  server.requests.push({url, body});
  if (url === '/api/state') return json(server.state);
  if (url === '/api/conversations') return json({conversations: server.conversations});
  if (url.startsWith('/api/conversation?')) {
    const id = decodeURIComponent(url.split('=')[1]);
    return json({conversation: {id, title: server.conversations.find(c => c.id === id)?.title || '새 대화', items: server.items.get(id) || []}});
  }
  if (url === '/api/conversation/new') {
    const id = body.id || 'conversation-' + (++sequence);
    const conversation = {id, title: body.title || '새 대화', preview: ''};
    server.conversations.unshift(conversation);
    server.items.set(id, []);
    return json({conversation});
  }
  if (url === '/api/conversation/rename') {
    const conversation = server.conversations.find(c => c.id === body.conversation_id);
    conversation.title = body.title;
    return json({conversation});
  }
  if (url === '/api/conversation/delete') {
    server.conversations = server.conversations.filter(c => c.id !== body.conversation_id);
    server.items.delete(body.conversation_id);
    return json({ok: true});
  }
  if (url === '/api/settings') {
    Object.assign(server.state, body.settings);
    return json({state: server.state});
  }
  if (url === '/api/cancel') return json({ok: true, status: 'cancelling'});
  if (url === '/api/import-local') return json({imported: body.conversations.length});
  if (url === '/api/feedback') return json({request_id: body.request_id, feedback: body.verdict
    ? {verdict: body.verdict, expected_tool: body.expected_tool, note: '', updated_at: 1} : null});
  if (url === '/api/models/config' || url === '/api/models/rescan') return json({state: server.state});
  if (url === '/api/models/load') return json({accepted: true, status: 'loading', ckpt: body.ckpt}, 202);
  if (url === '/api/cmd') {
    const [name, ...rest] = body.line.slice(1).split(' '), arg = rest.join(' ').trim();
    if (body.line === '/clear') {
      server.items.set(body.conversation_id, []);
      const conversation = server.conversations.find(c => c.id === body.conversation_id);
      return json({message: '이력 비움', state: server.state,
        conversation: {id: body.conversation_id, title: conversation?.title || '새 대화', items: []}});
    }
    if (name === 'new') {
      const id = 'conversation-' + (++sequence), conversation = {id, title: '새 대화', preview: ''};
      server.conversations.unshift(conversation); server.items.set(id, []);
      return json({action:'new',message:'',state:server.state,conversation:{...conversation,items:[]}});
    }
    if (name === 'resume' && !arg) return json({action:'resume',message:'',state:server.state,conversations:server.conversations});
    if (name === 'resume') {
      const conversation=server.conversations.find(value=>value.id===arg||value.title===arg);
      return json({action:'open',message:'',state:server.state,conversation:{...conversation,items:server.items.get(conversation.id)||[]}});
    }
    if (name === 'rename') {
      const conversation=server.conversations.find(value=>value.id===body.conversation_id);
      if(arg)conversation.title=arg;
      return json({action:arg?'renamed':'rename',message:'',state:server.state,conversation:{...conversation,items:server.items.get(conversation.id)||[]}});
    }
    if (name === 'export') return json({action:'export',message:'',state:server.state,export:{filename:'대화.md',mime:'text/markdown',content:'# 대화\n'}});
    if (name === 'context') return json({action:'context',message:'',state:server.state,context:'저장 당시 모델 · prompt 12\n[사용자]\n실제 입력'});
    if (name === 'model') return json({action:'model',message:'',state:server.state});
    if (name === 'help') return json({action:'help',message:'',state:server.state});
    return json({message: '완료', state: server.state});
  }
  throw new Error('Unhandled fetch: ' + url);
}
const fetch = (...args) => fetchOverride ? fetchOverride(...args) : defaultFetch(...args);
const storage = new Map();
const timers = new Map();
let timerSeq = 0;
const context = vm.createContext({
  document, fetch, TextDecoder, TextEncoder, console,
  pywebview: {api: {save_export: async (filename, content) => {nativeExport={filename,content};return '/tmp/'+filename;}}},
  localStorage: {
    getItem: key => storage.get(key) ?? null,
    setItem: (key, value) => storage.set(key, String(value)),
    removeItem: key => storage.delete(key),
  },
  crypto: {randomUUID: () => 'request-' + (++sequence)},
  prompt: () => null, confirm: () => true,
  setTimeout: (callback, delay) => { const id = ++timerSeq; timers.set(id, {callback, delay}); return id; },
  clearTimeout: id => timers.delete(id),
});
const html = fs.readFileSync(path.join(__dirname, '..', 'app', 'index.html'), 'utf8');
vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1], context);
const run = code => vm.runInContext(code, context);
const tick = () => new Promise(resolve => setImmediate(resolve));

function stream(events, chunkSize = 3) {
  const bytes = new TextEncoder().encode(events.map(event => 'data: ' + JSON.stringify(event) + '\r\n\r\n').join(''));
  let position = 0;
  return {
    ok: true,
    body: {getReader: () => ({read: async () => {
      if (position >= bytes.length) return {done: true};
      const value = bytes.slice(position, position + chunkSize);
      position += chunkSize;
      return {done: false, value};
    }})},
  };
}

async function main() {
  await tick();
  await tick();
  assert.equal(server.conversations.length, 1, 'boot creates an initial server conversation');
  assert.equal(elements.get('#query').disabled, false, 'composer permits model-independent commands before a model is ready');
  assert.equal(elements.get('#send').disabled, true);
  elements.get('#modelsButton').onclick();
  assert(elements.get('#modelsDrawer').classList.contains('show'), 'model management is available while not ready');

  server.state = {...readyState};
  run('applyState(' + JSON.stringify(readyState) + ')');
  assert.equal(elements.get('#modelSelect').children.length, 1, 'top bar has one model selector');
  assert.equal(elements.get('#query').disabled, false);
  assert.equal(elements.get('#currentModel').textContent, 'review', 'compact model button shows the active model');
  assert(elements.get('#modelList').children[0].innerHTML.includes('사용 중 · 기본 모델'), 'current and default labels can appear together');
  await run("loadModel('/models/new/best.pt',true)");
  assert.equal(run('STATE.ckpt'), '/models/review/best.pt', 'loading does not replace the active model');
  assert.equal(run('pendingCkpt'), '/models/new/best.pt');
  run('applyState(' + JSON.stringify(readyState) + ')');
  assert.equal(run('pendingCkpt'), null, 'successful state refresh clears the pending model');
  assert(run("formatMeta({status:'error',meta:{error:'DB에 저장된 오류'}})").includes('DB에 저장된 오류'));
  assert(!html.includes('입력과 답변은 이 기기에 저장됩니다'));
  assert(!html.includes('로컬에서 실행'));
  assert(!html.includes('위키 검색 사용 가능'));
  assert(html.includes('--bg:#101216') && html.includes('--panel:#15171b'), 'accepted charcoal palette is present');
  const composerMarkup = html.match(/<form id="chatForm"[\s\S]*?<\/form>/)[0];
  assert(!composerMarkup.includes('data-tool='), 'tool toggles stay out of the composer');
  assert(html.includes('.composer textarea:focus-visible{outline:none}'), 'textarea focus uses the composer border');

  const searchHtml = run("toolStep({name:'search',arg:'경복궁',result:[{title:'경복궁',text:'법궁',score:10},{title:'조선 궁궐',text:'배치',score:8}]},'req:0').innerHTML");
  assert(searchHtml.includes('검색 2개'));
  assert(searchHtml.includes('경복궁') && searchHtml.includes('조선 궁궐'));
  assert(!searchHtml.includes('score'), 'search disclosure hides raw score JSON');
  const longSearch = '가'.repeat(1000);
  run("var longSearchStep=toolStep({name:'search',arg:'긴 문단',result:[{title:'긴 문단',text:"+JSON.stringify(longSearch)+",score:12}]},'req:long')");
  const longSearchHtml = run('longSearchStep.innerHTML');
  assert(longSearchHtml.split('<div class="io">')[0].includes('검색 1개'), 'collapsed header shows only result count');
  assert(!longSearchHtml.split('<div class="io">')[0].includes('가가'), 'collapsed header does not leak long text');
  assert(longSearchHtml.includes(longSearch), 'expanded disclosure keeps the full parent passage');
  run("longSearchStep.querySelector('.tool-head').onclick()");
  assert(run('longSearchStep.classList.contains("open")'));
  run("var openStep=toolStep({name:'calc',arg:'1+1',result:'2'},'req:1');openStep.querySelector('.tool-head').onclick()");
  assert.equal(run("openTools.has('req:1')"), true, 'tool disclosure state survives rerenders');
  assert(run("toolStep({name:'calc',arg:'1+1',result:'2'},'req:1').classList.contains('open')"));

  server.requests.length = 0;
  tools.find(item => item.dataset.tool === 'search').onclick();
  await tick();
  const settingsRequest = server.requests.find(request => request.url === '/api/settings');
  assert.equal(settingsRequest.body.settings.tools.search, true, 'tool settings use the settings API');
  assert.equal(elements.get('#notice').textContent, '', 'successful settings save leaves no persistent notice');
  server.requests.length = 0;
  elements.get('#maxTokens').value = '500';
  elements.get('#maxTokens').oninput();
  assert.equal(run('pendingSettings.n'), 500, 'number input is queued before blur');
  await run('flushSettings()');
  assert.equal(server.requests.find(request => request.url === '/api/settings').body.settings.n, 500, 'queued sampling value is persisted before chat');

  assert.deepEqual([...run('COMMANDS.map(command=>command[0])')], ['help','new','resume','rename','export','context','model','clear']);
  await run("sendCommand('/help')");
  assert(elements.get('#palette').classList.contains('show'));
  assert.equal(elements.get('#palette').children.length, 8);
  elements.get('#query').value = '';
  elements.get('#palette').classList.remove('show');
  const firstConversation = run('currentId');
  await run("sendCommand('/new')");
  const newConversation = run('currentId');
  assert.notEqual(newConversation, firstConversation, '/new switches to a new server conversation');
  assert(server.conversations.some(conversation => conversation.id === firstConversation), '/new keeps the previous conversation');
  await run("sendCommand('/rename 작업 기록')");
  assert.equal(server.conversations.find(conversation => conversation.id === newConversation).title, '작업 기록');
  await run("sendCommand('/resume '+"+JSON.stringify(firstConversation)+")");
  assert.equal(run('currentId'), firstConversation, '/resume exact id opens the saved conversation');
  await run("sendCommand('/resume')");
  assert.equal(elements.get('#conversationSearch').focused, true, '/resume without an argument focuses conversation search');
  elements.get('#conversationSearch').value = '작업';
  elements.get('#conversationSearch').oninput();
  assert.equal(elements.get('#convs').children.length, 1, 'conversation search filters the existing sidebar');
  elements.get('#conversationSearch').value = '';
  elements.get('#conversationSearch').oninput();
  nativeExport = null;
  await run("sendCommand('/export')");
  assert.deepEqual(nativeExport, {filename:'대화.md',content:'# 대화\n'}, 'native export receives the server payload');
  await run("sendCommand('/context')");
  assert(elements.get('#context').textContent.includes('실제 입력'));
  assert(elements.get('#infoDrawer').classList.contains('show'));
  elements.get('#modelsDrawer').classList.remove('show');
  await run("sendCommand('/model')");
  assert(elements.get('#modelsDrawer').classList.contains('show'), '/model opens model management');

  const conversationId = run('currentId');
  const completed = [
    {type: 'user', text: '안녕', status: 'completed', request_id: 'request-chat'},
    {type: 'bot', text: '한글🙂 응답', status: 'completed', complete: true, request_id: 'request-chat',
      tools: [{name: 'calc', arg: '1+1', result: '2'}], meta: {gen_tokens: 4, sec: 1, prompt_tokens: 3, ctx: 'prompt context'}},
  ];
  fetchOverride = async (url, options = {}) => {
    if (url === '/api/chat') {
      const body = JSON.parse(options.body);
      assert.equal(body.conversation_id, conversationId);
      assert(body.request_id);
      assert.equal(Object.hasOwn(body, 'history'), false, 'SQLite server owns model history');
      server.items.set(conversationId, completed);
      return stream([
        {type: 'accepted', request_id: body.request_id},
        {type: 'tool', name: 'calc', arg: '1+1', result: '2'},
        {type: 'delta', text: '한글🙂 응답'},
        {type: 'done', request_id: body.request_id, status: 'completed', n: 4, sec: 1, prompt_tokens: 3, ctx: 'prompt context'},
      ]);
    }
    return defaultFetch(url, options);
  };
  await run("startChat('안녕',currentId)");
  assert.equal(run('busyRequest'), null);
  assert.equal(run('currentItems[1].text'), '한글🙂 응답');
  assert.equal(run('currentItems[1].status'), 'completed');
  assert.equal(elements.get('#context').textContent, 'prompt context');

  // 스트리밍 delta가 올 때 #log 전체를 매번 비우지 않고 활성 말풍선만 증분 갱신한다.
  run("setBusy({id:'stream-inc',conversationId:currentId,bot:null,restored:false})");
  run("updateLiveBot({type:'delta',text:'첫 '})");
  const liveBotEl = run('busyRequest.el');
  assert(liveBotEl && liveBotEl._answer, 'incremental streaming binds the live bot element');
  run("updateLiveBot({type:'delta',text:'토큰'})");
  assert.equal(run('busyRequest.el'), liveBotEl, 'subsequent deltas keep the same DOM node without full rerender');
  assert.equal(liveBotEl._answer.textContent, '첫 토큰');
  run('setBusy(null)');

  // <|think|> 스트리밍은 실시간으로 펼쳐지고, 첫 답변 delta가 오면 자동 접히며, 이력 재렌더 시 접힘·수동 펼침 유지 & HTML 이스케이프된다.
  run("setBusy({id:'stream-think',conversationId:currentId,bot:null,restored:false})");
  run("updateLiveBot({type:'think',text:'먼저 '})");
  const liveThinkEl = run('busyRequest.el');
  assert(liveThinkEl && liveThinkEl._thinkBox && liveThinkEl._thinkBox.classList.contains('live'), 'live think box is created');
  assert(liveThinkEl._thinkBox.classList.contains('open'), 'live think box opens while streaming');
  assert.equal(liveThinkEl._thinkName.textContent, '생각 중…');
  run("updateLiveBot({type:'think',text:'계산 <script>x</script>'})");
  assert.equal(run('busyRequest.el'), liveThinkEl, 'subsequent think chunks update incrementally without full rerender');
  assert.equal(liveThinkEl._thinkBody.textContent, '먼저 계산 <script>x</script>');
  assert.equal(liveThinkEl._thinkBody.innerHTML, '', 'think text uses textContent, never raw HTML');
  run("updateLiveBot({type:'delta',text:'정답'})");
  assert(!liveThinkEl._thinkBox.classList.contains('live'), 'first answer delta ends live think state');
  assert(!liveThinkEl._thinkBox.classList.contains('open'), 'think box collapses automatically once answer starts');
  assert.equal(liveThinkEl._thinkName.textContent, '생각 과정');
  assert.equal(liveThinkEl._thinkBox._head.attributes['aria-expanded'], 'false');
  run("updateLiveBot({type:'done',n:5,sec:1,prompt_tokens:3,think:'먼저 계산 <script>x</script>'})");
  assert.equal(run('busyRequest.bot.meta.think'), '먼저 계산 <script>x</script>');
  run('setBusy(null)');

  const savedThinkItem = run("renderItem({type:'bot',text:'정답',status:'completed',complete:true,request_id:'saved-th',tools:[],meta:{think:'저장된 생각'}})");
  assert(savedThinkItem._thinkBox && !savedThinkItem._thinkBox.classList.contains('open'), 'saved think box starts collapsed');
  savedThinkItem._thinkBox._head.onclick();
  assert(savedThinkItem._thinkBox.classList.contains('open'), 'clicking think-head expands saved think');
  assert.equal(run("openThinks.has('saved-th:think')"), true, 'expanded think state persists across rerenders');
  const rerenderedThink = run("renderItem({type:'bot',text:'정답',status:'completed',complete:true,request_id:'saved-th',tools:[],meta:{think:'저장된 생각'}})");
  assert(rerenderedThink._thinkBox.classList.contains('open'));

  server.requests.length = 0;
  elements.get('#thinkMode').onchange({target: {value: 'on'}});
  await tick();
  assert.equal(server.requests.find(r => r.url === '/api/settings').body.settings.think, 'on', 'thinkMode selector posts to /api/settings');

  // 여러 400M 모델(best/last/gguf)이 최신순으로 보이고 정리된 이름과 형식 배지가 표시된다.
  run('applyState(' + JSON.stringify({
    ...readyState,
    ckpt: '/runs/32_sft-v2_400M_2ep/sj-400m-sft-s7500-q8_0.gguf',
    models: [
      '/runs/31_sft-v2_400M_2ep/best.pt',
      '/runs/32_sft-v2_400M_2ep/last.pt',
      '/runs/32_sft-v2_400M_2ep/sj-400m-sft-s7500-q8_0.gguf',
    ],
  }) + ')');
  assert(elements.get('#modelList').children[0].innerHTML.includes('GGUF'), 'newest GGUF model appears first');
  assert(elements.get('#modelList').children[0].innerHTML.includes('400M · SFT v2 (run32 · 7.5k Q8)'), 'human-readable GGUF label is shown');
  assert(elements.get('#modelList').children[1].innerHTML.includes('400M · SFT v2 (run32 · last)'), 'human-readable last.pt label is shown');
  run('applyState(' + JSON.stringify(readyState) + ')');

  // 마크다운 렌더링은 HTML을 이스케이프해 XSS를 막고 굵게·코드·목록을 변환한다.
  const md = run("renderMarkdown('**핵심** `code` <script>x</script>\\n- 하나\\n- 둘')");
  assert(!md.includes('<script>'), 'markdown renderer escapes raw HTML tags');
  assert(md.includes('<strong>핵심</strong>') && md.includes('<code class="md-inline">code</code>'));
  assert(md.includes('<ul><li>하나</li><li>둘</li></ul>'));

  run('var judgedItem=' + JSON.stringify({type: 'bot', text: '뿌리에서', status: 'completed', complete: true,
    request_id: 'judge-me', tools: [{name: 'search', arg: '광합성', result: [{title: '광합성', text: '엽록체', score: 30}]}],
    meta: {mode: 'forced', decision: {label: 'search', backend: 'rules', abstained: false, fallback: true}}, feedback: null}));
  const judgedOuter = run('renderItem(judgedItem)');
  const row = judgedOuter.children.find(child => child.classList.contains('judge'));
  assert(row, 'completed answers get a judge row');
  assert.equal(row.children.find(child => child.classList.contains('judge-decision')).textContent,
    'forced · rules → 검색 · fallback', 'routing decision is visible next to the answer');
  const verdict = name => row.children.find(child => child.dataset.verdict === name);
  const feedbackPosts = () => server.requests.filter(request => request.url === '/api/feedback').map(request => request.body);
  server.requests.length = 0;
  verdict('read').onclick();
  await tick();
  assert.deepEqual(feedbackPosts(), [{request_id: 'judge-me', verdict: 'read', expected_tool: null}]);
  assert.equal(run('judgedItem.feedback.verdict'), 'read');
  assert(verdict('read').classList.contains('on'), 'saved verdict is highlighted');
  verdict('read').onclick();
  await tick();
  assert.equal(feedbackPosts().at(-1).verdict, null, 'clicking the active verdict clears it');
  assert.equal(run('judgedItem.feedback'), null);
  verdict('route').onclick();
  assert(row.classList.contains('picking'), 'routing verdict first asks for the correct tool');
  assert.equal(feedbackPosts().length, 2, 'opening the tool picker does not save anything');
  row.children.find(child => child.classList.contains('route-pick')).children.find(child => child.dataset.expected === 'none').onclick();
  await tick();
  assert.deepEqual(feedbackPosts().at(-1), {request_id: 'judge-me', verdict: 'route', expected_tool: 'none'});
  assert(row.children.find(child => child.classList.contains('route-pick')).children.find(child => child.dataset.expected === 'none').classList.contains('on'));
  const unfinished = run("renderItem({type:'bot',text:'부분',status:'interrupted',request_id:'stopped',tools:[],meta:{}})");
  assert(!unfinished.children.some(child => child.classList.contains('judge')), 'interrupted answers cannot be judged');
  assert(html.includes('font-size:12px;line-height:1.55;font-family:inherit'), 'passage text uses the body font, not monospace');

  server.state = {...readyState, ready: false, model: null, ckpt: null};
  run('applyState(' + JSON.stringify(server.state) + ')');
  elements.get('#query').value = '/clear';
  elements.get('#query').dispatch('input');
  assert.equal(elements.get('#send').disabled, false, '/clear is available without a loaded model');
  await elements.get('#chatForm').onsubmit({preventDefault() {}});
  assert.equal(run('currentItems.length'), 0, '/clear renders the returned empty conversation');
  assert.equal(elements.get('#log').children.length, 1, 'no command or result system message remains');
  assert(server.requests.some(request => request.url === '/api/cmd' && request.body.line === '/clear'));
  server.state = {...readyState};
  run('applyState(' + JSON.stringify(server.state) + ')');

  fetchOverride = async (url, options) => {
    if (url === '/api/chat') throw new Error('offline');
    return defaultFetch(url, options);
  };
  await run("startChat('실패',currentId)");
  assert.equal(run('busyRequest'), null, 'network failure restores controls');
  assert(elements.get('#notice').textContent.includes('offline'));
  assert(!elements.get('#send').classList.contains('stop'));

  fetchOverride = async (url, options) => {
    if (url === '/api/chat') return stream([
      {type: 'accepted', request_id: 'interrupted-request'},
      {type: 'delta', text: '부분'},
      {type: 'interrupted', request_id: 'interrupted-request', status: 'interrupted', message: '중단됨'},
    ]);
    return defaultFetch(url, options);
  };
  server.items.set(conversationId, [
    ...completed,
    {type: 'user', text: '중단', status: 'completed', request_id: 'interrupted-request'},
    {type: 'bot', text: '부분', status: 'interrupted', complete: false, request_id: 'interrupted-request', tools: [], meta: {}},
  ]);
  await run("startChat('중단',currentId)");
  assert.equal(run('currentItems.at(-1).status'), 'interrupted');
  assert.equal(run('currentItems.at(-1).complete'), false);

  fetchOverride = null;
  run("setBusy({id:'cancel-me',conversationId:currentId,restored:true})");
  await run('cancelGeneration()');
  const cancel = server.requests.find(request => request.url === '/api/cancel' && request.body.request_id === 'cancel-me');
  assert(cancel, 'stop sends the active request id');
  run('setBusy(null)');

  let submits = 0;
  elements.get('#chatForm').requestSubmit = () => { submits += 1; };
  elements.get('#query').dispatch('keydown', {key: 'Enter', keyCode: 229, isComposing: true});
  assert.equal(submits, 0, 'IME composition Enter does not submit');
  elements.get('#query').dispatch('keydown', {key: 'Enter', keyCode: 13, isComposing: false});
  assert.equal(submits, 1, 'plain Enter submits once');

  storage.delete('harness.sqlite-migrated.v1');
  storage.set('harness.convs', JSON.stringify([{id: 'legacy', title: '예전 대화', items: []}]));
  server.requests.length = 0;
  await run('migrateLegacy()');
  assert(server.requests.some(request => request.url === '/api/import-local'));
  assert.equal(storage.get('harness.sqlite-migrated.v1'), 'done');
  assert.equal(storage.has('harness.convs'), false, 'legacy data is removed only after successful import');

  // Web search toggle + MLX bundle badge regression tests
  server.state = {...readyState, web_search: true, models: ['/models/20_270102_sft_2B/model_q6.mlx']};
  run('applyState(' + JSON.stringify(server.state) + ')');
  const webBtn = elements.get('#webSearchToggle');
  assert.equal(webBtn.textContent, '켜짐', 'web search defaults to on');
  assert.equal(webBtn.attributes['aria-pressed'], 'true');
  assert.equal(run("modelFormat('/models/20_270102_sft_2B/model_q6.mlx')"), 'MLX');
  assert(elements.get('#modelList').children.some(c => c.innerHTML.includes('model-badge mlx')), 'MLX bundle renders MLX badge');
  server.requests.length = 0;
  webBtn.onclick();
  await tick();
  assert(server.requests.some(r => r.url === '/api/settings' && r.body.settings.web_search === false));
  assert.equal(webBtn.textContent, '꺼짐', 'clicking web search toggle turns it off');
  assert.equal(webBtn.attributes['aria-pressed'], 'false');

  console.log('UI runtime regression tests passed');
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
