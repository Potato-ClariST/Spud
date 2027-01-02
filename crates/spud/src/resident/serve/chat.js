'use strict';
const find = selector => document.querySelector(selector);
const main = find('main'), log = find('#log'), intro = find('#intro');
const chat = find('#chat'), input = find('#message'), send = find('#send');
const reset = find('#reset'), notice = find('#notice'), login = find('#login');
function add(parent, tag, text = '', className = '') {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = text;
  parent.append(node);
  return node;
}

// Axum emits one data line per event. Preserve split UTF-8 and partial lines.
async function* chunks(response) {
  let pending = '';
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  try {
    while (true) {
      const {done, value} = await reader.read();
      if (done) break;
      const lines = (pending + value).split('\n');
      pending = lines.pop();
      for (const line of lines) {
        if (!line.startsWith('data:')) continue;
        const data = line.slice(5).trim();
        if (data === '[DONE]') return;
        const chunk = JSON.parse(data);
        if (chunk.error) throw Error(chunk.error.message);
        yield chunk;
      }
    }
  } finally {
    reader.releaseLock();
  }
  throw Error('Stream ended before completion.');
}

function rate(value) {
  return Number.isFinite(value) ? value.toFixed(2) + ' tok/s' : '—';
}


const balanced = {temperature:0.7, top_k:20, top_p:0.9, min_p:0, presence_penalty:0, frequency_penalty:0};
const fast = {...balanced, temperature:0, top_k:0, top_p:1};
const defaults = {theme:'dark', reasoning_effort:'high', system:'', max_tokens:32768, seed:'', ...balanced};
const preset = find('#preset'), output = find('#output');
let capacity;
const controls = find('#controls'), preferences = find('#preferences');
const manage = find('#manage'), rename = find('#rename'), search = find('#search');
const chats = new Map();
const headers = {};
let settings = {...defaults}, db, current, model, active;
const files = find('#files'), attach = find('#attach'), previews = find('#attachments');
let canReadVideo = false;
let pendingImages = [], reading = false, requestBytes = 8 * 1024 * 1024;

function thumbnail(parent, url) {
  const image = add(parent, 'img');
  image.alt = typeof url === 'string' ? 'Attached image' : 'Video preview';
  image.src = typeof url === 'string' ? url : url.frames[0];
  if (typeof url !== 'string') parent.append(' Video · ' + url.frames.length + ' frames ');
}

function showAttachments(images) {
  pendingImages = images;
  previews.replaceChildren();
  previews.hidden = !images.length;
  images.forEach((url, i) => {
    const remove = add(previews, 'button');
    remove.setAttribute('aria-label', 'Remove image ' + (i + 1));
    thumbnail(remove, url);
    remove.append('×');
    remove.onclick = () => {
      if (!reading) showAttachments(images.filter((_, j) => j !== i));
    };
  });
  resize();
}

function attachmentBytes(item) {
  return typeof item === 'string' ? item.length : item.frames.reduce((n, s) => n + s.length, 0);
}

// The browser decodes the local file. The model receives timestamped
// temporal pairs. Never send an object URL or a filesystem path.
async function sampleVideo(file, budget) {
  const video = document.createElement('video');
  video.muted = true;
  video.preload = 'auto';
  const url = URL.createObjectURL(file);
  const wait = (event, start) => new Promise((resolve, reject) => {
    const finish = error => {
      clearTimeout(timer);
      video.removeEventListener(event, ready);
      video.removeEventListener('error', failed);
      if (error) reject(error); else resolve();
    };
    const ready = () => finish();
    const failed = () => finish(Error('Cannot decode this video. Try a browser-supported MP4 or WebM file.'));
    const timer = setTimeout(failed, 15000);
    video.addEventListener(event, ready);
    video.addEventListener('error', failed);
    start();
  });
  try {
    await wait('loadeddata', () => { video.src = url; });
    const {duration, videoWidth:w, videoHeight:h} = video;
    if (!Number.isFinite(duration) || duration <= 0 || !w || !h || duration > 60000)
      throw Error('Video requires a finite duration of up to 60000 seconds.');
    const fps = Math.min(2, 600 / duration);
    const count = Math.min(600, Math.max(1, Math.ceil(duration * fps)));
    const scale = Math.min(1, 1920 / Math.max(w,h), 1080 / Math.min(w,h));
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.round(w * scale));
    canvas.height = Math.max(1, Math.round(h * scale));
    const ctx = canvas.getContext('2d');
    const frames = [];
    for (let i = 0; i < count; i++) {
      if (i) await wait('seeked', () => { video.currentTime = i / fps; });
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      const frame = canvas.toDataURL('image/jpeg', 0.9);
      budget -= frame.length;
      if (budget < 0) throw Error('Video frames exceed the request limit. Choose a shorter clip.');
      frames.push(frame);
    }
    return {type:'video_frames', frames, fps};
  } finally {
    video.removeAttribute('src');
    video.load();
    URL.revokeObjectURL(url);
  }
}

async function loadFiles(items) {
  if (reading || active || attach.hidden || !items.length) return;
  reading = true;
  const original = pendingImages;
  resize();
  try {
    notice.textContent = '';
    const history = (current?.turns || []).flatMap(t => t.images || []);
    let bytes = [...history,...original].reduce((n,url) => n + attachmentBytes(url), 0);
    const images = [...original];
    for (const file of items) {
      if (canReadVideo && file.type.startsWith('video/')) {
        const video = await sampleVideo(file, requestBytes - bytes);
        bytes += attachmentBytes(video);
        images.push(video);
        continue;
      }
      if (!['image/png','image/jpeg'].includes(file.type)) throw Error('Choose a PNG or JPEG image.');
      bytes += 4 * Math.ceil(file.size / 3) + ('data:' + file.type + ';base64,').length;
      if (bytes > requestBytes) throw Error('Images exceed the request limit of ' + (requestBytes / 1048576) + ' MiB.');
      images.push(await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onerror = () => reject(Error('Could not read the image.'));
        reader.onload = () => resolve(reader.result);
        reader.readAsDataURL(file);
      }));
    }
    if (pendingImages === original) showAttachments(images);
  } catch (e) {
    notice.textContent = e.message;
  } finally {
    reading = false;
    resize();
  }
}
attach.onclick = () => files.click();
files.onchange = () => {
  loadFiles([...files.files]);
  files.value = '';
};
input.onpaste = e => {
  if (!attach.hidden && e.clipboardData.files.length) {
    e.preventDefault();
    loadFiles([...e.clipboardData.files]);
  }
};

function storageError() {
  find('#storage').textContent = 'Unable to save in this browser. Export chats before leaving.';
}

// Store only chat data and preferences. Authorization stays in memory.
function save(id, value) {
  if (!db) return;
  try {
    const tx = db.transaction('records', 'readwrite');
    tx.onabort = storageError;
    const store = tx.objectStore('records');
    if (value === undefined) store.delete(id);
    else store.put({id, value});
    tx.commit?.();
  } catch { storageError(); }
}

async function restore() {
  const records = await new Promise((resolve, reject) => {
    const request = indexedDB.open('spud-chat', 1);
    request.onupgradeneeded = () => request.result.createObjectStore('records', {keyPath:'id'});
    request.onerror = reject;
    request.onsuccess = () => {
      db = request.result;
      const read = db.transaction('records').objectStore('records').getAll();
      read.onerror = reject;
      read.onsuccess = () => resolve(read.result);
    };
  });
  for (const {id, value} of records) {
    if (id === 'settings') {
      settings = {...defaults};
      for (const name of Object.keys(defaults)) {
        if (Object.hasOwn(value ?? {}, name)) settings[name] = value[name];
      }
      // An empty field in the old UI meant "use the default".
      if (settings.max_tokens === '') settings.max_tokens = defaults.max_tokens;
    }
    else if (id === 'selected') current = value;
    else {
      if (!Array.isArray(value?.turns)) continue;
      const prompt = value.turns[0]?.prompt;
      if (prompt && value.title === prompt.replace(/\s+/g, ' ').slice(0,60)) value.title = promptTitle(prompt);
      chats.set(id, value);
    }
  }
}

const dark = matchMedia('(prefers-color-scheme: dark)');
function applyTheme(theme = settings.theme) {
  document.documentElement.dataset.theme = theme === 'system' ? (dark.matches ? 'dark' : 'light') : theme;
}
dark.onchange = () => applyTheme();
function updateBudget() {
  const used = current?.turns?.at(-1)?.total ?? 0;
  const meter = find('#context progress');
  const count = value => value.toLocaleString('en-US');
  if (capacity && Number.isFinite(used)) {
    meter.max = capacity;
    meter.value = used;
    meter.hidden = false;
    find('#context').classList.toggle('full', used >= capacity * 0.9);
    find('#context span').textContent = 'Context ' + count(used) + ' / ' + count(capacity);
  } else {
    meter.hidden = true;
    find('#context span').textContent = 'Context usage unavailable';
  }
  const limit = settings.max_tokens;
  const label = limit === 'auto' ? 'Auto' : limit % 1024 ? count(limit) : limit / 1024 + 'K';
  output.textContent = 'Output · ' + label;
}

function customLimit() {
  const custom = preset.value === 'custom';
  find('#custom').hidden = !custom;
  controls.elements.max_tokens.disabled = !custom;
  controls.elements.max_tokens.required = custom;
}
preset.onchange = customLimit;

function showSampling() {
  for (const [name, values] of Object.entries({balanced, fast})) {
    const matches = Object.entries(values).every(([key,v]) => controls.elements[key].valueAsNumber === v);
    find('#' + name).setAttribute('aria-pressed', String(matches));
  }
}
function fill(values) {
  for (const [name, value] of Object.entries(values)) {
    if (name !== 'max_tokens' && controls.elements[name]) controls.elements[name].value = value;
  }
  if ('max_tokens' in values) {
    preset.value = String(values.max_tokens);
    if (!preset.value) preset.value = 'custom';
    controls.elements.max_tokens.value = values.max_tokens === 'auto' ? '' : values.max_tokens;
    customLimit();
  }
  showSampling();
  if (values.theme) applyTheme(values.theme);
}
controls.oninput = showSampling;
find('#balanced').onclick = () => fill(balanced);
find('#fast').onclick = () => fill(fast);
find('#settings').onclick = output.onclick = event => {
  closeMenu();
  fill(settings);
  preferences.showModal();
  if (event.currentTarget === output) preset.focus();
};
find('#defaults').onclick = () => fill(defaults);
controls.elements.theme.onchange = event => applyTheme(event.target.value);
preferences.onclose = () => applyTheme();
for (const button of document.querySelectorAll('[data-close]')) {
  button.onclick = () => button.closest('dialog').close();
}
controls.onsubmit = event => {
  event.preventDefault();
  for (const field of controls.elements) {
    if (field.type === 'checkbox') settings[field.name] = field.checked;
    else if (field.name) settings[field.name] = field.type === 'number' && field.value !== ''
      ? field.valueAsNumber : field.value;
  }
  if (preset.value !== 'custom') {
    settings.max_tokens = preset.value === 'auto' ? 'auto' : Number(preset.value);
  }
  updateBudget();
  save('settings', settings);
  preferences.close();
};

function closeMenu() {
  document.body.classList.remove('open');
  find('#workspace').inert = false;
}
find('#menu').onclick = () => {
  document.body.classList.add('open');
  find('#workspace').inert = true;
  search.focus();
};
find('#closeMenu').onclick = find('#shade').onclick = closeMenu;
document.addEventListener('keydown', event => {
  if (event.key === 'Escape') closeMenu();
});
matchMedia('(max-width:760px)').onchange = closeMenu;

function list() {
  updateBudget();
  const nav = find('nav');
  nav.replaceChildren();
  const term = search.value.trim().toLowerCase();
  const sorted = [...chats.values()].sort((a,b) => b.updated - a.updated);
  for (const item of sorted) {
    if (term && !item.title.toLowerCase().includes(term) &&
        !item.turns.some(t => (t.prompt + '\n' + t.answer).toLowerCase().includes(term))) continue;
    const button = add(nav, 'button', item.title);
    button.title = item.title + ' · ' + new Date(item.updated).toLocaleString();
    button.setAttribute('aria-current', String(item === current));
    button.disabled = !!active;
    button.onclick = () => select(item);
  }
  if (!nav.childElementCount) add(nav, 'small', term ? 'No matches' : 'Your chats will appear here.');
  find('#title').textContent = current?.title || 'New chat';
  find('#actions').hidden = !current;
  for (const button of [reset, find('#new'), find('#actions')]) button.disabled = !!active;
}
search.oninput = list;

function select(item) {
  showAttachments([]);
  current = item;
  save('selected', item?.id ?? null);
  closeMenu();
  search.value = input.value = notice.textContent = '';
  resize();
  list();
  log.replaceChildren();
  intro.hidden = !!item;
  item?.turns.forEach((turn, i) => render(turn, i === item.turns.length - 1));
  main.scrollTop = main.scrollHeight;
}
reset.onclick = find('#new').onclick = () => { select(null); input.focus(); };
find('#actions').onclick = () => {
  rename.elements.title.value = current.title;
  manage.showModal();
};
rename.onsubmit = event => {
  event.preventDefault();
  const title = rename.elements.title.value.trim();
  if (!title) return;
  current.title = title;
  save(current.id, current);
  list();
  manage.close();
};
find('#delete').onclick = () => {
  if (!confirm('Delete this chat from this browser?')) return;
  chats.delete(current.id);
  save(current.id);
  manage.close();
  select(null);
};
find('#export').onclick = () => {
  const lines = ['# ' + current.title];
  for (const t of current.turns) {
    lines.push('## You', t.prompt, '## Spud', t.answer, metrics(t));
  }
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([lines.join('\n\n')], {type:'text/markdown;charset=utf-8'}));
  link.download = current.title.replace(/[<>:"/\\|?*\x00-\x1f]/g, '_') + '.md';
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 30000);
  manage.close();
};

function copyButton(parent, value) {
  const button = add(parent, 'button', 'Copy');
  button.onclick = async () => {
    try {
      if (navigator.clipboard) await navigator.clipboard.writeText(value);
      else {
        // Clipboard API is unavailable over plain HTTP on the LAN.
        const area = add(document.body, 'textarea', value);
        try {
          area.select();
          if (!document.execCommand('copy')) throw Error();
        } finally { area.remove(); }
      }
      button.textContent = 'Copied';
    } catch { button.textContent = 'Copy failed'; }
    setTimeout(() => button.textContent = 'Copy', 1800);
  };
}


// Build a small Markdown subset with DOM nodes. Never interpret generated HTML.
function inline(parent, value) {
  const pattern = /`([^`\n]+)`|\*\*([^*\n]+)\*\*|\*([^*\n]+)\*|\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/gi;
  let offset = 0;
  for (const match of value.matchAll(pattern)) {
    parent.append(value.slice(offset, match.index));
    const [whole, code, bold, italic, label, href] = match;
    if (href) {
      const link = add(parent, 'a', label);
      link.href = href;
      link.target = '_blank';
      link.rel = 'noopener noreferrer';
    } else add(parent, code ? 'code' : bold ? 'strong' : 'em', code || bold || italic);
    offset = match.index + whole.length;
  }
  parent.append(value.slice(offset));
}

function markdown(parent, value) {
  parent.className = 'markdown';
  parent.replaceChildren();
  const lines = value.replace(/\r\n?/g, '\n').split('\n');
  const cells = line => line.trim().replace(/^\||\|$/g, '').split('|');
  let block;
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const fence = line.match(/^\s*(```|~~~)(.*)$/);
    const heading = line.match(/^(#{1,6})\s+(.+)/);
    const bullet = line.match(/^\s*([-*+]|\d+\.)\s+(.+)/);
    if (fence) {
      const group = add(parent, 'div', '', 'code');
      const bar = add(group, 'div', '', 'row');
      add(bar, 'span', fence[2].trim() || 'Code');
      const start = ++i;
      while (i < lines.length && lines[i].trim() !== fence[1]) i++;
      const code = lines.slice(start, i).join('\n');
      copyButton(bar, code);
      add(add(group, 'pre'), 'code', code);
    } else if (line.includes('|') && lines[i+1]?.includes('|') &&
               cells(lines[i+1]).every(v => /^\s*:?-{3,}:?\s*$/.test(v))) {
      const table = add(add(parent, 'div', '', 'table'), 'table');
      function row(line, tag) {
        const tr = add(table, 'tr');
        for (const cell of cells(line)) inline(add(tr, tag), cell.trim());
      }
      row(line, 'th');
      i++;
      while (lines[i+1]?.includes('|')) row(lines[++i], 'td');
    } else if (heading) {
      inline(add(parent, 'h' + Math.min(heading[1].length + 1, 6)), heading[2]);
    } else if (bullet) {
      const tag = bullet[1].endsWith('.') ? 'ol' : 'ul';
      if (block?.localName !== tag) block = add(parent, tag);
      inline(add(block, 'li'), bullet[2]);
      continue;
    } else if (line.startsWith('> ')) inline(add(parent, 'blockquote'), line.slice(2));
    else if (line.trim()) {
      if (block?.localName !== 'p') block = add(parent, 'p');
      else block.append('\n');
      inline(block, line);
      continue;
    }
    block = null;
  }
}

function mode(timing) {
  if (!timing?.speculation) return '';
  return ' · ' + (timing.speculation === 'off' ? 'MTP off' : timing.speculation.toUpperCase());
}

function promptTitle(prompt) {
  const title = prompt.match(/^\s*(?:<!doctype html|<html)[\s\S]*?<title[^>]*>([^<]+)<\/title>/i);
  return (title?.[1] || prompt).replace(/\s+/g, ' ').trim().slice(0,60);
}

function metrics(turn) {
  const vision = turn.timings?.vision;
  let stats = 'Prefill ' + rate(turn.timings?.prefill_tps) + ' · Decode ' + rate(turn.timings?.decode_tps) + mode(turn.timings);
  if (!vision) return stats;
  if (vision.device === 'cached') return stats + ' · Image cached';
  const device = vision.fallback ? 'CPU fallback' : vision.device.toUpperCase();
  return stats + ' · Vision ' + device + ' ' + vision.encode_s.toFixed(2) + ' s';
}

function render(turn, latest, streaming = false) {
  if (turn.prompt.length > 1000) {
    const folded = add(add(log, 'article', '', 'user'), 'details');
    add(folded, 'summary', promptTitle(turn.prompt) + ' · ' + turn.prompt.length.toLocaleString() + ' characters');
    add(folded, 'div', turn.prompt);
  } else add(log, 'article', turn.prompt, 'user');
  for (const image of turn.images || []) thumbnail(log.lastChild, image);
  const reply = add(log, 'article');
  add(reply, 'b', 'Spud');
  const reasoning = add(reply, 'details');
  add(reasoning, 'summary', 'Thinking');
  const thoughts = add(reasoning, 'div', turn.thinking);
  reasoning.hidden = !turn.thinking;
  const answer = add(reply, 'div', '', 'text');
  const stats = add(reply, 'footer');
  if (streaming) {
    stats.textContent = 'Waiting for first token…';
    return {reasoning, thoughts, answer, stats};
  }
  markdown(answer, turn.answer);
  add(stats, 'span', metrics(turn));
  if (turn.limit) add(stats, 'span', 'Token limit reached');
  if (!turn.answer) add(stats, 'span', 'No text returned');
  if (turn.answer) copyButton(stats, turn.answer);
  if (latest) {
    const retry = add(stats, 'button', 'Retry');
    retry.id = 'retry';
    retry.onclick = () => generate(turn.prompt, true, turn.images || []);
  }
}

function resize() {
  input.style.height = 'auto';
  input.style.height = input.scrollHeight + 'px';
  attach.disabled = reading || !!active;
  send.disabled = !active && (reading || !model || (!input.value.trim() && !pendingImages.length));
}
input.oninput = resize;
input.onkeydown = event => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!active) chat.requestSubmit();
  }
};
chat.onsubmit = event => {
  event.preventDefault();
  if (active) return active.abort();
  const prompt = input.value.trim();
  if (model && !reading && (prompt || pendingImages.length)) {
    const images = pendingImages;
    showAttachments([]);
    input.value = '';
    generate(prompt, false, images);
  }
};

function userContent(prompt, images) {
  if (!images?.length) return prompt;
  const parts = images.map(url => typeof url === 'string' ? {type:'image_url', image_url:{url}} : url);
  if (prompt) parts.push({type:'text', text:prompt});
  return parts;
}

function payload(prompt, turns, images) {
  const {theme, system, max_tokens, ...options} = settings;
  options.fit_context = true;
  if (max_tokens !== 'auto') options.max_tokens = max_tokens;
  if (options.seed === '') options.seed = crypto.getRandomValues(new Uint32Array(1))[0];
  const messages = [];
  if (system.trim()) messages.push({role:'system', content:system});
  for (const t of turns) {
    if (!t.answer) continue;
    messages.push({role:'user', content:userContent(t.prompt,t.images)}, {role:'assistant', content:t.answer, reasoning_content:t.thinking});
  }
  messages.push({role:'user', content:userContent(prompt,images)});
  return JSON.stringify({model, messages, ...options, stream:true,
    stream_options:{include_usage:true, include_timings:true, live_timings:true}});
}

// Check the shared queue only when a response has gone quiet. A request
// waiting for headers may still be behind another client's generation.
function watchProgress(stats, signal) {
  const status = add(stats, 'span');
  const stages = {
    dispatch:'Waiting for the worker', loading:'Loading model', preparing:'Preparing input',
    memory:'Checking memory', cache:'Preparing cache', prefill:'Processing prompt',
    placement:'Preparing expert weights', first_token:'Generating first token',
    decode:'Generating reply', finishing:'Finishing request'
  };
  let last = performance.now(), checking = false;
  const timer = setInterval(async () => {
    if (checking || performance.now() - last < 3000) return;
    checking = true;
    const since = last;
    try {
      const response = await fetch('/health', {headers, signal, cache:'no-store'});
      if (!response.ok) return;
      const h = await response.json();
      if (signal.aborted || since !== last || !h.active) return;
      const seconds = Math.floor(h.progress_age_ms / 1000);
      status.textContent = 'Server · ' + (stages[h.active_stage] || 'Working') +
        (h.queued ? ' · ' + h.queued + ' queued' : '') +
        (seconds >= 15 ? ' · No progress for ' + seconds + ' s' : '');
    } catch {
      if (!signal.aborted && since === last) status.textContent = 'Cannot reach the server';
    } finally { checking = false; }
  }, 3000);
  signal.addEventListener('abort', () => clearInterval(timer), {once:true});
  return () => { last = performance.now(); status.textContent = ''; };
}

async function generate(prompt, retry, images) {
  if (active) return;
  active = new AbortController();
  const previous = current?.turns || [];
  const turns = retry ? previous.slice(0,-1) : previous;
  const turn = {prompt, images, answer:'', thinking:''};
  const oldRetry = find('#retry');
  if (oldRetry) oldRetry.hidden = true;
  const start = log.childElementCount;
  list();
  send.textContent = 'Stop';
  notice.textContent = '';
  resize();
  intro.hidden = true;
  const ui = render(turn, false, true);
  const phase = ui.stats.firstChild;
  const live = add(ui.stats, 'span');
  const received = watchProgress(ui.stats, active.signal);
  const answer = ui.answer.appendChild(document.createTextNode(''));
  const thoughts = ui.thoughts.appendChild(document.createTextNode(''));
  main.scrollTop = main.scrollHeight;
  try {
    const body = payload(prompt, turns, images);
    if (new Blob([body]).size > requestBytes)
      throw Error('Chat exceeds the request limit of ' + (requestBytes / 1048576) + ' MiB. Shorten the chat or use smaller images.');
    const response = await fetch('/v1/chat/completions', {
      method:'POST', signal:active.signal, headers:{...headers, 'Content-Type':'application/json'},
      body
    });
    if (!response.ok) {
      const detail = await response.json().catch(() => null);
      throw Error(detail?.error?.message || 'Chat request failed (HTTP ' + response.status + ')');
    }
    try {
      for await (const chunk of chunks(response)) {
        received();
        const choice = chunk.choices[0];
        const follow = main.scrollHeight - main.scrollTop - main.clientHeight < 80;
        if (chunk.progress) {
          const {generated, processed, prefill_tps, decode_tps} = chunk.progress;
          phase.data = generated ? generated + ' tokens' : 'Prefilling ' + processed + ' tokens';
          live.textContent = 'Prefill ' + rate(prefill_tps) + (generated ? ' · Decode ' + rate(decode_tps) : '') + mode(chunk.progress);
        }
        if (choice?.delta.reasoning_content) {
          ui.reasoning.hidden = false;
          thoughts.appendData(choice.delta.reasoning_content);
          if (!live.textContent) phase.data = 'Thinking…';
        }
        if (choice?.delta.content) {
          answer.appendData(choice.delta.content);
          if (!live.textContent) phase.data = 'Generating…';
        }
        if (choice?.finish_reason === 'length') turn.limit = true;
        if (chunk.usage) turn.total = chunk.usage.total_tokens;
        if (chunk.timings) turn.timings = chunk.timings;
        if (follow) main.scrollTop = main.scrollHeight;
      }
    } catch (error) {
      if (!active.signal.aborted || !(answer.length || thoughts.length)) throw error;
      notice.textContent = 'Stopped';
      turn.stopped = true;
    }
    turn.answer = answer.data;
    turn.thinking = thoughts.data;
    const follow = main.scrollHeight - main.scrollTop - main.clientHeight < 80;
    if (!current) {
      const id = crypto.getRandomValues(new Uint32Array(4)).join('-');
      current = {id, title:promptTitle(prompt) || 'Image'};
      chats.set(id, current);
    }
    current.turns = [...turns, turn];
    current.updated = Date.now();
    save(current.id, current);
    save('selected', current.id);
    // Keep the previous reply until a retry succeeds.
    oldRetry?.remove();
    while (log.childElementCount > start - (retry ? 2 : 0)) log.lastChild.remove();
    render(turn, true);
    if (follow) main.scrollTop = main.scrollHeight;
  } catch (error) {
    while (log.childElementCount > start) log.lastChild.remove();
    if (oldRetry) oldRetry.hidden = false;
    intro.hidden = !!current;
    notice.textContent = active.signal.aborted ? 'Stopped' : error.message;
    if (!input.value && !retry) input.value = prompt;
    if (!retry) showAttachments(images);
  } finally {
    active.abort();
    active = null;
    list();
    send.textContent = 'Send';
    resize();
    input.focus();
  }
}

async function connect(event) {
  event?.preventDefault();
  const key = find('#login input');
  if (key.value) headers.Authorization = 'Bearer ' + key.value;
  key.value = '';
  try {
    const response = await fetch('/v1/models', {headers});
    if (response.status === 401) {
      login.hidden = false;
      notice.textContent = headers.Authorization ? 'Invalid bearer key. Try again.' : '';
      find('#model').textContent = 'Sign in';
      key.focus();
      return;
    }
    if (!response.ok) throw Error();
    const catalog = await response.json();
    const info = catalog.data[0];
    requestBytes = catalog.max_request_bytes || 8 * 1024 * 1024;
    model = info.id;
    attach.hidden = !info.vision;
    canReadVideo = !!(info.vision && info.video_frames);
    files.accept = 'image/png,image/jpeg' + (canReadVideo ? ',video/*' : '');
    attach.title = canReadVideo ? 'Attach images or a video (visual content only)' : 'Attach PNG or JPEG';
    attach.setAttribute('aria-label', canReadVideo ? 'Attach images or video' : 'Attach images');
    capacity = info.context_length;
    if (capacity) controls.elements.max_tokens.max = capacity;
    output.disabled = false;
    find('#model').textContent = model;
    login.hidden = true;
    notice.textContent = '';
    input.disabled = false;
    select(chats.get(current));
  } catch {
    find('#model').textContent = 'Offline';
    notice.textContent = 'Could not load the model. Check the server and reload.';
  }
}
login.onsubmit = connect;
async function init() {
  find('#settings').disabled = reset.disabled = find('#new').disabled = true;
  try { await restore(); } catch { storageError(); }
  applyTheme();
  find('#settings').disabled = false;
  await connect();
}
init();
