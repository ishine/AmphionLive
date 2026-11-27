// Interface language: Chinese (the source text) or English.
//
// The page is written in Chinese. With English picked, every text node and the attributes in ATTRS are looked up in
// i18n-en.js (exact text first, then patterns) and replaced; a MutationObserver does the same for whatever the app
// renders later. The Chinese original is kept, so switching back restores it without a reload (a reload would drop a
// call in progress and the one-time 本机配置 token). Text that is not in the dictionary stays Chinese.
//
// The choice comes from ?lang=en|zh, then the saved choice, then Chinese. Buttons marked data-lang-toggle switch it.
// What people and the model say is never translated: SKIP lists those containers.

import {EXACT, PATTERNS} from './i18n-en.js';

const KEY = 'livecode.lang';
const ATTRS = ['placeholder', 'title', 'aria-label', 'alt'];
const SKIP = '#captions, script, style, textarea, [translate="no"], [contenteditable="true"]';
const HAN = /[㐀-鿿]/;

const originals = new WeakMap(); // Text -> Chinese
const written = new WeakMap(); // Text -> what this module last wrote
const attrOriginals = new WeakMap(); // Element -> Map(attribute -> Chinese)
let lang = initialLang();
let observer;
const listeners = new Set();

function initialLang() {
  const asked = new URLSearchParams(location.search).get('lang');
  if (asked === 'en' || asked === 'zh') return asked;
  try {
    const saved = localStorage.getItem(KEY);
    if (saved === 'en' || saved === 'zh') return saved;
  } catch {
    // storage blocked: Chinese
  }
  return 'zh';
}

export function currentLang() {
  return lang;
}

/** English for one Chinese string, or null when the dictionary has none. Surrounding whitespace is kept. */
export function translate(text) {
  if (!text || !HAN.test(text)) return null;
  const core = text.trim();
  let out = Object.hasOwn(EXACT, core) ? EXACT[core] : null;
  if (out === null) {
    for (const [re, replacement] of PATTERNS) {
      if (re.test(core)) {
        out = core.replace(re, replacement);
        break;
      }
    }
  }
  if (out === null) return null;
  const start = text.indexOf(core);
  return text.slice(0, start) + out + text.slice(start + core.length);
}

/** For code that builds text for places the DOM pass cannot reach (document.title, confirm dialogs). */
export function t(text) {
  return lang === 'en' ? translate(text) ?? text : text;
}

function skipped(node) {
  const el = node.nodeType === Node.ELEMENT_NODE ? node : node.parentElement;
  return !el || Boolean(el.closest(SKIP));
}

function textNode(node) {
  if (skipped(node)) return;
  const data = node.data;
  if (written.get(node) !== data) originals.set(node, data); // the app wrote it: that is the new original
  const original = originals.get(node);
  if (original === undefined) return;
  const next = lang === 'en' ? translate(original) ?? original : original;
  if (next !== data) node.data = next;
  written.set(node, next);
}

function attributes(el) {
  if (skipped(el)) return;
  let saved = attrOriginals.get(el);
  for (const name of ATTRS) {
    if (!el.hasAttribute(name)) continue;
    const value = el.getAttribute(name);
    if (!saved) attrOriginals.set(el, (saved = new Map()));
    const last = saved.get(name);
    if (!last || (value !== last.zh && value !== last.out)) saved.set(name, {zh: value, out: value});
    const entry = saved.get(name);
    const next = lang === 'en' ? translate(entry.zh) ?? entry.zh : entry.zh;
    entry.out = next;
    if (next !== value) el.setAttribute(name, next);
  }
}

function walk(root) {
  if (root.nodeType === Node.TEXT_NODE) return textNode(root);
  if (root.nodeType !== Node.ELEMENT_NODE) return;
  attributes(root);
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT);
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    if (node.nodeType === Node.TEXT_NODE) textNode(node);
    else attributes(node);
  }
}

function observe() {
  observer = new MutationObserver(records => {
    for (const record of records) {
      if (record.type === 'characterData') textNode(record.target);
      else if (record.type === 'attributes') attributes(record.target);
      else for (const node of record.addedNodes) walk(node);
    }
  });
  observer.observe(document.body, {subtree: true, childList: true, characterData: true, attributes: true,
    attributeFilter: ATTRS});
}

function paintToggles() {
  for (const button of document.querySelectorAll('[data-lang-toggle]')) {
    button.textContent = lang === 'en' ? '中文' : 'EN';
    button.setAttribute('lang', lang === 'en' ? 'zh-CN' : 'en');
    button.setAttribute('aria-label', lang === 'en' ? '切换到中文' : 'Switch to English');
    button.setAttribute('translate', 'no');
  }
}

function applyDocument() {
  document.documentElement.lang = lang === 'en' ? 'en' : 'zh-CN';
  walk(document.body);
  const title = document.querySelector('title');
  if (title) {
    if (!originals.has(title)) originals.set(title, document.title);
    document.title = lang === 'en' ? translate(originals.get(title)) ?? originals.get(title) : originals.get(title);
  }
  paintToggles();
}

export function setLang(next) {
  if (next !== 'en' && next !== 'zh') return;
  lang = next;
  try {
    localStorage.setItem(KEY, next);
  } catch {
    // storage blocked: the choice lasts for this visit
  }
  applyDocument();
  for (const listener of listeners) listener(lang);
}

export function onLangChange(listener) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

/** Call once, after the static page is in the DOM. */
export function startI18n() {
  applyDocument();
  observe();
  document.addEventListener('click', event => {
    const button = event.target.closest?.('[data-lang-toggle]');
    if (button) setLang(lang === 'en' ? 'zh' : 'en');
  });
}
