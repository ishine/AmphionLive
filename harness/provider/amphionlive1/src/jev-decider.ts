import {execFileSync} from 'node:child_process';
import {ProxyAgent, fetch as undiciFetch} from 'undici';
import {frontendEnvironment} from '@amphionlive/provider-realtime';
import type {KindlessRoute, RouteDecider, RouteOpinion} from './delegation-route.js';

const DEFAULT_URL = 'https://openrouter.ai/api/v1/systemone';
const DEFAULT_MODEL = 'typesafe/jev-1.14';
/** Matches DuplexAgent's remote JEV timeout. A short one drops a slow answer back onto the rules. */
const TIMEOUT_MS = 4_000;
/** When a proxy is already configured, don't let a dead direct path use the whole budget. */
const DIRECT_WAIT_MS = 1_500;

const CHOICES: Record<KindlessRoute, string> = {
  task:
    'These words ask for work and no task is running. When a task is listed as running, do not choose task.',
  steer:
    'The new words add a detail or change one detail of the running task, such as a count, a time, a place, or an extra item. It stays the same task. Changing a booking from two people to four is steer.',
  interrupt:
    'Different work that should replace the running task. When a task is already running and the new words are new work, choose interrupt, not task. A change to a detail of the running task is steer. A sentence that asks the assistant for nothing is drop, not interrupt.',
  cancel: 'The user only wants the running task stopped, and names no replacement work.',
  drop:
    'Not a request to the assistant: a greeting, thanks, small talk, or a sentence spoken to someone else in the room, such as where to put an object. A repeat of an instruction the running task already has is also drop. A request to do finished work again is task, not drop.',
};

type JevInit = {
  method: string;
  headers: Record<string, string>;
  body: string;
  signal: AbortSignal;
  dispatcher?: unknown;
};

type JevFetch = (url: string, init: JevInit) => Promise<Response>;

function defaultFetch(url: string, init: JevInit): Promise<Response> {
  return undiciFetch(url, init as Parameters<typeof undiciFetch>[1]) as unknown as Promise<Response>;
}

/**
 * One JEV question for a kindless delegation. Absent unless
 * `LIVECODE_DECISION_TRANSPORT=jev` and a key is set. The key is read from the
 * environment LiveCode already merges, including `~/.config/livecode/.env`.
 * A missing key, a timeout, or a low-confidence answer leaves the rules in charge.
 */
export function jevDeciderFromEnv(
  env: NodeJS.ProcessEnv = frontendEnvironment(),
  fetchImpl: JevFetch = defaultFetch
): RouteDecider | undefined {
  if (env.LIVECODE_DECISION_TRANSPORT?.trim().toLowerCase() !== 'jev') return undefined;
  const apiKey = env.LIVECODE_DECISION_API_KEY?.trim() || env.OPENROUTER_API_KEY?.trim();
  if (!apiKey) return undefined;
  const url = env.LIVECODE_DECISION_URL?.trim() || DEFAULT_URL;
  const model = env.LIVECODE_DECISION_MODEL?.trim() || DEFAULT_MODEL;
  return new JevRouteDecider(url, model, apiKey, fetchImpl);
}

export class JevRouteDecider implements RouteDecider {
  private directBlocked = false;

  constructor(
    private readonly url: string,
    private readonly model: string,
    private readonly apiKey: string,
    private readonly fetchImpl: JevFetch,
    private readonly proxyLookup: () => string | undefined = systemProxyUrl
  ) {}

  async decide(text: string, running: readonly string[], previous?: string): Promise<RouteOpinion | undefined> {
    try {
      const response = await this.post(this.body(text, running, previous));
      if (!response?.ok) return undefined;
      const payload = (await response.json()) as {answers?: {route?: {choice?: unknown; confidence?: unknown}}};
      const answer = payload.answers?.route;
      const choice = answer?.choice;
      const confidence = answer?.confidence;
      if (typeof choice !== 'string' || typeof confidence !== 'number') return undefined;
      if (!Object.hasOwn(CHOICES, choice)) return undefined;
      return {choice: choice as KindlessRoute, confidence};
    } catch {
      return undefined;
    }
  }

  /**
   * Some networks answer the System One path with "Request path cannot be
   * relayed" on a direct connection and accept the same call through the
   * proxy the machine already uses. Node's own fetch drops that proxy agent,
   * so both attempts go through undici. Once the proxy has answered, later
   * questions skip the direct path.
   */
  private async post(body: string): Promise<Response | undefined> {
    const proxy = this.proxyLookup();
    if (this.directBlocked && proxy) return this.attempt(body, proxy, TIMEOUT_MS);
    const first = await this.attempt(body, undefined, proxy ? DIRECT_WAIT_MS : TIMEOUT_MS);
    if (first?.ok) return first;
    if (!proxy || !(await relayFailure(first))) return undefined;
    const second = await this.attempt(body, proxy, TIMEOUT_MS);
    if (second?.ok && first?.status === 400) this.directBlocked = true;
    return second;
  }

  private async attempt(body: string, proxy: string | undefined, timeoutMs: number): Promise<Response | undefined> {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    timer.unref?.();
    try {
      return await this.fetchImpl(this.url, {
        method: 'POST',
        headers: {
          authorization: `Bearer ${this.apiKey}`,
          'content-type': 'application/json',
        },
        body,
        signal: controller.signal,
        ...(proxy ? {dispatcher: dispatcherFor(proxy)} : {}),
      });
    } catch {
      return undefined;
    } finally {
      clearTimeout(timer);
    }
  }

  private body(text: string, running: readonly string[], previous?: string): string {
    const lines = running.length ? running.map(item => `- ${item}`).join('\n') : '- (none)';
    const prior = previous?.trim() ? `Previous task:\n- ${previous.trim()}\n` : '';
    return JSON.stringify({
      model: this.model,
      state: `${prior}Running task:\n${lines}\nNew delegation:\n${text.trim()}`,
      questions: {
        route: {
          type: 'choice',
          instructions:
            'A voice model delegated text without saying whether it opens work, continues the running task, replaces it, or stops it. Choose one.',
          criteria: CHOICES,
        },
      },
    });
  }
}

async function relayFailure(response: Response | undefined): Promise<boolean> {
  if (!response) return true;
  if (response.status !== 400) return false;
  try {
    return (await response.text()).includes('cannot be relayed');
  } catch {
    return false;
  }
}

const agents = new Map<string, ProxyAgent>();

function dispatcherFor(proxy: string): unknown {
  const cached = agents.get(proxy);
  if (cached) return cached;
  const agent = new ProxyAgent(proxy);
  agents.set(proxy, agent);
  return agent;
}

let cachedProxy: string | undefined;
let proxyRead = false;

/** `HTTPS_PROXY`, else the macOS system HTTPS proxy. Empty when neither is set. */
export function systemProxyUrl(): string | undefined {
  if (proxyRead) return cachedProxy;
  proxyRead = true;
  const fromEnv =
    process.env.HTTPS_PROXY?.trim() ||
    process.env.https_proxy?.trim() ||
    process.env.ALL_PROXY?.trim() ||
    process.env.HTTP_PROXY?.trim() ||
    process.env.http_proxy?.trim();
  if (fromEnv) {
    cachedProxy = fromEnv;
    return cachedProxy;
  }
  if (process.platform !== 'darwin') return undefined;
  try {
    const text = execFileSync('scutil', ['--proxy'], {encoding: 'utf8', timeout: 500});
    if (!/HTTPSEnable\s*:\s*1/.test(text)) return undefined;
    const host = /HTTPSProxy\s*:\s*(\S+)/.exec(text)?.[1];
    const port = /HTTPSPort\s*:\s*(\d+)/.exec(text)?.[1];
    if (!host || !port) return undefined;
    cachedProxy = `http://${host}:${port}`;
    return cachedProxy;
  } catch {
    return undefined;
  }
}
