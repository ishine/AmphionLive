import type {KindlessRoute, RouteDecider, RouteOpinion} from './delegation-route.js';

const DEFAULT_URL = 'https://openrouter.ai/api/v1/systemone';
const DEFAULT_MODEL = 'typesafe/jev-1.14';
const TIMEOUT_MS = 1500;

const CHOICES: Record<KindlessRoute, string> = {
  task:
    'These words ask for work and no task is running. When a task is listed as running, do not choose task.',
  steer: 'The new words only add a detail or a follow-up to the running task. The goal stays the same.',
  interrupt:
    'A different goal, or a correction that replaces what the running task is doing. When a task is already running and the new words are new work, choose interrupt, not task.',
  cancel: 'The user only wants the running task stopped, and names no replacement work.',
  drop:
    'The new words repeat an instruction the running task already has, or are not a request at all. A request to do finished work again is task, not drop.',
};

/**
 * One JEV question for a kindless delegation. Absent unless
 * `LIVECODE_DECISION_TRANSPORT=jev` and a key is set. A missing key, a
 * timeout, or a low-confidence answer leaves the rules in charge.
 */
export function jevDeciderFromEnv(
  env: NodeJS.ProcessEnv = process.env,
  fetchImpl: typeof fetch = fetch
): RouteDecider | undefined {
  if (env.LIVECODE_DECISION_TRANSPORT?.trim().toLowerCase() !== 'jev') return undefined;
  const apiKey = env.LIVECODE_DECISION_API_KEY?.trim() || env.OPENROUTER_API_KEY?.trim();
  if (!apiKey) return undefined;
  const url = env.LIVECODE_DECISION_URL?.trim() || DEFAULT_URL;
  const model = env.LIVECODE_DECISION_MODEL?.trim() || DEFAULT_MODEL;
  return new JevRouteDecider(url, model, apiKey, fetchImpl);
}

export class JevRouteDecider implements RouteDecider {
  constructor(
    private readonly url: string,
    private readonly model: string,
    private readonly apiKey: string,
    private readonly fetchImpl: typeof fetch
  ) {}

  async decide(text: string, running: readonly string[], previous?: string): Promise<RouteOpinion | undefined> {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
    timer.unref?.();
    try {
      const response = await this.fetchImpl(this.url, {
        method: 'POST',
        headers: {
          authorization: `Bearer ${this.apiKey}`,
          'content-type': 'application/json',
        },
        body: JSON.stringify({
          model: this.model,
          state: stateFor(text, running, previous),
          questions: {
            route: {
              type: 'choice',
              instructions:
                'A voice model delegated text without saying whether it opens work, continues the running task, replaces it, or stops it. Choose one.',
              criteria: CHOICES,
            },
          },
        }),
        signal: controller.signal,
      });
      if (!response.ok) return undefined;
      const payload = (await response.json()) as {answers?: {route?: {choice?: unknown; confidence?: unknown}}};
      const answer = payload.answers?.route;
      const choice = answer?.choice;
      const confidence = answer?.confidence;
      if (typeof choice !== 'string' || typeof confidence !== 'number') return undefined;
      if (!Object.hasOwn(CHOICES, choice)) return undefined;
      return {choice: choice as KindlessRoute, confidence};
    } catch {
      return undefined;
    } finally {
      clearTimeout(timer);
    }
  }
}

function stateFor(text: string, running: readonly string[], previous?: string): string {
  const lines = running.length ? running.map(item => `- ${item}`).join('\n') : '- (none)';
  const prior = previous?.trim() ? `Previous task:\n- ${previous.trim()}\n` : '';
  return `${prior}Running task:\n${lines}\nNew delegation:\n${text.trim()}`;
}
