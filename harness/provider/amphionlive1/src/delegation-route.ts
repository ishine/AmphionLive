import {interruptRequest, stopRequest, taskRedirection} from '@amphionlive/core';

/**
 * What a FlexiSLM `delegate` call means when the model omitted `kind`.
 * An explicit `task`, `interrupt` or `cancel` never comes through here.
 *
 * `task` opens work. `steer` continues the running task. `interrupt` replaces
 * its goal. `cancel` stops it. `drop` is a repeat of work already in hand.
 */
export type KindlessRoute = 'task' | 'steer' | 'interrupt' | 'cancel' | 'drop';

export interface RouteOpinion {
  choice: KindlessRoute;
  confidence: number;
}

/**
 * Asked for every kindless delegation that is not already a duplicate.
 * `previous` is the task that just finished or was replaced, when there is one.
 */
export interface RouteDecider {
  decide(
    text: string,
    running: readonly string[],
    previous?: string
  ): Promise<RouteOpinion | undefined>;
}

const MIN_CONFIDENCE = 0.6;
const STOPWORDS = new Set([
  'a',
  'an',
  'the',
  'to',
  'of',
  'and',
  'or',
  'for',
  'in',
  'on',
  'at',
  'please',
  'just',
  '的',
  '了',
  '一下',
]);

/**
 * The model sometimes rewrites an identifier (`W4082` heard, `W4802` delegated).
 * When its text introduces a digit code the transcript does not contain, keep
 * the transcript. Otherwise keep the model's wording.
 */
export function delegationText(modelText: string, heard: readonly string[]): string {
  const transcript = heard.map(item => item.trim()).filter(Boolean).join(' ').trim();
  if (transcript.length < 8) return modelText;
  const heardCodes = codes(transcript);
  const invented = [...codes(modelText)].filter(code => !heardCodes.has(code));
  return invented.length > 0 ? transcript : modelText;
}

/** Folds case and closing punctuation the way the orchestrator compares instructions. */
export function sameInstruction(left: string, right: string): boolean {
  const a = normalize(interruptRequest(left).text);
  const b = normalize(interruptRequest(right).text);
  return a === b || (Math.min(a.length, b.length) >= 6 && (a.endsWith(b) || b.endsWith(a)));
}

/**
 * The declared fallback. A stop phrase cancels, a repeat is dropped, and a
 * second request that does not continue the running one replaces it instead
 * of being appended.
 */
export function fallbackRoute(text: string, running: readonly string[]): KindlessRoute {
  const body = interruptRequest(text).text.trim();
  if (!body) return 'drop';
  if (stopRequest(body)) return 'cancel';
  if (running.length === 0) return 'task';
  if (running.some(item => sameInstruction(item, body))) return 'drop';
  if (taskRedirection(body) || changesGoal(body)) return 'interrupt';
  if (follows(body, running)) return 'steer';
  return 'interrupt';
}

const KINDS: readonly KindlessRoute[] = ['task', 'steer', 'interrupt', 'cancel', 'drop'];

/**
 * JEV decides when a decider is configured. The rules answer only when it is
 * absent, slow, or not confident enough.
 *
 * Two ledger facts are not re-opened: an empty body, and a repeat of an
 * instruction the running task already has. A confident `task` while a task
 * is open replaces it. This session has one slot, so a second goal is not
 * appended to the first.
 */
export async function routeKindless(
  text: string,
  running: readonly string[],
  decider?: RouteDecider,
  previous?: string
): Promise<KindlessRoute> {
  const fallback = fallbackRoute(text, running);
  if (fallback === 'drop') return 'drop';
  if (!decider) return fallback;
  try {
    const opinion = await decider.decide(text, running, previous);
    if (!opinion || opinion.confidence < MIN_CONFIDENCE || !isKind(opinion.choice)) return fallback;
    return settle(opinion.choice, running);
  } catch {
    return fallback;
  }
}

function settle(choice: KindlessRoute, running: readonly string[]): KindlessRoute {
  if (running.length === 0) return choice === 'steer' || choice === 'interrupt' ? 'task' : choice;
  return choice === 'task' ? 'interrupt' : choice;
}

function isKind(choice: string): choice is KindlessRoute {
  return (KINDS as readonly string[]).includes(choice);
}

/** A correction that names the running work and changes it. */
function changesGoal(text: string): boolean {
  const low = text.toLowerCase();
  const points =
    /\b(?:that|this|it|those)\b/u.test(low) || /这个|那个|它/.test(text);
  const changes =
    /\b(?:not|instead|rather)\b/u.test(low) || /改成|换成|不是/.test(text);
  return points && changes;
}

/** Most of the new request's content words already belong to the running task. */
function follows(text: string, running: readonly string[]): boolean {
  const next = tokens(text);
  if (next.size === 0) return false;
  const have = new Set(running.flatMap(item => [...tokens(item)]));
  let shared = 0;
  for (const token of next) if (have.has(token)) shared += 1;
  return shared / next.size >= 0.5;
}

function normalize(text: string): string {
  return text
    .toLowerCase()
    .replace(/\s+/g, ' ')
    .replace(/[\s.!?,;:。！？，；：、]+$/u, '')
    .trim();
}

function codes(text: string): Set<string> {
  return new Set((text.match(/[a-z]*\d[\w-]*/gi) ?? []).map(code => code.toLowerCase()));
}

function tokens(text: string): Set<string> {
  const found = text.toLowerCase().match(/[a-z0-9']+|[\u4e00-\u9fff]/gu) ?? [];
  return new Set(found.filter(token => !STOPWORDS.has(token)));
}
