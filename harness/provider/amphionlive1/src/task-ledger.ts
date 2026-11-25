import type {FrontendNotice} from '@amphionlive/core';

/**
 * The FlexiSLM session's task ledger. The orchestrator still runs one task at
 * a time; this records which request that slot is, which requests it replaced,
 * and which result belongs to which request.
 *
 * A result is spoken at most once, and only for the task that is still current.
 * A result for a request that was replaced is not spoken, and does not clear
 * the task that replaced it. Borrowed from DuplexAgent's ledger: stale results
 * are dropped, and a result that could be confused with another task carries
 * the request it answers.
 */

export interface LedgerTask {
  ids: string[];
  instructions: string[];
  outcome?: 'done' | 'failed' | 'stopped';
  /** The agent's own answer, without the request line added for the model. */
  result?: string;
  told: boolean;
  replied: string[];
}

export interface Ledger {
  current?: LedgerTask;
  /** Newest last. Replaced and finished tasks, kept so a late result can be recognized. */
  closed: LedgerTask[];
}

const MAX_CLOSED = 4;

export function emptyLedger(): Ledger {
  return {closed: []};
}

/** Records a delegation the frontend accepted. `task` while one is open continues it. */
export function noteDelegation(
  ledger: Ledger,
  kind: 'task' | 'interrupt' | 'cancel',
  text: string,
  id: string
): void {
  if (kind === 'cancel') {
    const task = ledger.current;
    if (!task) return;
    task.ids.push(id);
    task.outcome = 'stopped';
    park(ledger, task);
    return;
  }
  if (kind === 'interrupt' || !ledger.current) {
    if (ledger.current) {
      ledger.current.outcome = 'stopped';
      park(ledger, ledger.current);
    }
    ledger.current = {ids: [id], instructions: [text], told: false, replied: []};
    return;
  }
  ledger.current.ids.push(id);
  ledger.current.instructions.push(text);
}

/**
 * The notice to hand the model, or undefined when it must not be spoken.
 * Updates the ledger either way.
 */
export function attributeNotice(ledger: Ledger, notice: FrontendNotice): FrontendNotice | undefined {
  if (notice.type !== 'result' && notice.type !== 'replied') return notice;
  const task = find(ledger, notice.delegationId);
  if (!task) return ledger.current ? undefined : notice;
  if (notice.type === 'replied') {
    if (task !== ledger.current || task.replied.includes(notice.delegationId)) return undefined;
    task.replied.push(notice.delegationId);
    return ambiguous(ledger, task)
      ? {...notice, text: withRequest(lineFor(task, notice.delegationId), notice.text)}
      : notice;
  }
  if (task.told) return undefined;
  // A newer task is already in the slot: the old result is not its result.
  if (task !== ledger.current && ledger.current) {
    task.told = true;
    return undefined;
  }
  // Replaced, and the answer showed up after the slot was free again.
  if (task.outcome === 'stopped' && notice.outcome !== 'stopped') {
    task.told = true;
    return undefined;
  }
  task.told = true;
  if (notice.outcome === 'done') {
    task.outcome = 'done';
    task.result = notice.text;
  } else if (notice.outcome === 'failed') {
    task.outcome = 'failed';
    task.result = notice.error;
  } else {
    task.outcome = 'stopped';
  }
  const outgoing =
    notice.outcome === 'done' && ambiguous(ledger, task)
      ? {...notice, text: withRequest(task.instructions[0] ?? '', notice.text)}
      : notice;
  if (ledger.current === task) park(ledger, task);
  return outgoing;
}

/** What JEV is told about the task that just finished or was replaced. */
export function previousLine(ledger: Ledger): string | undefined {
  const last = ledger.closed.at(-1);
  if (!last) return undefined;
  const goal = (last.instructions[0] ?? '').replace(/\s+/g, ' ').trim();
  if (!goal) return undefined;
  if (!last.result) return `${goal} (${last.outcome ?? 'finished'})`;
  const snippet = last.result.replace(/\s+/g, ' ').trim().slice(0, 160);
  return `${goal} (${last.outcome ?? 'done'}: ${snippet})`;
}

/** The request in front of the answer, so the model does not announce it for the wrong task. */
export function withRequest(request: string, text: string): string {
  const ask = request.replace(/\s+/g, ' ').trim();
  if (!ask) return text;
  const short = ask.length > 120 ? `${ask.slice(0, 119)}…` : ask;
  if (text.toLowerCase().includes(short.toLowerCase())) return text;
  return `${short}\n${text}`;
}

function park(ledger: Ledger, task: LedgerTask): void {
  if (ledger.current === task) ledger.current = undefined;
  if (!ledger.closed.includes(task)) ledger.closed.push(task);
  if (ledger.closed.length > MAX_CLOSED) ledger.closed.shift();
}

function find(ledger: Ledger, id: string): LedgerTask | undefined {
  if (ledger.current?.ids.includes(id)) return ledger.current;
  return ledger.closed.find(task => task.ids.includes(id));
}

function lineFor(task: LedgerTask, id: string): string {
  const index = task.ids.indexOf(id);
  return task.instructions[index] ?? task.instructions[0] ?? '';
}

/** Another request is in play, so a bare answer could be attributed to the wrong one. */
function ambiguous(ledger: Ledger, task: LedgerTask): boolean {
  return task.instructions.length > 1 || ledger.closed.some(item => item !== task);
}
