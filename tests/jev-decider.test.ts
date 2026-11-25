import {expect, it} from 'vitest';
import {JevRouteDecider, jevDeciderFromEnv} from '../harness/provider/amphionlive1/src/jev-decider.js';

it('stays off unless the transport is jev and a key is set', () => {
  expect(jevDeciderFromEnv({})).toBeUndefined();
  expect(jevDeciderFromEnv({LIVECODE_DECISION_TRANSPORT: 'jev'})).toBeUndefined();
  expect(
    jevDeciderFromEnv({LIVECODE_DECISION_TRANSPORT: 'rules', OPENROUTER_API_KEY: 'present'})
  ).toBeUndefined();
  expect(
    jevDeciderFromEnv({LIVECODE_DECISION_TRANSPORT: 'jev', LIVECODE_DECISION_API_KEY: 'present'})
  ).toBeTypeOf('object');
});

it('sends the running task, the previous one, and accepts the answer', async () => {
  let body: {state?: string; questions?: {route?: {criteria?: {task?: string}}}} | undefined;
  const decider = new JevRouteDecider(
    'https://example.test/systemone',
    'typesafe/jev-1.14',
    'test-key',
    (async (_url, init) => {
      body = JSON.parse(String(init?.body)) as typeof body;
      return {ok: true, json: async () => ({answers: {route: {choice: 'interrupt', confidence: 0.8}}})} as Response;
    }) as typeof fetch
  );
  const opinion = await decider.decide(
    "What is Nvidia's stock price right now?",
    ['Book a table for two.'],
    'Set a reminder (stopped)'
  );
  expect(opinion).toEqual({choice: 'interrupt', confidence: 0.8});
  expect(body?.state).toContain('Book a table for two.');
  expect(body?.state).toContain('Set a reminder (stopped)');
  expect(body?.questions?.route?.criteria?.task).toBeTruthy();
  expect(JSON.stringify(body)).not.toContain('test-key');
});

it('abstains when the call fails', async () => {
  const decider = new JevRouteDecider(
    'https://example.test/systemone',
    'typesafe/jev-1.14',
    'test-key',
    (async () => {
      throw new Error('offline');
    }) as typeof fetch
  );
  expect(await decider.decide('Book a table.', [])).toBeUndefined();
});
