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
  let body: {model?: string; state?: string; questions?: {route?: {criteria?: {task?: string}}}} | undefined;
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
  expect(body?.model).toBe('typesafe/jev-1.14');
  expect(body?.state).toContain('Book a table for two.');
  expect(body?.state).toContain('Set a reminder (stopped)');
  expect(body?.questions?.route?.criteria?.task).toBeTruthy();
  expect(JSON.stringify(body)).not.toContain('test-key');
});

it('retries when the direct path cannot be relayed', async () => {
  let calls = 0;
  const decider = new JevRouteDecider(
    'https://example.test/systemone',
    'typesafe/jev-1.14',
    'test-key',
    (async () => {
      calls += 1;
      if (calls === 1) {
        return new Response(
          JSON.stringify({error: {message: 'Request path cannot be relayed'}}),
          {status: 400}
        );
      }
      return new Response(JSON.stringify({answers: {route: {choice: 'steer', confidence: 0.9}}}));
    }) as typeof fetch,
    () => 'http://127.0.0.1:9'
  );
  expect(await decider.decide('add a high chair', ['Book a table for two.'])).toEqual({
    choice: 'steer',
    confidence: 0.9,
  });
  expect(calls).toBe(2);
});

it('keeps using the proxy after that rejection', async () => {
  const viaProxy: boolean[] = [];
  const decider = new JevRouteDecider(
    'https://example.test/systemone',
    'typesafe/jev-1.14',
    'test-key',
    (async (_url, init) => {
      const proxied = Boolean(init?.dispatcher);
      viaProxy.push(proxied);
      if (!proxied) {
        return new Response(
          JSON.stringify({error: {message: 'Request path cannot be relayed'}}),
          {status: 400}
        );
      }
      return new Response(JSON.stringify({answers: {route: {choice: 'drop', confidence: 0.91}}}));
    }) as typeof fetch,
    () => 'http://127.0.0.1:9'
  );
  expect(await decider.decide('Hey, good morning!', [])).toEqual({choice: 'drop', confidence: 0.91});
  expect(await decider.decide('Thanks, that is all.', [])).toEqual({choice: 'drop', confidence: 0.91});
  expect(viaProxy).toEqual([false, true, true]);
});

it('does not retry a rejected key', async () => {
  let calls = 0;
  const decider = new JevRouteDecider(
    'https://example.test/systemone',
    'typesafe/jev-1.14',
    'test-key',
    (async () => {
      calls += 1;
      return new Response('unauthorized', {status: 401});
    }) as typeof fetch,
    () => 'http://127.0.0.1:9'
  );
  expect(await decider.decide('Book a table.', [])).toBeUndefined();
  expect(calls).toBe(1);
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
