import {expect, it} from 'vitest';
import {delegationText, fallbackRoute, routeKindless} from '../harness/provider/amphionlive1/src/delegation-route.js';

const BOOKING = 'Book a table for two at seven tonight at the Italian place on Main Street.';

it('opens a task when nothing is running', () => {
  expect(fallbackRoute('What is 47 times 23 plus 118?', [])).toBe('task');
});

it('asks JEV about a stop phrase and keeps the rule when JEV is silent', async () => {
  const asked = {n: 0};
  const silent = await routeKindless('Cancel that, please.', [BOOKING], {
    decide: async () => {
      asked.n += 1;
      return undefined;
    },
  });
  expect(silent).toBe('cancel');
  expect(asked.n).toBe(1);
  const overruled = await routeKindless('Cancel that, please.', [BOOKING], {
    decide: async () => ({choice: 'steer', confidence: 0.91}),
  });
  expect(overruled).toBe('steer');
});

it('does not ask JEV to reopen an instruction the running task already has', async () => {
  const asked = {n: 0};
  const route = await routeKindless(BOOKING, [BOOKING], {
    decide: async () => {
      asked.n += 1;
      return {choice: 'interrupt', confidence: 0.99};
    },
  });
  expect(route).toBe('drop');
  expect(asked.n).toBe(0);
});

it('lets a confident JEV answer open, drop, or replace work', async () => {
  expect(
    await routeKindless('Book a table for two.', [], {
      decide: async () => ({choice: 'drop', confidence: 0.9}),
    })
  ).toBe('drop');
  expect(
    await routeKindless('Book a table for two.', [], {
      decide: async () => ({choice: 'steer', confidence: 0.9}),
    })
  ).toBe('task');
  expect(
    await routeKindless("What is Nvidia's stock price right now?", [BOOKING], {
      decide: async () => ({choice: 'task', confidence: 0.9}),
    })
  ).toBe('interrupt');
});

it('drops a repeat of the running instruction', () => {
  expect(fallbackRoute(BOOKING, [BOOKING])).toBe('drop');
  expect(fallbackRoute('  book a table for two at seven tonight at the italian place on main street!', [BOOKING])).toBe('drop');
});

it('replaces the running task when the next request is a different goal', () => {
  expect(fallbackRoute("What is Nvidia's stock price right now?", [BOOKING])).toBe('interrupt');
  expect(fallbackRoute('Actually, make that for four people, not two.', [BOOKING])).toBe('interrupt');
});

it('steers when the new words mostly continue the running task', () => {
  expect(fallbackRoute('add a high chair at the italian place for two', [BOOKING])).toBe('steer');
});

it('keeps the heard words when the model invents a different code', () => {
  expect(
    delegationText('My order number is W4802, can you tell me where it is?', [
      'My order number is W four thousand eighty two. Can you tell me where it is',
    ])
  ).toBe('My order number is W four thousand eighty two. Can you tell me where it is');
  expect(delegationText('Book a table for two.', ['Book a table for two'])).toBe('Book a table for two.');
});

it('keeps a confident follow-up judgment and ignores a weak one', async () => {
  expect(
    await routeKindless("What is Nvidia's stock price right now?", [BOOKING], {
      decide: async () => ({choice: 'drop', confidence: 0.91}),
    })
  ).toBe('drop');
  expect(
    await routeKindless("What is Nvidia's stock price right now?", [BOOKING], {
      decide: async () => ({choice: 'steer', confidence: 0.4}),
    })
  ).toBe('interrupt');
});
