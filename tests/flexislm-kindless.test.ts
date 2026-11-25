import {expect, it} from 'vitest';
import type {AudioEngine, RealtimeEvent} from '../harness/core/src/types.js';
import {FlexiSlmDuplexFrontend} from '../harness/provider/amphionlive1/src/flexislm.js';

function harness() {
  const handlers = new Map<string, (event: {data?: unknown}) => void>();
  const socket = {
    send: () => {},
    close: () => {},
    addEventListener: (type: string, cb: (event: {data?: unknown}) => void) => handlers.set(type, cb),
  };
  const audio = {
    sendData: () => {},
    setSpeakerSuppressed: async () => {},
    onTransportEvent: () => ({dispose() {}}),
  };
  const events: RealtimeEvent[] = [];
  const frontend = new FlexiSlmDuplexFrontend(
    {websocketUrl: 'ws://localhost'} as ConstructorParameters<typeof FlexiSlmDuplexFrontend>[0],
    'delegation',
    () => socket
  );
  frontend.onEvent(event => events.push(event));
  const connected = frontend.connect(
    {model: 'amphionlive-1', voice: 'serena', instructions: '', initialItems: []},
    audio as unknown as AudioEngine
  );
  handlers.get('open')?.({});
  handlers.get('message')?.({data: JSON.stringify({type: 'session.ready'})});
  const frame = (data: unknown) => handlers.get('message')?.({data: JSON.stringify(data)});
  return {frontend, events, frame, connected};
}

const delegations = (events: RealtimeEvent[]) =>
  events.filter(event => event.type === 'delegation.created');

it('keeps an explicit kind and drops the same call repeated inside the window', async () => {
  const {events, frame, connected} = harness();
  await connected;
  const call = {type: 'tool_call', frame: 1, name: 'delegate', arguments: {text: 'Find the bug in main.ts', kind: 'task'}};
  frame(call);
  frame({...call, frame: 2});
  expect(delegations(events)).toMatchObject([
    {text: 'Find the bug in main.ts', mode: 'task'},
  ]);
});

it('accepts a kindless delegate, then replaces a different request instead of steering it', async () => {
  const {events, frame, connected} = harness();
  await connected;
  frame({
    type: 'tool_call',
    frame: 3,
    name: 'delegate',
    text: '<tool_call><function=delegate><parameter=text>Book a table for two.</parameter></function></tool_call>',
    arguments: {text: 'Book a table for two.'},
    delegate_mode: 'steer',
  });
  frame({
    type: 'tool_call',
    frame: 9,
    name: 'delegate',
    arguments: {text: "What is Nvidia's stock price right now?"},
  });
  await new Promise(resolve => setImmediate(resolve));
  expect(delegations(events).map(event => event.type === 'delegation.created' ? event.mode : '')).toEqual([
    'task',
    'interrupt',
  ]);
});

it('passes the heard order number when the model rewrites it', async () => {
  const {events, frame, connected} = harness();
  await connected;
  frame({type: 'user.text', final: true, text: 'My order number is W four thousand eighty two. Can you tell me where it is'});
  frame({
    type: 'tool_call',
    frame: 4,
    name: 'delegate',
    arguments: {text: 'My order number is W4802, can you tell me where it is?'},
  });
  await new Promise(resolve => setImmediate(resolve));
  expect(delegations(events)).toMatchObject([
    {mode: 'task', text: 'My order number is W four thousand eighty two. Can you tell me where it is'},
  ]);
});

it('cancels from the words when the model left out the kind, and repeats are dropped', async () => {
  const {frontend, events, frame, connected} = harness();
  await connected;
  frame({type: 'tool_call', frame: 1, name: 'delegate', arguments: {text: 'Set a reminder for Thursday at 3 pm.'}});
  frame({type: 'tool_call', frame: 4, name: 'delegate', arguments: {text: 'Set a reminder for Thursday at 3 pm.'}});
  frame({type: 'tool_call', frame: 8, name: 'delegate', arguments: {text: 'Cancel that, please.'}});
  await new Promise(resolve => setImmediate(resolve));
  expect(delegations(events).map(event => (event.type === 'delegation.created' ? event.mode : ''))).toEqual([
    'task',
    'cancel',
  ]);
  const stopped = frontend.deliver({type: 'result', outcome: 'stopped', delegationId: 'flexislm-2'});
  expect(stopped.spoken).toBe(true);
  frame({type: 'tool_call', frame: 12, name: 'delegate', arguments: {text: 'Set a reminder for Thursday at 3 pm.'}});
  await new Promise(resolve => setImmediate(resolve));
  expect(delegations(events).map(event => (event.type === 'delegation.created' ? event.mode : ''))).toEqual([
    'task',
    'cancel',
    'task',
  ]);
});

it('does not give a replaced task’s result to the task that replaced it', async () => {
  const {frontend, events, frame, connected} = harness();
  await connected;
  frame({type: 'tool_call', frame: 1, name: 'delegate', arguments: {text: 'Book a table for two.'}});
  frame({
    type: 'tool_call',
    frame: 2,
    name: 'delegate',
    arguments: {text: "What is Nvidia's stock price right now?"},
  });
  await new Promise(resolve => setImmediate(resolve));
  const stale = frontend.deliver({
    type: 'result',
    outcome: 'done',
    delegationId: 'flexislm-1',
    text: 'Table at 7.',
    openingHeard: false,
  });
  expect(stale.spoken).toBe(false);
  const current = frontend.deliver({
    type: 'result',
    outcome: 'done',
    delegationId: 'flexislm-2',
    text: 'The price is 140.',
    openingHeard: false,
  });
  expect(current.context[0]?.text).toContain("What is Nvidia's stock price right now?");
  expect(current.context[0]?.text).toContain('The price is 140.');
  const again = frontend.deliver({
    type: 'result',
    outcome: 'done',
    delegationId: 'flexislm-2',
    text: 'The price is 140.',
    openingHeard: false,
  });
  expect(again.spoken).toBe(false);
  frame({type: 'tool_call', frame: 3, name: 'delegate', arguments: {text: 'Book a table for two.'}});
  await new Promise(resolve => setImmediate(resolve));
  expect(delegations(events).at(-1)).toMatchObject({mode: 'task', text: 'Book a table for two.'});
});

it('accepts the same request again once its result has been delivered', async () => {
  const {events, frame, frontend, connected} = harness();
  await connected;
  frame({type: 'tool_call', frame: 1, name: 'delegate', arguments: {text: 'Book a table for two.'}});
  await new Promise(resolve => setImmediate(resolve));
  frontend.deliver({
    type: 'result',
    outcome: 'done',
    delegationId: 'flexislm-1',
    text: 'Table at 7.',
    openingHeard: false,
  });
  frame({type: 'tool_call', frame: 2, name: 'delegate', arguments: {text: 'Book a table for two.'}});
  await new Promise(resolve => setImmediate(resolve));
  expect(delegations(events).map(event => (event.type === 'delegation.created' ? event.mode : ''))).toEqual([
    'task',
    'task',
  ]);
});

it('leaves the answer of a single task worded as the agent wrote it', async () => {
  const {frontend, frame, connected} = harness();
  await connected;
  frame({type: 'tool_call', frame: 1, name: 'delegate', arguments: {text: 'Book a table for two.'}});
  await new Promise(resolve => setImmediate(resolve));
  const delivery = frontend.deliver({
    type: 'result',
    outcome: 'done',
    delegationId: 'flexislm-1',
    text: 'Table at 7.',
    openingHeard: false,
  });
  expect(delivery.context[0]?.text).toBe('result done\nTable at 7.');
});
