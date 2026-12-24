/**
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

import type { TraceData } from '@genkit-ai/tools-common';
import fs from 'fs';
import os from 'os';
import path from 'path';
import { describe, expect, it, onTestFinished } from 'vitest';
import { Index, LocalFileTraceStore } from '../src/file-trace-store.js';
import { span } from './fixtures/trace.js';

const TRACE_ID = '1234';
const TRACE_ID_1 = '1234';
const TRACE_ID_2 = '2345';
const TRACE_ID_3 = '3456';
const SPAN_A = 'abc';
const SPAN_B = 'bcd';
const SPAN_C = 'cde';

async function setupTraceStore() {
  const tempDir = fs.mkdtempSync(
    path.join(os.tmpdir(), 'telemetry-trace-store-test-')
  );
  onTestFinished(() => {
    fs.rmSync(tempDir, { recursive: true, force: true });
  });
  const storeRoot = path.join(tempDir, 'traces');
  const indexRoot = path.join(tempDir, 'traces_idx');
  const store = new LocalFileTraceStore({ storeRoot, indexRoot });
  await store.init();
  return { store, storeRoot, indexRoot };
}

function setupIndex() {
  const tempDir = fs.mkdtempSync(
    path.join(os.tmpdir(), 'telemetry-trace-index-test-')
  );
  onTestFinished(() => {
    fs.rmSync(tempDir, { recursive: true, force: true });
  });
  const indexRoot = path.join(tempDir, 'traces_idx');
  const index = new Index(indexRoot);
  return { index, indexRoot };
}

describe('LocalFileTraceStore', () => {
  it('writes and loads a trace', async () => {
    const { store } = await setupTraceStore();
    const traceData: TraceData = {
      traceId: TRACE_ID,
      displayName: 'trace',
      spans: { [SPAN_A]: span(TRACE_ID, SPAN_A, 100, 100) },
    };

    await store.save(TRACE_ID, traceData);

    expect(await store.load(TRACE_ID)).toEqual(traceData);
  });

  it('appends spans to an existing trace', async () => {
    const { store } = await setupTraceStore();
    const spanA = span(TRACE_ID, SPAN_A, 100, 100);
    const spanB = span(TRACE_ID, SPAN_B, 200, 200);

    await store.save(TRACE_ID, {
      traceId: TRACE_ID,
      spans: { [SPAN_A]: spanA },
    });
    await store.save(TRACE_ID, {
      traceId: TRACE_ID,
      spans: { [SPAN_B]: spanB },
    });

    expect(await store.load(TRACE_ID)).toEqual({
      traceId: TRACE_ID,
      spans: {
        [SPAN_A]: spanA,
        [SPAN_B]: spanB,
      },
    });
  });

  it('prevents overwriting a completed span with an incomplete span', async () => {
    const { store } = await setupTraceStore();
    const completedSpan = span(TRACE_ID, SPAN_A, 100, 200);
    const incompleteSpan = span(TRACE_ID, SPAN_A, 100, 100);
    incompleteSpan.endTime = 0;

    await store.save(TRACE_ID, {
      traceId: TRACE_ID,
      spans: { [SPAN_A]: completedSpan },
    });
    await store.save(TRACE_ID, {
      traceId: TRACE_ID,
      spans: { [SPAN_A]: incompleteSpan },
    });

    expect(await store.load(TRACE_ID)).toEqual({
      traceId: TRACE_ID,
      spans: { [SPAN_A]: completedSpan },
    });
  });

  it('updates trace metadata when later saves provide defined values', async () => {
    const { store } = await setupTraceStore();
    const spanA = span(TRACE_ID, SPAN_A, 100, 100);
    const spanB = span(TRACE_ID, SPAN_B, 200, 200);

    await store.save(TRACE_ID, {
      traceId: TRACE_ID,
      spans: { [SPAN_A]: spanA },
    });
    expect(await store.load(TRACE_ID)).toEqual({
      traceId: TRACE_ID,
      spans: { [SPAN_A]: spanA },
    });

    await store.save(TRACE_ID, {
      traceId: TRACE_ID,
      displayName: 'final display name',
      startTime: 111,
      endTime: 999,
      spans: { [SPAN_B]: spanB },
    });

    expect(await store.load(TRACE_ID)).toEqual({
      traceId: TRACE_ID,
      displayName: 'final display name',
      startTime: 111,
      endTime: 999,
      spans: {
        [SPAN_A]: spanA,
        [SPAN_B]: spanB,
      },
    });
  });

  it('lists traces in reverse chronological order', async () => {
    const { store } = await setupTraceStore();
    const wantTraces: TraceData[] = [];
    for (let i = 0; i < 3; i++) {
      const spanId = `abc_${i}`;
      const traceId = `${TRACE_ID}_${i}`;
      const trace: TraceData = {
        traceId,
        displayName: 'trace',
        spans: {
          [spanId]: span(traceId, spanId, 100 + i, 100 + i, 1000 + i, 2000 + i),
        },
      };
      wantTraces.push(trace);
      await store.save(traceId, trace);
    }

    const response = await store.list();

    expect(response.traces).toEqual(wantTraces.reverse());
  });

  it('filters listed traces', async () => {
    const { store } = await setupTraceStore();
    const wantTraces: TraceData[] = [];
    for (let i = 0; i < 3; i++) {
      const spanId = `abc_${i}`;
      const traceId = `${TRACE_ID}_${i}`;
      const spanData = span(
        traceId,
        spanId,
        100 + i,
        100 + i,
        1000 + i,
        2000 + i
      );
      if (i % 2 === 0) {
        spanData.attributes['genkit:type'] = 'banana';
      }
      const trace: TraceData = {
        traceId,
        displayName: 'trace',
        spans: { [spanId]: spanData },
      };
      if (i % 2 !== 0) {
        wantTraces.push(trace);
      }
      await store.save(traceId, trace);
    }

    const response = await store.list({ filter: { neq: { type: 'banana' } } });

    expect(response.traces).toEqual(wantTraces.reverse());
  });

  it('paginates listed traces with continuation tokens', async () => {
    const { store } = await setupTraceStore();
    const wantTraces: TraceData[] = [];
    for (let i = 0; i < 20; i++) {
      const spanId = `abc_${i}`;
      const traceId = `${TRACE_ID}_${i}`;
      const trace: TraceData = {
        traceId,
        displayName: 'trace',
        spans: {
          [spanId]: span(traceId, spanId, 100 + i, 100 + i, 1000 + i, 2000 + i),
        },
      };
      wantTraces.push(trace);
      await store.save(traceId, trace);
    }
    const pageSize = 4;

    const page1 = await store.list({ limit: pageSize });
    expect(page1.traces).toEqual(
      wantTraces.slice(wantTraces.length - pageSize).reverse()
    );

    const page2 = await store.list({
      limit: pageSize,
      continuationToken: page1.continuationToken,
    });
    expect(page2.traces).toEqual(
      wantTraces
        .slice(wantTraces.length - pageSize * 2, wantTraces.length - pageSize)
        .reverse()
    );
  });

  describe('path traversal protection', () => {
    const maliciousIds = [
      '../../pwned',
      '../../../etc/passwd',
      '..\\..\\pwned',
      '/etc/passwd',
      'foo/bar',
      'foo\\bar',
      '.',
      '..',
      'has\0null',
      '',
    ];

    const sampleTrace: TraceData = {
      traceId: 'x',
      displayName: 'trace',
      spans: { [SPAN_A]: span('x', SPAN_A, 100, 100) },
    };

    it.each(maliciousIds)('rejects save with malicious id %j', async (id) => {
      const { store } = await setupTraceStore();

      await expect(store.save(id, sampleTrace)).rejects.toThrow(
        /Invalid trace id/
      );
    });

    it.each(maliciousIds)('rejects load with malicious id %j', async (id) => {
      const { store } = await setupTraceStore();

      await expect(store.load(id)).rejects.toThrow(/Invalid trace id/);
    });

    it('does not write outside storeRoot on traversal save', async () => {
      const { store, storeRoot } = await setupTraceStore();
      const outside = path.resolve(storeRoot, '.genkit', 'pwned');

      await expect(store.save('../pwned', sampleTrace)).rejects.toThrow(
        /Invalid trace id/
      );
      expect(fs.existsSync(outside)).toBe(false);
    });

    it('does not read outside storeRoot on traversal load', async () => {
      const { store, storeRoot } = await setupTraceStore();
      // Plant a file directly above `<storeRoot>/.genkit/traces` and confirm it cannot be read.
      const secretPath = path.resolve(storeRoot, '.genkit', 'secret');
      fs.writeFileSync(secretPath, JSON.stringify({ hello: 'world' }));

      await expect(store.load('../secret')).rejects.toThrow(/Invalid trace id/);
    });

    it('allows valid trace ids and writes under .genkit/traces', async () => {
      const { store, storeRoot } = await setupTraceStore();
      const validTrace: TraceData = {
        traceId: 'valid_1234',
        displayName: 'trace',
        spans: { [SPAN_A]: span('valid_1234', SPAN_A, 100, 100) },
      };

      await store.save('valid_1234', validTrace);

      const loaded = await store.load('valid_1234');
      expect(loaded?.traceId).toBe('valid_1234');
      expect(
        fs.existsSync(path.resolve(storeRoot, '.genkit/traces', 'valid_1234'))
      ).toBe(true);
    });
  });
});

describe('Index', () => {
  it('indexes and searches spans', () => {
    const { index } = setupIndex();
    const spanA = span(TRACE_ID_1, SPAN_A, 100, 100, 1234, 2345);
    spanA.displayName = 'spanA';
    const spanB = span(TRACE_ID_2, SPAN_B, 200, 200, 2345, 3456);
    spanB.displayName = 'spanB';

    index.add({ traceId: TRACE_ID_1, spans: { [SPAN_A]: spanA } });
    index.add({ traceId: TRACE_ID_2, spans: { [SPAN_B]: spanB } });

    expect(index.search({ limit: 5 }).data).toEqual([
      {
        id: TRACE_ID_2,
        type: 'flow',
        name: 'spanB',
        start: 2345,
        end: 3456,
        status: 0,
      },
      {
        id: TRACE_ID_1,
        type: 'flow',
        name: 'spanA',
        start: 1234,
        end: 2345,
        status: 0,
      },
    ]);
  });

  it('applies eq and neq search filters', () => {
    const { index } = setupIndex();
    const spanA = span(TRACE_ID_1, SPAN_A, 100, 100);
    spanA.displayName = 'flowA';
    spanA.attributes['genkit:type'] = 'banana';
    const spanB = span(TRACE_ID_2, SPAN_B, 200, 200);
    spanB.displayName = 'flowA';
    const spanC = span(TRACE_ID_3, SPAN_C, 200, 200);
    spanC.displayName = 'flowB';

    index.add({ traceId: TRACE_ID_1, spans: { [SPAN_A]: spanA } });
    index.add({ traceId: TRACE_ID_2, spans: { [SPAN_B]: spanB } });
    index.add({ traceId: TRACE_ID_3, spans: { [SPAN_C]: spanC } });

    expect(
      index.search({ limit: 5, filter: { eq: { name: 'flowA' } } }).data
    ).toEqual([
      {
        id: TRACE_ID_2,
        type: 'flow',
        name: 'flowA',
        start: 1,
        end: 2,
        status: 0,
      },
      {
        id: TRACE_ID_1,
        type: 'banana',
        name: 'flowA',
        start: 1,
        end: 2,
        status: 0,
      },
    ]);

    expect(
      index.search({
        limit: 5,
        filter: { eq: { name: 'flowA', type: 'banana' } },
      }).data
    ).toEqual([
      {
        id: TRACE_ID_1,
        type: 'banana',
        name: 'flowA',
        start: 1,
        end: 2,
        status: 0,
      },
    ]);

    expect(
      index.search({
        limit: 5,
        filter: { eq: { name: 'flowA' }, neq: { type: 'banana' } },
      }).data
    ).toEqual([
      {
        id: TRACE_ID_2,
        type: 'flow',
        name: 'flowA',
        start: 1,
        end: 2,
        status: 0,
      },
    ]);
  });

  it('indexes and filters by sessionId', () => {
    const { index } = setupIndex();
    const spanA = span(TRACE_ID_1, SPAN_A, 100, 100);
    spanA.displayName = 'agentA';
    spanA.attributes['genkit:metadata:agent:sessionId'] = 'session-1';

    const spanB = span(TRACE_ID_2, SPAN_B, 200, 200);
    spanB.displayName = 'agentA';
    spanB.attributes['session.id'] = 'session-2';

    const spanC = span(TRACE_ID_3, SPAN_C, 200, 200);
    spanC.displayName = 'flowB';

    index.add({ traceId: TRACE_ID_1, spans: { [SPAN_A]: spanA } });
    index.add({ traceId: TRACE_ID_2, spans: { [SPAN_B]: spanB } });
    index.add({ traceId: TRACE_ID_3, spans: { [SPAN_C]: spanC } });

    expect(
      index.search({ limit: 5, filter: { eq: { sessionId: 'session-1' } } })
        .data
    ).toEqual([
      {
        id: TRACE_ID_1,
        type: 'flow',
        name: 'agentA',
        start: 1,
        end: 2,
        status: 0,
        sessionId: 'session-1',
      },
    ]);

    expect(
      index.search({ limit: 5, filter: { eq: { sessionId: 'session-2' } } })
        .data
    ).toEqual([
      {
        id: TRACE_ID_2,
        type: 'flow',
        name: 'agentA',
        start: 1,
        end: 2,
        status: 0,
        sessionId: 'session-2',
      },
    ]);
  });

  it('filters out unknown types', () => {
    const { index } = setupIndex();
    const spanA = span(TRACE_ID_1, SPAN_A, 100, 100);
    spanA.displayName = 'flowA';
    spanA.attributes['genkit:type'] = 'banana';

    const spanB = span(TRACE_ID_2, SPAN_B, 200, 200);
    spanB.displayName = 'flowB';
    spanB.attributes['genkit:type'] = undefined;

    const spanC = span(TRACE_ID_3, SPAN_C, 200, 200);
    spanC.displayName = 'flowC';
    spanC.attributes['genkit:type'] = undefined;

    index.add({ traceId: TRACE_ID_1, spans: { [SPAN_A]: spanA } });
    index.add({ traceId: TRACE_ID_2, spans: { [SPAN_B]: spanB } });
    index.add({ traceId: TRACE_ID_3, spans: { [SPAN_C]: spanC } });

    expect(
      index.search({ limit: 5, filter: { neq: { type: 'UNKNOWN' } } }).data
    ).toEqual([
      {
        id: TRACE_ID_1,
        type: 'banana',
        name: 'flowA',
        start: 1,
        end: 2,
        status: 0,
      },
    ]);
  });

  it('supports array filters for IN and NOT IN', () => {
    const { index } = setupIndex();
    const spanA = span(TRACE_ID_1, SPAN_A, 100, 100);
    spanA.displayName = 'flowA';
    spanA.attributes['genkit:type'] = 'banana';

    const spanB = span(TRACE_ID_2, SPAN_B, 200, 200);
    spanB.displayName = 'flowB';
    spanB.attributes['genkit:type'] = undefined;

    const spanC = span(TRACE_ID_3, SPAN_C, 200, 200);
    spanC.displayName = 'flowC';
    spanC.attributes['genkit:type'] = undefined;

    index.add({ traceId: TRACE_ID_1, spans: { [SPAN_A]: spanA } });
    index.add({ traceId: TRACE_ID_2, spans: { [SPAN_B]: spanB } });
    index.add({ traceId: TRACE_ID_3, spans: { [SPAN_C]: spanC } });

    expect(
      index.search({
        limit: 5,
        filter: { eq: { name: ['flowA', 'flowC'] } },
      }).data
    ).toEqual([
      {
        id: TRACE_ID_3,
        type: 'UNKNOWN',
        name: 'flowC',
        start: 1,
        end: 2,
        status: 0,
      },
      {
        id: TRACE_ID_1,
        type: 'banana',
        name: 'flowA',
        start: 1,
        end: 2,
        status: 0,
      },
    ]);

    expect(
      index.search({
        limit: 5,
        filter: { neq: { name: ['flowB', 'flowC'] } },
      }).data
    ).toEqual([
      {
        id: TRACE_ID_1,
        type: 'banana',
        name: 'flowA',
        start: 1,
        end: 2,
        status: 0,
      },
    ]);
  });

  it('supports case-insensitive contains filters', () => {
    const { index } = setupIndex();
    const spanA = span(TRACE_ID_1, SPAN_A, 100, 100);
    spanA.displayName = 'Flow with Banana';
    spanA.attributes['genkit:type'] = 'FruitFlow';

    const spanB = span(TRACE_ID_2, SPAN_B, 200, 200);
    spanB.displayName = 'Another Apple Flow';
    spanB.attributes['genkit:type'] = 'fruitflow';

    const spanC = span(TRACE_ID_3, SPAN_C, 200, 200);
    spanC.displayName = 'Cherry Flow';
    spanC.attributes['genkit:type'] = 'Other';

    index.add({ traceId: TRACE_ID_1, spans: { [SPAN_A]: spanA } });
    index.add({ traceId: TRACE_ID_2, spans: { [SPAN_B]: spanB } });
    index.add({ traceId: TRACE_ID_3, spans: { [SPAN_C]: spanC } });

    expect(
      index
        .search({ limit: 5, filter: { contains: { name: 'apple' } } })
        .data.map((d) => d.id)
    ).toEqual([TRACE_ID_2]);

    expect(
      index
        .search({
          limit: 5,
          filter: { contains: { name: ['BANANA', 'cherry'] } },
        })
        .data.map((d) => d.id)
    ).toEqual([TRACE_ID_3, TRACE_ID_1]);

    expect(
      index
        .search({ limit: 5, filter: { contains: { type: 'FRUIT' } } })
        .data.map((d) => d.id)
    ).toEqual([TRACE_ID_2, TRACE_ID_1]);
  });

  it('supports mixed number and string array filters', () => {
    const { index } = setupIndex();
    const spanA = span(TRACE_ID_1, SPAN_A, 100, 100);
    spanA.displayName = 'flowA';
    spanA.attributes['genkit:type'] = 'banana';

    const spanB = span(TRACE_ID_2, SPAN_B, 200, 200);
    spanB.displayName = 'flowB';
    spanB.attributes['genkit:type'] = undefined;
    spanB.status = undefined;

    const spanC = span(TRACE_ID_3, SPAN_C, 200, 200);
    spanC.displayName = 'flowC';
    spanC.attributes['genkit:type'] = 'flow';
    spanC.status = { code: 1 };

    index.add({ traceId: TRACE_ID_1, spans: { [SPAN_A]: spanA } });
    index.add({ traceId: TRACE_ID_2, spans: { [SPAN_B]: spanB } });
    index.add({ traceId: TRACE_ID_3, spans: { [SPAN_C]: spanC } });

    expect(
      index
        .search({ limit: 5, filter: { eq: { status: [1, 'UNKNOWN'] } } })
        .data.map((d) => ({ id: d.id, status: d.status }))
    ).toEqual([
      { id: TRACE_ID_3, status: 1 },
      { id: TRACE_ID_2, status: 'UNKNOWN' },
    ]);
  });

  it.each([
    { name: 'gt', filter: { gt: { start: 200 } }, expected: ['t4', 't3'] },
    {
      name: 'gte',
      filter: { gte: { start: 200 } },
      expected: ['t4', 't3', 't2'],
    },
    { name: 'lt', filter: { lt: { start: 300 } }, expected: ['t2', 't1'] },
    {
      name: 'lte',
      filter: { lte: { start: 300 } },
      expected: ['t3', 't2', 't1'],
    },
    {
      name: 'combined gt and lt',
      filter: { gt: { start: 100 }, lt: { start: 400 } },
      expected: ['t3', 't2'],
    },
  ])('supports numeric comparison filter ($name)', ({ filter, expected }) => {
    const { index } = setupIndex();
    for (const [id, start, end] of [
      ['t1', 100, 200],
      ['t2', 200, 300],
      ['t3', 300, 400],
      ['t4', 400, 500],
    ] as const) {
      index.add({
        traceId: id,
        spans: { s: span(id, 's', 10, 10, start, end) },
      });
    }

    expect(index.search({ limit: 10, filter }).data.map((d) => d.id)).toEqual(
      expected
    );
  });

  it('paginates search results', () => {
    const { index } = setupIndex();
    for (let i = 0; i < 20; i++) {
      const traceId = `trace_${i}`;
      const spanId = `span_${i}`;
      const s = span(traceId, spanId, 100 + i, 200 + i, 1234 + i, 2345 + i);
      s.displayName = 'spanA';
      index.add({ traceId, spans: { [spanId]: s } });
    }

    const page1 = index.search({ limit: 3 });
    expect(page1.data.map((d) => d.id)).toEqual([
      'trace_19',
      'trace_18',
      'trace_17',
    ]);
    expect(page1.pageLastIndex).toBe(3);

    const page2 = index.search({
      limit: 3,
      startFromIndex: page1.pageLastIndex,
    });
    expect(page2.data.map((d) => d.id)).toEqual([
      'trace_16',
      'trace_15',
      'trace_14',
    ]);
    expect(page2.pageLastIndex).toBe(6);

    const exactEnd = index.search({ limit: 3, startFromIndex: 17 });
    expect(exactEnd.data.map((d) => d.id)).toEqual([
      'trace_2',
      'trace_1',
      'trace_0',
    ]);
    expect(exactEnd.pageLastIndex).toBeUndefined();

    const partialEnd = index.search({ limit: 10, startFromIndex: 18 });
    expect(partialEnd.data.map((d) => d.id)).toEqual(['trace_1', 'trace_0']);
    expect(partialEnd.pageLastIndex).toBeUndefined();
  });

  it('deduplicates when a root span is added twice (start then end)', () => {
    const { index } = setupIndex();
    const spanStart = span(TRACE_ID_1, SPAN_A, 100, 100, 1000);
    spanStart.displayName = 'rootSpan';
    spanStart.endTime = 0;

    const spanEnd = span(TRACE_ID_1, SPAN_A, 100, 100, 1000, 2000);
    spanEnd.displayName = 'rootSpan';

    index.add({ traceId: TRACE_ID_1, spans: { [SPAN_A]: spanStart } });
    index.add({ traceId: TRACE_ID_1, spans: { [SPAN_A]: spanEnd } });

    expect(index.search({ limit: 10 }).data).toEqual([
      {
        id: TRACE_ID_1,
        type: 'flow',
        name: 'rootSpan',
        start: 1000,
        end: 2000,
        status: 0,
      },
    ]);
  });

  it('returns an empty list for an empty index', () => {
    const { index } = setupIndex();

    expect(index.search({ limit: 10 })).toEqual({ data: [] });
  });

  it('paginates accurately after deduplication', () => {
    const { index } = setupIndex();
    const entries = [
      { traceId: TRACE_ID_1, start: 5000, end: undefined },
      { traceId: TRACE_ID_2, start: 2000, end: undefined },
      { traceId: TRACE_ID_3, start: 3000, end: undefined },
      { traceId: 'trace_4', start: 4000, end: undefined },
      { traceId: 'trace_5', start: 1000, end: undefined },
      { traceId: TRACE_ID_1, start: 5000, end: 5500 },
      { traceId: TRACE_ID_2, start: 2000, end: 2500 },
      { traceId: TRACE_ID_3, start: 3000, end: 3500 },
      { traceId: 'trace_4', start: 4000, end: 4500 },
      { traceId: 'trace_5', start: 1000, end: 1500 },
    ];

    for (const entry of entries) {
      const s = span(entry.traceId, 'span', 100, 100, entry.start, entry.end);
      if (!entry.end) {
        s.endTime = 0;
      }
      index.add({ traceId: entry.traceId, spans: { span: s } });
    }

    const page1 = index.search({ limit: 2 });
    expect(page1).toEqual({
      pageLastIndex: 2,
      data: [
        expect.objectContaining({ id: TRACE_ID_1, start: 5000, end: 5500 }),
        expect.objectContaining({ id: 'trace_4', start: 4000, end: 4500 }),
      ],
    });

    const page2 = index.search({ limit: 3, startFromIndex: 2 });
    expect(page2.data.map((d) => d.id)).toEqual([
      TRACE_ID_3,
      TRACE_ID_2,
      'trace_5',
    ]);
  });

  it('sorts entries by start time descending', () => {
    const { index } = setupIndex();
    for (const [traceId, start] of [
      [TRACE_ID_1, 100],
      [TRACE_ID_2, 300],
      [TRACE_ID_3, 200],
    ] as const) {
      index.add({
        traceId,
        spans: { span: span(traceId, 'span', 100, 100, start, start + 10) },
      });
    }

    expect(index.search({ limit: 10 }).data.map((d) => d.id)).toEqual([
      TRACE_ID_2,
      TRACE_ID_3,
      TRACE_ID_1,
    ]);
  });

  it('indexes in-progress spans without an end time', () => {
    const { index } = setupIndex();
    const inProgressSpan = span(TRACE_ID_1, SPAN_A, 100, 100, 1000);
    inProgressSpan.endTime = 0;

    index.add({ traceId: TRACE_ID_1, spans: { [SPAN_A]: inProgressSpan } });

    const result = index.search({ limit: 10 });
    expect(result.data).toEqual([
      {
        id: TRACE_ID_1,
        type: 'flow',
        name: `Span ${SPAN_A}`,
        start: 1000,
        status: 0,
      },
    ]);
  });

  it('deduplicates when a span transitions from in-progress to completed', () => {
    const { index } = setupIndex();
    const spanStart = span(TRACE_ID_1, SPAN_A, 100, 100, 1000);
    spanStart.endTime = 0;
    const spanEnd = span(TRACE_ID_1, SPAN_A, 100, 100, 1000, 2000);

    index.add({ traceId: TRACE_ID_1, spans: { [SPAN_A]: spanStart } });
    index.add({ traceId: TRACE_ID_1, spans: { [SPAN_A]: spanEnd } });

    expect(index.search({ limit: 10 }).data).toEqual([
      {
        id: TRACE_ID_1,
        type: 'flow',
        name: `Span ${SPAN_A}`,
        start: 1000,
        end: 2000,
        status: 0,
      },
    ]);
  });

  it('handles a mix of in-progress and completed spans', () => {
    const { index } = setupIndex();
    const completedSpan = span(TRACE_ID_1, SPAN_A, 100, 100, 1000, 2000);
    const inProgressSpan = span(TRACE_ID_2, SPAN_B, 100, 100, 3000);
    inProgressSpan.endTime = 0;

    index.add({ traceId: TRACE_ID_1, spans: { [SPAN_A]: completedSpan } });
    index.add({ traceId: TRACE_ID_2, spans: { [SPAN_B]: inProgressSpan } });

    expect(index.search({ limit: 10 }).data).toEqual([
      {
        id: TRACE_ID_2,
        type: 'flow',
        name: `Span ${SPAN_B}`,
        start: 3000,
        status: 0,
      },
      {
        id: TRACE_ID_1,
        type: 'flow',
        name: `Span ${SPAN_A}`,
        start: 1000,
        end: 2000,
        status: 0,
      },
    ]);
  });
});
