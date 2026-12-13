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

import * as assert from 'assert';
import { beforeEach, describe, it, mock } from 'node:test';
import { GenkitAI } from '../../../src/ai/genkit-ai.js';
import { GenerateResponseData } from '../../../src/ai/model-types.js';
import { defineBackgroundModel, resolveModel } from '../../../src/ai/model.js';
import {
  BackgroundActionRunOptions,
  Operation,
} from '../../../src/core/index.js';
import { logger } from '../../../src/core/logging.js';
import { initNodeFeatures } from '../../../src/core/node.js';
import { Registry } from '../../../src/core/registry.js';
import { configureInstrumentation } from '../../../src/core/tracing.js';
import { TestInstrumentation } from '../../core/utils.js';

initNodeFeatures();
const spanRecorder = new TestInstrumentation();
configureInstrumentation(spanRecorder);

describe('background model', () => {
  let registry: Registry;
  let ai: GenkitAI;

  beforeEach(() => {
    registry = new Registry();
    ai = new GenkitAI(registry);
  });

  it('should pass options to check and cancel via ai.checkOperation and ai.cancelOperation', async () => {
    let checkOptionsReceived: any = null;
    let cancelOptionsReceived: any = null;

    defineBackgroundModel(registry, {
      name: 'test-background-model',
      start: async (request) => {
        return {
          id: 'test-op',
          action: '/background-model/test-background-model',
        };
      },
      check: async (op, options) => {
        checkOptionsReceived = options;
        return op;
      },
      cancel: async (op, options) => {
        cancelOptionsReceived = options;
        return op;
      },
    });

    const testOptions: BackgroundActionRunOptions = {
      context: { auth: { customKey: 'secret' } },
      telemetryLabels: { foo: 'bar' },
    };

    const op: Operation<GenerateResponseData> = {
      id: 'test-op',
      action: '/background-model/test-background-model',
    };

    // Test ai.checkOperation passes options down correctly
    await ai.checkOperation(op, testOptions);
    assert.deepStrictEqual(checkOptionsReceived?.context, testOptions.context);
    assert.deepStrictEqual(
      checkOptionsReceived?.telemetryLabels,
      testOptions.telemetryLabels
    );

    // Test ai.cancelOperation passes options down correctly
    await ai.cancelOperation(op, testOptions);
    assert.deepStrictEqual(cancelOptionsReceived?.context, testOptions.context);
    assert.deepStrictEqual(
      cancelOptionsReceived?.telemetryLabels,
      testOptions.telemetryLabels
    );

    // Reset received
    checkOptionsReceived = null;
    cancelOptionsReceived = null;

    // Test omitting options does not throw and works smoothly
    await ai.checkOperation(op);
    assert.ok(
      checkOptionsReceived?.trace?.traceId,
      'check without options should fall back to ambient context and create a trace'
    );

    await ai.cancelOperation(op);
    assert.ok(
      cancelOptionsReceived?.trace?.traceId,
      'cancel without options should fall back to ambient context and create a trace'
    );
  });

  it('should pass context to start via ai.generate', async () => {
    let startOptionsReceived: any = null;

    defineBackgroundModel(registry, {
      name: 'test-background-model-2',
      start: async (request, options) => {
        startOptionsReceived = options;
        return {
          id: 'test-op-2',
          action: '/background-model/test-background-model-2',
        };
      },
      check: async (op) => op,
    });

    const testContext = { auth: { apiKey: 'secret-start-key' } };

    await ai.generate({
      model: 'test-background-model-2',
      background: true,
      prompt: 'hello',
      context: testContext,
    });

    assert.ok(startOptionsReceived, 'start should have received options');
    assert.deepStrictEqual(startOptionsReceived?.context, testContext);
    assert.ok(
      startOptionsReceived?.trace?.traceId,
      'start should receive trace info'
    );
  });

  it('keeps stage in metadata and warns when deprecated', async () => {
    defineBackgroundModel(registry, {
      name: 'old-background-model',
      stage: 'deprecated',
      start: async () => ({ id: 'op' }),
      check: async (op) => op,
    });
    const warn = mock.method(logger, 'warn', () => {});
    let resolved;
    try {
      resolved = await resolveModel(registry, 'old-background-model', {
        background: true,
        warnDeprecated: true,
      });
    } finally {
      warn.mock.restore();
    }

    assert.strictEqual(
      resolved.modelAction.__action.metadata?.model?.stage,
      'deprecated'
    );
    assert.deepStrictEqual(
      warn.mock.calls.map((c) => c.arguments),
      [
        [
          "Model 'old-background-model' is deprecated and may be removed in a future release.",
        ],
      ]
    );
  });
});
