/**
 * Copyright 2025 Google LLC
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
import { genkit, type GenkitBeta } from '../src/beta.js';
import { GenkitError } from '../src/core/index.js';
import { logger } from '../src/core/logging.js';
import type { ActionType } from '../src/core/registry.js';
import { tool } from '../src/index.js';
import {
  backgroundModel,
  embedderActionMetadata,
  genkitPlugin,
  model,
  modelActionMetadata,
  type GenkitPlugin,
} from '../src/plugin.js';
import { defineEchoModel } from './helpers.js';

const myPlugin = genkitPlugin({
  name: 'myPlugin',
  init() {
    return [
      model({ name: 'model_eager' }, async () => {
        return {};
      }),
    ];
  },
  resolve(actionType, name) {
    switch (actionType) {
      case 'model':
        if (name === 'not-found') {
          return undefined;
        }
        return model({ name }, async () => {
          return {};
        });
      case 'background-model':
        return backgroundModel({
          name,
          async start() {
            return { id: 'abc' };
          },
          async check(operation) {
            return operation;
          },
          async cancel(operation) {
            return operation;
          },
        });
    }
    return undefined;
  },
  list() {
    return [
      modelActionMetadata({
        name: 'potential_model',
      }),
      embedderActionMetadata({
        // Already-namespaced names are kept as is.
        name: 'myPlugin/potential_embedder',
      }),
    ];
  },
});

describe('plugins', () => {
  let ai: GenkitBeta;

  beforeEach(() => {
    ai = genkit({
      model: 'echoModel',
      plugins: [myPlugin],
    });
  });

  it('lists actions', async () => {
    assert.deepStrictEqual(
      new Set(
        Object.keys(await ai.registry.listResolvableActions()).filter(
          (a) => a.startsWith('/model') || a.startsWith('/embedder')
        )
      ),
      new Set([
        '/embedder/myPlugin/potential_embedder',
        '/model/myPlugin/model_eager',
        '/model/myPlugin/potential_model',
      ])
    );
    assert.deepStrictEqual(
      new Set(
        Object.keys(await ai.registry.listActions()).filter(
          (a) => a.startsWith('/model') || a.startsWith('/embedder')
        )
      ),
      new Set(['/model/myPlugin/model_eager'])
    );
  });

  it('resolves actions', async () => {
    const act = await ai.registry.lookupAction(
      '/model/myPlugin/potential_model'
    );
    assert.ok(act);
    assert.strictEqual(act.__action.name, 'myPlugin/potential_model');
    assert.strictEqual(act.__action.actionType, 'model');

    assert.deepStrictEqual(
      new Set(
        Object.keys(await ai.registry.listActions()).filter(
          (a) => a.startsWith('/model') || a.startsWith('/embedder')
        )
      ),
      new Set([
        '/model/myPlugin/model_eager',
        '/model/myPlugin/potential_model',
      ])
    );
  });

  it('returns undefined for actions the plugin does not resolve', async () => {
    assert.strictEqual(
      await ai.registry.lookupAction('/model/myPlugin/not-found'),
      undefined
    );
  });

  it('resolves background models', async () => {
    const act = await ai.registry.lookupAction(
      '/background-model/myPlugin/bg-model'
    );
    assert.ok(act);
    assert.strictEqual(act.__action.name, 'myPlugin/bg-model');
    assert.strictEqual(act.__action.actionType, 'background-model');

    assert.deepStrictEqual(
      new Set(
        Object.keys(await ai.registry.listActions()).filter(
          (a) =>
            a.startsWith('/background-model') ||
            a.startsWith('/check-operation') ||
            a.startsWith('/cancel-operation')
        )
      ),
      new Set([
        '/background-model/myPlugin/bg-model',
        '/check-operation/myPlugin/bg-model/check',
        '/cancel-operation/myPlugin/bg-model/cancel',
      ])
    );
  });

  it('resolves only the action type picked by `background`', async () => {
    // The plugin resolves any name as either type, so a lookup of the other
    // type would show up as a registered action.
    const { operation } = await ai.generate({
      model: 'myPlugin/either',
      prompt: 'hi',
      background: true,
    });
    assert.strictEqual(operation?.id, 'abc');
    assert.strictEqual(operation?.action, '/background-model/myPlugin/either');
    // The action key is namespaced, so the check action can be found.
    const checked = await ai.checkOperation(operation!);
    assert.strictEqual(checked.action, '/background-model/myPlugin/either');
    const cancelled = await ai.cancelOperation(operation!);
    assert.strictEqual(cancelled.action, '/background-model/myPlugin/either');

    const resolved = Object.keys(await ai.registry.listActions()).filter((a) =>
      a.endsWith('/myPlugin/either')
    );
    assert.deepStrictEqual(resolved, ['/background-model/myPlugin/either']);
  });
});

describe('plugin resolve', () => {
  it('passes un-namespaced names to resolve', async () => {
    const names: string[] = [];
    const plugin = genkitPlugin({
      name: 'ns',
      resolve: (actionType, name) => {
        names.push(name);
        return actionType === 'model'
          ? model({ name }, async () => ({}))
          : undefined;
      },
    });
    const ai = genkit({ plugins: [plugin] });
    assert.ok(await ai.registry.lookupAction('/model/ns/foo'));
    assert.deepStrictEqual(names, ['foo']);
  });
});

describe('class-based plugins', () => {
  // Hooks live on the prototype and use a private field, so genkitPlugin()
  // must forward calls to the instance rather than copy its own properties.
  class ClassPlugin implements GenkitPlugin {
    readonly name = 'classy';
    #prefix = 'class';

    init() {
      return [model({ name: `${this.#prefix}_eager` }, async () => ({}))];
    }

    resolve(actionType: ActionType, name: string) {
      return actionType === 'model' && name.startsWith(`${this.#prefix}_`)
        ? model({ name }, async () => ({}))
        : undefined;
    }

    list() {
      return [modelActionMetadata({ name: `${this.#prefix}_listed` })];
    }
  }

  it('registers init, resolve and list hooks', async () => {
    const ai = genkit({ plugins: [genkitPlugin(new ClassPlugin())] });

    assert.ok(await ai.registry.lookupAction('/model/classy/class_eager'));
    assert.ok(await ai.registry.lookupAction('/model/classy/class_lazy'));
    assert.ok(
      (await ai.registry.listResolvableActions())['/model/classy/class_listed']
    );
  });
});

describe('plugin.model()', () => {
  it('resolves models without a Genkit instance', async () => {
    const echo = genkitPlugin({
      name: 'echo',
      resolve: (actionType, name) =>
        actionType === 'model'
          ? model({ name }, async (req) => ({
              message: {
                role: 'model',
                content: [
                  { text: `${name}: ${req.messages[0].content[0].text}` },
                ],
              },
            }))
          : undefined,
    });
    const act = await echo.model('loud');
    assert.strictEqual(act.__action.name, 'loud');
    assert.strictEqual(act.__action.actionType, 'model');
    const response = await act({
      messages: [{ role: 'user', content: [{ text: 'hi' }] }],
    });
    assert.strictEqual(response.message?.content[0].text, 'loud: hi');
  });

  it('throws NOT_FOUND when the plugin does not resolve the model', async () => {
    await assert.rejects(myPlugin.model('not-found'), {
      name: 'GenkitError',
      status: 'NOT_FOUND',
    });
    await assert.rejects(genkitPlugin({ name: 'noResolve' }).model('foo'), {
      name: 'GenkitError',
      status: 'NOT_FOUND',
    });
  });
});

describe('v1 plugins', () => {
  it('genkitPlugin rejects the v1 call shape', () => {
    // Simulates an un-migrated JS caller.
    const v1GenkitPlugin = genkitPlugin as unknown as (
      name: string,
      initFn: () => void
    ) => GenkitPlugin;
    assert.throws(
      () => v1GenkitPlugin('legacy', () => {}),
      (e: unknown) =>
        e instanceof GenkitError &&
        e.status === 'INVALID_ARGUMENT' &&
        e.message.includes('genkitPlugin({ name, init })')
    );
  });

  it('genkit() rejects function plugins', () => {
    const v1Plugin = (() => ({
      name: 'legacy',
      initializer: () => {},
    })) as unknown as GenkitPlugin;
    assert.throws(
      () => genkit({ plugins: [v1Plugin] }),
      (e: unknown) =>
        e instanceof GenkitError &&
        e.status === 'INVALID_ARGUMENT' &&
        e.message.includes('plugins[0]') &&
        e.message.includes('removed in Genkit 2.0')
    );
  });
});

describe('plugin tools', () => {
  it('are not registered again when passed to generate', async () => {
    const toolPlugin = genkitPlugin({
      name: 'toolPlugin',
      init: () => [
        tool({ name: 'eager', description: 'eager' }, async () => 'ok'),
        tool(
          { name: 'multipart', description: 'multipart', multipart: true },
          async () => ({ output: 'ok' })
        ),
      ],
      resolve: (actionType, name) =>
        actionType === 'tool.v2'
          ? tool({ name, description: name }, async () => 'ok')
          : undefined,
    });
    const ai = genkit({ model: 'echoModel', plugins: [toolPlugin] });
    defineEchoModel(ai);
    const tools = await Promise.all(
      [
        '/tool.v2/toolPlugin/eager',
        '/tool.v2/toolPlugin/multipart',
        '/tool.v2/toolPlugin/lazy',
      ].map((key) => ai.registry.lookupAction(key))
    );
    const errors = mock.method(logger, 'error');

    try {
      await ai.generate({ prompt: 'hi', tools });
      await ai.generate({ prompt: 'hi', tools });
    } finally {
      errors.mock.restore();
    }

    assert.deepStrictEqual(
      errors.mock.calls.map((c) => c.arguments),
      []
    );
    assert.ok(tools.every((t) => t.__registry === ai.registry));
  });
});
