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

import { describe, expect, it } from 'vitest';
import { SUPPORTED_GPT_MODELS } from '../src/openai/gpt.js';
import { SUPPORTED_RESPONSES_MODELS } from '../src/openai/responses.js';
import {
  RESPONSES_ONLY_MODELS,
  SERVED_RESPONSES_ONLY_MODELS,
} from '../src/openai/transport-data.js';
import {
  defaultTransport,
  isNonStreamingResponsesModel,
  isOpenAIHost,
  isResponsesOnlyModelName,
  parseTransport,
  resolveTransport,
  type OpenAITransport,
} from '../src/openai/transport.js';

const OPENAI = 'https://api.openai.com/v1';
const PROXY = 'https://gateway.example.com/v1';

describe('curated transport data', () => {
  it('registers exactly the served ids', () => {
    expect(Object.keys(SUPPORTED_RESPONSES_MODELS)).toEqual([
      ...SERVED_RESPONSES_ONLY_MODELS,
    ]);
  });

  it('keeps Responses-only ids out of the chat catalog', () => {
    for (const id of RESPONSES_ONLY_MODELS) {
      expect(Object.keys(SUPPORTED_GPT_MODELS)).not.toContain(id);
    }
  });
});

describe('isResponsesOnlyModelName', () => {
  it.each(['o3-pro', 'o3-pro-2025-06-10', 'gpt-5-pro-preview', 'o1-pro'])(
    'matches %s',
    (name) => {
      expect(isResponsesOnlyModelName(name)).toBe(true);
    }
  );

  it.each(['gpt-5', 'gpt-5-mini', 'o3', 'gpt-5.4', 'gpt-5-proton', 'xo3-pro'])(
    'does not match %s',
    (name) => {
      expect(isResponsesOnlyModelName(name)).toBe(false);
    }
  );
});

describe('parseTransport', () => {
  it.each(['chat_completions', 'responses'] as const)('accepts %s', (v) => {
    expect(parseTransport(v, 'config')).toBe(v);
  });

  it.each([undefined, null])('treats %s as unset', (v) => {
    expect(parseTransport(v, 'config')).toBeUndefined();
  });

  it.each(['Responses', 'auto', 'chat', '', 1])('rejects %p', (v) => {
    expect(() => parseTransport(v, 'plugin option')).toThrow(
      expect.objectContaining({
        status: 'INVALID_ARGUMENT',
        message: expect.stringContaining('(plugin option)'),
      })
    );
  });
});

describe('isOpenAIHost', () => {
  it.each([
    [OPENAI, true],
    ['https://api.openai.com', true],
    ['https://eu.api.openai.com/v1', true],
    ['https://us.api.openai.com/v1', true],
    ['https://jp.api.openai.com/v1', true],
    ['https://gb.api.openai.com/v1', true],
    ['https://other.api.openai.com/v1', true],
    ['https://api.openai.com.example.com/v1', false],
    ['https://evilapi.openai.com/v1', false],
    ['http://jp.api.openai.com/v1', false],
    ['https://jp.api.openai.com:8443/v1', false],
    ['https://api.openai.com:443/v1', true],
    ['http://api.openai.com/v1', false],
    ['https://api.openai.com:8443/v1', false],
    [PROXY, false],
    ['http://localhost:8080/v1', false],
    ['not a url', false],
  ])('%s -> %s', (url, expected) => {
    expect(isOpenAIHost(url)).toBe(expected);
  });
});

describe('defaultTransport', () => {
  it.each([
    ['o3-pro', OPENAI, 'responses'],
    ['o3-pro', 'https://eu.api.openai.com/v1', 'responses'],
    ['o3-pro-2025-06-10', OPENAI, 'responses'],
    ['gpt-5.1-codex-mini', OPENAI, 'responses'],
    ['ft:gpt-5-pro:org::id', OPENAI, 'responses'],
    ['gpt-5', OPENAI, 'chat_completions'],
    ['o3', OPENAI, 'chat_completions'],
    ['o3-pro', PROXY, 'chat_completions'],
  ])('%s on %s -> %s', (model, url, expected) => {
    expect(defaultTransport(model, url)).toBe(expected);
  });
});

describe('resolveTransport', () => {
  it.each<
    [
      string | null | undefined,
      OpenAITransport | undefined,
      string,
      string,
      OpenAITransport,
    ]
  >([
    [undefined, undefined, 'o3-pro', OPENAI, 'responses'],
    ['chat_completions', undefined, 'o3-pro', OPENAI, 'chat_completions'],
    ['responses', undefined, 'o3-pro', PROXY, 'responses'],
    [undefined, undefined, 'o3-pro', PROXY, 'chat_completions'],
    ['responses', undefined, 'gpt-5', OPENAI, 'responses'],
    [null, undefined, 'gpt-5', OPENAI, 'chat_completions'],
    [undefined, 'responses', 'gpt-5', OPENAI, 'responses'],
    [undefined, 'responses', 'gpt-5', PROXY, 'responses'],
    [undefined, 'chat_completions', 'o3-pro', OPENAI, 'chat_completions'],
    ['chat_completions', 'responses', 'gpt-5', OPENAI, 'chat_completions'],
    ['responses', 'chat_completions', 'gpt-5', OPENAI, 'responses'],
  ])(
    'config %p, plugin option %p, on %s at %s -> %s',
    (transport, pluginTransport, modelName, baseURL, expected) => {
      expect(
        resolveTransport({
          config: { transport },
          pluginTransport,
          modelName,
          baseURL,
        })
      ).toBe(expected);
    }
  );

  it('rejects an unknown config value', () => {
    expect(() =>
      resolveTransport({
        config: { transport: 'Responses' },
        pluginTransport: undefined,
        modelName: 'o3-pro',
        baseURL: OPENAI,
      })
    ).toThrow(expect.objectContaining({ status: 'INVALID_ARGUMENT' }));
  });
});

describe('isNonStreamingResponsesModel', () => {
  it.each([
    ['o3-pro', true],
    ['o3-pro-2025-06-10', true],
    ['o1-pro', true],
    ['gpt-5-pro', false],
    ['o3', false],
  ])('%s -> %s', (name, expected) => {
    expect(isNonStreamingResponsesModel(name)).toBe(expected);
  });
});
