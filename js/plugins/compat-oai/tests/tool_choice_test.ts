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

import type { GenerateRequest, MessageData } from 'genkit';
import { describe, expect, it } from 'vitest';
import { effectiveToolChoice } from '../src/tool-choice.js';

const USER: MessageData = { role: 'user', content: [{ text: 'weather?' }] };
const MODEL_CALL: MessageData = {
  role: 'model',
  content: [{ toolRequest: { name: 'getWeather', ref: 'call_1', input: {} } }],
};
const TOOL_RESPONSE: MessageData = {
  role: 'tool',
  content: [
    { toolResponse: { name: 'getWeather', ref: 'call_1', output: 'sunny' } },
  ],
};

function request(
  toolChoice: unknown,
  messages: MessageData[] = [USER]
): GenerateRequest {
  return { messages, toolChoice } as GenerateRequest;
}

describe('effectiveToolChoice', () => {
  it('returns undefined when toolChoice is unset', () => {
    expect(effectiveToolChoice(request(undefined), true)).toBeUndefined();
  });

  it.each(['auto', 'required', 'none'] as const)(
    'returns undefined for %s when the wire request has no tools',
    (toolChoice) => {
      expect(effectiveToolChoice(request(toolChoice), false)).toBeUndefined();
    }
  );

  it.each(['auto', 'required', 'none'] as const)(
    'returns %s as-is when the wire request has tools',
    (toolChoice) => {
      expect(effectiveToolChoice(request(toolChoice), true)).toBe(toolChoice);
    }
  );

  it('sends auto for required after a tool response', () => {
    expect(
      effectiveToolChoice(
        request('required', [USER, MODEL_CALL, TOOL_RESPONSE]),
        true
      )
    ).toBe('auto');
  });

  it('keeps required for a new user turn after a tool loop', () => {
    expect(
      effectiveToolChoice(
        request('required', [
          USER,
          MODEL_CALL,
          TOOL_RESPONSE,
          { role: 'model', content: [{ text: 'sunny' }] },
          USER,
        ]),
        true
      )
    ).toBe('required');
  });

  it('keeps auto after a tool response', () => {
    expect(
      effectiveToolChoice(
        request('auto', [USER, MODEL_CALL, TOOL_RESPONSE]),
        true
      )
    ).toBe('auto');
  });

  it('keeps none after a tool response', () => {
    expect(
      effectiveToolChoice(
        request('none', [USER, MODEL_CALL, TOOL_RESPONSE]),
        true
      )
    ).toBe('none');
  });

  it.each(['any', 'Required', ''])(
    'rejects toolChoice %j with INVALID_ARGUMENT',
    (toolChoice) => {
      expect(() => effectiveToolChoice(request(toolChoice), true)).toThrow(
        expect.objectContaining({ status: 'INVALID_ARGUMENT' })
      );
    }
  );
});
