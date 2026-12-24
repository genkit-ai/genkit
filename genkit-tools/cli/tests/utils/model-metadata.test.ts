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
import {
  extractModelMetadata,
  formatModelCapabilities,
} from '../../src/utils/model-metadata.js';
import { makeAction, makeModelAction } from '../fixtures/actions.js';

describe('model-metadata', () => {
  it('extracts label, stage, versions, supports, and configSchema from action.metadata.model', () => {
    const action = makeModelAction('googleai/gemini-4-hydrogen', {
      label: 'Google AI - Gemini 4 Hydrogen',
      stage: 'stable',
      versions: ['gemini-4-hydrogen-001'],
      supports: { multiturn: true, tools: true, media: true },
      customOptions: {
        type: 'object',
        properties: { temperature: { type: 'number' } },
      },
    });

    expect(extractModelMetadata(action)).toEqual({
      label: 'Google AI - Gemini 4 Hydrogen',
      stage: 'stable',
      versions: ['gemini-4-hydrogen-001'],
      supports: { multiturn: true, tools: true, media: true },
      configSchema: {
        type: 'object',
        properties: { temperature: { type: 'number' } },
      },
    });
  });

  it('falls back to metadata.model.configSchema when customOptions is absent', () => {
    const action = makeModelAction('googleai/gemini-4-hydrogen', {
      configSchema: {
        type: 'object',
        properties: { topK: { type: 'number' } },
      },
    });

    expect(extractModelMetadata(action)).toEqual({
      configSchema: {
        type: 'object',
        properties: { topK: { type: 'number' } },
      },
    });
  });

  it('returns an empty object when model metadata is absent', () => {
    expect(extractModelMetadata(makeAction())).toEqual({});
  });

  it('omits empty supports/customOptions and filters non-string versions', () => {
    const action = makeModelAction('googleai/gemini-4-hydrogen', {
      supports: {},
      customOptions: {},
      versions: ['v1', 42, null, 'v2'],
    });

    expect(extractModelMetadata(action)).toEqual({
      versions: ['v1', 'v2'],
    });
  });

  it('formats boolean, array, and string capabilities while skipping falsy/none values', () => {
    expect(
      formatModelCapabilities({
        multiturn: true,
        tools: true,
        media: false,
        constrained: 'all',
        disabledFeature: 'none',
        output: ['text', 'json'],
        emptyList: [],
      })
    ).toBe('multiturn,tools,constrained=all,output=text,output=json');
  });

  it('returns an empty string when capabilities are undefined', () => {
    expect(formatModelCapabilities(undefined)).toBe('');
  });
});
