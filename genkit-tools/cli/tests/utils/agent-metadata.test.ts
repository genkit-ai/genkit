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
import { extractAgentMetadata } from '../../src/utils/agent-metadata.js';
import { makeAction } from '../fixtures/actions.js';

describe('agent-metadata', () => {
  it('extracts stateManagement, abortable, and stateSchema from action.metadata.agent', () => {
    const action = makeAction({
      key: '/agent/supportAgent',
      name: 'supportAgent',
      metadata: {
        agent: {
          stateManagement: 'server',
          abortable: true,
          stateSchema: {
            type: 'object',
            properties: { customerId: { type: 'string' } },
          },
        },
      },
    });

    expect(extractAgentMetadata(action)).toEqual({
      stateManagement: 'server',
      abortable: true,
      stateSchema: {
        type: 'object',
        properties: { customerId: { type: 'string' } },
      },
    });
  });

  it('returns an empty object when agent metadata is absent', () => {
    expect(extractAgentMetadata(makeAction())).toEqual({});
  });

  it('omits invalid field values and empty stateSchema while preserving client/false values', () => {
    expect(
      extractAgentMetadata(
        makeAction({
          metadata: {
            agent: {
              stateManagement: 'invalid',
              abortable: 'yes',
              stateSchema: {},
            },
          },
        })
      )
    ).toEqual({});

    expect(
      extractAgentMetadata(
        makeAction({
          metadata: {
            agent: { stateManagement: 'client', abortable: false },
          },
        })
      )
    ).toEqual({ stateManagement: 'client', abortable: false });
  });
});
