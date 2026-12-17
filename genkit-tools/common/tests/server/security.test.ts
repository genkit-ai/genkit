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
  isCrossSiteBrowserRequest,
  isLoopbackHostHeader,
} from '../../src/server/security.js';

describe('isLoopbackHostHeader', () => {
  it.each([
    ['localhost', true],
    ['LOCALHOST:4000', true],
    ['127.0.0.1:4000', true],
    ['127.0.1.1:4033', true],
    ['[::1]', true],
    ['[::1]:4000', true],
    [undefined, false],
    ['', false],
    ['attacker.evil.com:4000', false],
    ['localhost.evil.com:4000', false],
    ['0.0.0.0:4000', false],
    ['[::1', false],
    ['localhost:abc', false],
    ['a:b:c', false],
  ])('returns %s for Host %j', (host, expected) => {
    expect(isLoopbackHostHeader(host)).toBe(expected);
  });
});

describe('isCrossSiteBrowserRequest', () => {
  it.each([
    [undefined, false],
    ['same-origin', false],
    ['none', false],
    ['cross-site', true],
    ['same-site', true],
    ['CROSS-SITE', true],
    [['same-origin', 'cross-site'], true],
  ])('returns %s for Sec-Fetch-Site %j', (header, expected) => {
    expect(isCrossSiteBrowserRequest(header)).toBe(expected);
  });

  it.each([
    {
      name: 'matching Origin and Host',
      origin: 'http://REMOTE-DEV:4000',
      host: 'remote-dev:4000',
      expected: false,
    },
    {
      name: 'matching http Origin with explicit :80 Host',
      origin: 'http://remote.dev',
      host: 'remote.dev:80',
      expected: false,
    },
    {
      name: 'matching https Origin with explicit :443 Host',
      origin: 'https://remote.dev',
      host: 'remote.dev:443',
      expected: false,
    },
    {
      name: 'foreign Origin',
      origin: 'https://evil.example.com',
      host: '192.168.1.5:4000',
      expected: true,
    },
    {
      name: 'sibling-port Origin',
      origin: 'http://192.168.1.5:9999',
      host: '192.168.1.5:4000',
      expected: true,
    },
    {
      name: 'null or empty Origin',
      origin: 'null',
      host: '192.168.1.5:4000',
      expected: true,
    },
    {
      name: 'empty-string Origin',
      origin: '',
      host: '192.168.1.5:4000',
      expected: true,
    },
    {
      name: 'Origin array with a foreign entry',
      origin: ['http://192.168.1.5:4000', 'https://evil.example.com'],
      host: '192.168.1.5:4000',
      expected: true,
    },
    {
      name: 'Origin present without Host',
      origin: 'http://192.168.1.5:4000',
      host: undefined,
      expected: true,
    },
  ])(
    'falls back to Origin when Sec-Fetch-Site is absent: $name',
    ({ origin, host, expected }) => {
      expect(isCrossSiteBrowserRequest(undefined, origin, host)).toBe(expected);
    }
  );
});
