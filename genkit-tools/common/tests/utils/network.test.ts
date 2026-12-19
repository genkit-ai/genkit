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
import { isLoopbackHost, isLoopbackUrl } from '../../src/utils/network.js';

describe('isLoopbackHost', () => {
  it.each([
    'localhost',
    'LOCALHOST',
    ' localhost ',
    '127.0.0.1',
    '127.1.2.3',
    '::1',
    '[::1]',
  ])('treats %j as loopback', (host) => {
    expect(isLoopbackHost(host)).toBe(true);
  });

  it.each([
    '',
    '0.0.0.0',
    '::',
    '192.168.1.5',
    'example.com',
    'localhost.evil.com',
    '127.0.0.1.example.com',
  ])('does not treat %j as loopback', (host) => {
    expect(isLoopbackHost(host)).toBe(false);
  });
});

describe('isLoopbackUrl', () => {
  it.each([
    'http://localhost:3100',
    'http://127.0.0.1:3100',
    'http://127.1.2.3:3100',
    'http://[::1]:3100',
    'ws://127.0.0.1:3200',
  ])('treats %s as loopback', (url) => {
    expect(isLoopbackUrl(url)).toBe(true);
  });

  it.each([
    'http://0.0.0.0:3100',
    'http://192.168.1.5:3100',
    'http://example.com:3100',
    'http://127.0.0.1.example.com:3100',
    'not a url',
  ])('does not treat %s as loopback', (url) => {
    expect(isLoopbackUrl(url)).toBe(false);
  });
});
