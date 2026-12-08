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
import { AtifMediaCollector } from '../../../src/utils/trajectory/atif-media.js';
import {
  MOCK_MP3_BYTES,
  MOCK_MP3_DATA_URL,
  MOCK_MP3_SHA256,
  MOCK_PNG_BYTES,
  MOCK_PNG_DATA_URL,
  MOCK_PNG_SHA256,
} from '../../fixtures/trajectory.js';

describe('AtifMediaCollector', () => {
  it('externalizes inline data URLs into SHA-256 paths and normalizes MIME aliases', () => {
    const collector = new AtifMediaCollector();

    const imgPart = collector.convertMediaPart(
      { media: { url: MOCK_PNG_DATA_URL, contentType: 'image/png' } },
      true
    );
    const audioPart = collector.convertMediaPart(
      { media: { url: MOCK_MP3_DATA_URL, contentType: 'audio/mp3' } },
      true
    );

    expect({
      imgPart,
      audioPart,
      files: collector.getFiles(),
    }).toEqual({
      imgPart: {
        type: 'image',
        source: {
          media_type: 'image/png',
          path: `images/${MOCK_PNG_SHA256}.png`,
        },
      },
      audioPart: {
        type: 'audio',
        source: {
          media_type: 'audio/mpeg',
          path: `audio/${MOCK_MP3_SHA256}.mp3`,
        },
      },
      files: [
        {
          path: `images/${MOCK_PNG_SHA256}.png`,
          mediaType: 'image/png',
          data: new Uint8Array(MOCK_PNG_BYTES),
        },
        {
          path: `audio/${MOCK_MP3_SHA256}.mp3`,
          mediaType: 'audio/mpeg',
          data: new Uint8Array(MOCK_MP3_BYTES),
        },
      ],
    });
  });

  it('deduplicates identical inline media bytes across repeated conversions', () => {
    const collector = new AtifMediaCollector();

    const first = collector.convertMediaPart(
      { media: { url: MOCK_PNG_DATA_URL, contentType: 'image/png' } },
      true
    );
    const second = collector.convertMediaPart(
      { media: { url: MOCK_PNG_DATA_URL } },
      true
    );

    expect({ first, second, files: collector.getFiles() }).toEqual({
      first: {
        type: 'image',
        source: {
          media_type: 'image/png',
          path: `images/${MOCK_PNG_SHA256}.png`,
        },
      },
      second: {
        type: 'image',
        source: {
          media_type: 'image/png',
          path: `images/${MOCK_PNG_SHA256}.png`,
        },
      },
      files: [
        {
          path: `images/${MOCK_PNG_SHA256}.png`,
          mediaType: 'image/png',
          data: new Uint8Array(MOCK_PNG_BYTES),
        },
      ],
    });
  });

  it('decodes unpadded base64 data URLs', () => {
    const collector = new AtifMediaCollector();
    const unpadded = MOCK_PNG_DATA_URL.replace(/=+$/, '');

    const part = collector.convertMediaPart({ media: { url: unpadded } }, true);

    expect({ part, files: collector.getFiles() }).toEqual({
      part: {
        type: 'image',
        source: {
          media_type: 'image/png',
          path: `images/${MOCK_PNG_SHA256}.png`,
        },
      },
      files: [
        {
          path: `images/${MOCK_PNG_SHA256}.png`,
          mediaType: 'image/png',
          data: new Uint8Array(MOCK_PNG_BYTES),
        },
      ],
    });
  });

  it('keeps data URLs inline when externalizeMedia is false', () => {
    const collector = new AtifMediaCollector();

    const part = collector.convertMediaPart(
      { media: { url: MOCK_PNG_DATA_URL, contentType: 'image/png' } },
      false
    );

    expect({ part, files: collector.getFiles() }).toEqual({
      part: {
        type: 'image',
        source: { media_type: 'image/png', path: MOCK_PNG_DATA_URL },
      },
      files: [],
    });
  });

  it('infers canonical MIME types from remote URL filename extensions', () => {
    const collector = new AtifMediaCollector();

    const part = collector.convertMediaPart(
      { media: { url: 'https://example.com/photo.jpg?sig=123' } },
      true
    );

    expect({ part, files: collector.getFiles() }).toEqual({
      part: {
        type: 'image',
        source: {
          media_type: 'image/jpeg',
          path: 'https://example.com/photo.jpg?sig=123',
        },
      },
      files: [],
    });
  });

  it.each([
    {
      name: 'uppercase DATA: scheme with explicit contentType',
      media: {
        url: MOCK_PNG_DATA_URL.replace(/^data:/, 'DATA:'),
        contentType: 'image/png',
      },
    },
    {
      name: 'mixed-case Data: scheme without contentType',
      media: { url: MOCK_PNG_DATA_URL.replace(/^data:/, 'Data:') },
    },
  ])('externalizes $name', ({ media }) => {
    const collector = new AtifMediaCollector();

    const part = collector.convertMediaPart({ media }, true);

    expect({ part, files: collector.getFiles() }).toEqual({
      part: {
        type: 'image',
        source: {
          media_type: 'image/png',
          path: `images/${MOCK_PNG_SHA256}.png`,
        },
      },
      files: [
        {
          path: `images/${MOCK_PNG_SHA256}.png`,
          mediaType: 'image/png',
          data: new Uint8Array(MOCK_PNG_BYTES),
        },
      ],
    });
  });

  it('trims surrounding whitespace from data and remote media URLs', () => {
    const collector = new AtifMediaCollector();

    const dataPart = collector.convertMediaPart(
      { media: { url: `  ${MOCK_PNG_DATA_URL}  `, contentType: 'image/png' } },
      true
    );
    const remotePart = collector.convertMediaPart(
      { media: { url: '  https://example.com/photo.jpg?sig=123  ' } },
      true
    );

    expect({ dataPart, remotePart, files: collector.getFiles() }).toEqual({
      dataPart: {
        type: 'image',
        source: {
          media_type: 'image/png',
          path: `images/${MOCK_PNG_SHA256}.png`,
        },
      },
      remotePart: {
        type: 'image',
        source: {
          media_type: 'image/jpeg',
          path: 'https://example.com/photo.jpg?sig=123',
        },
      },
      files: [
        {
          path: `images/${MOCK_PNG_SHA256}.png`,
          mediaType: 'image/png',
          data: new Uint8Array(MOCK_PNG_BYTES),
        },
      ],
    });
  });

  it('falls back to URL MIME inference when contentType is whitespace-only', () => {
    const collector = new AtifMediaCollector();

    const dataPart = collector.convertMediaPart(
      { media: { url: MOCK_PNG_DATA_URL, contentType: '   ' } },
      true
    );
    const remotePart = collector.convertMediaPart(
      {
        media: {
          url: 'https://example.com/photo.jpg',
          contentType: '   ',
        },
      },
      true
    );

    expect({ dataPart, remotePart, files: collector.getFiles() }).toEqual({
      dataPart: {
        type: 'image',
        source: {
          media_type: 'image/png',
          path: `images/${MOCK_PNG_SHA256}.png`,
        },
      },
      remotePart: {
        type: 'image',
        source: {
          media_type: 'image/jpeg',
          path: 'https://example.com/photo.jpg',
        },
      },
      files: [
        {
          path: `images/${MOCK_PNG_SHA256}.png`,
          mediaType: 'image/png',
          data: new Uint8Array(MOCK_PNG_BYTES),
        },
      ],
    });
  });

  it.each([
    {
      name: 'unsupported video MIME type',
      media: { url: 'https://example.com/clip.mp4', contentType: 'video/mp4' },
    },
    {
      name: 'malformed base64 payload',
      media: { url: 'data:image/png;base64,!!!not-base64!!!' },
    },
    {
      name: 'malformed padded base64 length',
      media: { url: 'data:image/png;base64,AA=' },
    },
    {
      name: 'dot in domain name without filename extension',
      media: { url: 'https://v1.example.com/image' },
    },
    {
      name: 'dot in parent directory without filename extension',
      media: { url: 'https://example.com/v1.png/avatar' },
    },
    {
      name: 'prototype key as URL extension',
      media: { url: 'https://example.com/file.constructor' },
    },
    {
      name: 'prototype key as contentType',
      media: { url: 'https://example.com/x', contentType: 'constructor' },
    },
    {
      name: 'whitespace-only URL with valid contentType',
      media: { url: '   ', contentType: 'image/png' },
    },
    {
      name: 'non-base64 data URL payload',
      media: { url: 'data:image/png,%89PNG' },
    },
  ])('returns undefined for $name', ({ media }) => {
    const collector = new AtifMediaCollector();

    expect({
      part: collector.convertMediaPart({ media }, true),
      files: collector.getFiles(),
    }).toEqual({ part: undefined, files: [] });
  });
});
