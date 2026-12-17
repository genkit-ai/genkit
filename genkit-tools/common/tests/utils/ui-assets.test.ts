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

import AdmZip from 'adm-zip';
import axios from 'axios';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { logger } from '../../src/utils/logger.js';
import { downloadAndExtractUiAssets } from '../../src/utils/ui-assets.js';

vi.mock('axios', () => ({ default: vi.fn() }));
const mockedAxios = vi.mocked(axios);

const INDEX_REL_PATH = 'ui/browser/index.html';

function createZipBuffer(html: string): Buffer {
  const zip = new AdmZip();
  zip.addFile(INDEX_REL_PATH, Buffer.from(html, 'utf8'));
  return zip.toBuffer();
}

describe('downloadAndExtractUiAssets', () => {
  const fileUrl = 'https://example.invalid/1.0.0.zip';
  const zipFileName = '1.0.0.zip';
  let extractPath: string;

  const indexPath = () => path.join(extractPath, INDEX_REL_PATH);
  const markerPath = () => path.join(extractPath, '.extracted');
  const zipPath = () => path.join(extractPath, zipFileName);
  const readIndex = () => fs.readFileSync(indexPath(), 'utf8');
  const writeIndex = (html: string) => {
    fs.mkdirSync(path.dirname(indexPath()), { recursive: true });
    fs.writeFileSync(indexPath(), html);
  };
  const mockZipResponse = (html: string) =>
    mockedAxios.mockResolvedValue({ data: createZipBuffer(html) });
  const run = (opts: { zipFileName?: string; expectedPath?: string } = {}) =>
    downloadAndExtractUiAssets({ fileUrl, extractPath, zipFileName, ...opts });

  beforeEach(() => {
    extractPath = fs.mkdtempSync(path.join(os.tmpdir(), 'genkit-ui-assets-'));
    mockedAxios.mockReset();
  });

  afterEach(() => {
    vi.restoreAllMocks();
    fs.rmSync(extractPath, { recursive: true, force: true });
  });

  it('downloads and extracts assets on first run', async () => {
    mockZipResponse('<h1>Dev UI</h1>');

    await run();

    expect(mockedAxios).toHaveBeenCalledWith({
      url: fileUrl,
      method: 'GET',
      responseType: 'arraybuffer',
    });
    expect(readIndex()).toBe('<h1>Dev UI</h1>');
    expect(fs.readFileSync(markerPath(), 'utf8')).toBe(zipFileName);
  });

  it.each([
    { name: 'default directory check', expectedPath: undefined },
    { name: 'expectedPath exists', expectedPath: INDEX_REL_PATH },
  ])(
    'skips downloading and re-extracting when cached ($name)',
    async ({ expectedPath }) => {
      fs.writeFileSync(markerPath(), zipFileName);
      writeIndex('<h1>Existing</h1>');

      await run({ expectedPath });

      expect(mockedAxios).not.toHaveBeenCalled();
      expect(readIndex()).toBe('<h1>Existing</h1>');
    }
  );

  it('re-extracts when a marker exists without extracted content', async () => {
    fs.writeFileSync(markerPath(), zipFileName);
    fs.writeFileSync(zipPath(), createZipBuffer('<h1>Restored</h1>'));

    await run();

    expect(mockedAxios).not.toHaveBeenCalled();
    expect(readIndex()).toBe('<h1>Restored</h1>');
  });

  it('re-downloads and extracts when expectedPath is missing despite a marker', async () => {
    fs.writeFileSync(markerPath(), zipFileName);
    fs.writeFileSync(path.join(extractPath, '.DS_Store'), '');
    mockZipResponse('<h1>Restored</h1>');

    await run({ expectedPath: INDEX_REL_PATH });

    expect(mockedAxios).toHaveBeenCalledTimes(1);
    expect(readIndex()).toBe('<h1>Restored</h1>');
  });

  it('re-downloads and extracts when extractPath is reused with a different zipFileName', async () => {
    fs.writeFileSync(markerPath(), zipFileName);
    writeIndex('<h1>v1</h1>');
    mockZipResponse('<h1>v2</h1>');

    await run({ zipFileName: '2.0.0.zip' });

    expect(mockedAxios).toHaveBeenCalledTimes(1);
    expect(readIndex()).toBe('<h1>v2</h1>');
    expect(fs.readFileSync(markerPath(), 'utf8')).toBe('2.0.0.zip');
  });

  it('extracts a pre-existing zip without re-downloading when no marker exists', async () => {
    fs.writeFileSync(zipPath(), createZipBuffer('<h1>Cached</h1>'));

    await run();

    expect(mockedAxios).not.toHaveBeenCalled();
    expect(readIndex()).toBe('<h1>Cached</h1>');
    expect(fs.readFileSync(markerPath(), 'utf8')).toBe(zipFileName);
  });

  it('removes a corrupt cached zip and clears any stale marker on extraction failure', async () => {
    fs.writeFileSync(markerPath(), zipFileName);
    fs.writeFileSync(zipPath(), Buffer.from('not a valid zip'));
    const errorSpy = vi.spyOn(logger, 'error').mockImplementation(() => {});

    await run();

    expect(errorSpy).toHaveBeenCalledTimes(1);
    expect(fs.existsSync(zipPath())).toBe(false);
    expect(fs.existsSync(markerPath())).toBe(false);
  });

  it('logs an error and leaves no cached zip when downloading fails', async () => {
    mockedAxios.mockRejectedValue(new Error('network error'));
    const errorSpy = vi.spyOn(logger, 'error').mockImplementation(() => {});

    await run();

    expect(errorSpy).toHaveBeenCalledTimes(1);
    expect(fs.existsSync(zipPath())).toBe(false);
  });
});
