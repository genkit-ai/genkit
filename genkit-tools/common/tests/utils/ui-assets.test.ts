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

vi.mock('axios', () => ({
  default: vi.fn(),
}));

const mockedAxios = vi.mocked(axios);

function createZipBuffer(files: Record<string, string>): Buffer {
  const zip = new AdmZip();
  for (const [entryPath, content] of Object.entries(files)) {
    zip.addFile(entryPath, Buffer.from(content, 'utf8'));
  }
  return zip.toBuffer();
}

describe('downloadAndExtractUiAssets', () => {
  const fileUrl = 'https://example.invalid/1.0.0.zip';
  const zipFileName = '1.0.0.zip';
  let extractPath: string;

  beforeEach(() => {
    extractPath = fs.mkdtempSync(path.join(os.tmpdir(), 'genkit-ui-assets-'));
    mockedAxios.mockReset();
  });

  afterEach(() => {
    vi.restoreAllMocks();
    fs.rmSync(extractPath, { recursive: true, force: true });
  });

  it('downloads and extracts assets on first run', async () => {
    mockedAxios.mockResolvedValue({
      data: createZipBuffer({ 'ui/browser/index.html': '<h1>Dev UI</h1>' }),
    });

    await downloadAndExtractUiAssets({ fileUrl, extractPath, zipFileName });

    expect(mockedAxios).toHaveBeenCalledWith({
      url: fileUrl,
      method: 'GET',
      responseType: 'arraybuffer',
    });
    expect(
      fs.readFileSync(path.join(extractPath, 'ui/browser/index.html'), 'utf8')
    ).toBe('<h1>Dev UI</h1>');
  });

  it('skips downloading and re-extracting when assets were already extracted', async () => {
    mockedAxios.mockResolvedValue({
      data: createZipBuffer({ 'ui/browser/index.html': '<h1>Dev UI</h1>' }),
    });

    await downloadAndExtractUiAssets({ fileUrl, extractPath, zipFileName });
    mockedAxios.mockClear();

    const indexPath = path.join(extractPath, 'ui/browser/index.html');
    fs.writeFileSync(indexPath, '<h1>Existing</h1>');

    await downloadAndExtractUiAssets({ fileUrl, extractPath, zipFileName });

    expect(mockedAxios).not.toHaveBeenCalled();
    expect(fs.readFileSync(indexPath, 'utf8')).toBe('<h1>Existing</h1>');
  });

  it('skips downloading and re-extracting when marker and expectedPath exist', async () => {
    const expectedPath = path.join(extractPath, 'ui/browser/index.html');
    mockedAxios.mockResolvedValue({
      data: createZipBuffer({ 'ui/browser/index.html': '<h1>Dev UI</h1>' }),
    });

    await downloadAndExtractUiAssets({
      fileUrl,
      extractPath,
      zipFileName,
      expectedPath,
    });
    mockedAxios.mockClear();
    fs.writeFileSync(expectedPath, '<h1>Existing</h1>');

    await downloadAndExtractUiAssets({
      fileUrl,
      extractPath,
      zipFileName,
      expectedPath,
    });

    expect(mockedAxios).not.toHaveBeenCalled();
    expect(fs.readFileSync(expectedPath, 'utf8')).toBe('<h1>Existing</h1>');
  });

  it('re-extracts when a marker exists without extracted content', async () => {
    fs.writeFileSync(path.join(extractPath, '.extracted'), zipFileName);
    fs.writeFileSync(
      path.join(extractPath, zipFileName),
      createZipBuffer({ 'ui/browser/index.html': '<h1>Restored</h1>' })
    );

    await downloadAndExtractUiAssets({ fileUrl, extractPath, zipFileName });

    expect(mockedAxios).not.toHaveBeenCalled();
    expect(
      fs.readFileSync(path.join(extractPath, 'ui/browser/index.html'), 'utf8')
    ).toBe('<h1>Restored</h1>');
  });

  it('re-downloads and extracts when expectedPath is missing despite a marker', async () => {
    fs.writeFileSync(path.join(extractPath, '.extracted'), zipFileName);
    fs.writeFileSync(path.join(extractPath, '.DS_Store'), '');
    mockedAxios.mockResolvedValue({
      data: createZipBuffer({ 'ui/browser/index.html': '<h1>Restored</h1>' }),
    });

    await downloadAndExtractUiAssets({
      fileUrl,
      extractPath,
      zipFileName,
      expectedPath: 'ui/browser/index.html',
    });

    expect(mockedAxios).toHaveBeenCalledTimes(1);
    expect(
      fs.readFileSync(path.join(extractPath, 'ui/browser/index.html'), 'utf8')
    ).toBe('<h1>Restored</h1>');
  });

  it('re-downloads and extracts when extractPath is reused with a different zipFileName', async () => {
    mockedAxios.mockResolvedValueOnce({
      data: createZipBuffer({ 'ui/browser/index.html': '<h1>v1</h1>' }),
    });
    await downloadAndExtractUiAssets({ fileUrl, extractPath, zipFileName });
    mockedAxios.mockClear();

    const nextFileUrl = 'https://example.invalid/2.0.0.zip';
    const nextZipFileName = '2.0.0.zip';
    mockedAxios.mockResolvedValueOnce({
      data: createZipBuffer({ 'ui/browser/index.html': '<h1>v2</h1>' }),
    });

    await downloadAndExtractUiAssets({
      fileUrl: nextFileUrl,
      extractPath,
      zipFileName: nextZipFileName,
    });

    expect(mockedAxios).toHaveBeenCalledWith({
      url: nextFileUrl,
      method: 'GET',
      responseType: 'arraybuffer',
    });
    expect(
      fs.readFileSync(path.join(extractPath, 'ui/browser/index.html'), 'utf8')
    ).toBe('<h1>v2</h1>');
    expect(fs.readFileSync(path.join(extractPath, '.extracted'), 'utf8')).toBe(
      nextZipFileName
    );
  });

  it('extracts a pre-existing zip without re-downloading when no marker exists', async () => {
    fs.writeFileSync(
      path.join(extractPath, zipFileName),
      createZipBuffer({ 'ui/browser/index.html': '<h1>Cached</h1>' })
    );

    await downloadAndExtractUiAssets({ fileUrl, extractPath, zipFileName });

    const indexPath = path.join(extractPath, 'ui/browser/index.html');
    expect(mockedAxios).not.toHaveBeenCalled();
    expect(fs.readFileSync(indexPath, 'utf8')).toBe('<h1>Cached</h1>');

    // A subsequent call should recognize the marker written above and skip re-extracting.
    fs.writeFileSync(indexPath, '<h1>Unchanged</h1>');
    await downloadAndExtractUiAssets({ fileUrl, extractPath, zipFileName });
    expect(fs.readFileSync(indexPath, 'utf8')).toBe('<h1>Unchanged</h1>');
  });

  it('clears a stale marker before extraction so a partial failure retries', async () => {
    const markerPath = path.join(extractPath, '.extracted');
    const expectedPath = 'ui/browser/index.html';
    const blockingFile = path.join(extractPath, 'ui/browser/static');
    fs.writeFileSync(markerPath, zipFileName);
    fs.mkdirSync(path.dirname(blockingFile), { recursive: true });
    fs.writeFileSync(blockingFile, 'obstacle');
    fs.writeFileSync(
      path.join(extractPath, zipFileName),
      createZipBuffer({
        [expectedPath]: '<h1>Partial</h1>',
        'ui/browser/static/app.js': 'console.log("app");',
      })
    );
    const errorSpy = vi.spyOn(logger, 'error').mockImplementation(() => {});

    await downloadAndExtractUiAssets({
      fileUrl,
      extractPath,
      zipFileName,
      expectedPath,
    });

    expect(errorSpy).toHaveBeenCalledTimes(1);
    expect(fs.existsSync(path.join(extractPath, expectedPath))).toBe(true);
    expect(fs.existsSync(markerPath)).toBe(false);

    fs.rmSync(blockingFile, { force: true });
    mockedAxios.mockResolvedValue({
      data: createZipBuffer({
        [expectedPath]: '<h1>Complete</h1>',
        'ui/browser/static/app.js': 'console.log("app");',
      }),
    });

    await downloadAndExtractUiAssets({
      fileUrl,
      extractPath,
      zipFileName,
      expectedPath,
    });

    expect(fs.readFileSync(path.join(extractPath, expectedPath), 'utf8')).toBe(
      '<h1>Complete</h1>'
    );
    expect(fs.readFileSync(markerPath, 'utf8')).toBe(zipFileName);
  });

  it('removes a corrupt cached zip so the next startup recovers cleanly', async () => {
    const zipPath = path.join(extractPath, zipFileName);
    fs.writeFileSync(zipPath, Buffer.from('not a valid zip'));
    const errorSpy = vi.spyOn(logger, 'error').mockImplementation(() => {});

    await downloadAndExtractUiAssets({ fileUrl, extractPath, zipFileName });

    expect(errorSpy).toHaveBeenCalledTimes(1);
    expect(fs.existsSync(zipPath)).toBe(false);

    mockedAxios.mockResolvedValue({
      data: createZipBuffer({ 'ui/browser/index.html': '<h1>Recovered</h1>' }),
    });

    await downloadAndExtractUiAssets({ fileUrl, extractPath, zipFileName });

    expect(mockedAxios).toHaveBeenCalledTimes(1);
    expect(
      fs.readFileSync(path.join(extractPath, 'ui/browser/index.html'), 'utf8')
    ).toBe('<h1>Recovered</h1>');
  });

  it('removes a corrupt downloaded zip when the server returns invalid data', async () => {
    const zipPath = path.join(extractPath, zipFileName);
    mockedAxios.mockResolvedValue({
      data: Buffer.from('<html>proxy error</html>'),
    });
    const errorSpy = vi.spyOn(logger, 'error').mockImplementation(() => {});

    await downloadAndExtractUiAssets({ fileUrl, extractPath, zipFileName });

    expect(errorSpy).toHaveBeenCalledTimes(1);
    expect(fs.existsSync(zipPath)).toBe(false);
  });

  it('logs an error and leaves no cached zip when downloading fails', async () => {
    mockedAxios.mockRejectedValue(new Error('network error'));
    const errorSpy = vi.spyOn(logger, 'error').mockImplementation(() => {});

    await downloadAndExtractUiAssets({ fileUrl, extractPath, zipFileName });

    expect(errorSpy).toHaveBeenCalledTimes(1);
    expect(fs.existsSync(path.join(extractPath, zipFileName))).toBe(false);
  });
});
