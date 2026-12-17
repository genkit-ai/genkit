/**
 * Copyright 2024 Google LLC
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
import {
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'fs';
import path from 'path';
import { logger } from './logger.js';

const EXTRACTION_MARKER = '.extracted';

interface DownloadAndExtractOptions {
  fileUrl: string;
  extractPath: string;
  zipFileName: string;
  expectedPath?: string;
}

function isAlreadyExtracted(
  extractPath: string,
  zipFileName: string,
  expectedPath?: string
): boolean {
  const markerPath = path.join(extractPath, EXTRACTION_MARKER);
  try {
    if (readFileSync(markerPath, 'utf8').trim() !== zipFileName) {
      return false;
    }
  } catch {
    return false;
  }

  if (expectedPath) {
    return existsSync(path.resolve(extractPath, expectedPath));
  }

  try {
    return readdirSync(extractPath).some(
      (entry) => entry !== EXTRACTION_MARKER && entry !== zipFileName
    );
  } catch {
    return false;
  }
}

// Helper function for downloading UI zip file and extracting it to local fs.
export async function downloadAndExtractUiAssets({
  fileUrl,
  extractPath,
  zipFileName,
  expectedPath,
}: DownloadAndExtractOptions) {
  try {
    if (isAlreadyExtracted(extractPath, zipFileName, expectedPath)) {
      return;
    }

    const markerPath = path.join(extractPath, EXTRACTION_MARKER);

    const downloadedFilePath = path.join(extractPath, zipFileName);
    if (!existsSync(downloadedFilePath)) {
      const response = await axios({
        url: fileUrl,
        method: 'GET',
        responseType: 'arraybuffer',
      });

      // Save the downloaded zip file
      mkdirSync(extractPath, { recursive: true });
      writeFileSync(downloadedFilePath, response.data);
    }

    // Extract the entire content of the zip file
    rmSync(markerPath, { force: true });
    try {
      const zip = new AdmZip(downloadedFilePath);
      zip.extractAllTo(extractPath, true /* overwrite any existing files */);
    } catch (extractError) {
      // Remove corrupt or truncated zip so the next startup can re-download cleanly.
      try {
        rmSync(downloadedFilePath, { force: true });
      } catch {
        // Best-effort cleanup; surface the original extraction error.
      }
      throw extractError;
    }

    writeFileSync(markerPath, zipFileName);
  } catch (error) {
    logger.error('Error downloading or extracting UI assets zip: ', error);
  }
}
