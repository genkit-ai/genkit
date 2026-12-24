/**
 * Copyright 2025 Google LLC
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

import { detectRuntimeSync } from '@genkit-ai/tools-common/utils';
import {
  existsSync,
  mkdirSync,
  readFileSync,
  renameSync,
  statSync,
} from 'node:fs';
import { writeFile } from 'node:fs/promises';
import { Readable } from 'node:stream';
import type { ReadableStream as WebReadableStream } from 'node:stream/web';
import os from 'os';
import path from 'path';
import { version } from './version.js';

export const SUPPORTED_DOC_LANGUAGES = ['js', 'go', 'python', 'dart'] as const;

export const DOCS_URL =
  process.env.GENKIT_DOCS_BUNDLE_URL ??
  'https://genkit.dev/docs-bundle-experimental.json';

export const DOCS_BUNDLE_FILE_PATH = path.resolve(
  os.homedir(),
  '.genkit',
  'docs',
  version,
  'bundle.json'
);

const DOC_LANGUAGE_ALIASES = new Map<string, SupportedDocLanguage>([
  ['javascript', 'js'],
  ['typescript', 'js'],
  ['ts', 'js'],
  ['node', 'js'],
  ['nodejs', 'js'],
  ['golang', 'go'],
  ['py', 'python'],
]);

const STOP_WORDS = new Set(['and', 'the', 'for']);

export type SupportedDocLanguage = (typeof SUPPORTED_DOC_LANGUAGES)[number];

export type DocLanguageResolution =
  { ok: true; language: SupportedDocLanguage } | { ok: false; error: string };

export interface ResolveDocLanguageOptions {
  /** Actionable hint appended when auto-detection fails. */
  specifyHint?: string;
}

export interface Doc {
  title: string;
  description?: string;
  text: string;
  lang: string;
  headers: string;
}

export function isSupportedDocLanguage(
  language: string
): language is SupportedDocLanguage {
  return (SUPPORTED_DOC_LANGUAGES as readonly string[]).includes(language);
}

/**
 * Auto-detects the default Genkit documentation/usage language from project
 * marker files in `projectRoot` (defaulting to `process.cwd()`). Returns
 * `undefined` when no recognized language marker is found or when the detected
 * runtime does not have documentation support (e.g. `'java'`).
 */
export function detectProjectLanguage(
  projectRoot?: string
): SupportedDocLanguage | undefined {
  const runtime = detectRuntimeSync(projectRoot || process.cwd());
  return runtime ? normalizeDocLanguage(runtime) : undefined;
}

/**
 * Resolves the target Genkit documentation language from an explicit `language`
 * argument or auto-detected project markers in `projectRoot`.
 *
 * Returns a structured error when the requested or detected language is
 * unsupported (e.g. `'java'`) or when no project language can be detected.
 */
export function resolveDocLanguage(
  language?: string,
  projectRoot?: string,
  options?: ResolveDocLanguageOptions
): DocLanguageResolution {
  const supportedList = SUPPORTED_DOC_LANGUAGES.join(', ');
  const specifyHint =
    options?.specifyHint ?? `Specify a language (${supportedList}).`;

  if (language !== undefined) {
    const normalized = normalizeDocLanguage(language);
    if (normalized) {
      return { ok: true, language: normalized };
    }
    return {
      ok: false,
      error: `Docs are not available for '${language}'. Supported languages: ${supportedList}.`,
    };
  }

  const runtime = detectRuntimeSync(projectRoot || process.cwd());
  if (runtime) {
    const normalized = normalizeDocLanguage(runtime);
    if (normalized) {
      return { ok: true, language: normalized };
    }
    return {
      ok: false,
      error: `Detected project language '${runtime}', but docs are not available for it. ${specifyHint}`,
    };
  }
  return {
    ok: false,
    error: `Could not detect project language. ${specifyHint}`,
  };
}

export async function maybeDownloadDocsBundle() {
  if (existsSync(DOCS_BUNDLE_FILE_PATH)) {
    const stats = statSync(DOCS_BUNDLE_FILE_PATH);
    const DOCS_TTL = 1000 * 60 * 60 * 24 * 7; // 1 week
    if (Date.now() - stats.mtimeMs < DOCS_TTL) {
      return;
    }
  }
  const response = await fetch(DOCS_URL);
  if (response.status !== 200) {
    throw new Error(
      'Failed to download genkit docs bundle. Try again later or/and report the issue.\n\n' +
        DOCS_URL
    );
  }
  const stream = Readable.fromWeb(response.body as WebReadableStream);

  mkdirSync(path.dirname(DOCS_BUNDLE_FILE_PATH), { recursive: true });

  await writeFile(DOCS_BUNDLE_FILE_PATH + '.pending', stream);
  renameSync(DOCS_BUNDLE_FILE_PATH + '.pending', DOCS_BUNDLE_FILE_PATH);
}

export async function loadDocs(): Promise<Record<string, Doc>> {
  await maybeDownloadDocsBundle();
  return JSON.parse(
    readFileSync(DOCS_BUNDLE_FILE_PATH, { encoding: 'utf8' })
  ) as Record<string, Doc>;
}

export function searchDocs(
  documents: Record<string, Doc>,
  query: string,
  lang: string
) {
  const terms = query.toLowerCase().split(/\s+/).filter(filterCommonWords);

  const TITLE_SCORE = 10;
  const DESC_SCORE = 5;
  const HEADERS_SCORE = 3;
  const FILE_PATH_SCORE = 5;

  const results = Object.keys(documents)
    .filter((file) => file.startsWith(lang))
    .map((file) => {
      const doc = documents[file];
      let score = 0;
      const title = doc.title.toLowerCase();
      const desc = (doc.description || '').toLowerCase();
      const headers = (doc.headers || '').toLowerCase();

      terms.forEach((term) => {
        if (title.includes(term)) score += TITLE_SCORE;
        if (desc.includes(term)) score += DESC_SCORE;
        if (headers.includes(term)) score += HEADERS_SCORE;
        if (file.includes(term)) score += FILE_PATH_SCORE;
      });

      return { file, doc, score };
    })
    .filter((r) => r.score > 0)
    .sort((a, b) => b.score - a.score);

  return results;
}

function normalizeDocLanguage(
  language: string
): SupportedDocLanguage | undefined {
  const raw = language.trim().toLowerCase();
  const normalized = DOC_LANGUAGE_ALIASES.get(raw) ?? raw;
  return isSupportedDocLanguage(normalized) ? normalized : undefined;
}

function filterCommonWords(term: string) {
  return term.length > 2 && !STOP_WORDS.has(term);
}
