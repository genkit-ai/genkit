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

import * as fs from 'fs/promises';
import {
  generateMiddleware,
  MessageData,
  z,
  type GenerateMiddleware,
} from 'genkit';
import * as path from 'path';
import { defineListFileTool } from './filesystem/list_files.js';
import { defineReadFileTool } from './filesystem/read_file.js';
import { defineSearchAndReplaceTool } from './filesystem/search_and_replace.js';
import { defineWriteFileTool } from './filesystem/write_file.js';

export const FilesystemOptionsSchema = z.object({
  rootDirectory: z
    .string()
    .describe(
      'The root directory to which all filesystem operations are restricted.'
    ),
  allowWriteAccess: z
    .boolean()
    .optional()
    .describe('If true, allows write access to the filesystem.'),
  toolNamePrefix: z
    .string()
    .optional()
    .describe('Prefix to add to the name of the injected tools.'),
});

export type FilesystemOptions = z.infer<typeof FilesystemOptionsSchema>;

// A path that takes more links than this to resolve is refused, which also
// ends a cycle of links.
const MAX_LINKS = 40;

function accessDenied(): Error {
  return new Error('Access denied: Path is outside of root directory.');
}

/**
 * Follows the symbolic links in an absolute path one component at a time, as
 * the OS does, and returns where an operation on that path would land. A `..`
 * in a link's target applies to where the links before it lead, not to the
 * path as written.
 *
 * Components that do not exist yet are kept as they are, so a path about to
 * be created resolves too. A dangling link is followed to its target for the
 * same reason: writing through it creates the target.
 */
async function followLinks(absolutePath: string): Promise<string> {
  const start = path.parse(absolutePath).root;
  const pending = splitPath(absolutePath.slice(start.length));
  let resolved = start;
  let links = 0;
  while (pending.length > 0) {
    const name = pending.shift()!;
    if (name === '.') continue;
    if (name === '..') {
      resolved = path.dirname(resolved);
      continue;
    }
    const next = path.join(resolved, name);
    let target: string | undefined;
    try {
      if ((await fs.lstat(next)).isSymbolicLink()) {
        target = await fs.readlink(next);
      }
    } catch (e: any) {
      // Nothing by that name (yet): the name stands. Any other failure leaves
      // the path unresolved; its own message would name where the links lead.
      if (e?.code !== 'ENOENT' && e?.code !== 'ENOTDIR') {
        throw new Error(
          `Access denied: Path cannot be resolved (${e?.code ?? 'error'}).`
        );
      }
    }
    if (target === undefined) {
      resolved = next;
      continue;
    }
    if (++links > MAX_LINKS) throw accessDenied();
    const targetRoot = path.parse(target).root;
    if (targetRoot) resolved = targetRoot;
    pending.unshift(...splitPath(target.slice(targetRoot.length)));
  }
  return resolved;
}

function splitPath(p: string): string[] {
  // A backslash is an ordinary character in a POSIX file name.
  return p.split(path.sep === '\\' ? /[\\/]+/ : '/').filter((s) => s !== '');
}

function isWithin(dir: string, p: string): boolean {
  return (
    p === dir || p.startsWith(dir.endsWith(path.sep) ? dir : dir + path.sep)
  );
}

/**
 * Creates a middleware that grants the LLM access to the filesystem.
 * Injects `list_files`, `read_file`, `write_file`, and `search_and_replace` tools restricted to the provided `rootDirectory`.
 */
export const filesystem: GenerateMiddleware<typeof FilesystemOptionsSchema> =
  generateMiddleware(
    {
      name: 'filesystem',
      description:
        'Injects tools for reading, writing, and searching files in a directory.',
      configSchema: FilesystemOptionsSchema,
    },
    ({ config }) => {
      if (!config?.rootDirectory) {
        throw new Error(
          'filesystem middleware requires a rootDirectory option'
        );
      }
      const rootDir = path.resolve(config.rootDirectory);

      async function resolvePath(requestedPath: string) {
        const p = path.resolve(rootDir, requestedPath);
        // The path as written must stay under rootDir (e.g. rootDir is /a/b,
        // requested is ../b_secret).
        if (!isWithin(rootDir, p)) throw accessDenied();
        // So must the place it leads to: a symbolic link inside the root can
        // point anywhere. Both sides are resolved the same way, so a root that
        // is itself reached through a link still contains its own files.
        //
        // A link swapped in between this check and the read or write that
        // follows is not caught. None of these tools can create a link, so a
        // model cannot arrange that with them alone.
        if (!isWithin(await followLinks(rootDir), await followLinks(p))) {
          throw accessDenied();
        }
        return p;
      }

      // Middleware is instantiated once per top generate call, so it's ok (by design) to keep state here.
      const messageQueue: MessageData[] = [];

      const listFilesTool = defineListFileTool(
        resolvePath,
        config.toolNamePrefix
      );
      const readFileTool = defineReadFileTool(
        messageQueue,
        resolvePath,
        config.toolNamePrefix
      );

      const filesystemTools = [listFilesTool, readFileTool];
      if (config.allowWriteAccess) {
        const writeFileTool = defineWriteFileTool(
          resolvePath,
          config.toolNamePrefix
        );
        const searchAndReplaceTool = defineSearchAndReplaceTool(
          resolvePath,
          config.toolNamePrefix
        );
        filesystemTools.push(writeFileTool, searchAndReplaceTool);
      }
      const filesystemToolNames = filesystemTools.map((t) => t.__action.name);

      return {
        tools: filesystemTools,
        tool: async (req, ctx, next) => {
          try {
            return await next(req, ctx);
          } catch (e: any) {
            // Don't catch ToolInterruptError — let it propagate for interrupt handling
            // (e.g. from toolApproval middleware further down the chain).
            if (e.name === 'ToolInterruptError') throw e;

            if (filesystemToolNames.includes(req.toolRequest.name)) {
              // Return a tool response with the error text so the LLM can
              // see what went wrong and retry.  This is provider-agnostic
              // (Anthropic requires a proper tool response after every tool
              // call — injecting a user-role message breaks its protocol).
              return {
                toolResponse: {
                  name: req.toolRequest.name,
                  ref: req.toolRequest.ref,
                  output: `Tool '${req.toolRequest.name}' failed: ${
                    e.message || String(e)
                  }`,
                },
              };
            }
            throw e;
          }
        },
        generate: async (envelope, ctx, next) => {
          const { request } = envelope;
          let { messageIndex } = envelope;
          if (messageQueue.length > 0) {
            if (ctx.onChunk) {
              for (const msg of messageQueue) {
                ctx.onChunk({
                  role: msg.role,
                  index: messageIndex++,
                  content: msg.content,
                });
              }
            }
            request.messages.push(...messageQueue);
            messageQueue.length = 0;
          }
          return await next({ ...envelope, request, messageIndex }, ctx);
        },
      };
    }
  );
