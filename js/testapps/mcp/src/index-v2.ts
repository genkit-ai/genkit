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

import { googleGenAI } from '@genkit-ai/google-genai';
import { defineMcpHost } from '@genkit-ai/mcp';
import { genkit, z } from 'genkit';
import { logger } from 'genkit/logging';
import path from 'path';
import { clientTransport } from './in-memory-server.js';

export const ai = genkit({
  plugins: [googleGenAI({ enterprise: false, experimental_debugTraces: true })],
  model: googleGenAI.model('gemini-flash-latest'),
});

logger.setLogLevel('debug'); // Set the logging level to debug for detailed output

export const mcpHost = defineMcpHost(ai, {
  name: 'test-mcp-manager',
  // How MCP tool results become tool responses. 'content' (the default) sends
  // only `content` to the model and keeps `structuredContent` in
  // `metadata.mcp`; servers can override it (see `structured` below).
  toolResponseMode: 'content',
  mcpServers: {
    'git-client': {
      command: 'uvx',
      args: ['mcp-server-git'],
    },
    fs: {
      command: 'npx',
      args: [
        '-y',
        '@modelcontextprotocol/server-filesystem',
        `${process.cwd()}/test-workspace`,
      ],
    },
    everything: {
      command: 'npx',
      args: ['-y', '@modelcontextprotocol/server-everything'],
    },
    // Same server, but its `structuredContent` becomes the tool `output`.
    structured: {
      command: 'npx',
      args: ['-y', '@modelcontextprotocol/server-everything'],
      toolResponseMode: 'structured',
    },
    inmemory: {
      transport: clientTransport,
    },
  },
});

ai.defineFlow('git-commits', async (q) => {
  const { text } = (
    await ai.generate({
      prompt: `summarize last 5 commits in '${path.resolve(process.cwd(), '../../..')}'`,
      tools: await mcpHost.getActiveTools(ai),
    })
  ).throwIfError();

  return text;
});

ai.defineFlow('dynamic-git-commits', async (q) => {
  const { text } = (
    await ai.generate({
      prompt: `summarize last 5 commits in '${path.resolve(process.cwd(), '../../..')}'`,
      tools: ['test-mcp-manager:tool/*'], // All the tools
    })
  ).throwIfError();

  return text;
});

ai.defineFlow('get-file', async (q) => {
  const { text } = (
    await ai.generate({
      prompt: `summarize contexts of hello-world.txt (in '${process.cwd()}/test-workspace')`,
      tools: await mcpHost.getActiveTools(ai),
    })
  ).throwIfError();

  return text;
});

ai.defineFlow('dynamic-get-file', async (q) => {
  const { text } = (
    await ai.generate({
      prompt: `summarize contexts of hello-world.txt (in '${process.cwd()}/test-workspace')`,
      tools: ['test-mcp-manager:tool/fs/read_file'], // Just this one tool
    })
  ).throwIfError();

  return text;
});

ai.defineFlow('dynamic-prefix-tool', async (q) => {
  // When specifying tools you can use a prefix - so
  // test-mcp-manager:tool/fs/read_* or
  // test-mcp-manager:tool/fs/* will use only the tools whose
  // names match the prefix.
  const { text } = (
    await ai.generate({
      prompt: `summarize contexts of hello-world.txt (in '${process.cwd()}/test-workspace')`,
      tools: ['test-mcp-manager:tool/fs/read_*'], // Just read tools from the fs/
    })
  ).throwIfError();

  return text;
});

ai.defineFlow('dynamic-disable-enable', async (q) => {
  // This shows that the dap cache is invalidated any time
  // we change something with the mcpHost config.
  const { text: text1 } = (
    await ai.generate({
      prompt: `summarize contexts of hello-world.txt (in '${process.cwd()}/test-workspace')`,
      tools: ['test-mcp-manager:tool/fs/read_file'], // Just this one tool
    })
  ).throwIfError();

  // Now disable fs to show that we invalidate the dap cache
  await mcpHost.disable('fs');
  let text2: string;
  try {
    // This should fail because the fs/read_file tool is not available
    // after disabling the mcp client providing it.
    const { text } = (
      await ai.generate({
        prompt: `summarize contexts of hello-world.txt (in '${process.cwd()}/test-workspace')`,
        tools: ['test-mcp-manager:tool/fs/read_file'], // Just this one tool
      })
    ).throwIfError();
    text2 =
      'ERROR! This should have failed to find the tool but succeeded instead: ' +
      text;
  } catch (e: any) {
    text2 = e.message;
  }

  // If we re-enable the fs it will succeed.
  await mcpHost.enable('fs');
  await mcpHost.reconnect('fs');
  const { text: text3 } = (
    await ai.generate({
      prompt: `summarize contexts of hello-world.txt (in '${process.cwd()}/test-workspace')`,
      tools: ['test-mcp-manager:tool/fs/read_file'], // Just this one tool
    })
  ).throwIfError();
  return (
    'Original: <br/>' +
    text1 +
    '<br/>After Disable: <br/>' +
    text2 +
    '<br/>After Enable: <br/>' +
    text3
  );
});

ai.defineFlow('tool-response-modes', async () => {
  const tools = await mcpHost.getActiveTools(ai);
  const find = (name: string) => tools.find((t) => t.__action.name === name)!;
  const input = { location: 'Chicago' };

  // 'content': the model sees the text content; structured data is in metadata.
  const content = await find('everything/get-structured-content')(input);
  // 'structured': structuredContent is the tool output.
  const structured = await find('structured/get-structured-content')(input);

  return {
    content: {
      content: content.content,
      structuredContent: (
        content.metadata?.mcp as Record<string, unknown> | undefined
      )?.structuredContent,
    },
    structured: { output: structured.output, content: structured.content },
  };
});

ai.defineFlow('tool-media', async () => {
  // MCP image content reaches the model as media parts.
  const { text } = (
    await ai.generate({
      prompt: 'Call get-tiny-image and describe the image in one sentence.',
      tools: ['test-mcp-manager:tool/everything/get-tiny-image'],
    })
  ).throwIfError();
  return text;
});

ai.defineFlow('test-resource', async (q) => {
  const { text } = (
    await ai.generate({
      prompt: [
        { text: 'analyze this: ' },
        {
          resource: { uri: 'demo://resource/static/document/architecture.md' },
        },
      ],
      resources: await mcpHost.getActiveResources(ai),
    })
  ).throwIfError();

  return text;
});

ai.defineFlow('dynamic-test-resources', async (q) => {
  const { text } = (
    await ai.generate({
      prompt: [
        { text: 'analyze this: ' },
        {
          resource: { uri: 'demo://resource/static/document/architecture.md' },
        },
      ],
      resources: ['test-mcp-manager:resource/*'],
    })
  ).throwIfError();

  return text;
});

ai.defineFlow('dynamic-test-one-resource', async (q) => {
  const { text } = (
    await ai.generate({
      prompt: [
        { text: 'analyze this: ' },
        {
          resource: { uri: 'demo://resource/static/document/architecture.md' },
        },
      ],
      resources: ['test-mcp-manager:resource/everything/architecture.md'],
    })
  ).throwIfError();

  return text;
});

ai.defineFlow('update-file', async (q) => {
  const { text } = (
    await ai.generate({
      prompt: `Improve hello-world.txt (in '${process.cwd()}/test-workspace') by rewriting the text, making it longer, just do it, use your imagination.`,
      tools: await mcpHost.getActiveTools(ai),
    })
  ).throwIfError();

  return text;
});

ai.defineFlow('get-image', async (q) => {
  const { text } = (
    await ai.generate({
      prompt: `get the test image and describe it`,
      tools: ['test-mcp-manager:tool/inmemory/get_test_image'],
    })
  ).throwIfError();

  return text;
});

ai.defineFlow('test-error-tool', async (q) => {
  // The MCP tool reports its error as content (isError), which the model
  // sees and explains: the generation itself succeeds.
  const { text } = (
    await ai.generate({
      prompt: `call the error_tool. When it fails, explain what happened.`,
      tools: ['test-mcp-manager:tool/inmemory/error_tool'],
    })
  ).throwIfError();

  return text;
});

ai.defineFlow('test-meta-tool', async (q) => {
  const { text } = (
    await ai.generate({
      prompt: `call the echo_meta_tool.`,
      tools: ['test-mcp-manager:tool/inmemory/echo_meta_tool'],
      context: {
        mcp: {
          _meta: { progressToken: 'look-at-me-i-am-a-meta-token' },
        },
      },
    })
  ).throwIfError();

  return text;
});

ai.defineFlow('test-structured-tool', async (q) => {
  const { text } = (
    await ai.generate({
      prompt: `call the get_structured_weather tool and tell me the weather.`,
      tools: ['test-mcp-manager:tool/inmemory/get_structured_weather'],
    })
  ).throwIfError();

  return text;
});

ai.defineFlow('test-resource-link-tool', async (q) => {
  const { text } = (
    await ai.generate({
      prompt: `call the get_resource_link tool and tell me what you got.`,
      tools: ['test-mcp-manager:tool/inmemory/get_resource_link'],
    })
  ).throwIfError();

  return text;
});

// Resource links returned by tools are only resolved against the resources
// listed on the request, so the model gets the content of main.rs here, and
// just the link in the flow above.
ai.defineFlow('test-resource-link-tool-resolved', async (q) => {
  const { text } = (
    await ai.generate({
      prompt: `call the get_resource_link tool and tell me what the file prints.`,
      tools: ['test-mcp-manager:tool/inmemory/get_resource_link'],
      resources: await mcpHost.getActiveResources(ai),
    })
  ).throwIfError();

  return text;
});

// MCP Controls
export const controlMcp = ai.defineFlow(
  {
    name: 'controlMcp',
    inputSchema: z.object({
      action: z.enum(['RECONNECT', 'ENABLE', 'DISABLE', 'DISCONNECT'] as const),
      clientId: z.string().optional(),
    }),
    outputSchema: z.string(),
  },
  async ({ action, clientId }) => {
    const id = clientId ?? 'git-client';
    switch (action) {
      case 'DISABLE':
        await mcpHost.disable(id);
        break;
      case 'DISCONNECT':
        await mcpHost.disconnect(id);
        break;
      case 'RECONNECT':
        await mcpHost.reconnect(id);
        break;
      case 'ENABLE':
        await mcpHost.enable(id);
        break;
    }
    return action;
  }
);
