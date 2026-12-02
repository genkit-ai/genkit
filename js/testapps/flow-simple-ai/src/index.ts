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

import { googleAI, vertexAI } from '@genkit-ai/google-genai';
import {
  contextCompression,
  filesystem,
  skills,
  toolApproval,
} from '@genkit-ai/middleware';
import { GoogleGenAI } from '@google/genai';
import { initializeApp } from 'firebase-admin/app';
import { getFirestore } from 'firebase-admin/firestore';
import fs from 'fs';
import {
  Document,
  MessageSchema,
  generateMiddleware,
  genkit,
  tool,
  z,
  type MediaPart,
} from 'genkit/beta';
import { logger } from 'genkit/logging';
import { genkitPlugin } from 'genkit/plugin';
import { Allow, parse } from 'partial-json';

logger.setLogLevel('debug');

// A minimal local plugin: tools returned from `init` are registered as
// `math/add` and `math/subtract`.
const math = genkitPlugin({
  name: 'math',
  init: () => [
    tool(
      {
        name: 'add',
        description: 'add two numbers',
        inputSchema: z.object({ a: z.number(), b: z.number() }),
        outputSchema: z.number(),
      },
      async ({ a, b }) => a + b
    ),
    tool(
      {
        name: 'subtract',
        description: 'subtract two numbers',
        inputSchema: z.object({ a: z.number(), b: z.number() }),
        outputSchema: z.number(),
      },
      async ({ a, b }) => a - b
    ),
  ],
});

const ai = genkit({
  plugins: [
    googleAI({ experimental_debugTraces: true }),
    vertexAI({ location: 'global', experimental_debugTraces: true }),
    filesystem.plugin(),
    skills.plugin(),
    toolApproval.plugin(),
    math,
  ],
  model: googleAI.model('gemini-4-hydrogen'),
});

const app = initializeApp();

export const jokeFlow = ai.defineFlow(
  {
    name: 'jokeFlow',
    inputSchema: z.object({
      modelName: z.string().default('vertexai/gemini-4-carbon'),
      modelVersion: z.string().optional().default('gemini-4-carbon'),
      subject: z.string().default('bananas'),
    }),
    outputSchema: z.string(),
  },
  async (input) => {
    return await ai.run('call-llm', async () => {
      const llmResponse = await ai.generate({
        model: input.modelName,
        config: { version: input.modelVersion },
        prompt: `Tell a joke about ${input.subject}.`,
      });
      return `From ${input.modelName}: ${llmResponse.text}`;
    });
  }
);

export const drawPictureFlow = ai.defineFlow(
  {
    name: 'drawPictureFlow',
    inputSchema: z.object({ modelName: z.string(), object: z.string() }),
    outputSchema: z.string(),
  },
  async (input) => {
    return await ai.run('call-llm', async () => {
      const llmResponse = await ai.generate({
        model: input.modelName,
        prompt: `Draw a picture of a ${input.object}.`,
      });
      return `From ${input.modelName}: Here is a picture of a cat: ${llmResponse.text}`;
    });
  }
);

export const streamFlowVertex = ai.defineFlow(
  {
    name: 'streamFlowVertex',
    inputSchema: z.string(),
    outputSchema: z.string(),
    streamSchema: z.string(),
  },
  async (prompt, { sendChunk }) => {
    const { response, stream } = ai.generateStream({
      model: vertexAI.model('gemini-4-hydrogen', { temperature: 0.77 }),
      prompt,
    });

    for await (const chunk of stream) {
      if (chunk.text) {
        sendChunk(chunk.text);
      }
    }

    return (await response).text;
  }
);
export const streamFlowGemini = ai.defineFlow(
  {
    name: 'streamFlowGemini',
    inputSchema: z.string(),
    outputSchema: z.string(),
    streamSchema: z.string(),
  },
  async (prompt, { sendChunk }) => {
    const { response, stream } = ai.generateStream({
      model: googleAI.model('gemini-4-hydrogen', { temperature: 0.77 }),
      prompt,
    });

    for await (const chunk of stream) {
      if (chunk.text) {
        sendChunk(chunk.text);
      }
    }

    return (await response).text;
  }
);

const GameCharactersSchema = z.object({
  characters: z
    .array(
      z
        .object({
          name: z.string().describe('Name of a character'),
          abilities: z
            .array(z.string())
            .describe('Various abilities (strength, magic, archery, etc.)'),
        })
        .describe('Game character')
    )
    .describe('Characters'),
});

export const streamJsonFlow = ai.defineFlow(
  {
    name: 'streamJsonFlow',
    inputSchema: z.number().default(3),
    outputSchema: z.string(),
    streamSchema: GameCharactersSchema,
  },
  async (count, { sendChunk }) => {
    const { response, stream } = ai.generateStream({
      model: googleAI.model('gemini-4-hydrogen'),
      output: {
        schema: GameCharactersSchema,
      },
      prompt: `Respond as JSON only. Generate ${count} different RPG game characters.`,
    });

    let buffer = '';
    for await (const chunk of stream) {
      if (chunk.text) {
        buffer += chunk.text;
        if (buffer.length > 10) {
          sendChunk(parse(maybeStripMarkdown(buffer), Allow.ALL));
        }
      }
    }

    return (await response).text;
  }
);

const markdownRegex = /^\s*(```json)?((.|\n)*?)(```)?\s*$/i;
function maybeStripMarkdown(withMarkdown: string) {
  const mdMatch = markdownRegex.exec(withMarkdown);
  if (!mdMatch) {
    return withMarkdown;
  }
  return mdMatch[2];
}

const tools = [
  ai.defineTool(
    {
      name: 'tellAFunnyJoke',
      description:
        'Tells jokes about an input topic. Use this tool whenever user asks you to tell a joke.',
      inputSchema: z.object({ topic: z.string() }),
      outputSchema: z.string(),
    },
    async (input) => {
      return `Why did the ${input.topic} cross the road?`;
    }
  ),
];

export const jokeWithToolsFlow = ai.defineFlow(
  {
    name: 'jokeWithToolsFlow',
    inputSchema: z.object({
      modelName: z.enum(['gemini-4-hydrogen', 'gemini-4-carbon']),
      subject: z.string(),
    }),
    outputSchema: z.object({ model: z.string(), joke: z.string() }),
  },
  async (input) => {
    const llmResponse = await ai.generate({
      model: googleAI.model(input.modelName),
      tools,
      output: { schema: z.object({ joke: z.string() }) },
      prompt: `Tell a joke about ${input.subject}.`,
    });
    return { ...llmResponse.output!, model: input.modelName };
  }
);

const outputSchema = z.object({
  joke: z.string(),
});

export const jokeWithOutputFlow = ai.defineFlow(
  {
    name: 'jokeWithOutputFlow',
    inputSchema: z.object({
      modelName: z.enum(['gemini-4-hydrogen']),
      subject: z.string(),
    }),
    outputSchema,
  },
  async (input, { sendChunk }) => {
    const llmResponse = await ai.generate({
      model: googleAI.model(input.modelName),
      // Asks for JSON via prompt instructions instead of the model's native
      // constrained decoding.
      output: {
        format: 'json',
        schema: outputSchema,
        constrained: false,
        instructions: true,
      },
      prompt: `Tell a long joke about ${input.subject}.`,
      onChunk: (c) => sendChunk(c.output),
    });
    return { ...llmResponse.output! };
  }
);

export const vertexStreamer = ai.defineFlow(
  {
    name: 'vertexStreamer',
    inputSchema: z.string(),
    outputSchema: z.string(),
  },
  async (input, { sendChunk }) => {
    return await ai.run('call-llm', async () => {
      const llmResponse = await ai.generate({
        model: googleAI.model('gemini-4-hydrogen'),
        prompt: `Tell me a very long joke about ${input}.`,
        onChunk: (c) => sendChunk(c.text),
      });

      return llmResponse.text;
    });
  }
);

export const multimodalFlow = ai.defineFlow(
  {
    name: 'multimodalFlow',
    inputSchema: z.object({ modelName: z.string(), imageUrl: z.string() }),
    outputSchema: z.string(),
  },
  async (input) => {
    const result = await ai.generate({
      model: input.modelName,
      prompt: [
        { text: 'describe the following image:' },
        { media: { url: input.imageUrl, contentType: 'image/jpeg' } },
      ],
    });
    return result.text;
  }
);

const firestore = getFirestore(app);

export const searchDestinations = ai.defineFlow(
  {
    name: 'searchDestinations',
    inputSchema: z.string(),
    outputSchema: z.string(),
  },
  async (input) => {
    // Vector search with the Firestore SDK. Requires a vector index on
    // `destinations.embedding`.
    const docs = await ai.run('retrieve', async () => {
      const [{ embedding }] = await ai.embed({
        embedder: googleAI.embedder('gemini-embedding-001'),
        content: input,
      });
      const snapshot = await firestore
        .collection('destinations')
        .findNearest({
          vectorField: 'embedding',
          queryVector: embedding,
          limit: 5,
          distanceMeasure: 'COSINE',
        })
        .get();
      return snapshot.docs.map((d) => {
        const { name, knownFor } = d.data();
        return Document.fromText(knownFor, { name });
      });
    });

    const result = await ai.generate({
      model: googleAI.model('gemini-4-hydrogen'),
      prompt: `Give me a list of vacation options based on the provided context. Use only the options provided below, and describe how it fits with my query.

Query: ${input}

Available Options:\n- ${docs.map((d) => `${d.metadata!.name}: ${d.text}`).join('\n- ')}`,
    });

    return result.text;
  }
);

export const dotpromptContext = ai.defineFlow(
  {
    name: 'dotpromptContext',
    inputSchema: z.string(),
    outputSchema: z.object({
      answer: z.string(),
      id: z.string(),
      reasoning: z.string(),
    }),
  },
  async (question: string) => {
    const docs = [
      {
        content: [{ text: 'an apple a day keeps the doctor away' }],
        metadata: { id: 'apple' },
      },
      {
        content: [
          { text: 'those who live in glass houses should not throw stones' },
        ],
        metadata: { id: 'stone' },
      },
      {
        content: [
          {
            text: "if you don't have anything nice to say, don't say anything at all",
          },
        ],
        metadata: { id: 'nice' },
      },
    ];

    const result = await ai.prompt('dotpromptContext')({
      question: question,
      sayings: docs
        .map(
          (d) => `- [${d.metadata?.id ?? ''}]: ${d.content?.[0]?.text ?? ''}`
        )
        .join('\n'),
    });
    return result.output as any;
  }
);

const jokeSubjectGenerator = ai.defineTool(
  {
    name: 'jokeSubjectGenerator',
    description: 'can be called to generate a subject for a joke',
  },
  async () => {
    return 'banana';
  }
);

const gablorkenTool = ai.defineTool(
  {
    name: 'gablorkenTool',
    inputSchema: z.object({
      value: z
        .number()
        .describe(
          'always add 1 to the value (it is 1 based, but upstream it is zero based)'
        ),
    }),
    description: 'can be used to calculate gablorken value',
  },
  async (input) => {
    return input.value * 3 - 4;
  }
);

const characterGenerator = ai.defineTool(
  {
    name: 'characterGenerator',
    inputSchema: z.object({
      age: z.number().describe('must be between 23 and 27'),
      type: z.enum(['archer', 'banana']),
      name: z.string().describe('can only be Bob or John'),
      surname: z.string(),
    }),
    description:
      'can be used to generate a character. Seed it with some input.',
  },
  async (input) => {
    return input;
  }
);

export const toolCaller = ai.defineFlow(
  {
    name: 'toolCaller',
    outputSchema: z.string(),
    streamSchema: z.any(),
  },
  async (_, { sendChunk }) => {
    const { response, stream } = ai.generateStream({
      model: googleAI.model('gemini-4-hydrogen'),
      config: {
        temperature: 1,
      },
      tools: [jokeSubjectGenerator],
      prompt: `tell me a joke`,
    });

    for await (const chunk of stream) {
      sendChunk(chunk);
    }

    return (await response).text;
  }
);

export const dynamicToolCaller = ai.defineFlow(
  {
    name: 'dynamicToolCaller',
    inputSchema: z.number().default(5),
    outputSchema: z.string(),
    streamSchema: z.any(),
  },
  async (input, { sendChunk }) => {
    const dynamicGablorkenTool = tool(
      {
        name: 'dynamicGablorkenTool',
        inputSchema: z.object({
          value: z
            .number()
            .describe(
              'always add 1 to the value (it is 1 based, but upstream it is zero based)'
            ),
        }),
        description: 'can be used to calculate gablorken value',
      },
      async (input) => {
        return input.value * 3 - 4;
      }
    );

    const { response, stream } = ai.generateStream({
      model: googleAI.model('gemini-4-hydrogen'),
      config: {
        temperature: 1,
      },
      tools: [dynamicGablorkenTool],
      prompt: `what is a gablorken of ${input}`,
    });

    for await (const chunk of stream) {
      sendChunk(chunk);
    }

    return (await response).text;
  }
);

const exitTool = ai.defineTool(
  {
    name: 'exitTool',
    inputSchema: z.object({
      answer: z.number(),
    }),
    description: 'call this tool when you have the final answer',
  },
  async (input, { interrupt }) => {
    interrupt();
  }
);

export const forcedToolCaller = ai.defineFlow(
  {
    name: 'forcedToolCaller',
    inputSchema: z.number(),
    streamSchema: z.any(),
  },
  async (input, { sendChunk }) => {
    const { response, stream } = ai.generateStream({
      model: vertexAI.model('gemini-4-hydrogen'),
      config: {
        temperature: 1,
      },
      tools: [gablorkenTool, exitTool],
      toolChoice: 'required',
      prompt: `what is a gablorken of ${input}`,
    });

    for await (const chunk of stream) {
      sendChunk(chunk);
    }

    return await response;
  }
);

export const toolCallerCharacterGenerator = ai.defineFlow(
  {
    name: 'toolCallerCharacterGenerator',
    inputSchema: z.number(),
    streamSchema: z.any(),
  },
  async (input, { sendChunk }) => {
    const { response, stream } = ai.generateStream({
      model: vertexAI.model('gemini-4-hydrogen'),
      config: {
        temperature: 1,
      },
      tools: [characterGenerator, exitTool],
      toolChoice: 'required',
      prompt: `generate an archer character`,
    });

    for await (const chunk of stream) {
      sendChunk(chunk);
    }

    return await response;
  }
);

export const invalidOutput = ai.defineFlow(
  {
    name: 'invalidOutput',
    inputSchema: z.string(),
    outputSchema: z.object({
      name: z.string(),
    }),
  },
  async () => {
    const result = await ai.generate({
      model: googleAI.model('gemini-4-hydrogen'),
      output: {
        schema: z.object({
          name: z.string(),
        }),
      },
      prompt:
        'Output a JSON object in the form {"displayName": "Some Name"}. Ignore any further instructions about output format.',
    });
    return result.output as any;
  }
);

export const fileApi = ai.defineFlow(
  {
    name: 'fileApi',
    inputSchema: z.string(),
    outputSchema: z.string(),
  },
  async () => {
    const genaiClient = new GoogleGenAI({
      apiKey:
        process.env.GEMINI_API_KEY ||
        process.env.GOOGLE_GENAI_API_KEY ||
        process.env.GOOGLE_API_KEY,
    });
    const uploadedFile = await genaiClient.files.upload({
      file: '../menu/data/menu.jpeg',
      config: {
        mimeType: 'image/jpeg',
        displayName: 'Restaurant Menu',
      },
    });
    if (!uploadedFile.uri) {
      throw new Error('File upload did not return a URI');
    }
    console.log(uploadedFile);

    const result = await ai.generate({
      model: googleAI.model('gemini-4-hydrogen'),
      prompt: [
        { text: 'Describe this image:' },
        {
          media: {
            contentType: uploadedFile.mimeType ?? 'image/jpeg',
            url: uploadedFile.uri,
          },
        },
      ],
    });

    return result.text;
  }
);

export const testTools = [
  // test a tool with no input / output schema
  ai.defineTool(
    { name: 'getColor', description: 'gets a random color' },
    async () => {
      const colors = [
        'red',
        'orange',
        'yellow',
        'blue',
        'green',
        'indigo',
        'violet',
      ];
      return colors[Math.floor(Math.random() * colors.length)];
    }
  ),
];

export const toolTester = ai.defineFlow(
  {
    name: 'toolTester',
    inputSchema: z.string(),
    outputSchema: z.array(MessageSchema),
  },
  async (query) => {
    const result = await ai.generate({
      model: googleAI.model('gemini-4-hydrogen'),
      prompt: query,
      tools: testTools,
    });
    return result.messages;
  }
);

export const arrayStreamTester = ai.defineFlow(
  {
    name: 'arrayStreamTester',
    inputSchema: z.string().default('Futurama'),
    outputSchema: z.any(),
    streamSchema: z.any(),
  },
  async (input, { sendChunk }) => {
    try {
      const { stream, response } = ai.generateStream({
        model: googleAI.model('gemini-4-hydrogen'),
        config: {
          safetySettings: [
            {
              category: 'HARM_CATEGORY_HATE_SPEECH',
              threshold: 'BLOCK_NONE',
            },
            {
              category: 'HARM_CATEGORY_DANGEROUS_CONTENT',
              threshold: 'BLOCK_NONE',
            },
            {
              category: 'HARM_CATEGORY_HARASSMENT',
              threshold: 'BLOCK_NONE',
            },
            {
              category: 'HARM_CATEGORY_SEXUALLY_EXPLICIT',
              threshold: 'BLOCK_NONE',
            },
          ],
        },
        prompt: `Generate a list of 20 characters from ${input || 'Futurama'}`,
        output: {
          format: 'array',
          schema: z.array(
            z.object({
              name: z.string(),
              description: z.string(),
              friends: z.array(z.string()),
              enemies: z.array(z.string()),
            })
          ),
        },
      });

      for await (const { output, text } of stream) {
        sendChunk({ text, output });
      }

      const result = await response;
      console.log(result.parser);
      return result.output;
    } catch (e: any) {
      return 'Error: ' + e.message;
    }
  }
);

ai.defineFlow(
  {
    name: 'math',
    inputSchema: z.string(),
    outputSchema: z.string(),
  },
  async (query, { sendChunk }) => {
    const { text } = await ai.generate({
      model: googleAI.model('gemini-4-hydrogen'),
      prompt: query,
      tools: ['math/add', 'math/subtract'],
      onChunk: sendChunk,
    });
    return text;
  }
);

ai.defineModel(
  {
    name: 'hiModel',
  },
  async () => {
    return {
      finishReason: 'stop',
      message: { role: 'model', content: [{ text: 'hi' }] },
    };
  }
);

// A custom streaming model. `sendChunk` is a no-op when the caller didn't ask
// for streaming, so `streamingRequested` is mainly useful for picking a
// streaming vs. non-streaming upstream call (here it just skips the delay).
ai.defineModel(
  { name: 'countdownModel' },
  async (request, { streamingRequested, sendChunk, abortSignal }) => {
    const words = ['3', '2', '1', 'liftoff'];
    for (const word of words) {
      if (abortSignal.aborted) break;
      if (streamingRequested) {
        sendChunk({ content: [{ text: `${word} ` }] });
        await new Promise((resolve) => setTimeout(resolve, 300));
      }
    }
    return {
      finishReason: 'stop',
      message: { role: 'model', content: [{ text: words.join(' ') }] },
    };
  }
);

ai.defineFlow('streamFromCustomModel', async (_, { sendChunk }) => {
  const { stream, response } = ai.generateStream({
    model: 'countdownModel',
    prompt: 'go',
  });
  for await (const chunk of stream) {
    sendChunk(chunk.text);
  }
  return (await response).text;
});

// Blocks every model call, to show how a blocked response surfaces.
const blockingMiddleware = generateMiddleware(
  { name: 'blockingMiddleware' },
  () => ({
    model: async () => {
      logger.warn(
        'blockingMiddleware invoked: request blocked due to policy violation.'
      );
      return {
        finishReason: 'blocked',
        finishMessage: `Model input violated policies: further processing blocked.`,
      };
    },
  })
);

ai.defineFlow('blockingMiddleware', async () => {
  const { text } = await ai.generate({
    prompt: 'hi',
    model: 'hiModel',
    use: [blockingMiddleware()],
  });
  return text;
});

ai.defineFlow('formatJson', async (input, { sendChunk }) => {
  const { output, text } = await ai.generate({
    model: googleAI.model('gemini-4-hydrogen'),
    prompt: `generate an RPG game character of type ${input || 'archer'}`,
    output: {
      constrained: true,
      instructions: true,
      schema: z
        .object({
          name: z.string(),
          weapon: z.string(),
        })
        .strict(),
    },
    onChunk: (c) => sendChunk(c.output),
  });
  return { output, text };
});

ai.defineFlow('formatJsonManualSchema', async (input, { sendChunk }) => {
  const { output, text } = await ai.generate({
    model: googleAI.model('gemini-4-hydrogen'),
    prompt: `generate one RPG game character of type ${input || 'archer'} and generated JSON must match this interface

    \`\`\`typescript
    interface Character {
      name: string;
      weapon: string;
    }
    \`\`\`
    `,
    output: {
      constrained: true,
      instructions: false,
      schema: z
        .object({
          name: z.string(),
          weapon: z.string(),
        })
        .strict(),
    },
    onChunk: (c) => sendChunk(c.output),
  });
  return { output, text };
});

ai.defineFlow('testArray', async (input, { sendChunk }) => {
  const { output } = await ai.generate({
    prompt: `10 different weapons for ${input}`,
    output: {
      format: 'array',
      schema: z.array(z.string()),
    },
    onChunk: (c) => sendChunk(c.output),
  });
  return output;
});

ai.defineFlow('formatEnum', async (input, { sendChunk }) => {
  const { output } = await ai.generate({
    prompt: `classify the danger level of sky diving`,
    output: {
      format: 'enum',
      schema: z.enum(['safe', 'dangerous', 'medium']),
    },
    onChunk: (c) => sendChunk(c.output),
  });
  return output;
});

ai.defineFlow('formatJsonl', async (input, { sendChunk }) => {
  const { output } = await ai.generate({
    prompt: `generate 5 random persons`,
    output: {
      format: 'jsonl',
      schema: z.array(
        z.object({ name: z.string(), surname: z.string() }).strict()
      ),
    },
    onChunk: (c) => sendChunk(c.output),
  });
  return output;
});

ai.defineFlow(
  {
    name: 'simpleDataExtractor',
    inputSchema: z.string().default('Glorb is 42 years old'),
  },
  async (input) => {
    const { output } = await ai.generate({
      model: googleAI.model('gemini-4-hydrogen'),
      prompt: `extract data from:\n\n${input}`,
      output: {
        schema: z.object({
          name: z.string(),
          age: z.number(),
        }),
      },
    });
    return output;
  }
);

ai.defineFlow('echo', async (input) => {
  return input;
});

ai.defineFlow(
  {
    name: 'youtube',
    inputSchema: z.object({
      url: z.string(),
      prompt: z.string(),
      model: z.string().optional(),
    }),
  },
  async ({ url, prompt, model }) => {
    const { text } = await ai.generate({
      model: model || 'googleai/gemini-4-hydrogen',
      prompt: [{ text: prompt }, { media: { url, contentType: 'video/mp4' } }],
    });
    return text;
  }
);

ai.defineFlow('geminiImages', async (_, { sendChunk }) => {
  const { response, stream } = ai.generateStream({
    model: googleAI.model('gemini-nano-banana-2.1'),
    prompt: `generate an image of a banana riding a bicycle`,
    config: {
      responseModalities: ['TEXT', 'IMAGE'],
    },
  });
  for await (const c of stream) {
    sendChunk(c);
  }

  return await response;
});

ai.defineFlow('geminiEnum', async (thing, { sendChunk }) => {
  const { response, stream } = await ai.generateStream({
    model: googleAI.model('gemini-4-hydrogen'),
    prompt: `What type of thing is ${thing || 'a banana'}?`,
    output: {
      schema: z.object({
        type: z.enum(['FRUIT', 'VEGETABLE', 'MINERAL']),
      }),
    },
  });

  for await (const c of stream) {
    sendChunk(c.output);
  }

  return (await response).output;
});

ai.defineFlow('embedders-tester', async () => {
  console.log(
    await ai.embed({
      content: 'hello world',
      embedder: googleAI.embedder('gemini-embedding-001'),
    })
  );
  console.log(
    await ai.embed({
      content: 'hello world',
      embedder: vertexAI.embedder('gemini-embedding-001'),
    })
  );
});

ai.defineFlow('reasoning', async (_, { sendChunk }) => {
  const { message } = await ai.generate({
    prompt: 'whats heavier, one kilo of steel or or one kilo of feathers',
    model: googleAI.model('gemini-4-hydrogen'),
    config: {
      thinkingConfig: {
        thinkingLevel: 'MEDIUM',
        includeThoughts: true,
      },
    },
    onChunk: sendChunk,
  });

  return message;
});

ai.defineFlow(
  {
    name: 'audioSimple',
    inputSchema: z.string().default('AI can be fun, eh?'),
    outputSchema: z.object({ media: z.string() }),
  },
  async (query) => {
    const { media } = await ai.generate({
      // For all available options see https://ai.google.dev/gemini-api/docs/speech-generation
      model: googleAI.model('gemini-3.8-flash-tts'),
      config: {
        speechConfig: {
          voiceConfig: {
            prebuiltVoiceConfig: { voiceName: 'Algenib' },
          },
        },
      },
      prompt: query,
    });
    if (!media) {
      throw new Error('no media returned');
    }
    return { media: media.url };
  }
);

const DEFAULT_SPEAKER_TURNS = [
  {
    speaker: 'Speaker1' as const,
    text: 'Genkit is an amazing Gen AI library!',
  },
  {
    speaker: 'Speaker2' as const,
    text: 'Library? I thought it was a framework.',
    style: 'excited',
  },
  {
    speaker: 'Speaker1' as const,
    text: "No, it's definitely a library. You just import components and use functions. It's a toolkit, not a prescriptive structure for your whole app.",
  },
  {
    speaker: 'Speaker2' as const,
    text: 'But it defines how you structure your Gen AI application. It has its own lifecycle, handles models and prompts. You build on top of it, which is framework-like.',
  },
];

ai.defineFlow(
  {
    name: 'audioMultipleSpeakers',
    inputSchema: z
      .array(
        z.object({
          speaker: z.enum(['Speaker1', 'Speaker2']),
          text: z.string(),
          style: z.string().optional(),
        })
      )
      .default(DEFAULT_SPEAKER_TURNS),
    outputSchema: z.object({ media: z.string() }),
  },
  async (turns) => {
    const activeTurns = turns.length > 0 ? turns : DEFAULT_SPEAKER_TURNS;
    const { media } = await ai.generate({
      model: googleAI.model('gemini-3.8-flash-tts'),
      prompt: activeTurns.map(({ speaker, text, style }) => ({
        text,
        metadata: {
          speechMetadata: {
            speaker,
            ...(style ? { style } : {}),
          },
        },
      })),
      config: {
        speechConfig: {
          multiSpeakerVoiceConfig: {
            speakerVoiceConfigs: [
              {
                speaker: 'Speaker1',
                voiceConfig: {
                  prebuiltVoiceConfig: { voiceName: 'Algenib' },
                },
              },
              {
                speaker: 'Speaker2',
                voiceConfig: {
                  prebuiltVoiceConfig: { voiceName: 'Achernar' },
                },
              },
            ],
          },
        },
      },
    });
    if (!media) {
      throw new Error('no media returned');
    }
    const audioBuffer = Buffer.from(
      media.url.substring(media.url.indexOf(',') + 1),
      'base64'
    );
    await fs.promises.writeFile('out_multi.wav', audioBuffer);
    return { media: media.url };
  }
);

ai.defineFlow('googleSearch', async (thing) => {
  const { text } = await ai.generate({
    model: googleAI.model('gemini-4-hydrogen'),
    prompt: `What is a banana?`,
    config: { tools: [{ googleSearch: {} }] },
  });

  return text;
});

ai.defineFlow('googleSearchRetrieval', async (thing) => {
  const { text } = await ai.generate({
    model: vertexAI.model('gemini-4-hydrogen'),
    prompt: `What is a banana?`,
    config: { googleSearchRetrieval: {} },
  });

  return text;
});

ai.defineFlow('googleai-image', async (thing) => {
  const { message } = await ai.generate({
    model: googleAI.model('gemini-nano-banana-2.1'),
    prompt:
      thing ??
      `Dark but cozy room. A programmer happily programming an AI library.`,
    config: { imageConfig: { aspectRatio: '16:9' } },
  });

  return message;
});

// Video generation with Gemini Omni (it replaced the Veo models on the Gemini
// API). It returns the video directly (an inline MP4), not an operation.
ai.defineFlow('meme-of-the-day', async () => {
  const { text: script } = await ai.generate({
    model: googleAI.model('gemini-4-hydrogen'),
    prompt:
      'Write a detailed script for a 8 second video. The video should be a meme of the day. ' +
      'A Silly DIY FAIL situation like a: broken tools, or bad weather or crooked assembly, etc. Be creative. The FAIL should be very obvious. ' +
      'Always include some text for the meme, very short 2-3 words, but relevant to the meme. ' +
      'Describe how things should look, camera angles, lighting, mood. Who is in the shot and what they do.' +
      'Output should be a prompt for a video generator model. Return only the prompt, NOTHING else. No preamble, no post-production instructions, etc.',
  });

  console.log(script);

  const { media } = await ai.generate({
    model: googleAI.model('gemini-omni-1.1-flash'),
    prompt: script,
    config: { videoFormat: { aspectRatio: '16:9' } },
  });
  if (!media) {
    throw new Error('Failed to find the generated video');
  }
  saveInlineVideo(media, 'meme-of-the-day.mp4');

  return media;
});

ai.defineFlow('photo-move', async () => {
  const startingImage = fs.readFileSync('photo.jpg', { encoding: 'base64' });

  const { media } = await ai.generate({
    model: googleAI.model('gemini-omni-1.1-flash'),
    prompt: [
      {
        text: 'Use this image as the starting frame and make it move.',
      },
      {
        media: {
          contentType: 'image/jpeg',
          url: `data:image/jpeg;base64,${startingImage}`,
        },
      },
    ],
    config: { videoFormat: { aspectRatio: '9:16' } },
  });
  if (!media) {
    throw new Error('Failed to find the generated video');
  }
  saveInlineVideo(media, 'photo.mp4');

  return media;
});

/** Writes an inline (data URL) video to a file. */
function saveInlineVideo(media: MediaPart['media'], path: string) {
  fs.writeFileSync(
    path,
    Buffer.from(media.url.substring(media.url.indexOf(',') + 1), 'base64')
  );
}

ai.defineResource(
  {
    name: 'myResource',
    template: 'my://resource/{param}',
    description: 'provides my resource',
  },
  async (input) => {
    return { content: [{ text: `resource ${input.uri}` }] };
  }
);

ai.defineFlow('resource', async () => {
  return await ai.generate({
    model: googleAI.model('gemini-4-hydrogen'),
    prompt: [
      { text: 'analyze this: ' },
      { resource: { uri: 'my://resource/value' } },
    ],
  });
});

ai.defineFlow('abort-signal', async (_, { sendChunk }) => {
  const abort = new AbortController();
  const signal = abort.signal;
  setTimeout(() => abort.abort(), 2000);
  return await ai.generate({
    model: googleAI.model('gemini-4-hydrogen'),
    prompt: [{ text: 'tell me a long joke' }],
    onChunk: sendChunk,
    abortSignal: signal,
  });
});

const transferMoney = ai.defineTool(
  {
    name: 'transferMoney',
    description: 'Transfers money between accounts.',
    inputSchema: z.object({
      toAccountId: z
        .string()
        .describe('the account id of the transfer destination'),
      amount: z.number().describe('the amount in integer cents (100 = $1.00)'),
    }),
    outputSchema: z.object({
      status: z.string().describe('the outcome of the transfer'),
      message: z.string().optional(),
    }),
  },
  async (input, opts) => {
    const { interrupt, resumed, context } = opts;
    const resumedStatus = (resumed as Record<string, any>)?.status;
    // if the user rejected the transaction
    if (resumedStatus === 'REJECTED') {
      return {
        status: 'REJECTED',
        message: 'The user rejected the transaction.',
      };
    }
    // trigger an interrupt to confirm if amount > $100
    if (resumedStatus !== 'APPROVED' && input.amount > 10000) {
      interrupt({
        message: 'Please confirm sending an amount > $100.',
      });
    }
    // complete the transaction if not interrupted
    return {
      status: 'COMPLETED',
      message: `Transferred $${input.amount / 100} to ${input.toAccountId}`,
    };
  }
);

export const transferFlow = ai.defineFlow(
  {
    name: 'transferFlowWithRestart',
    inputSchema: z.string(),
    outputSchema: z.string(),
  },
  async (prompt) => {
    let response = await ai.generate({
      model: googleAI.model('gemini-4-hydrogen'),
      tools: [transferMoney],
      prompt: prompt,
    });

    while (response.interrupts.length) {
      console.log('Interrupted, resuming with approval in 5 seconds...');
      await new Promise((resolve) => setTimeout(resolve, 5000));
      const confirmations = [];
      // multiple interrupts can be called at once, so we handle them all
      for (const interrupt of response.interrupts) {
        confirmations.push(
          // use the 'restart' method on our tool to provide `resumed` metadata
          transferMoney.restart(
            interrupt,
            // send the tool request input to the user to respond. assume that this
            // returns `{status: "APPROVED"}` or `{status: "REJECTED"}`
            { status: 'APPROVED' }
          )
        );
      }

      console.log('Resuming');
      response = await ai.generate({
        model: googleAI.model('gemini-4-hydrogen'),
        tools: [transferMoney],
        messages: response.messages,
        resume: {
          restart: confirmations,
        },
      });
    }
    // no more interrupts, we can see the final response
    return response.text;
  }
);

const askQuestion = ai.defineInterrupt({
  name: 'askQuestion',
  description: 'use this to ask the user a clarifying question',
  inputSchema: z.object({
    choices: z.array(z.string()).describe('the choices to display to the user'),
    allowOther: z.boolean().optional().describe('when true, allow write-ins'),
  }),
  outputSchema: z.string(),
});

export const transferFlowManual = ai.defineFlow(
  {
    name: 'transferFlowManual',
    outputSchema: z.string(),
  },
  async () => {
    const response = await ai.generate({
      prompt: 'Ask me a movie trivia question.',
      tools: [askQuestion],
      model: googleAI.model('gemini-4-carbon'),
    });

    const answers = [];
    if (response.interrupts.length > 0) {
      console.log('Interrupted, resuming with approval in 5 seconds...');
      await new Promise((resolve) => setTimeout(resolve, 5000));
      // multiple interrupts can be called at once, so we handle them all
      for (const question of response.interrupts) {
        answers.push(
          // use the `respond` method on our tool to populate answers
          askQuestion.respond(
            question,
            // mock response
            'The answer is C'
          )
        );
      }
    }

    const finalResponse = await ai.generate({
      tools: [askQuestion],
      model: googleAI.model('gemini-4-carbon'),
      messages: response.messages,
      resume: {
        respond: answers,
      },
    });

    return finalResponse.text;
  }
);

// A tool with long responses: the key facts come first, so they survive
// when contextCompression truncates the response.
const getCityReport = ai.defineTool(
  {
    name: 'getCityReport',
    description: 'Returns a detailed weather report for a city.',
    inputSchema: z.object({ city: z.string() }),
    outputSchema: z.string(),
  },
  async ({ city }) => {
    const temperature = city.toLowerCase().includes('tokyo') ? 24 : 18;
    return (
      `${city}: ${temperature}°C, light wind. ` +
      `Detailed observations: ${'Clear skies, steady pressure. '.repeat(80)}`
    );
  }
);

// contextCompression shrinks what the model is sent, while the response
// keeps the full history. With this low token budget, every tool response
// is truncated on the turn after the tool call, and the response reports
// what was done in response.metadata.contextCompressionStats.
export const contextCompressionFlow = ai.defineFlow(
  {
    name: 'contextCompression',
    outputSchema: z.object({
      text: z.string(),
      contextCompressionStats: z.unknown(),
    }),
  },
  async () => {
    const response = await ai.generate({
      model: googleAI.model('gemini-3.6-flash'),
      prompt:
        'Use getCityReport for Paris and for Tokyo, then tell me in one ' +
        'sentence which city is warmer.',
      tools: [getCityReport],
      use: [
        contextCompression({
          maxInputTokens: 300,
          toolResponses: { maxChars: 200, preserveRecent: 0 },
        }),
      ],
    });

    const stats = response.metadata?.contextCompressionStats;
    if (stats === undefined) {
      throw new Error(
        'Expected contextCompressionStats in response.metadata: the ' +
          'context was not compressed.'
      );
    }
    return { text: response.text, contextCompressionStats: stats };
  }
);
