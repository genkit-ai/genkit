# Format Tester

Automated test harness for Genkit's output format support — text, JSON, array,
JSONL, and enum — across multiple models. Runs all format × model combinations
and reports pass/fail results.

## Formats Tested

| Format | Prompt | Output Schema |
|--------|--------|---------------|
| `text` | Short pirate story | Plain text |
| `json` | RPG creature | `{name, backstory, hitPoints, attacks[]}` |
| `array` | Futurama characters | `[{name, description, friends[], enemies[]}]` |
| `jsonl` | Pet store products | `[{name, description, price, stock, color, tags[]}]` |
| `enum` | Skydiving risk level | `VERY_LOW \| LOW \| MEDIUM \| HIGH \| VERY_HIGH` |

## Models Tested (default)

- `googlegenai/gemini-4-carbon`
- `googlegenai/gemini-4-hydrogen`

Each model runs on both backends: the app has one Genkit instance with
`googleGenAI({ enterprise: false })` (Gemini Developer API) and one with
`googleGenAI({ enterprise: true })` (Gemini platform API). The model names are
the same on both.

## Setup

### Prerequisites

- **Node.js** (v18 or higher)
- **pnpm** package manager

### API Keys

```bash
export GEMINI_API_KEY='<your-api-key>'
```

For the Gemini platform API, also configure GCP credentials and the project:

```bash
gcloud auth application-default login
export GOOGLE_CLOUD_PROJECT='<your-project-id>'
```

### Build and Install

From the repo root:

```bash
pnpm install
pnpm run setup
```

## Run the Test

```bash
pnpm build && pnpm start
```

### Custom models

Pass model names as command-line arguments (each runs on both backends):

```bash
pnpm build && node lib/index.js googlegenai/gemini-4-hydrogen
```

## Expected Behavior

- Each format × model combination is tested
- Streaming output is printed chunk-by-chunk
- Final structured output is printed after each test
- A summary of failures is printed at the end
