# Model Tester

Automated conformance test suite that runs Genkit's built-in model tests
against both Gemini backends. Reports pass/fail/skip for each model.

## Models Tested

| Backend | Models |
|---------|--------|
| Gemini Developer API (`googleGenAI({ enterprise: false })`) | `googlegenai/gemini-4-carbon`, `googlegenai/gemini-4-hydrogen` |
| Gemini platform API (`googleGenAI({ enterprise: true })`) | `googlegenai/gemini-4-carbon`, `googlegenai/gemini-4-hydrogen` |

The app has one Genkit instance per backend; the model names are the same on
both.

## Setup

### Prerequisites

- **Node.js** (v18 or higher)
- **pnpm** package manager

### API Keys

For the Gemini Developer API:

```bash
export GEMINI_API_KEY='<your-api-key>'
```

For the Gemini platform API:

```bash
gcloud auth application-default login
export GOOGLE_CLOUD_PROJECT='<your-project-id>'
```

### Ollama (optional)

The Ollama plugin is commented out in `src/index.ts`. To test `gemma2`,
install and start Ollama, then uncomment it and add `ollama/gemma2` to the
models:

```bash
ollama serve
ollama pull gemma2
```

### Build and Install

From the repo root:

```bash
pnpm install
pnpm run setup
```

## Run the Tests

```bash
pnpm run genkit:dev
```

Or run directly:

```bash
pnpm build && pnpm start
```

## Expected Behavior

- Each model is tested against the standard conformance tests
- Results are printed with colored PASSED/FAILED/SKIPPED indicators
- Failed tests include error message and stack trace
- Process exits with code 1 if any test fails
