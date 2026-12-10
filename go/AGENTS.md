# Go Development Guidelines

## Agent Instructions

As an AI developer working on this codebase, you MUST adhere to these operational protocols:

* **Registry-First Thinking**: Genkit is built around a central registry. Always use `g.DefineX` (e.g., `g.DefineFlow`, `g.DefineTool`) for any component that should be discoverable by tools or the Dev UI.
* **Context is Mandatory**: Every Genkit function and tool execution requires a `context.Context`. Pass it through faithfully; never use `context.Background()` inside an implementation unless it is the entry point.
* **Schema Strictness**: When defining input/output types for Flows or Tools, use clear, JSON-tagged Go structs. The model uses these tags and types to understand the interface.
* **Search Before Implementing**: Many common utilities exist in `internal/base` or the root `genkit` package. Check there before implementing new JSON parsing or string manipulation logic.
* **Idiomatic Concurrency**: Prefer Go's native concurrency (goroutines/channels) but be mindful of the `context` lifecycle within long-running background tasks.

## Architecture & Patterns

* **Package Structure**:
  * Module root (package `genkit`, import path `github.com/genkit-ai/genkit-go/v2`): The primary entry point for application developers. Contains `Genkit`, flows, plugins, models, prompts, tools, embedders, resources, middleware interfaces, and functional options.
  * `action` and `action/exp` (package `actionx`): Low-level action primitives, descriptors, background operations, key/context helpers, and experimental bidirectional streaming actions for plugins and transports.
  * `status`, `logger`, `schema`, `tracing`: Focused leaf subpackages for canonical error statuses, context-scoped `slog` logging, JSON schema helpers, and pluggable tracing.
  * `tool`: In-tool runtime verbs (`tool.Interrupt`, `tool.Fail`, `tool.AttachParts`, `tool.SendChunk`), `tool.IsFailError`, and tool hints (`tool.Hints`).
  * `exp` (package `genkitx`): Experimental APIs (agents, durable streaming) with `exp/localstore` and `exp/sessionstoretest`.
  * `genkithttp` and `genkithttp/exp`: `net/http` handlers for serving actions and agents over HTTP.
  * `middleware` and `middleware/exp`: Reusable generation middleware implementations.
  * `plugins`: Independent Go modules for providers (Google AI, Vertex AI, Anthropic, Ollama, etc.).
  * `internal`: Private implementations, shared utilities, and development tools (`base`, `cmd`, `metrics`, `wire`, `fakeembedder`).
* **Constructors & Registration**:
  * **`DefineX`** (e.g., `g.DefineFlow`, `g.DefineTool`): Creates **and registers** a Genkit action with a `*Genkit` instance and returns its handle. Use this for actions that should be discoverable by the reflection API (and thus the Dev UI).
  * **`NewX`** (e.g., `genkit.NewTool`, `genkit.NewMiddlewareDesc`): Creates a component **without registering it**. Use this for plugins, dynamic creation, or testing.
  * **`RegisterX`** (e.g., `g.RegisterActions`, `g.RegisterFormatters`, `g.RegisterMiddlewares`, `g.RegisterSchema`): Registers existing actions, extensions, schemas, templates, or values on `*Genkit`.
  * **`*As[T]`** (e.g., `resp.OutputAs[T]()`, `part.InterruptAs[T]()`, `tool.ResumeDataAs[T](ctx)`, `action.ContextValueAs[T](ctx, name)`): Generic extractors that decode or return a value as `T`.
* **Options Pattern**:
  * Use functional options (e.g., `genkit.WithModel`, `genkit.WithPlugins`) for optional configuration parameters in constructors and method calls. This maintains API stability while allowing for expansion.

## Canonical Coding Patterns

### Defining a Flow
Use `g.DefineFlow` for orchestration tasks. Use typed structs for input and output to ensure schema generation.

```go
type OrderInput struct {
	ID int `json:"id"`
}

type OrderOutput struct {
	Status string `json:"status"`
}

// Define the flow
var GetOrderStatusFlow = g.DefineFlow("getOrderStatus",
	func(ctx context.Context, input *OrderInput) (*OrderOutput, error) {
		// Use genkit.Run to create a trace span for a specific step
		status, err := genkit.Run(ctx, "lookup-db", func(ctx context.Context) (string, error) {
			return "Shipped", nil 
		})
		if err != nil {
			return nil, err
		}
		return &OrderOutput{Status: status}, nil
	},
)
```

### Defining a Tool
Tools are used by models. The description is crucial as the model uses it to decide when to call the tool.

```go
type WeatherInput struct {
	Location string `json:"location"`
}

var WeatherTool = g.DefineTool("getWeather", "fetches current weather for a location",
	func(ctx context.Context, input *WeatherInput) (string, error) {
		// Implementation logic
		return "Sunny", nil
	},
)
```

### Generation with Typed Data
Use `g.GenerateData` to get structured output from a model directly into a Go struct.

```go
type Recipe struct {
	Name        string   `json:"name"`
	Ingredients []string `json:"ingredients"`
}

recipe, _, err := g.GenerateData[Recipe](ctx,
	genkit.WithModelName("googleai/gemini-flash-latest"),
	genkit.WithPrompt("Suggest a pancake recipe"),
)
```

## Code Quality & Linting

* **Modules**: The core is the module at the root (`github.com/genkit-ai/genkit-go/v2`). Each directory in `plugins/` is a module of its own (`github.com/genkit-ai/genkit-go/plugins/<name>`), and so are `plugins/internal` (test helpers only), `samples`, and `tests` (end-to-end and SDK/static-analysis tests). `go.work` joins them for development. In workspace mode `./...` matches only the module in the current directory, so name each module: `go vet ./... ./plugins/googlegenai/...`.
* **Public API only in plugins**: A plugin imports only exported core packages, never `internal/`. A helper that several plugins need goes into a public core package, or each plugin keeps its own copy.
* **Run Linting**: Always run `go vet` on each module you change, from the `go/` directory.
* **Format Code**: Run `bin/fmt` (which runs `go fmt`) to ensure code is formatted correctly.
* **Pass All Tests**: Ensure all unit tests pass in each module you change (`go test ./... ./plugins/<name>/...`). A change to the core module also runs `./tests/...`, which holds the core's SDK integration tests and static-analysis checks.
* **Tidy Modules**: After changing imports, run `GOWORK=off go mod tidy` in each changed module. CI checks that each module builds on its own.
* **Production Ready**: The objective is to produce production-grade code.
* **Shift Left**: Employ a "shift left" strategy—catch errors early.
* **Strict Typing**: Go is statically typed. Do not use `interface{}` (or `any`) unless absolutely necessary and documented.
* **No Warning Suppression**: Avoid ignoring linter warnings unless there is a compelling, documented reason.
* Group imports: standard library first, then third-party, then internal. `goimports` handles this automatically.

## Generated Files & Data Model

* **Do Not Edit Generated Files**: Files generated by tools (like protobufs or strict-type generators) should not be modified directly.
* **Do Not Edit gen.go**: `go/gen.go`, `go/exp/gen.go`, and `go/status/gen.go` are auto-generated files. **DO NOT MODIFY THEM DIRECTLY.**
* **Generator/Sanitizer**: Any necessary transformations to the core types must be applied to the generator script or the schema sanitizer.
* **Canonical Parity**: The data model MUST be identical to the JSON schema defined in the JavaScript (canonical) implementation.
* **Regenerating gen.go**: If updates to generated types are needed:
  1. Modify the Zod schemas in `genkit-tools/common/src/types/` (e.g., `model.ts` for `ToolDefinition`).
  2. Regenerate the JSON schema:

     ```bash
     cd genkit-tools && pnpm run export:schemas
     ```

  3. Regenerate the Go code:

     ```bash
     cd go && go generate .
     ```

     To point at a schema file or URL outside this repository, set `GENKIT_SCHEMA`:

     ```bash
     cd go && GENKIT_SCHEMA=https://github.com/genkit-ai/genkit/blob/<ref>/genkit-tools/genkit-schema.json go generate .
     ```

     GitHub `/blob/` and `/raw/` URLs are rewritten to `raw.githubusercontent.com` automatically. Fetching from a remote URL also writes `genkit-schema.json` locally so subsequent offline `go generate .` runs stay reproducible.

  * **Opt-In Config**: `go/schemas.yaml` lists the types generated into each package. Only types listed under `packages` are emitted.
  * **Overwrite Risk**: Do not edit `genkit-tools/genkit-schema.json` directly. It is a generated file and will be overwritten by the `export:schemas` script.

## Detailed Coding Guidelines

### Target Environment

* **Go Version**: Target Go 1.27 or newer.
* **Environment**: Use `go mod` for dependency management.

### Typing & Style

* **Syntax**:
  * Use standard Go formatting (`gofmt`).
  * Use idioms like `if err != nil` for error handling.
  * Prefer short variable names for short scopes (e.g., `i` for index, `ctx` for context).
* **Interfaces**: Define interfaces where they are used (consumer-side), not where they are implemented (producer-side).
* **Concurrency**: Use channels and goroutines for concurrency. Avoid shared mutable state where possible.
* **Comments**:
  * Use proper punctuation.
  * Start function comments with the function name.
  * Use `// TODO(issue-id): Fix this later.` format for stubs.
* Ensure that `go vet` passes without errors.

### Documentation

* **Format**: Write comprehensive GoDoc-style comments for exported packages, types, and functions.
* **Content**:
  * **Explain Concepts**: Explain the terminology and concepts used in the code to someone unfamiliar with the code.
  * **Visuals**: Prefer using diagrams if helpful to explain complex flows.
* **Required Sections**:
  * **Overview**: Description of what the package/function does.
  * **Examples**: Provide examples for complex APIs (using `Example` functions in `_test.go` files is best practice).
* **External Packages**: **Use the `go doc` command to understand type and function definitions when working with external packages.**
* **References**:
  * Please use the descriptions from genkit.dev and github.com/genkit-ai/docsite as the source of truth for the API and concepts.
  * When you are not sure about the API or concepts, please refer to the JavaScript implementation for the same.
* Keep examples in documentation and comments simple.
* Add links to relevant documentation on the Web or elsewhere in the relevant places in comments.
* Always update package comments and function comments when updating code.
* Scan documentation for every package you edit and keep it up-to-date.

### Implementation

* Always add unit tests to improve coverage. Use Genkit primitives and helper
functions instead of mocking types.
* When aiming to achieve parity the API and behavior should be identical to the JS canonical implementation.
* Always add/update samples to demonstrate the usage of the API or functionality.
* Use default input values for flows and actions to make them easier to use.
* In the samples, explain the whys, hows, and whats of the sample in the package comment so the user learns more about the feature being demonstrated. Also explain how to test the sample.
* Avoid mentioning sample specific stuff in core framework or plugin code.
* All samples are in the `samples` module. Run `GOWORK=off go mod tidy` in `samples` after a sample imports something new.
* When a plugin such as a model provider is updated or changes, please also update relevant documentation and samples.
* Avoid boilerplate comments in the code. Comments should tell why, not what.
* Always update the README.md (if exists) to match the updated code changes.
* Make sure to not leave any dead code or unused imports.

### Formatting

* **Tool**: Format code using `go fmt` (via `bin/fmt` or editor).
* **Line Length**: Go doesn't have a strict line length limit, but keep it reasonable (e.g., 80-100 characters).
* **Strings**: Wrap long lines and strings appropriately.

### Testing

* **Framework**: Use the standard `testing` package. **Do not use external assertion libraries (like `testify`) for new core code.**
  * *Note: Existing plugins may use `testify`, but prefer standard library for consistency.*
* **Assertions**: Use plain `if/else` blocks following the `want`/`got` pattern.
  * Example:

      ```go
      if got := func(); got != want {
          t.Errorf("func() = %v, want %v", got, want)
      }
      ```

  * For complex object comparisons (structs, slices, maps), use `github.com/google/go-cmp/cmp` (and `cmpopts` if needed).

      ```go
      if diff := cmp.Diff(want, got); diff != "" {
          t.Errorf("mismatch (-want +got):\n%s", diff)
      }
      ```

* **Scope**: Write comprehensive unit tests following the fail-fast approach.
* **Execution**: Run via `go test` with each changed module named (see Modules).
* **Porting**: Maintain 1:1 logic parity accurately if porting tests. Do not invent behavior.
* **Fixes**: Fix underlying code issues rather than special-casing tests.
* **Modernize**: Consider using `modernize` to update code to modern Go idioms (e.g., `slices`, `maps`) when fixing underlying issues.
* **Genkit Testing**:
  * **Test Actions Directly**: Use `flow.Run(ctx, input)` or `tool.Run(ctx, input)` to test the logic of your Genkit components.
  * **Verify Schemas**: Ensure that the `Action` returned by `DefineX` has the expected input and output schemas.
  * **Mock Models**: When testing Flows that call models, use a mock model implementation to ensure deterministic tests.
  * **Trace Inspection**: For complex flows, use tests to verify that `genkit.Run` steps are being executed as expected.

### Logging

* **Library**: Use the `logger` package-level functions (`logger.Debug(ctx, ...)`, `logger.Info`, `logger.Warn`, `logger.Error`) whenever a `context.Context` is available; they use the context's logger and let handlers correlate records with the active trace span (Dev UI, Cloud Logging). Fall back to `log/slog` only where there is no context (package init, load-time code).
* **Format**: Use structured logging keys and values. Messages are lowercase, stable phrases with no trailing punctuation; put variable data in attributes, never `fmt.Sprintf` into the message. Use `"error"` (not `"err"`) as the key for errors.
* **Levels**: `Debug` for per-request detail (spans, model turns, tool runs, middleware hooks); `Info` sparingly for one-time lifecycle events (init complete, server listening); `Warn` for misconfiguration, fallbacks, and skipped work; `Error` only where the error is not also returned to the caller (background goroutines, server handlers writing 500s). Never log-and-return the same error.

### Licensing

Include the Apache 2.0 license header at the top of each file (update year as needed):

```go
// Copyright [year] Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// SPDX-License-Identifier: Apache-2.0
```

## Git commit message guidelines

* Please draft a plain-text commit message after you're done with changes.
* Please do not include absolute file paths as links in commit messages.
* Since lines starting with `#` are treated as comments, please use a simpler format for headings.
* Add a rationale paragraph explaining the why and the what before listing all the changes.
* Please use conventional commits for the format.
* For scope, please refer to release-please configuration if available.
* Keep it short and simple.
