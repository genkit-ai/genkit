# Migrating to Genkit Go v2

This guide lists the breaking changes in Genkit Go v2 and how to update your
code for each one.

## Genkit is consolidated under `genkit.dev/genkit/v2`, and each plugin is a module

Genkit Go moves to its own repository. The core module is
`genkit.dev/genkit/v2`, and the `genkit` package is at its root.
The application-facing parts of `ai`, `core`, and `genkit` are consolidated into
`genkit`, while low-level action primitives live in `action` (and `action/exp`
for experimental bidirectional streaming) for plugin and transport authors.
Focused subpackages live directly at the module root (`action`, `status`,
`logger`, `schema`, `tracing`, `tool`, `exp`, `genkithttp`, `middleware`).

Each plugin is a separate module under `genkit.dev/genkit/plugins/`,
with its own versions. An application downloads only the dependencies of the
plugins it imports, and a plugin can have a new major version while the core
stays on v2. Each plugin's `go.mod` states the lowest core version that it
needs.

| v1 import path | v2 import path |
| --- | --- |
| `github.com/firebase/genkit/go/genkit`, `.../ai`, `.../core` (app API) | `genkit.dev/genkit/v2` (`genkit`) |
| `github.com/firebase/genkit/go/core` (actions), `.../core/api` | `genkit.dev/genkit/v2/action` (`action`) and `.../action/exp` (`actionx`) |
| `github.com/firebase/genkit/go/genkit/exp`, `.../ai/exp`, `.../core/x/streaming` | `genkit.dev/genkit/v2/exp` (`genkitx`) |
| `github.com/firebase/genkit/go/ai/exp/localstore`, `.../sessionstoretest` | `genkit.dev/genkit/v2/exp/localstore`, `.../exp/sessionstoretest` |
| `github.com/firebase/genkit/go/ai/tool` | `genkit.dev/genkit/v2/tool` |
| `github.com/firebase/genkit/go/core/status` | `genkit.dev/genkit/v2/status` |
| `github.com/firebase/genkit/go/core/logger` | `genkit.dev/genkit/v2/logger` |
| `github.com/firebase/genkit/go/core/tracing` | `genkit.dev/genkit/v2/tracing` |
| `github.com/firebase/genkit/go/plugins/middleware` | `genkit.dev/genkit/v2/middleware` |
| `github.com/firebase/genkit/go/plugins/googlegenai` (and each other plugin) | `genkit.dev/genkit/plugins/googlegenai` |

Typical imports look like:

```go
import (
	"genkit.dev/genkit/plugins/googlegenai"
	"genkit.dev/genkit/v2"
)
```

Notable renames from the package consolidation:

| v1 | v2 |
| --- | --- |
| `genkit.GenkitOption` | `genkit.InitOption` |
| `core.Func[In, Out]` | `action.Func[In, Out]` |
| `core.StreamingFunc[In, Out, Stream]` | `action.StreamingFunc[In, Out, Stream]` |
| `ai.StreamValue[Out, Stream]` | `genkit.GenerateStreamValue[Out, Stream]` |
| `ai.Operation` / `core.Operation[Out]` | `action.Operation[Out]` (`genkit.ModelOperation` is an alias for `action.Operation[*genkit.ModelResponse]`) |
| `ai.IsToolInterruptError` | `genkit.IsInterruptError(err) bool` + `genkit.InterruptErrorAs[T](err) (T, bool)` |
| `ai.ToolHints`, `ai.ToolHintsMetadataKey` | `tool.Hints`, `tool.HintsMetadataKey` |
| `ai.IsToolFailError` | Removed. Check `errors.Is(err, genkit.ErrToolFailed)` on `Generate` errors. |
| `api.Registry` | Removed. Use `*genkit.Genkit` methods directly. |
| `ai.LoadPrompt(r, dir, file, ns)` | `g.LoadPrompt(path, genkit.WithPromptNamespace(ns))` |
| `ai.LoadPromptFromFS(r, fsys, dir, file, ns)` | `g.LoadPrompt(path, genkit.WithPromptFS(fsys), genkit.WithPromptNamespace(ns))` |
| `ai.ConfigureFormats`, `ai.DefineGenerateAction`, `ai.DEFAULT_FORMATS` | Unexported; handled automatically by `genkit.Init`. |

v1 and v2 are different modules, so one binary can import both while you
migrate. They do not share a registry: an action defined with one is not
visible to the other.

## Requires Go 1.27; operations on `Genkit`, responses, and parts are methods

Genkit Go v2 requires Go 1.27 or newer and uses generic methods so that
operations on `*genkit.Genkit`, `*genkit.ModelResponse`,
`*genkit.ModelResponseChunk`, and `*genkit.Part` are methods on their receiver
rather than package-level functions.

- Every function in `package genkit` that took `g *Genkit` is now a method on
  `*genkit.Genkit`:
  - Generation and embedding: `g.Generate`, `g.GenerateText`,
    `g.GenerateData[Out]`, `g.GenerateStream`, `g.GenerateDataStream[Out]`,
    `g.GenerateWithRequest`, `g.CheckOperation[Out]`
    (infers `Out` from `op`; replaces `CheckModelOperation`),
    `g.CancelOperation[Out]`, `g.WaitOperation[Out]`, `g.Embed`.
  - Action definition (`Define*` creates and registers an action and returns
    its handle): `g.DefineFlow`, `g.DefineStreamingFlow`, `g.DefineTool`,
    `g.DefineResumableTool`, `g.DefineModel`, `g.DefineBackgroundModel`,
    `g.DefineEmbedder`, `g.DefinePrompt[In]`, `g.DefineDataPrompt[In, Out]`,
    `g.DefineResource`, `g.DefineResourceTemplate`.
  - Registration (`Register*` stores existing actions, formatters, middleware
    descriptors, schemas, partials, helpers, or values): `g.RegisterActions`,
    `g.RegisterFormatters`, `g.RegisterMiddlewares` (with `NewMiddlewareDesc`),
    `g.RegisterSchema`, `g.RegisterSchemasFor`, `g.RegisterSchemaFor[T]`,
    `g.RegisterPartial`, `g.RegisterHelper`, `g.RegisterValue`,
    `g.RegisterValueIfAbsent`.
  - Prompt loading: `g.LoadPrompt`, `g.LoadPromptDir`, and
    `g.LoadPromptFromSource` (all return `error`, using `WithPromptFS` and
    `WithPromptNamespace` instead of `LoadPromptFromFS` and
    `LoadPromptDirFromFS`).
  - Lookup and listing: `g.LookupAction`, `g.LookupModel`,
    `g.LookupBackgroundModel`, `g.LookupEmbedder`, `g.LookupTool`,
    `g.LookupPrompt`, `g.LookupDataPrompt[In, Out]`, `g.LookupMiddleware`,
    `g.LookupFormatter` (replaces `IsDefinedFormat`), `g.LookupResource`,
    `g.MatchResource` (renamed from `FindMatchingResource`), `g.LookupPlugin`,
    `g.LookupValue`, `g.ListActions`, `g.ListFlows`, `g.ListTools`,
    `g.ListPrompts`, `g.ListResources`, `g.ListValues` (`LookupBackgroundAction`
    is removed).
- `(*genkit.ModelResponse).OutputAs[Out]()` and
  `(*genkit.ModelResponseChunk).OutputAs[Out]()` replace both the untyped
  `Output(v any) error` method and `ai.OutputFrom[Out](resp)`:

  ```go
  // v1
  var joke Joke
  err := resp.Output(&joke)
  // or: joke := ai.OutputFrom[Joke](resp)

  // v2
  joke, err := resp.OutputAs[Joke]()
  ```

- `(*genkit.Part).InterruptAs[T]()` decodes interrupt data on the part directly:

  ```go
  // v2
  meta, ok := part.InterruptAs[TransferInterrupt]()
  ```

- Experimental functions in `exp` (`genkitx.DefineAgent`, `genkitx.LookupAgent`,
  `genkitx.ListAgents`, etc.) and plugin helpers stay package-level functions
  taking `g *genkit.Genkit`.

```go
// v1
flow := genkit.DefineFlow(g, "joke", func(ctx context.Context, topic string) (Joke, error) {
	joke, _, err := genkit.GenerateData[Joke](ctx, g, ai.WithPrompt("Tell a joke about %s", topic))
	return *joke, err
})

// v2
flow := g.DefineFlow("joke", func(ctx context.Context, topic string) (Joke, error) {
	joke, _, err := g.GenerateData[Joke](ctx, genkit.WithPrompt("Tell a joke about %s", topic))
	return joke, err
})
```

## Retrievers, indexers, and rerankers are removed

Genkit Go no longer has retriever, indexer, or reranker primitives. Call your
vector store's own client from a flow or a tool, and give the results to the
model as context documents.

Removed from `ai`:

- `Retriever`, `RetrieverAction`, `RetrieverFunc`, `RetrieverActionFunc`,
  `RetrieverArg`, `RetrieverRef`, `RetrieverOptions`, `RetrieverSupports`,
  `RetrieverOption`
- `NewRetriever`, `NewRetrieverAction`, `NewRetrieverRef`, `LookupRetriever`,
  `Retrieve`, `WithRetriever`, `WithRetrieverName`
- `RetrieverRequest`, `RetrieverResponse`, `RerankerRequest`,
  `RerankerResponse`, `RankedDocumentData`, `RankedDocumentMetadata`

Removed from `genkit`: `Retrieve`, `DefineRetriever`, `DefineRetrieverAction`,
and `LookupRetriever`.

Removed from `core` (v1 `core/api`): `ActionTypeRetriever` and `ActionTypeIndexer`.

Removed plugins: `alloydb`, `localvec`, `pinecone`, `weaviate`, and
`vertexai/vectorsearch`.

Changed plugins:

- `firebase`: `DefineRetriever`, `RetrieverOptions`, and `(*firebase.Firebase).Firestore`
  are removed. Use `cloud.google.com/go/firestore` directly for `FindNearest`
  queries. The Firestore session store and stream manager moved to
  `genkit.dev/genkit/plugins/googlecloud/firestore/exp`.
- `postgresql`: the plugin keeps `PostgresEngine`, its options, and the
  session store in `postgresql/exp`. `Config`, `DefineRetriever`, `Retriever`,
  `DocStore`, `InitVectorstoreTable`, the vector index methods on `Postgres`,
  and the distance strategies are removed. For AlloyDB, connect with
  `postgresql.WithPool`.

`genkit.Document`, `(*genkit.Genkit).Embed`, `genkit.WithDocs`, and `genkit.WithTextDocs`
stay for embedding only. Generation context documents (`GenerateActionRequest.Docs`,
`ModelRequest.Docs`, `ModelSupports.Context`, `DocumentOption`, `WithDocsFn`, and
`WithDocs`/`WithTextDocs` on `Generate` and prompts) are removed. To ground a
prompt in your own search, include the retrieved text in `WithSystemFn` or
`WithPromptPartsFn`:

```go
g.DefinePrompt[Question]("answer",
	genkit.WithSystemFn(func(ctx context.Context, in Question) (string, error) {
		docs, err := myStore.Search(ctx, in.Text, 5)
		if err != nil {
			return "", err
		}
		return formatReferenceMaterial(docs), nil
	}),
	// ...
)
```

## Model middleware uses `genkit.Middleware` only

The `ModelMiddleware` function type is removed. Write middleware as a
`genkit.Middleware` and attach it with `genkit.WithUse`. Its `WrapModel` hook
replaces a `ModelMiddleware`, and it can also hook the generate loop
(`WrapGenerate`) and tool calls (`WrapTool`).

| v1 | v2 |
| --- | --- |
| `ai.ModelMiddleware` | `genkit.Middleware` with a `WrapModel` hook |
| `ai.WithMiddleware(mw)` | `genkit.WithUse(mw)` |
| `ai.GenerateWithRequest(ctx, r, opts, mw, cb)` | `g.GenerateWithRequest(ctx, req, genkit.WithStreaming(cb))` (`req` is `*genkit.GenerateActionRequest`, with middleware in `req.Use`) |
| `genkit.GenerateWithRequest(ctx, g, opts, mw, cb)` | `g.GenerateWithRequest(ctx, req, genkit.WithStreaming(cb))` |
| `ai.DownloadRequestMedia(&ai.DownloadMediaOptions{...})` | `&middleware.DownloadRequestMedia{...}` from `middleware` |
| `ai.AugmentWithContextOptions` | removed; models add context documents to the prompt when they do not support them natively |

For a one-off middleware, adapt a function:

```go
// v1
logRequests := func(next ai.ModelFunc) ai.ModelFunc {
	return func(ctx context.Context, req *ai.ModelRequest, cb ai.ModelStreamCallback) (*ai.ModelResponse, error) {
		log.Printf("model request: %d messages", len(req.Messages))
		return next(ctx, req, cb)
	}
}
resp, err := genkit.Generate(ctx, g, ai.WithPrompt("hi"), ai.WithMiddleware(logRequests))

// v2
logRequests := genkit.Hooks{
	WrapModel: func(ctx context.Context, params *genkit.ModelParams, next genkit.ModelNext) (*genkit.ModelResponse, error) {
		log.Printf("model request: %d messages", len(params.Request.Messages))
		return next(ctx, params)
	},
}
resp, err := g.Generate(ctx, genkit.WithPrompt("hi"), genkit.WithUse(logRequests))
```

For inline middleware that allocates per-call state, use `genkit.MiddlewareFunc`.
To apply middleware globally to every generation, pass `genkit.WithDefaultUse` to
`genkit.Init`. To make a middleware available by name to the Developer UI and to prompt
files, define it as a struct and register it with
`g.RegisterMiddlewares(genkit.NewMiddlewareDesc(...))` or a plugin's `Middlewares`
method.

## Errors come from `status` only

The error types in `core` are removed. `status.Error` is the one error type,
and sentinels classify failures so callers match them with `errors.Is`.

| v1 | v2 |
| --- | --- |
| `core.GenkitError` | `status.Error` |
| `core.UserFacingError` | `status.Error` with `Public` set, from `status.PublicErrorf` |
| `core.NewError(core.NOT_FOUND, format, args...)` | `status.Errorf(status.ErrNotFound, format, args...)` |
| `core.NewPublicError(core.INVALID_ARGUMENT, msg, details)` | `status.PublicErrorf(status.ErrInvalidArgument, "%s", msg).WithDetails(details)` |
| `core.AsGenkitError(err)` | `status.Convert(err)`, or `status.Of(err)` for the status only |
| `core.StatusName` | `status.Name` |
| `core.INVALID_ARGUMENT`, `core.NOT_FOUND`, ... | `status.InvalidArgument`, `status.NotFound`, ... |
| `core.CodeInvalidArgument`, ..., `core.StatusNameToCode[n]` | `n.Code()` |
| `core.HTTPStatusCode(n)` | `n.HTTPCode()` |
| `core.StatusFromHTTPCode(code)` | `status.FromHTTPCode(code)` |
| `core.Status`, `core.NewStatus` | `status.Error` |
| `(*status.Error).HTTPCode` | `e.Status.HTTPCode()` |
| `(*status.Error).Source` | removed |

Behavior changes to know:

- `status.Errorf` formats like `fmt.Errorf`. Use `%w` to wrap a cause.
  `core.NewError` wrapped the last error argument even without `%w`.
- The stack is in `(*status.Error).Stack()`, not in `Details["stack"]`.
- `status.PublicMessage` no longer reads a `PublicMessage()` method from other
  error types. Return an error from `status.PublicErrorf` to send its message
  to clients.

Match a failure with `errors.Is` and a sentinel, not with the error's
message or a type assertion:

```go
// v1
var ge *core.GenkitError
if errors.As(err, &ge) && ge.Status == core.NOT_FOUND { ... }

// v2
if errors.Is(err, status.ErrNotFound) { ... }       // any NOT_FOUND
if errors.Is(err, genkit.ErrModelNotFound) { ... }  // a missing model only
```

Define your own sentinels with `Subtype`. They keep the parent's status, so
callers can match either one:

```go
var ErrQuotaExceeded = status.ErrResourceExhausted.Subtype("quota exceeded")

return status.Errorf(ErrQuotaExceeded, "tenant %q is over its daily limit", tenant)
```

## `genkit.Init` returns an error

`genkit.Init` returns `(*Genkit, error)` and no longer panics. It returns an
error for a bad option, a plugin whose `Init` fails (a missing API key, for
example), a duplicate registration, a prompt file that cannot be read or
parsed, and a reflection server that cannot start. A panic during
initialization also comes back as an error. `genkit.MustInit` keeps the v1
behavior and panics instead.

```go
// v1
g := genkit.Init(ctx, genkit.WithPlugins(&googlegenai.GoogleAI{}))

// v2
g, err := genkit.Init(ctx, genkit.WithPlugins(&googlegenai.GoogleGenAI{}))
if err != nil {
	log.Fatal(err)
}

// v2, in tests and programs that cannot run without Genkit
g := genkit.MustInit(ctx, genkit.WithPlugins(&googlegenai.GoogleGenAI{}))
```

The prompt loaders are consolidated to three methods that return `error` and
take `WithPromptFS` and `WithPromptNamespace` options (`WithPromptNamespace`
also works on `Init`):

| v1 | v2 |
| --- | --- |
| `genkit.LoadPromptDir(g, dir, ns)` | `err := g.LoadPromptDir(dir, genkit.WithPromptNamespace(ns))` |
| `genkit.LoadPromptDirFromFS(g, fsys, dir, ns)` | `err := g.LoadPromptDir(dir, genkit.WithPromptFS(fsys), genkit.WithPromptNamespace(ns))` |
| `p := genkit.LoadPrompt(g, path, ns)` (nil on failure) | `err := g.LoadPrompt(path, genkit.WithPromptNamespace(ns))` |
| `ai.LoadPromptFromFS(r, fsys, dir, file, ns)` | `err := g.LoadPrompt(filePath, genkit.WithPromptFS(fsys), genkit.WithPromptNamespace(ns))` |
| `p, err := genkit.LoadPromptFromSource(g, src, name, ns)` | `err := g.LoadPromptFromSource(src, name, genkit.WithPromptNamespace(ns))` |

A prompt or partial file that cannot be read or parsed used to be logged and
skipped. Now the directory loaders, and so `Init`, stop and return an error
that names the file.

## `genkit.Init` does not install signal handlers; close with `Close` or `Shutdown`

In v1, `genkit.Init` called `signal.NotifyContext(ctx, os.Interrupt, syscall.SIGTERM)`
and discarded the cancel function, leaking a signal watcher per call and
intercepting process signals behind the caller's back. It also tied the
reflection server's lifetime to the `Init` context and shut it down in an
unawaited goroutine.

In v2, `Init` does not touch OS signals and uses `ctx` only for startup (plugin
initialization and initial reflection bind or dial). Manage signals in `main`
and call `Close` (5-second drain) or `Shutdown(ctx)` to drain the reflection
server and remove its runtime discovery file before exit.

```go
// v1: Init intercepted SIGINT/SIGTERM and tied reflection to ctx
ctx := context.Background()
g := genkit.Init(ctx, genkit.WithPlugins(&googlegenai.GoogleAI{}))

// v2: main owns signals; Close/Shutdown owns reflection teardown
ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
defer stop()

g, err := genkit.Init(ctx, genkit.WithPlugins(&googlegenai.GoogleGenAI{}))
if err != nil {
	log.Fatal(err)
}
defer g.Close()
```

Programs that relied on canceling the `Init` context to stop the reflection
server (such as tests) should call `g.Close()` or `g.Shutdown(ctx)` instead.

## `Plugin.Init` returns an error

For plugin authors. `genkit.Plugin.Init` returns `([]action.Any, error)`, and
`genkit.Init` fails with that error, naming the plugin. Report configuration
problems as errors, not panics.

```go
// v1
func (p *MyPlugin) Init(ctx context.Context) []api.Action {
	if p.APIKey == "" {
		panic("myplugin: APIKey is required")
	}
	return []api.Action{p.newModel()}
}

// v2
func (p *MyPlugin) Init(ctx context.Context) ([]action.Any, error) {
	if p.APIKey == "" {
		return nil, errors.New("myplugin: APIKey is required")
	}
	return []action.Any{p.newModel()}, nil
}
```

A plugin that wraps another plugin, such as one built on
`compat_oai.OpenAICompatible`, checks the error of the inner `Init`.

Every plugin in this module returns its configuration errors from `Init`. Code
that recovered a panic from a direct call to a plugin's `Init` checks the
returned error instead.

## `DynamicPlugin.ListActions` returns an error

For plugin authors. `genkit.DynamicPlugin.ListActions` returns
`([]action.Desc, error)`. Return a failed listing (an unreachable server, a
rejected key) as an error rather than logging it and returning nothing. The
Dev UI's action list logs the error once per run of failures and still shows
the actions of the other plugins. Descriptors returned together with an error
are still listed, so a plugin can describe the actions it knows without the
server.

```go
// v1
func (p *MyPlugin) ListActions(ctx context.Context) []api.ActionDesc {
	ids, err := p.client.ListModels(ctx)
	if err != nil {
		logger.Error(ctx, "unable to list models", "error", err)
		return nil
	}
	return p.describe(ids)
}

// v2
func (p *MyPlugin) ListActions(ctx context.Context) ([]action.Desc, error) {
	ids, err := p.client.ListModels(ctx)
	if err != nil {
		return nil, err
	}
	return p.describe(ids), nil
}
```

`compat_oai.ListChatActions` and `compat_oai.ListModelActions` also return
`([]action.Desc, error)`.

`ResolveAction` is unchanged. It only builds the action, has no context, and
must not call the network. The provider decides whether an ID exists when the
action runs, with the request's context.

## Evaluators are removed

The evaluator primitive and the `evaluators` plugin are deleted. Go
applications no longer register evaluators for the Dev UI or `genkit eval`.
Score model output in your own code or test harness, for example with a flow
that calls a model as the judge.

Removed: `ai.Evaluator`, `ai.EvaluatorAction`, `ai.EvaluatorRef`,
`ai.EvaluatorArg`, `ai.EvaluatorOptions`, `ai.EvaluatorFunc`,
`ai.BatchEvaluatorFunc`, the request, response, and score types,
`ai.NewEvaluator*`, `ai.NewBatchEvaluator*`, `ai.LookupEvaluator`,
`ai.Evaluate`, `ai.EvaluatorOption`, `ai.WithEvaluator`,
`ai.WithEvaluatorName`, `ai.WithDataset`, `ai.WithID`,
`genkit.DefineEvaluator*`, `genkit.DefineBatchEvaluator*`,
`genkit.LookupEvaluator`, `genkit.Evaluate`, `api.ActionTypeEvaluator`, and
`plugins/evaluators`.

## Typed constructors take the plain names

The constructors that pass a primitive's config to its function as a typed
value were added next to the untyped ones under longer names. The untyped
constructors are removed, and the typed ones take their names.

| v1 (removed) | v1 typed form | v2 |
| --- | --- | --- |
| `genkit.DefineModel` | `genkit.DefineModelAction` | `(*genkit.Genkit).DefineModel` |
| `genkit.DefineBackgroundModel` | `genkit.DefineBackgroundModelAction` | `(*genkit.Genkit).DefineBackgroundModel` |
| `genkit.DefineEmbedder` | `genkit.DefineEmbedderAction` | `(*genkit.Genkit).DefineEmbedder` |
| `ai.NewModel` | `ai.NewModelAction` | `genkit.NewModel` |
| `ai.NewBackgroundModel` | `ai.NewBackgroundModelAction` | `genkit.NewBackgroundModel` |
| `ai.NewEmbedder` | `ai.NewEmbedderAction` | `genkit.NewEmbedder` |
| `ai.ModelFunc` | `ai.ModelActionFunc[Config]` | `genkit.ModelFunc[Config]` |
| `ai.StartModelOpFunc` | `ai.BackgroundModelActionFunc[Config]` | `genkit.BackgroundModelFunc[Config]` |
| `ai.EmbedderFunc` | `ai.EmbedderActionFunc[Config]` | `genkit.EmbedderFunc[Config]` |
| `core.NewAction` | `core.NewActionOf` | `action.New` |
| `core.NewStreamingAction` | `core.NewStreamingActionOf` | `action.NewStreaming` |
| `core.NewBackgroundAction` | `core.NewBackgroundActionOf` | `action.NewBackground` |
| `core.NewBidiAction` | `core.NewBidiActionOf` | `actionx.NewBidi` |

Code that already uses the typed forms only renames them. Code on the untyped
forms adds a config parameter. `Config` is inferred from the function, and
`any` keeps the v1 behavior: the function gets the config as sent and reads it
from the request as before.

```go
// v1
genkit.DefineModel(g, "acme/echo", nil,
	func(ctx context.Context, req *ai.ModelRequest, cb ai.ModelStreamCallback) (*ai.ModelResponse, error) {
		...
	})

// v2, config untyped as before
g.DefineModel("acme/echo", nil,
	func(ctx context.Context, req *genkit.ModelRequest, _ any, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		...
	})

// v2, config typed and validated against its schema
g.DefineModel("acme/echo", nil,
	func(ctx context.Context, req *genkit.ModelRequest, cfg EchoConfig, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		...
	})
```

The action constructors take the action type first and an options struct:

```go
// v1
core.NewAction(name, atype, metadata, inputSchema, fn)
core.NewBackgroundAction(name, atype, metadata, startFn, checkFn, cancelFn)

// v2
action.New(atype, name, &action.Options{Metadata: metadata, InputSchema: inputSchema}, fn)
action.NewBackground(atype, name, &action.BackgroundOptions[In, Out]{
	Metadata: metadata, Check: checkFn, Cancel: cancelFn,
}, startFn)
```

## Model, embedder, and tool arguments are sealed

`genkit.ModelArg`, `genkit.EmbedderArg`, and `genkit.ToolArg` each carry an unexported
marker method, so only the models, embedders, tools, and references of the
`genkit` package satisfy them. In v1 all three were `interface{ Name() string }`,
so any model, embedder, or tool fit any of them: passing a model to
`WithTools` compiled and failed at generation time with a "not found"
error. It is now a compile error.

`ai.ToolRef` is renamed to `genkit.ToolArg` to match the other two.

```go
// v1: compiles, fails when generating
genkit.Generate(ctx, g, ai.WithTools(myModel))

// v2: does not compile
// cannot use myModel (variable of type *genkit.Model) as genkit.ToolArg value
```

## Prompts are one generic type

The `ai.Prompt` interface and the `ai.DataPrompt[In, Out]` struct are merged
into one generic type, `genkit.Prompt[In, Out, Stream]`. Two aliases name its
shapes, and the constructor sets `Stream`, so code never writes it:

```go
type genkit.TextPrompt[In any]      = genkit.Prompt[In, string, *genkit.ModelResponseChunk]
type genkit.DataPrompt[In, Out any] = genkit.Prompt[In, Out, Out]
```

| v1 | v2 |
| --- | --- |
| `genkit.DefinePrompt(g, name, ...)` returns `ai.Prompt` | `g.DefinePrompt[In](name, ...)` returns `*genkit.TextPrompt[In]` |
| `genkit.LookupPrompt(g, name)` returns `ai.Prompt` | `g.LookupPrompt(name)` returns `*genkit.TextPrompt[any]` |
| `genkit.LoadPrompt`, `genkit.LoadPromptFromSource` return `ai.Prompt` | `g.LoadPrompt`, `g.LoadPromptFromSource` return `error`; look up with `g.LookupPrompt` or `g.LookupDataPrompt[In, Out]` |
| `ai.AsDataPrompt[In, Out](p)` | `g.LookupDataPrompt[In, Out](name)` |
| `ai.WithInput(v)` | the `input` parameter of `Execute`, `ExecuteStream`, and `Render` |

The input is a parameter, and `Execute` returns the output first, for every
prompt:

```go
// v1
p := genkit.DefinePrompt(g, "greeting",
	ai.WithInputType(Greeting{}),
	ai.WithPrompt("Write a {{style}} greeting for {{name}}."),
)
resp, err := p.Execute(ctx, ai.WithInput(Greeting{Name: "Ana", Style: "formal"}))
fmt.Println(resp.Text())

// v2
p := g.DefinePrompt[Greeting]("greeting",
	genkit.WithPrompt("Write a {{style}} greeting for {{name}}."),
)
text, resp, err := p.Execute(ctx, Greeting{Name: "Ana", Style: "formal"})
fmt.Println(text)
```

`DefinePrompt` needs its type parameter. Use `any` to keep a prompt untyped, and
pass `nil` as the input of a prompt that takes none:
`p.Execute(ctx, nil, genkit.WithModelName(...))`.

Behavior that changes:

- **The input schema comes from `In`** when no input schema option is given.
  An interface type such as `any` leaves the input untyped. `In` must be a
  struct, a pointer to one, or a map with string keys, and other types panic
  where the prompt is defined. The zero value of `In` is not a default input;
  `genkit.WithInputType` still sets one.
- **A text `ExecuteStream` fills `Output`** on the `Done` value with the
  response text. Its chunks are still the raw `*genkit.ModelResponseChunk`.
- **An option in the input position is an error.** On a prompt whose `In` is
  an interface type, `p.Execute(ctx, genkit.WithConfig(c))` compiles. It returns
  an `INVALID_ARGUMENT` error, not a request rendered from the option.
- **A data prompt keeps the `GenerateData` rules**: a blocked response is an
  error, and a response with no text yields the zero value. A text prompt
  returns the response text as `GenerateText` does.
- **`WithUse` on `Execute` adds middleware.** It runs inside the middleware
  the prompt was defined with, which still applies. In v1 it replaced the
  prompt's middleware, so a caller could drop a guard such as a tool approval.
- **The definition options are not fields.** v1's `*ai.DataPrompt` exposed
  them as promoted fields, such as `p.Model` and `p.Tools`. Read a prompt's
  definition with `p.Desc()`.

## Tools take a `context.Context`, and `ToolContext` is removed

A tool function takes a plain `context.Context`. The verbs in package
`tool` act on the running call through it, so `ai.ToolContext` and the
deprecated tool API around it are removed.

```go
// v1
genkit.DefineTool(g, "getWeather", "Gets the weather",
	func(ctx *ai.ToolContext, in WeatherInput) (string, error) { ... })

// v2
g.DefineTool("getWeather", "Gets the weather",
	func(ctx context.Context, in WeatherInput) (string, error) { ... })
```

Inside a tool:

| v1 | v2 |
| --- | --- |
| `ctx.Interrupt(&ai.InterruptOptions{Metadata: m})`, `ai.InterruptWith(ctx, v)` | `tool.Interrupt(ctx, v)` |
| `ctx.IsResumed()`, `ctx.Resumed`, `ai.IsToolResumed(ctx)` | `resume, ok := tool.ResumeDataAs[T](ctx)`, or a resume parameter with `(*genkit.Genkit).DefineResumableTool` |
| `ai.ResumedValue[T](ctx, key)` | `tool.ResumeDataAs[T](ctx)` with a struct that names the fields |
| `ctx.OriginalInput`, `ai.OriginalInputAs[T](ctx)` | `tool.OriginalInputAs[T](ctx)` |
| a `*ai.MultipartToolResponse` from `genkit.DefineMultipartTool` | `tool.AttachParts(ctx, parts...)` and `tool.AttachMetadata(ctx, m)` from any tool |

`tool.AttachMetadata` is new. It sets the response metadata that a multipart
tool returned in v1, and it merges across calls, a later key replacing an
earlier one.

```go
// v1
genkit.DefineMultipartTool(g, "chart", "Draws a chart",
	func(ctx *ai.ToolContext, in ChartInput) (*ai.MultipartToolResponse, error) {
		return &ai.MultipartToolResponse{
			Output:   "drawn",
			Content:  []*ai.Part{ai.NewMediaPart("image/png", png)},
			Metadata: map[string]any{"source": "plotter"},
		}, nil
	})

// v2
g.DefineTool("chart", "Draws a chart",
	func(ctx context.Context, in ChartInput) (string, error) {
		tool.AttachParts(ctx, genkit.NewMediaPart("image/png", png))
		tool.AttachMetadata(ctx, map[string]any{"source": "plotter"})
		return "drawn", nil
	})
```

The output schema now comes from the output type, as for any tool.

On the caller side, the verbs that answer an interrupt are on the part or on
the claimed call, and `genkit.WithResume` takes both kinds of part:

| v1 | v2 |
| --- | --- |
| `t.Restart(part, &ai.RestartOptions{...})`, `t.RestartWith(part, ...)` | `call, _ := t.Interrupted(part)` then `call.Restart(resume)` or `call.RestartWithInput(in, resume)`; or `part.ToToolRestart(resume)` |
| `t.Respond(part, out, ...)`, `t.RespondWith(part, out, ...)` | `call.Respond(out)`, or `part.ToToolResponse(out)` |
| `ai.WithToolRestarts(parts...)`, `ai.WithToolResponses(parts...)` | `genkit.WithResume(parts...)` |

Also removed: `genkit.DefineToolWithInputSchema` and
`ai.NewToolWithInputSchema` (use `DefineTool` or `NewTool` with
`genkit.WithInputSchema` and `In = any`), `ai.MultipartToolFunc`, the `ai.ToolDef`
alias (use `genkit.Tool`), the `Respond` and `Restart` methods of the v1
`ai.Tool` interface, and the option types `ai.InterruptOptions`,
`ai.RestartOptions`, `ai.RespondOptions`, `ai.RestartWithOption`,
`ai.RespondWithOption`, `ai.WithNewInput`, `ai.WithResumedMetadata`, and
`ai.WithResponseMetadata`.

## `RunJSON` returns the run's trace and span IDs

For code that runs actions through `action.Any`. `RunJSON` returns an
`action.RunResult` value, which has the output in `Output` and the run's
`TraceID` and `SpanID`. `RunJSONWithTelemetry` and `api.ActionRunResult`,
which it returned, are removed. `actionx.AnyBidi.RunBidiJSON` returns
`action.RunResult` too. This applies to each action type, such as `action.Action`,
`genkit.Flow`, and the model, embedder, and tool types.

```go
// v1
out, err := act.RunJSON(ctx, input, nil)
res, err := act.RunJSONWithTelemetry(ctx, input, nil)
traceID := res.TraceId

// v2
res, err := act.RunJSON(ctx, input, nil)
out, traceID := res.Output, res.TraceID
```

When `RunJSON` returns an error, the result still holds the trace and span
IDs if the run started, and the output if the action returned output together
with its error. `actionx.Bidi.RunBidi` also returns that output with its
error, the same as `Run`.

## Explicit context caching is removed

`(*ai.Message).WithCacheTTL` and `(*ai.Message).WithCacheName` are removed,
and so is the `googlegenai` code that created, reused, and named Gemini cache
resources for them. Responses no longer carry `"cache"` message metadata.

Gemini 2.5 and newer models cache repeated prompt prefixes on their own
(implicit caching), with no code and no storage charge. Keep the stable content
at the front of the prompt and read the hit from
`resp.Usage.CachedContentTokens`. Delete the calls:

```go
// v1
ai.WithMessages(ai.NewUserTextMessage(largeContent).WithCacheTTL(300))

// v2
genkit.WithMessages(genkit.NewUserTextMessage(largeContent))
```

The `cachedContent` field of `genai.GenerateContentConfig` is still rejected
with `INVALID_ARGUMENT`.

## Models, embedders, tools, and resources are concrete types

The primitives are exported structs with the plain names, and the interfaces
of the same names are removed. Constructors and lookups return the structs.
Each one implements `action.Any`, so it goes to `g.RegisterActions` or a
plugin's `Init` result without a type assertion.

| v1 interface | v1 concrete type | v2 |
| --- | --- | --- |
| `ai.Model` | `*ai.ModelAction` | `*genkit.Model` |
| `ai.BackgroundModel` | `*ai.BackgroundModelAction` | `*genkit.BackgroundModel` |
| `ai.Embedder` | `*ai.EmbedderAction` | `*genkit.Embedder` |
| `ai.Resource` | (unexported) | `*genkit.Resource` |
| `ai.Tool` | `*ai.ToolAction[In, Out]` | `*genkit.Tool[In, Out]` |
| | `*ai.ResumableToolAction[In, Out, Res]` | `*genkit.ResumableTool[In, Out, Res]` |

`Tool` and `ResumableTool` are generic, so a list of tools with different
types needs a view without type parameters. That view is the `genkit.AnyTool`
interface. `(*genkit.Genkit).LookupTool`, `(*genkit.Genkit).ListTools`, `genkit.Hooks.Tools`, and
`genkit.ToolParams.Tool` use it. `AnyTool` has no `Register` method. A tool
from a lookup is registered already, and generation registers the tools passed
to `genkit.WithTools` and `genkit.Hooks.Tools` itself.

```go
// v1
var m ai.Model = genkit.LookupModel(g, "googleai/gemini-flash-latest")
action, ok := m.(api.Action)

// v2
var m *genkit.Model = g.LookupModel("googlegenai/gemini-flash-latest")
var act action.Any = m // no assertion needed
```

A lookup that finds nothing returns a nil pointer. Passing it to
`genkit.WithModel` or `genkit.WithEmbedder` acts as if no model or embedder was set,
the same as the nil interface did in v1.

## The primitives do not expose their core action

A model, background model, embedder, resource, prompt, or flow holds its
`action.Action` in an unexported field. The methods that each type declares are
its full API, and the package documentation shows all of them. These changes
follow:

- `genkit.Flow` has no `Action` field. Use `Run` or `Stream` on the flow, and
  `Name`, `Desc`, or `RunJSON` where the flow is an `action.Any`.
- The three-argument `Run(ctx, input, cb)` is removed from the model,
  background model, and embedder types. Use the method of the type:

| v1 | v2 |
| --- | --- |
| `(*ai.ModelAction).Run(ctx, req, cb)` | `(*genkit.Model).Generate(ctx, req, cb)` |
| `(*ai.EmbedderAction).Run(ctx, req, nil)` | `(*genkit.Embedder).Embed(ctx, req)` |
| `(*ai.BackgroundModelAction).Run(ctx, req, nil)` | `(*genkit.BackgroundModel).Start(ctx, req)` |
| `flow.Action.Run(ctx, input, cb)` | `flow.Stream(ctx, input)` |

## `core/api` is split into `action` and `genkit`

The low-level action types from `core` and `core/api` move to `action` (and
experimental bidirectional actions to `action/exp`, package `actionx`), while
plugin interfaces and application primitives live in `genkit`.

| v1 | v2 |
| --- | --- |
| `api.Action` | `action.Any` |
| `api.BidiAction` | `actionx.AnyBidi` |
| `core.ActionOptions`, `core.BackgroundAction`, `core.BackgroundActionOptions` | `action.Options`, `action.Background`, `action.BackgroundOptions` |
| `core.BidiAction`, `core.BidiActionOptions` | `actionx.Bidi`, `actionx.BidiOptions` |
| `api.Plugin`, `api.DynamicPlugin` | `genkit.Plugin`, `genkit.DynamicPlugin` |
| `api.Registry` | Removed. Use `*genkit.Genkit`. |
| `api.ActionDesc`, `api.ActionType`, `api.ActionType*` constants | `action.Desc`, `action.Type`, `action.Type*` constants |
| `api.KeyFromName`, `api.NewKey`, `api.ParseKey`, `api.NewName`, `api.ParseName` | Same names in `action` |
| `api.RunResult` | `action.RunResult` |
| `api.BidiJSONOptions`, `api.BidiJSONConnection` | Same names in `action/exp` (`actionx`) |
| `api.Registerable` | Removed. `(*genkit.Genkit).RegisterActions` takes `...action.Any`. |
| `api.Environment`, `api.CurrentEnvironment`, `api.EnvironmentDev`, `api.EnvironmentProd` | Removed. Read the `GENKIT_ENV` environment variable: `os.Getenv("GENKIT_ENV") == "dev"`. |
| `api.DefaultModelKey`, `api.PromptDirKey`, `api.ExperimentalKey` | Removed. Use `genkit.WithDefaultModel` / `genkit.WithDefaultModelName`, `genkit.WithPromptDir`, and `genkit.WithExperimental`. |

```go
// v1
import "github.com/firebase/genkit/go/core/api"

func (p *MyPlugin) Init(ctx context.Context) []api.Action { ... }
// v2
import "genkit.dev/genkit/v2/action"

func (p *MyPlugin) Init(ctx context.Context) ([]action.Any, error) { ... }
```

## Actions are registered through `(*genkit.Genkit).RegisterActions`

The `Register(r)` method is removed from `action.Action`, `Flow`, `action.Background`,
`actionx.Bidi`, the AI primitives, `genkitx.Agent`, `genkitx.AgentHandle`, and
`MiddlewareDesc`. Registration goes through the Genkit instance, so the
registry is not part of each type's API.

```go
// v1
model := ai.NewModel("myplugin/model", opts, fn)
model.Register(r) // r is an api.Registry
// v2
model := genkit.NewModel("myplugin/model", opts, fn)
g.RegisterActions(model)
```

A middleware descriptor is not an action. Register one with
`g.RegisterMiddlewares(genkit.NewMiddlewareDesc(...))`, or return it from a
plugin's `Middlewares` method.

`g.RegisterActions` panics for a type of your own that embeds a Genkit
primitive, such as a struct that embeds a `*genkit.Flow` to override `RunJSON`.
In v1 the promoted `Register` registered the embedded primitive and dropped the
type's own methods without an error. Register the primitive itself, or
implement `action.Any` without embedding one.

An agent from `genkitx.NewCustomAgent` goes to `g.RegisterActions`, which also
registers its snapshot companions and makes the instance available to the
agent through `genkit.FromContext`. Register a remote agent with
`genkitx.DefineRemoteAgent(g, name, url, ...)` instead of
`genkitx.NewRemoteAgent(name, url, ...).Register(r)`. A handle from
`genkitx.LookupAgent` or `Agent.Handle` names an agent that is registered already.

These other changes make the action API smaller:

- `core.Middleware`, `core.Middlewares`, and `core.ChainMiddleware` are
  removed. Wrap the function yourself, or use `genkit.Middleware` for model calls.
- `core.ResolveActionFor` and `core.ResolveBidiActionFor` are removed. Use a
  typed lookup such as `g.LookupModel`, which also resolves an action
  that a dynamic plugin has not loaded yet. `g.LookupAction` with a key
  from `action.KeyFromName` finds only actions that are registered already.

## Resources use split static/template constructors and functional options

`ai.ResourceOptions` is removed. Static URI resources and URI template
resources have distinct constructors taking variadic `genkit.ResourceOption`
arguments (`genkit.WithDescription`, `genkit.WithMetadata`), matching tools and prompts:

```go
// v1
genkit.DefineResource(g, "about", &ai.ResourceOptions{
	URI:         "app://about",
	Description: "About this app.",
}, fn)
genkit.DefineResource(g, "page", &ai.ResourceOptions{
	Template: "app://pages/{id}",
}, fn)

// v2
g.DefineResource("about", "app://about", fn, genkit.WithDescription("About this app."))
g.DefineResourceTemplate("page", "app://pages/{id}", fn)
```

Other resource changes:

- `g.MatchResource(uri)` (renamed from `genkit.FindMatchingResource`) returns
  `*genkit.Resource` (`nil` when none matches) instead of
  `(*ai.Resource, *ai.ResourceInput, error)`, because
  `(*genkit.Resource).Execute` now validates the URI and extracts template
  variables automatically.
- `(*genkit.Resource).ExtractVariables` returns `(map[string]string, bool)` instead
  of `(map[string]string, error)`.
- `g.LookupResource` is added, `g.ListResources` returns resources
  sorted by name, and `*genkit.Resource` exposes `URI()`, `Template()`, and
  `Description()`.
- `genkit.WithResources` accepts `...genkit.ResourceArg` (`*genkit.Resource`,
  `genkit.ResourceName`, or `genkit.ResourceSet`), and works across `Generate`,
  `GenerateWithRequest`, `DefinePrompt`, and `Prompt.Execute`.
- Missing resources report `genkit.ErrResourceNotFound` (`status.ErrNotFound`).

## Flow steps take a context, and `FlowStreamValue` replaces `StreamingFlowValue`

`genkit.Run` passes the step's context to the function, and
`RunWithContext`, which did that before, is removed. Work started with that
context nests under the step in the trace.

```go
// v1
out, err := genkit.Run(ctx, "clean", func() (string, error) { ... })
file, err := genkit.RunWithContext(ctx, "upload", func(ctx context.Context) (*File, error) { ... })

// v2
out, err := genkit.Run(ctx, "clean", func(ctx context.Context) (string, error) { ... })
file, err := genkit.Run(ctx, "upload", func(ctx context.Context) (*File, error) { ... })
```

`core.StreamingFlowValue` is renamed `genkit.FlowStreamValue`, to match
`genkit.ModelStreamValue`, and its `Stream` field is renamed `Chunk`, to match
`genkit.GenerateStreamValue`. Both `FlowStreamValue` and `GenerateStreamValue`
are yielded by value (`iter.Seq2[V, error]`) instead of pointer:

```go
// v1
for v, err := range flow.Stream(ctx, input) {
	if !v.Done {
		fmt.Print(v.Stream)
	}
}

// v2
for v, err := range flow.Stream(ctx, input) {
	if !v.Done {
		fmt.Print(v.Chunk)
	}
}
```

## Deprecated APIs are removed

The deprecated functions, methods, and types are removed. Each row names
the replacement that the deprecation notice gave.

| Removed | Use |
| --- | --- |
| `genkit.DefineFormat(g, name, f)` | `g.RegisterFormatters(f)`, which takes the name from `f.Name()` |
| `core.ActionDef`, `core.BackgroundActionDef` | `action.Action`, `action.Background` |
| `core.LookupActionFor` | `g.LookupAction(action.KeyFromName(typ, name))` with a type assertion, or a typed lookup such as `g.LookupModel` |
| `tracing.TracerProvider()`, `tracing.Tracer()` | Your own OpenTelemetry setup: `otel.SetTracerProvider`, `otel.GetTracerProvider().Tracer(...)` |
| `tracing.WriteTelemetryImmediate`, `WriteTelemetryBatch`, `WriteTelemetryRealtime` | `tracing.SetInstrumentation(&tracing.OTelInstrumentation{}, tracing.NewDirectTelemetryInstrumentation(client))` |
| `(*anthropic.Anthropic).DefineModel`, `(*compat_oai/anthropic.Anthropic).DefineModel`, `(*openai.OpenAI).DefineModel`, `(*googlegenai.GoogleAI).DefineModel`, `(*googlegenai.VertexAI).DefineModel` | An entry in the plugin's `Models` field |
| `(*openai.OpenAI).DefineEmbedder`, `(*googlegenai.GoogleAI).DefineEmbedder`, `(*googlegenai.VertexAI).DefineEmbedder` | An entry in the plugin's `Embedders` field |
| `anthropic.Model`, `(*compat_oai/anthropic.Anthropic).Model`, `(*openai.OpenAI).Model`, `(*compat_oai.OpenAICompatible).Model`, `googlegenai.GoogleAIModel`, `googlegenai.VertexAIModel` | `genkit.WithModelName("provider/id")`, the plugin's `ModelRef`, or `g.LookupModel` |
| `(*openai.OpenAI).Embedder`, `(*compat_oai.OpenAICompatible).Embedder`, `googlegenai.GoogleAIEmbedder`, `googlegenai.VertexAIEmbedder` | `genkit.WithEmbedderName("provider/id")`, `openai.NewEmbedderRef`, or `g.LookupEmbedder` |
| `anthropic.IsDefinedModel`, `(*compat_oai.OpenAICompatible).IsDefinedModel`, `IsDefinedEmbedder`, `(*googlegenai.GoogleAI).IsDefinedEmbedder`, `(*googlegenai.VertexAI).IsDefinedEmbedder` | Nothing. Configure capabilities through `Models` and `Embedders`. |
| `googlegenai.GoogleAIModelRef(id, cfg)`, `googlegenai.VertexAIModelRef(id, cfg)` | `googlegenai.ModelRef(id, cfg)` |
| `openai.EmbedderRef` (struct) | `openai.NewEmbedderRef(id, cfg)` |
| `(*compat_oai.OpenAICompatible).DefineModel(provider, id, opts)` | `NewModel(id, opts)`, which takes the provider from the plugin |
| `(*compat_oai.OpenAICompatible).DefineEmbedder(provider, id, opts)` | `NewEmbedder(id, opts)` |
| `(*compat_oai.ModelGenerator).WithConfig(cfg)` | `WithParams(openai.ChatCompletionNewParams)` |

The Mistral models of `plugins/vertexai/modelgarden` now come from
`NewModel`, so the framework validates their config against
`openai.ChatCompletionNewParams` before the request. The camelCase map keys
that `WithConfig` renamed, such as `topP`, are not renamed. Use the SDK field
names, such as `top_p`.

## Format handlers are one interface, and generation does not rewrite output

`ai.FormatHandler` and `ai.StreamingFormatHandler` are merged into one
interface. The old `ParseMessage`, which returned a rewritten message, is
removed, and `ParseOutput` is renamed `ParseMessage`, to match `ParseChunk`:

```go
// v1
type FormatHandler interface {
	ParseMessage(message *Message) (*Message, error)
	Instructions() string
	Config() ModelOutputConfig
}
type StreamingFormatHandler interface {
	ParseOutput(message *Message) (any, error)
	ParseChunk(chunk *ModelResponseChunk) (any, error)
}

// v2
type FormatHandler interface {
	Instructions() string
	Config() ModelOutputConfig
	ParseMessage(message *Message) (any, error)
	ParseChunk(chunk *ModelResponseChunk) (any, error)
}
```

A custom handler renames `ParseOutput` to `ParseMessage` and deletes its old
`ParseMessage`.

Generation no longer changes the model's message. In v1 the `json` format
replaced the text with one JSON part with the markdown fence removed, and the
`enum` format replaced it with the clean enum value. In v2 `resp.Text()` is the
text the model wrote, and `resp.Output` parses it as before. As in JS, the
output is checked only on the final turn and only when the request has an
output schema: a `ParseMessage` error then fails generation with
`ErrInvalidOutput`. The `json` format with no schema no longer rejects text that
is not valid JSON.

## Schema helpers are in `schema`, and `middleware` is a root package

The schema functions of `core` move to the new `schema` package. The
package also has the config-schema helpers that the first-party plugins use,
so a third-party plugin can curate a reflected SDK schema the same way.

| v1 | v2 |
| --- | --- |
| `core.InferSchemaMap(v)` | `schema.Infer(v)` |
| `core.SchemaRef(name)` | `schema.Ref(name)` |
| `core.ResolveSchema(r, s)` | Removed. It took a registry, which only Genkit holds. |

```go
// New in schema
type Overrides struct {
	Descriptions map[string]string // path -> dev UI help text
	Hidden       []string          // paths a Genkit option owns
}
func (o Overrides) Apply(s map[string]any)
func (o Overrides) Unresolved(s map[string]any) []string
func At(s map[string]any, path string) any
func Walk(s map[string]any, visit func(map[string]any) map[string]any)
func Strict(s map[string]any) map[string]any
```

The stock middleware is framework code, not a provider integration, so it
moves out of `plugins`:

```go
// v1
import "github.com/firebase/genkit/go/plugins/middleware"
// v2
import "genkit.dev/genkit/v2/middleware"
```

These are also new:

- `(*genkit.Part).InlineData()` returns the content type and bytes of a media or
  data part whose content is an inline `data:` URL, with the part's own
  content type first. `genkit.ParseDataURL(url)` decodes a `data:` URL string.
  Plugins that send inline media no longer accept an `http` or `gs` URL in its
  place: the anthropic and ollama plugins now return an error for one.
- `genkit.MergeAdjacentText(parts)` merges runs of plain text and reasoning parts,
  for a plugin that folds a stream into its final message.
- `genkit.Version()` returns the Genkit version that the program was built
  with.
- `anthropic.NewModel(client, provider, name, opts)` builds a Claude model on
  any Anthropic SDK client. `plugins/vertexai/modelgarden` uses it.

## Third-party schema and template types are out of the core API

The core API no longer exposes types from `invopop/jsonschema` or
`google/dotprompt`, so Genkit can upgrade or replace those libraries in a v2
minor release.

A type that describes its own schema implements `schema.Provider`, which
returns a `map[string]any` like every other schema in Genkit:

```go
// v1: the invopop/jsonschema hook
func (Celsius) JSONSchema() *jsonschema.Schema {
	return &jsonschema.Schema{Type: "number"}
}
// v2
func (Celsius) JSONSchema() map[string]any {
	return map[string]any{"type": "number"}
}
```

Schema inference still honors the `invopop/jsonschema` hooks, so a v1 type
keeps its schema until it moves to `schema.Provider`.

| v1 | v2 |
| --- | --- |
| `(status.Error).JSONSchema() *jsonschema.Schema` | Returns `map[string]any` |
| `(ai.ModelRef).JSONSchema() *jsonschema.Schema` | Returns `map[string]any` |
| `(ollama.ThinkOption).JSONSchema() *jsonschema.Schema` | Returns `map[string]any` |
| `api.Registry.Dotprompt()` | Removed. Register partials and helpers with `g.RegisterPartial` and `g.RegisterHelper`. |

## `GenerateData` returns its output by value

`GenerateData[Out]` returns `(Out, *genkit.ModelResponse, error)`, the same as
`GenerateDataStream` and a data prompt's `Execute`. Out is the output type
itself, so `GenerateData[Joke]` returns a `Joke`, not a `*Joke`.

```go
// v1
joke, _, err := genkit.GenerateData[Joke](ctx, g, ai.WithPrompt("Tell a joke."))
fmt.Println(joke.Text) // joke is a *Joke, nil when there was no output
// v2
joke, _, err := g.GenerateData[Joke](ctx, genkit.WithPrompt("Tell a joke."))
fmt.Println(joke.Text) // joke is a Joke, the zero value when there was no output
```

A response with no text to parse, such as one that holds only tool requests,
yields the zero value of `Out` and a nil error, where v1 yielded a nil
pointer. Check `resp.FinishReason`, `resp.ToolRequests()`, or
`resp.Interrupts()` to tell that case apart.

A streamed struct output no longer yields a zero-value chunk for a chunk that
has nothing to parse yet, such as an opening code fence.

## Internal wire types and helpers are not exported

These were exported by accident: they named an internal or unexported type,
or carried a wire format only Genkit's own tools read.

| v1 | v2 |
| --- | --- |
| `genkit.Reflection*Params`, `genkit.Reflection*Response` | Unexported. They are the reflection API's wire format. |
| `ai.ActionMetadata`, `ai.ModelInfo`, `ai.ModelReference`, `ai.PathMetadata`, `ai.TraceMetadata` | Removed. Nothing in Go built or read them. |
| `ai.GenerateOperation(ctx, r *registry.Registry, ...)` | Removed. Call `g.Generate(ctx, ..., genkit.WithBackground())` and read `resp.Operation`. |
| `ai.DefineGenerateAction(ctx, r)` | Unexported. `genkit.Init` calls it. |
| `tracing.NewHTTPTelemetryClient(url)` | Unexported. |
| `ai.OutputFrom[Out](resp) Out` | `resp.OutputAs[Out]() (Out, error)` |

`OutputFrom` returned the zero value when the output did not parse.
`(*genkit.ModelResponse).OutputAs` and `(*genkit.ModelResponseChunk).OutputAs`
return the typed value and the parse error:

```go
// v1
joke := ai.OutputFrom[Joke](resp)
// v2
joke, err := resp.OutputAs[Joke]()
```

## Explicit background mode and operation lifecycle

`GenerateOperation` is removed and background models are no longer resolved
implicitly by `g.Generate`. Pass `genkit.WithBackground()` to resolve a
background model and read `resp.Operation`; `g.Generate` without
`WithBackground()` resolves regular models only, so a model ID can be
registered as both. Streaming with background mode fails fast with
`status.ErrInvalidArgument`.

`g.CancelOperation` cancels a background operation (returning
`status.ErrUnimplemented` when the background action does not support
cancellation), and `g.WaitOperation` polls until completion with configurable
polling interval (`WithPollInterval`), timeout (`WithWaitTimeout`), context
cancellation, and transient-error retries (`WithWaitRetry`,
`WithoutWaitRetry`).

## Operation errors are `*status.Error`

`action.Operation.Error` is `*status.Error`, the same as
`genkit.ModelResponse.Error`. A failed operation keeps its status class through
`Generate` with `WithBackground()` and across the wire, so `errors.Is` works on
it. The `error` interface field could not be decoded from JSON, and a plain
error encoded as `{}`.

| v1 | v2 |
| --- | --- |
| `core.Operation[Out].Error error` | `*status.Error` |
| `ai.Operation.Error *ai.OperationError` | `action.Operation[Out].Error *status.Error`. Read the text with `Error.Message`. |
| `ai.Operation`, `ai.OperationError` | Removed (`ModelResponse.Operation` is `*genkit.ModelOperation`) |

```go
resp, err := g.Generate(ctx, genkit.WithModelName(model), genkit.WithPrompt(p), genkit.WithBackground())
// ...
if errors.Is(resp.Operation.Error, status.ErrInvalidArgument) {
	// The provider rejected the request.
}
```

A background model sets the error with `status.Errorf`:

```go
op.Error = status.Errorf(status.ErrUnavailable, "render failed: %s", msg)
```

## HTTP serving moves to `genkithttp` and `genkithttp/exp`

The HTTP action handlers, server helper, route builders, and custom context
providers are replaced by two `net/http` packages. They serve Genkit actions
and leave routing, CORS, auth, and server lifecycle to your router and its
middleware:

- `genkit.dev/genkit/v2/genkithttp` (`package genkithttp`) for
  serving one action (`NewHandler` returning `*Handler` with `Shutdown`,
  `WithMaxBodyBytes`, `WithHeartbeat`, `WithOnError`), writing Genkit error
  bodies from middleware (`WriteError`), and the wire header names
  (`HeaderTraceID`, `HeaderSpanID`, `DefaultAllowedHeaders`,
  `DefaultExposedHeaders`).
- `genkit.dev/genkit/v2/genkithttp/exp` (`package genkithttpx`)
  for experimental features: an agent's turn and snapshot companion routes
  (`AgentRoutes`, `Route`, `RouteKind`) and durable streaming
  (`WithStreamManager`, `WithStreamTimeout`, `HeaderStreamID`,
  `HeaderLastEventID`).

| v1 / earlier v2 | v2 |
| --- | --- |
| `genkit.Handler(a, opts...)` | `genkithttp.NewHandler(a, opts...)` |
| `genkit.HandlerFunc(a, opts...)` | Removed; use `genkithttp.NewHandler` with `WithOnError` |
| `genkit.WithStreamManager(sm)` | `genkithttpx.WithStreamManager(sm)` |
| `server.Start(ctx, addr, mux)` (`plugins/server`) | `http.ListenAndServe` or your own `http.Server` |
| `genkitx.AgentRoutes`, `AllAgentRoutes` | `genkithttpx.AgentRoutes(path, agent)`, once per agent |
| `genkitx.FlowRoutes`, `AllFlowRoutes`, `Route` | `mux.Handle("POST /"+flow.Name(), genkithttp.NewHandler(flow))` per flow |
| `genkit.WithContextProviders`, `core.ContextProvider`, `core.RequestData` | Standard `net/http` middleware setting values on `r.Context()` + `genkithttp.WriteError` + `action.WithContextValue` |
| `firebase.ContextProvider(ctx, g, policy)` | `firebase.AuthMiddleware(ctx, g, policy)` (or `firebase.NewAuthMiddleware(client, policy)`) + `firebase.AuthFromContext(ctx)`; the policy signature changes (see below) |

**Before:**

```go
mux := http.NewServeMux()
mux.HandleFunc("POST /story", genkit.Handler(storyFlow,
	genkit.WithContextProviders(authProvider),
))
for _, r := range genkitx.AllAgentRoutes(g) {
	mux.HandleFunc(r.Pattern(), r.Handler())
}
log.Fatal(server.Start(ctx, "127.0.0.1:8080", mux))
```

**After:**

```go
func requireAuth(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		user, err := verifyToken(r.Context(), r.Header.Get("Authorization"))
		if err != nil {
			genkithttp.WriteError(w, status.PublicErrorf(status.ErrUnauthenticated, "sign in required"))
			return
		}
		next.ServeHTTP(w, r.WithContext(action.WithContextValue(r.Context(), "auth", user)))
	})
}

api := http.NewServeMux()
api.Handle("POST /story", genkithttp.NewHandler(storyFlow))
for _, rt := range genkithttpx.AgentRoutes("/chat", chatAgent) {
	api.Handle(rt.Pattern(), rt.Handler)
}

mux := http.NewServeMux()
mux.Handle("/api/", http.StripPrefix("/api", requireAuth(api)))
log.Fatal(http.ListenAndServe("127.0.0.1:8080", mux))
```

For browser clients, wrap the handler in your router's CORS middleware or a
library such as `github.com/rs/cors`, and allow `genkithttp.DefaultAllowedHeaders()`
and expose `genkithttp.DefaultExposedHeaders()` so clients can send and read
the Genkit headers.

`action.WithContextValue(ctx, name, v)` adds `v` to the action context,
where the Dev UI and CLI `--context` also put values. Flows read it with
`action.ContextValueAs[T](ctx, name)`, which also converts the decoded JSON
that a Dev UI run holds in place of your Go type. Dotprompt templates read it
as `{{@name}}`, addressing a struct's fields by their JSON names
(`{{@auth.uid}}`). For a value that only Go code reads, use plain
`context.WithValue`.

```go
flow := g.DefineFlow("greet", func(ctx context.Context, _ string) (string, error) {
	user, ok := action.ContextValueAs[User](ctx, "auth")
	if !ok {
		return "", status.PublicErrorf(status.ErrUnauthenticated, "sign in required")
	}
	return "Hello, " + user.Name, nil
})
```

## HTTP clients see stricter requests and real error statuses

The handler checks requests more strictly than `genkit.Handler` did, and it
reports errors that happen before a stream starts with their HTTP status.
The Genkit JS client and Go remote agents need no change; a hand-written
client or a `curl` command may:

- **A non-empty body needs `Content-Type: application/json`.** Other content
  types get `415`. Add `-H 'Content-Type: application/json'` to `curl -d`.
- **The body is one envelope object with known fields.** Unknown top-level
  fields (anything other than `data` and `init`) and anything after the
  object get `400`. `genkit.Handler` ignored both.
- **A stream that fails before its first chunk gets a 4xx or 5xx JSON
  error.** Input validation, auth, and unknown-snapshot failures used to
  arrive as an SSE error frame on a `200` response. A failure after the first
  chunk is still an SSE error frame.
- **`X-Genkit-Stream-Id` needs durable streaming.** Sent to a handler without
  `genkithttpx.WithStreamManager`, it gets `501`; `genkit.Handler` ignored the
  header and ran the action again. Durable stream IDs are also scoped per
  action, so a reconnect to a stream that started before the upgrade finds
  nothing.

## Firebase auth policies get the request, not the input

**v1:**

```go
policy := func(ctx context.Context, auth firebase.AuthContext, input json.RawMessage) error {
	// could inspect the action input
}
```

**v2:**

```go
policy := func(r *http.Request, auth firebase.AuthContext) error {
	if auth.Firebase.SignInProvider == "anonymous" {
		return status.PublicErrorf(status.ErrPermissionDenied, "sign in with an account")
	}
	return nil
}
```

The policy runs in HTTP middleware, before the handler reads the body, so it
cannot see the action input, and a policy that reads `r.Body` leaves the
handler an empty body. Move a check on the input into the flow, where the
input is typed:

```go
g.DefineFlow("getOrder", func(ctx context.Context, in OrderRequest) (*Order, error) {
	auth, ok := firebase.AuthFromContext(ctx)
	if !ok || auth.UID != in.UserID {
		return nil, status.PublicErrorf(status.ErrPermissionDenied, "not your order")
	}
	return loadOrder(ctx, in.OrderID)
})
```

## Firestore session store and stream manager move to `googlecloud/firestore`

The Firestore session store and durable stream manager move out of
`plugins/firebase/exp` into a standalone submodule,
`genkit.dev/genkit/plugins/googlecloud/firestore/exp` (package `firestorex`),
backed directly by `cloud.google.com/go/firestore` rather than the Firebase
Admin SDK. They no longer require registering a `genkit.Plugin`; pass a
`*firestore.Client` directly from `firestore.NewClient` (or
`firestore.NewClientWithDatabase`). `FIREBASE_PROJECT_ID` is no longer read by
Firestore client setup; pass the project ID explicitly or use
`firestore.DetectProjectID` (which checks `GOOGLE_CLOUD_PROJECT`, Application
Default Credentials, and the emulator).

`(*firebase.Firebase).Firestore` is removed; `plugins/firebase` keeps Firebase
Auth middleware and `EnableFirebaseTelemetry`.

| v1 (`plugins/firebase/exp`) | v2 (`plugins/googlecloud/firestore/exp`, `firestorex`) |
| --- | --- |
| `FirestoreSessionStore[S]` | `firestorex.SessionStore[S]` |
| `NewFirestoreSessionStore[S](ctx, g, opts...)` | `firestorex.NewSessionStore[S](client, opts...)` |
| `FirestoreStreamManager` | `firestorex.StreamManager` |
| `NewFirestoreStreamManager(ctx, g, opts...)` | `firestorex.NewStreamManager(client, opts...)` |
| `(*firebase.Firebase).Firestore(ctx)` | `firestore.NewClient(ctx, projectID, opts...)` |

```go
// v1
g := genkit.Init(ctx, genkit.WithPlugins(&firebase.Firebase{ProjectId: "my-project"}))
store, err := firebasex.NewFirestoreSessionStore[MyState](ctx, g)
sm, err := firebasex.NewFirestoreStreamManager(ctx, g, firebasex.WithCollection("genkit-streams"))

// v2
client, err := firestore.NewClient(ctx, firestore.DetectProjectID)
if err != nil {
	log.Fatal(err)
}
defer client.Close()

store, err := firestorex.NewSessionStore[MyState](client)
sm, err := firestorex.NewStreamManager(client, firestorex.WithCollection("genkit-streams"))
```

## One `GoogleGenAI` plugin replaces `GoogleAI` and `VertexAI`

`googlegenai.GoogleAI` (provider `"googleai"`) and `googlegenai.VertexAI`
(provider `"vertexai"`) are replaced by a single `googlegenai.GoogleGenAI`
plugin under the `"googlegenai"` provider prefix. Model and embedder names stay
`"googlegenai/<id>"` on both backends. Client configuration delegates directly
to `google.golang.org/genai.NewClient` via `ClientConfig *genai.ClientConfig`.

```go
// v1
g := genkit.Init(ctx, genkit.WithPlugins(&googlegenai.GoogleAI{}))
// or:
g := genkit.Init(ctx, genkit.WithPlugins(&googlegenai.VertexAI{ProjectID: "my-project", Location: "us-central1"}))

// v2: Gemini Developer API (default, or Vertex AI via GOOGLE_GENAI_USE_ENTERPRISE=true)
g, err := genkit.Init(ctx, genkit.WithPlugins(&googlegenai.GoogleGenAI{}))

// v2: explicit Vertex AI via ClientConfig
g, err := genkit.Init(ctx, genkit.WithPlugins(&googlegenai.GoogleGenAI{
	ClientConfig: &genai.ClientConfig{
		Backend:  genai.BackendEnterprise,
		Project:  "my-project", // optional: defaults to GOOGLE_CLOUD_PROJECT
		Location: "global",     // optional: defaults to env, then "global"
	},
}))
```

- Replace `"googleai/<id>"` and `"vertexai/<id>"` model and embedder names
  (including in `.prompt` files) with `"googlegenai/<id>"`.
- Move v1 plugin fields (`APIKey`, `ProjectID`, `Location`, `Credentials`,
  `APIVersion`, `BaseURL`, `Headers`, `HTTPClient`) into
  `GoogleGenAI.ClientConfig` (`*genai.ClientConfig`).
- `googlegenai.ModelRef`, `ImageModelRef`, `VideoModelRef`, and `EmbedderRef`
  accept bare or `"googlegenai/"`-prefixed IDs, matching `anthropic.ModelRef`
  and `openai.ModelRef`.
- Calling a model or embedder only served by the other backend (such as Veo,
  Imagen, tuned endpoints, or non-Gemini embedders on the Developer API; or
  Gemma on Vertex AI) fails with `NOT_FOUND` before sending a request.
- `googlegenai.GetModelOptions` and `googlegenai.GetEmbedderOptions` are
  unexported; override capabilities through `GoogleGenAI.Models` and
  `GoogleGenAI.Embedders`.

## Gemini models use the Interactions API

The `googlegenai` plugin serves Gemini models through the
[Interactions API](https://ai.google.dev/gemini-api/docs/interactions) on both
Google AI and Vertex AI. Models the Interactions API does not serve stay on
generateContent: older models such as `gemini-2.5-flash` and
`gemini-3.5-flash`, TTS models, Gemma models, tuned Vertex AI endpoints, and
Gemini image models on Vertex AI. The config type is still
`genai.GenerateContentConfig`.

The Interactions API cannot express some config fields. A request to an
Interactions model that sets one fails with `INVALID_ARGUMENT` and names the
field:

| Field | Instead |
| --- | --- |
| `ThinkingConfig.ThinkingBudget` | `ThinkingConfig.ThinkingLevel` |
| `TopK`, `PresencePenalty`, `FrequencyPenalty` | Remove it, or use `UseGenerateContent` |
| `CandidateCount` above 1, `ResponseLogprobs`, `Logprobs` | Remove it, or use `UseGenerateContent` |
| `MediaResolution`, `AudioTimestamp`, `RoutingConfig`, `ModelSelectionConfig`, `ModelArmorConfig`, `EnableEnhancedCivicAnswers` | Remove it, or use `UseGenerateContent` |
| `HTTPOptions` other than `Timeout` | Set it on the plugin |
| The `Retrieval`, `EnterpriseWebSearch`, `ExaAISearch`, and `ParallelAISearch` tools | Use `UseGenerateContent` |

To keep every model on generateContent, for example behind a gateway that
implements only that API, set `UseGenerateContent`:

```go
// v2
g, err := genkit.Init(ctx, genkit.WithPlugins(&googlegenai.GoogleGenAI{
	ClientConfig: &genai.ClientConfig{
		HTTPOptions: genai.HTTPOptions{BaseURL: "https://my-gateway.example.com"},
	},
	UseGenerateContent: true,
}))
```

Responses from Interactions models change shape in two places:

- `ModelResponse.Raw` holds the raw `*interactions.Interaction` (package
  `google.golang.org/genai/interactions/models/interactions`), not
  `map[string]any{"candidates": ..., "promptFeedback": ...}`. Read grounding
  results, such as the Maps widget token, from its `Steps`.
- Server-side tool steps (search, Maps, URL context, code execution) arrive as
  parts whose `Custom["interactionStep"]` holds the step as the server sent
  it. Keep these parts in the history: the plugin sends them back unchanged.

Interactions models apply a JSON schema only to requests without tools. A
request that has tools and asks for structured output gets the schema as
instructions in the prompt, and Genkit parses the reply as before.

Requests stay stateless: the plugin sends the whole history each turn and asks
the server not to store it. Set `Store` in the config to have the server keep
the interaction and continue it on the next turn.

## Smaller changes

- **The action context is read and written one value at a time.**
  `core.FromContext`, `core.WithActionContext`, and the `core.ActionContext`
  map type are removed. Add a value with `action.WithContextValue` and
  read one with `action.ContextValueAs[T]`; `action.ContextValueAs[any]`
  returns a value as stored. `core.FromContext` returned the stored map, so a
  flow that wrote to it changed the values its caller's context held.
- **`WithDefaultModel` takes a `ModelArg`, and `Init` options follow standard merge rules.**
  `genkit.WithDefaultModel` now accepts a `genkit.ModelArg` (`*Model`, `*BackgroundModel`,
  or `ModelRef`, whose config applies when the request sets none), matching `WithModel`.
  Pass a string model name with `genkit.WithDefaultModelName`. Use `genkit.WithDefaultUse`
  to attach global middleware on `genkit.Init`. Single-value `InitOption`s take the last
  value set instead of returning an error when repeated, and `WithPlugins` and
  `WithDefaultUse` accumulate.
- **Nil options and nil list elements are skipped.** `genkit.WithModel`,
  `genkit.WithDefaultModel`, and `genkit.WithEmbedder` ignore a nil model or
  embedder (including a typed nil from a lookup that found nothing). Variadic
  list options (`WithPlugins`, `WithTools`, `WithResources`, `WithUse`,
  `WithDefaultUse`, `WithMessages`, `WithSystemParts`, `WithPromptParts`,
  `WithDocs`, `WithResume`) and `opts ...Option` lists also skip `nil` and typed
  `nil` values.
- **Tools have a typed `Run`, and `RunRaw` returns `*ToolResult`.** `(*genkit.Tool[In, Out]).Run(ctx, in)`
  returns an `Out`. `MultipartToolResponse` is renamed to `genkit.ToolResult`,
  `RunRawMultipart` is removed, and `RunRaw` returns `(*genkit.ToolResult, error)` directly.
- **`Prompt.Execute` list options append.** `WithTools` appends and deduplicates identical
  tools, and `WithResources` appends with last-wins matching on URI.
- **`(*ai.Tool).IsMultipart` is removed.** No Go tool is multipart, so it
  always returned false.
- **`(*genkit.Genkit).ListFlows` returns `[]genkit.AnyFlow`.** `g.ListFlows()`
  returns `[]genkit.AnyFlow` instead of `[]api.Action`. `AnyFlow` embeds
  `action.Any`, so range loops over the slice need no change, while explicit
  `[]api.Action` or `[]action.Any` slice types must change to
  `[]genkit.AnyFlow`.
- **Generated struct fields follow Go initialism casing.**
  `GenerateActionOutputConfig.JsonSchema` is `JSONSchema`, `Media.Url` is `URL`,
  and `ResourcePart.Uri` is `URI`. JSON tags are unchanged.
- **`genkit.GenerationCommonConfig` is removed.** Pass the model provider's
  native config struct (for example `*genai.GenerateContentConfig`,
  `*ollama.GenerateContentConfig`) or a `map[string]any` to `genkit.WithConfig`.
- **`ModelResponse.Custom` is removed.** Read `ModelResponse.Raw` for provider
  data and `ModelResponse.Metadata` for non-provider data such as middleware
  reports (for example, `ContextCompression` stats under
  `Metadata["contextCompressionStats"]`).

## Experimental packages are named after their import aliases

Every experimental package is still in an `exp` directory, but its package
name is now the alias that the documentation and samples used, so two of them
no longer have the same name.

| Import path | v1 package name | v2 package name |
| --- | --- | --- |
| `genkit.dev/genkit/v2/action/exp` | (new) | `actionx` |
| `genkit.dev/genkit/v2/exp` (includes v1 `ai/exp` and `core/x/streaming`) | `exp` | `genkitx` |
| `genkit.dev/genkit/v2/middleware/exp` | `exp` | `middlewarex` |
| `genkit.dev/genkit/plugins/a2ui/exp` | `exp` | `a2uix` |
| `genkit.dev/genkit/plugins/googlecloud/firestore/exp` | `exp` (`plugins/firebase/exp`) | `firestorex` |
| `genkit.dev/genkit/plugins/postgresql/exp` | `exp` | `postgresqlx` |
| `genkit.dev/genkit/plugins/systemone/exp` | `exp` | `systemonex` |

An import that already has one of these aliases needs no change. An import
with no alias now binds the new name, so change `exp.` to the new name, or add
`exp` as the alias:

```go
// v1
import "github.com/firebase/genkit/go/ai/exp"

opt := exp.WithSessionStore(store)
// v2
import genkitx "genkit.dev/genkit/v2/exp"

opt := genkitx.WithSessionStore(store)
```

## Durable streaming is in `exp` (`genkitx`) and `genkithttp/exp`

The durable streaming types move from `core/x/streaming` to `exp`,
imported as `genkitx`, and `WithStreamManager` moves from `genkit` to
`genkithttp/exp` (`genkithttpx`), next to the handler it configures. No
stable package names an experimental type, so a change to durable streaming
cannot change a stable signature.

| v1 | v2 |
| --- | --- |
| `github.com/firebase/genkit/go/core/x/streaming` | `genkit.dev/genkit/v2/exp` (`genkitx`) |
| `streaming.StreamManager`, `streaming.NewInMemoryStreamManager`, and the other types | Same names in `genkitx` |
| `streaming.WithTTL` | `genkitx.WithStreamTTL` |
| `genkit.WithStreamManager` | `genkithttpx.WithStreamManager` |

```go
// v1
genkit.Handler(countdown, genkit.WithStreamManager(
	streaming.NewInMemoryStreamManager(streaming.WithTTL(10*time.Minute))))
// v2
genkithttp.NewHandler(countdown, genkithttpx.WithStreamManager(
	genkitx.NewInMemoryStreamManager(genkitx.WithStreamTTL(10*time.Minute))))
```

`genkithttpx.WithStreamManager` does not require `genkit.WithExperimental`.

## `genkitx.DefineStreamingFlow` is removed

The channel-based streaming flow is removed. Use `(*genkit.Genkit).DefineStreamingFlow`,
which streams through a callback:

```go
// v1
genkitx.DefineStreamingFlow(g, "countdown",
	func(ctx context.Context, n int, out chan<- int) (string, error) {
		for i := n; i > 0; i-- {
			out <- i
		}
		return "liftoff", nil
	})
// v2
g.DefineStreamingFlow("countdown",
	func(ctx context.Context, n int, send func(context.Context, int) error) (string, error) {
		for i := n; i > 0; i-- {
			if err := send(ctx, i); err != nil {
				return "", err
			}
		}
		return "liftoff", nil
	})
```

`genkitx.StreamingFunc` is removed with it.

## Models see tool names without their provider prefix

A tool whose name has a provider prefix, such as `myplugin/search`, reaches
the model as `search`, as in Genkit JS: Gemini, OpenAI, and Anthropic reject
`/` in function names. Only the model call is translated. The tool keeps its
full name everywhere else: in the response's history, in interrupts, and in
middleware. A tool whose bare name would collide with another tool's keeps its
full name.

If a model fake, or a model's own middleware, checks the tool names in a
request, expect the bare names there. A `WrapModel` hook of `genkit.WithUse`
middleware runs outside the translation and sees the full names.

## Tool actions advertise their declared output, and tools take metadata

A tool's action has the tool's declared output schema as its output schema,
the schema of the `output` field of the tool response it returns, as in Genkit
JS and Dart. It used to have the schema of the whole response, and the
declared schema was in the `originalOutputSchema` metadata key, which is gone.
The Dev UI shows the declared schema. A `tool.v2` action's output is not
validated against its output schema.

Tools register only under `/tool.v2/<name>` (no longer under `/tool/<name>`),
and `LookupTool`, `ListTools`, and dynamic tool resolution use
`action.TypeToolV2`.

`genkit.WithMetadata` is also a tool option. The metadata is on the tool's action
and on its `ToolDefinition.Metadata`, where middleware can read it.

## Model plugins deliver the content of tool responses

Each model plugin of this repository delivers `ToolResponse.Content`, the
content parts a tool returns with `tool.AttachParts` or that an MCP tool
returns, in the way its API allows, as in Genkit JS. Before, Gemini failed on
text parts, and OpenAI-compatible models and Ollama dropped the content.

- **Gemini**: media that function responses accept goes in their parts; text,
  resources, and other media are added to the JSON response under `"text"`. A
  nil output no longer sends `"content": null`.
- **Anthropic**: text, images, and PDFs go in the `tool_result`; audio, video,
  resources, and other files become text notes instead of failing the request.
- **OpenAI-compatible models and Ollama**: text is added to the tool message,
  and media goes in a user message right after the tool messages, or becomes a
  note for a model without media support. A string output is sent as it is,
  not as JSON. Ollama sends each tool response as its own tool message, with
  the tool's name.

For a model plugin from elsewhere that does not deliver content, add
`genkit.WithUse(&middleware.FoldToolResponseContent{})`. It adds text to the
output and sends media in a user message.

## Plugins are shut down with Genkit

`Genkit.Shutdown` and `Genkit.Close` call `Shutdown(ctx)`, or `Close()`, on
each initialized plugin that has one, in the reverse of the order they were
initialized in, and so does an `Init` that fails after a plugin initialized. A
plugin whose `Init` fails is not shut down; it releases what it started before
it returns the error.

## The MCP plugin is rebuilt on the official MCP SDK

`plugins/mcp` is built on
[`github.com/modelcontextprotocol/go-sdk`](https://github.com/modelcontextprotocol/go-sdk)
instead of `github.com/mark3labs/mcp-go`, and its API is new.

| v1 | v2 |
| --- | --- |
| `mcp.NewGenkitMCPClient(mcp.MCPClientOptions{Name: "fs", Stdio: &mcp.StdioConfig{...}})` | `mcp.Connect(ctx, "fs", mcp.Stdio(command, args...))` |
| `StreamableHTTP: &mcp.StreamableHTTPConfig{BaseURL: url, Headers: h}` | `mcp.HTTP(url, mcp.WithHeader(k, v))` |
| `SSE: &mcp.SSEConfig{BaseURL: url}` | `mcp.SSE(url)` |
| `client.GetActiveTools(ctx, g)`, then `ai.WithTools(tools...)` | `genkit.WithTools(client)`: a client is a `genkit.Toolset` |
| `client.GetPrompt(ctx, g, name, args)` | `client.GetPrompt(ctx, name, args)` returns the messages; `client.PromptMessages(name)` renders it on each execution |
| `client.GetActiveResources(ctx)` | `genkit.WithResources(client)` (a client is a `genkit.ResourceSet`), or `client.Resources(ctx)` |
| `client.Disconnect()` | `client.Close()` |
| `mcp.NewMCPHost(g, mcp.MCPHostOptions{MCPServers: ...})` | the `mcp.MCP` plugin, with `Servers` |
| `host.Connect`, `host.Disconnect` | `(*mcp.MCP).Connect`, `(*mcp.MCP).Disconnect` |
| `host.GetActiveTools(ctx, g)` | `genkit.WithTools(mcpPlugin)`, `genkit.WithTools(mcp.LookupClient(g, name))`, or `genkit.ToolName("mcp/<server>_<tool>")` |
| `mcp.NewMCPServer(g, mcp.MCPServerOptions{Name: n})` | `mcp.NewServer(g, n, mcp.ExposeTools(...))` |
| `server.ServeStdio()` | `server.ServeStdio(ctx)` |
| `server.GetServer()` wrapped in an mcp-go HTTP server | `server.Handler(nil)` (stateless Streamable HTTP by default) |

Behavior changes:

- `Connect` fails when the server cannot be started or reached, instead of
  returning a client that fails later. Use `NewClient` (or `ServerConfig.Lazy` /
  `ServerConfig.Optional` on the plugin) to defer or tolerate unavailable
  servers.
- Tool names are `<server>_<tool>`, made safe for every model provider.
- A tool's result reaches the model as content parts, one for each block of
  the result, with no output, as in Genkit JS. It is not the JSON of the
  whole MCP result. `mcp.WithToolResult(mcp.StructuredResult)` gives the
  structured content as the output, and `mcp.WithToolResult(mcp.RawResult)`
  keeps the old shape. An error result reaches the model as a tool failure.
- An MCP server exposes only what its `Expose*` options name, instead of every
  registered tool and resource. `mcp.ExposeAll()` exposes everything
  registered.
- A Genkit tool's error reaches MCP clients as an error result
  (`isError: true`), not a protocol error.
