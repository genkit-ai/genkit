// Copyright 2025 Google LLC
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

// Package genkit provides Genkit functionality for application developers.
package genkit

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"iter"
	"log/slog"
	"os"
	"os/signal"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/firebase/genkit/go/ai"
	"github.com/firebase/genkit/go/core"
	"github.com/firebase/genkit/go/core/api"
	"github.com/firebase/genkit/go/core/logger"
	"github.com/firebase/genkit/go/core/tracing"
	"github.com/firebase/genkit/go/internal/base"
	"github.com/firebase/genkit/go/internal/registry"
	"github.com/firebase/genkit/go/internal/tracingbridge"
)

// genkitCtxKey is the context key for the Genkit instance.
var genkitCtxKey = base.NewContextKey[*Genkit]()

// configureLoggingOnce guards configureLogging: Init may run more than once
// (commonly in tests), but log handlers must only be installed once.
var configureLoggingOnce sync.Once

// configureLogging applies GENKIT_LOG_LEVEL to the console handler and, when a
// telemetry server is reachable, wires trace and log export to it (logs are
// correlated with the active trace span).
//
// reflectionOn comes from the first Init's resolved reflection config, so a
// runtime with GENKIT_REFLECTION_ENABLED=true still exports to whatever
// telemetry server it is given.
func configureLogging(reflectionOn bool) {
	if v := os.Getenv("GENKIT_LOG_LEVEL"); v != "" {
		var lvl slog.Level
		if err := lvl.UnmarshalText([]byte(v)); err != nil {
			slog.Warn("ignoring invalid GENKIT_LOG_LEVEL", "value", v, "error", err)
		} else if logger.HasCustomDefault() {
			// The application brought its own handler; its level is not ours
			// to manage. Warn rather than stay silent, since the user set the
			// variable expecting an effect.
			slog.Warn("ignoring GENKIT_LOG_LEVEL because the application installed its own default logger", "value", v)
		} else {
			logger.SetLevel(lvl)
		}
	}
	if api.CurrentEnvironment() == api.EnvironmentDev || reflectionOn {
		logger.AddHandler(tracing.LogExportHandler())
		// The CLI normally provides the telemetry server URL in the
		// environment; when it arrives later via the reflection API instead,
		// configureTelemetry enables export at that point. Read once here,
		// not per span.
		url := os.Getenv("GENKIT_TELEMETRY_SERVER")
		tracingbridge.SetDevTelemetryServer(url)
		tracing.EnableLogExport(url)
	}
}

// FromContext returns the [*Genkit] instance stored in the context.
// This is set automatically by every generation, whether it starts from
// [Generate] and related functions, a prompt's Execute, or the generate action
// that the Dev UI runs, and in each agent turn by the agent constructors in
// [github.com/firebase/genkit/go/genkit/exp]. Middleware implementations can
// use this to access the Genkit instance during generation.
func FromContext(ctx context.Context) *Genkit {
	return genkitCtxKey.FromContext(ctx)
}

// Genkit encapsulates a Genkit instance, providing access to its registry,
// configuration, and core functionalities. It serves as the central hub for
// defining and managing Genkit resources like flows, models, tools, and prompts.
//
// A Genkit instance is created using [Init].
type Genkit struct {
	reg *registry.Registry // Registry for actions, values, and other resources.
}

// genkitOptions are options for configuring the Genkit instance.
type genkitOptions struct {
	DefaultModel string       // Default model to use if no other model is specified.
	PromptDir    string       // Directory where dotprompts are stored. Will be loaded automatically on initialization.
	PromptFS     fs.FS        // Embedded filesystem containing prompts (alternative to PromptDir).
	Plugins      []api.Plugin // Plugin to initialize automatically.
	Experimental bool         // Whether the experimental genkit/exp surface is allowed to be used.
	// ReflectionPort is the exact reflection API port; nil means unset (probe
	// from 3100) and 0 lets the OS pick. A pointer so that 0 is not mistaken
	// for unset. See [WithReflectionPort].
	ReflectionPort *int
}

type GenkitOption interface {
	apply(g *genkitOptions) error
}

// apply applies the options to the Genkit options.
func (o *genkitOptions) apply(gOpts *genkitOptions) error {
	if o.DefaultModel != "" {
		if gOpts.DefaultModel != "" {
			return errors.New("cannot set default model more than once (WithDefaultModel)")
		}
		gOpts.DefaultModel = o.DefaultModel
	}

	if o.PromptDir != "" {
		if gOpts.PromptDir != "" {
			return errors.New("cannot set prompt directory more than once (WithPromptDir)")
		}
		gOpts.PromptDir = o.PromptDir
	}

	if o.PromptFS != nil {
		if gOpts.PromptFS != nil {
			return errors.New("cannot set prompt filesystem more than once (WithPromptFS)")
		}
		gOpts.PromptFS = o.PromptFS
	}

	if len(o.Plugins) > 0 {
		if gOpts.Plugins != nil {
			return errors.New("cannot set plugins more than once (WithPlugins)")
		}
		gOpts.Plugins = o.Plugins
	}

	// Experimental is a pure opt-in toggle, so applying it more than once is
	// harmless and idempotent rather than an error.
	if o.Experimental {
		gOpts.Experimental = true
	}

	if o.ReflectionPort != nil {
		if gOpts.ReflectionPort != nil {
			return errors.New("cannot set reflection port more than once (WithReflectionPort)")
		}
		gOpts.ReflectionPort = o.ReflectionPort
	}

	return nil
}

// WithPlugins provides a list of plugins to initialize when creating the Genkit instance.
// Each plugin's [api.Plugin.Init] method will be called sequentially during [Init].
// This option can only be applied once.
func WithPlugins(plugins ...api.Plugin) GenkitOption {
	return &genkitOptions{Plugins: plugins}
}

// WithDefaultModel sets the default model name to use for generation tasks
// when no specific model is provided in the request options, typically
// formatted as "<provider>/<model-id>" (for example,
// "googleai/gemini-flash-latest").
//
// The name may refer to a model registered via [DefineModelAction] or one
// resolved on demand by a dynamic plugin via its provider prefix. This option
// can only be applied once.
func WithDefaultModel(model string) GenkitOption {
	return &genkitOptions{DefaultModel: model}
}

// WithPromptDir specifies the directory where `.prompt` files are located.
// Prompts are automatically loaded from this directory during [Init].
// The default directory is "prompts" relative to the project root where
// [Init] is called.
//
// When used with [WithPromptFS], this directory serves as the root path within
// the embedded filesystem instead of a local disk path. For example, if using
// `//go:embed prompts/*`, set the directory to "prompts" to match.
//
// Invalid prompt files will result in logged errors during initialization,
// while valid files that define invalid prompts will cause [Init] to panic.
func WithPromptDir(dir string) GenkitOption {
	return &genkitOptions{PromptDir: dir}
}

// WithPromptFS specifies an embedded filesystem ([fs.FS]) containing `.prompt` files.
// This is useful for embedding prompts directly into the binary using Go's [embed] package,
// eliminating the need to distribute prompt files separately.
//
// The `fsys` parameter should be an [fs.FS] implementation (e.g., [embed.FS]).
// Use [WithPromptDir] to specify the root directory within the filesystem where
// prompts are located (defaults to "prompts").
//
// Example:
//
//	import "embed"
//
//	//go:embed prompts/*
//	var promptsFS embed.FS
//
//	func main() {
//		g := genkit.Init(ctx,
//			genkit.WithPromptFS(promptsFS),
//			genkit.WithPromptDir("prompts"),
//		)
//	}
//
// Invalid prompt files will result in logged errors during initialization,
// while valid files that define invalid prompts will cause [Init] to panic.
func WithPromptFS(fsys fs.FS) GenkitOption {
	return &genkitOptions{PromptFS: fsys}
}

// WithExperimental opts the Genkit instance into its experimental surface: the
// constructors in the genkit/exp package, such as DefineAgent, DefineTool, and
// DefineStreamingFlow. Without this option, calling any of those constructors
// panics with a message pointing back here.
//
// These features are in preview and/or under active development. Their APIs are
// still taking shape, so opting in means accepting that they may have breaking
// or backward-incompatible changes between minor releases, without the
// source-stability guarantees that apply to the rest of Genkit. Pin your Genkit
// version if you build on them.
func WithExperimental() GenkitOption {
	return &genkitOptions{Experimental: true}
}

// WithReflectionPort sets the exact port for the Reflection API server; [Init]
// panics if it cannot be bound. Port 0 lets the OS pick, as with
// [net.Listen]. Without this option the server probes upward from 3100.
//
// The GENKIT_REFLECTION_PORT environment variable overrides this. The option
// does not start the server by itself: the server runs under GENKIT_ENV=dev
// or with GENKIT_REFLECTION_ENABLED=true.
// This option can only be applied once.
func WithReflectionPort(port int) GenkitOption {
	return &genkitOptions{ReflectionPort: &port}
}

// Init creates and initializes a new [Genkit] instance with the provided options.
// It sets up the registry, initializes plugins ([WithPlugins]), loads prompts
// ([WithPromptDir]), and configures other settings like the default model
// ([WithDefaultModel]).
//
// During local development (when the `GENKIT_ENV` environment variable is set to `dev`),
// Init also starts the Reflection API server as a background goroutine. This server
// provides metadata about registered actions and is used by developer tools.
// By default, it listens on port 3100.
//
// The provided context should handle application shutdown signals (like SIGINT, SIGTERM)
// to ensure graceful termination of background processes, including the reflection server.
//
// Example:
//
//	package main
//
//	import (
//		"context"
//		"log"
//
//		"github.com/firebase/genkit/go/ai"
//		"github.com/firebase/genkit/go/genkit"
//		"github.com/firebase/genkit/go/plugins/googlegenai" // Example plugin
//	)
//
//	func main() {
//		ctx := context.Background()
//
//		// Assumes a prompt file at ./prompts/jokePrompt.prompt
//		g := genkit.Init(ctx,
//			genkit.WithPlugins(&googlegenai.GoogleAI{}),
//			genkit.WithDefaultModel("googleai/gemini-3-flash-preview"),
//			genkit.WithPromptDir("./prompts"),
//		)
//
//		// Generate text using the default model
//		funFact, err := genkit.GenerateText(ctx, g, ai.WithPrompt("Tell me a fake fun fact!"))
//		if err != nil {
//			log.Fatalf("GenerateText failed: %v", err)
//		}
//		log.Println("Generated Fact:", funFact)
//
//		// Look up and execute a loaded prompt
//		jokePrompt := genkit.LookupPrompt(g, "jokePrompt")
//		if jokePrompt == nil {
//			log.Fatalf("Prompt 'jokePrompt' not found.")
//		}
//
//		resp, err := jokePrompt.Execute(ctx, nil) // Execute with default input (if any)
//		if err != nil {
//			log.Fatalf("jokePrompt.Execute failed: %v", err)
//		}
//		log.Println("Generated joke:", resp.Text())
//	}
func Init(ctx context.Context, opts ...GenkitOption) *Genkit {
	ctx, _ = signal.NotifyContext(ctx, os.Interrupt, syscall.SIGTERM)

	start := time.Now()

	gOpts := &genkitOptions{}
	for _, opt := range opts {
		if err := opt.apply(gOpts); err != nil {
			panic(fmt.Errorf("genkit.Init: error applying options: %w", err))
		}
	}

	// The reflection API runs under GENKIT_ENV=dev, or in any environment with
	// GENKIT_REFLECTION_ENABLED=true. An invalid setting fails Init rather than
	// silently falling back. Resolved once here and shared with logging setup.
	reflectCfg, err := resolveReflectionConfig(os.Getenv, gOpts.ReflectionPort)
	if err != nil {
		panic(fmt.Errorf("genkit.Init: %w", err))
	}
	configureLoggingOnce.Do(func() { configureLogging(reflectCfg.enabled()) })

	r := registry.New()
	g := &Genkit{reg: r}

	for _, plugin := range gOpts.Plugins {
		logger.Debug(ctx, "initializing plugin", "plugin", plugin.Name())
		pluginStart := time.Now()
		actions := plugin.Init(ctx)
		for _, action := range actions {
			action.Register(r)
		}
		r.RegisterPlugin(plugin.Name(), plugin)

		if mp, ok := plugin.(ai.MiddlewarePlugin); ok {
			descs, err := mp.Middlewares(ctx)
			if err != nil {
				panic(fmt.Errorf("genkit.Init: plugin %q Middlewares failed: %w", plugin.Name(), err))
			}
			for _, d := range descs {
				d.Register(r)
			}
		}
		logger.Debug(ctx, "initialized plugin",
			"plugin", plugin.Name(),
			"actions", len(actions),
			"duration", time.Since(pluginStart).Round(time.Millisecond))
	}

	ai.ConfigureFormats(r)
	ai.DefineGenerateAction(ctx, r)
	if gOpts.PromptFS != nil {
		dir := gOpts.PromptDir
		if dir == "" {
			dir = "prompts"
		}
		ai.LoadPromptDirFromFS(r, gOpts.PromptFS, dir, "")
	} else {
		loadPromptDirOS(r, gOpts.PromptDir, "")
	}

	r.RegisterValue(api.DefaultModelKey, gOpts.DefaultModel)
	r.RegisterValue(api.PromptDirKey, gOpts.PromptDir)
	r.RegisterValue(api.ExperimentalKey, gOpts.Experimental)

	if reflectCfg.enabled() {
		errCh := make(chan error, 1)
		serverStartCh := make(chan struct{})
		// startupErrCh carries the startup outcome to the select below. The
		// supervisor goroutine is the sole reader of errCh, so a post-startup
		// serve error can never be mistaken for a startup failure here, and a
		// startup failure never strands the supervisor waiting on a start
		// signal that will not come.
		startupErrCh := make(chan error, 1)

		if reflectCfg.mode == reflectionV2 {
			// V2: connect to the CLI's WebSocket server.
			go startReflectionServerV2(ctx, g, reflectionServerV2Options{
				URL:    reflectCfg.v2URL,
				Secret: reflectCfg.secret,
			}, errCh, serverStartCh)
		} else {
			// V1: start an HTTP reflection server. Startup errors arrive on
			// errCh; success closes serverStartCh.
			go startReflectionServer(ctx, g, reflectCfg, errCh, serverStartCh)
		}

		go func() {
			select {
			case <-serverStartCh:
				startupErrCh <- nil
				select {
				case err := <-errCh:
					if err != nil {
						logger.Error(ctx, "reflection server error", "error", err)
					}
				case <-ctx.Done():
				}
			case err := <-errCh:
				// Both channels can be ready when the server fails right
				// after starting; started-then-failed is a runtime error,
				// not a startup failure.
				select {
				case <-serverStartCh:
					startupErrCh <- nil
					if err != nil {
						logger.Error(ctx, "reflection server error", "error", err)
					}
				default:
					startupErrCh <- err
				}
			case <-ctx.Done():
			}
		}()

		select {
		case err := <-startupErrCh:
			if err != nil {
				panic(fmt.Errorf("genkit.Init: reflection server startup failed: %w", err))
			}
		case <-ctx.Done():
			panic(ctx.Err())
		}
	}

	logger.Info(ctx, "Genkit initialized",
		"env", api.CurrentEnvironment(),
		"plugins", pluginNames(gOpts.Plugins),
		"duration", time.Since(start).Round(time.Millisecond))

	return g
}

// pluginNames returns the names of the given plugins for the init log line.
func pluginNames(plugins []api.Plugin) []string {
	names := make([]string, len(plugins))
	for i, p := range plugins {
		names[i] = p.Name()
	}
	return names
}

// RegisterAction registers a [api.Action] that was previously created by calling
// NewX instead of DefineX.
//
// Example:
//
//	model := ai.NewModel(...)
//	genkit.RegisterAction(g, model)
func RegisterAction(g *Genkit, action api.Registerable) {
	action.Register(g.reg)
}

// LookupAction returns the action registered with g under key, or nil if
// none is registered. key is an action's fully qualified
// "/type/provider/name" identifier; build it with [api.NewKey] or
// [api.KeyFromName]. For example, an agent's getSnapshot companion is keyed
// by api.KeyFromName(api.ActionTypeAgentSnapshot, agentName).
//
// This is the generic, type-agnostic lookup. Prefer a typed accessor
// ([LookupModel], [LookupPrompt], etc.) when one exists for the kind of
// action you need.
func LookupAction(g *Genkit, key string) api.Action {
	return g.reg.LookupAction(key)
}

// DefineValue records an arbitrary value in the registry under the given
// name. Values are namespaced by convention using a "/type/name" key so
// tooling can enumerate them by type (e.g. the Dev UI's GET /api/values?type=).
// It panics if a value with the same name is already registered.
//
// This is the general-purpose counterpart of the typed Define* helpers, for
// plugins that need to publish non-action resources (e.g. catalogs) that the
// Dev UI or other components can discover via [ListValues].
func DefineValue(g *Genkit, name string, value any) {
	g.reg.RegisterValue(name, value)
}

// DefineValueIfAbsent registers value under name only if nothing is already
// registered under it in g's own registry, returning true if the value was
// stored and false if an entry already existed. Unlike [DefineValue] it never
// panics on a duplicate, so it is safe for concurrent register-if-absent
// callers (e.g. plugins seeding a shared resource) racing on the same key.
func DefineValueIfAbsent(g *Genkit, name string, value any) bool {
	return g.reg.RegisterValueIfAbsent(name, value)
}

// LookupValue returns the value registered with g under name, or nil if none
// is registered. It checks the current registry then falls back to the parent
// hierarchy.
func LookupValue(g *Genkit, name string) any {
	return g.reg.LookupValue(name)
}

// ListValues returns all values registered with g, keyed by their registration
// name. This includes values from the parent registry hierarchy.
func ListValues(g *Genkit) map[string]any {
	return g.reg.ListValues()
}

// DefineFlow defines a non-streaming flow, registers it by name as a
// [core.Action] of type Flow on g (making it discoverable by the Genkit CLI,
// Developer UI, and Reflection API), and returns a [core.Flow] runner for
// invoking the flow directly from Go via [core.Flow.Run]. When a flow is only
// invoked externally via the Genkit CLI or HTTP server, the returned value can
// be ignored.
//
// The provided function `fn` takes an input of type `In` and returns an output of type `Out`.
// Flows are the primary mechanism for orchestrating multi-step AI tasks in Genkit.
// Each run of a flow is traced, and steps within the flow can be traced using [Run].
//
// Example:
//
//	myFlow := genkit.DefineFlow(g, "mySimpleFlow",
//		func(ctx context.Context, name string) (string, error) {
//			greeting := fmt.Sprintf("Hello, %s!", name)
//			// You could add more steps here, potentially using genkit.Run()
//			return greeting, nil
//		},
//	)
//
//	// Later, run the flow:
//	result, err := myFlow.Run(ctx, "World")
//	if err != nil {
//		// handle error
//	}
//	fmt.Println(result) // Output: Hello, World!
func DefineFlow[In, Out any](g *Genkit, name string, fn core.Func[In, Out]) *core.Flow[In, Out, struct{}] {
	f := core.NewFlow(name, fn)
	f.Register(g.reg)
	return f
}

// DefineStreamingFlow defines a streaming flow, registers it by name as a
// [core.Action] of type Flow on g (making it discoverable by the Genkit CLI,
// Developer UI, and Reflection API), and returns a [core.Flow] runner capable
// of streaming. When a flow is only invoked externally via the Genkit CLI or
// HTTP server, the returned value can be ignored.
//
// The provided function `fn` takes an input of type `In`. It can optionally stream
// intermediate results of type `Stream` by invoking the provided callback function.
// Finally, it returns a final output of type `Out`.
//
// If the function supports streaming and the callback is non-nil when the flow is run,
// it should invoke the callback periodically with `Stream` values. The final `Out` value,
// typically an aggregation of the streamed data, is returned at the end.
// If the callback is nil or the function doesn't support streaming for a given input,
// it should simply compute and return the `Out` value directly.
//
// Example:
//
//	counterFlow := genkit.DefineStreamingFlow(g, "counter",
//		func(ctx context.Context, limit int, stream core.StreamCallback[int]) (string, error) {
//			if stream == nil { // Non-streaming case
//				return fmt.Sprintf("Counted up to %d", limit), nil
//			}
//			// Streaming case
//			for i := 1; i <= limit; i++ {
//				if err := stream(ctx, i); err != nil {
//					return "", fmt.Errorf("streaming error: %w", err)
//				}
//				// time.Sleep(100 * time.Millisecond) // Optional delay
//			}
//			return fmt.Sprintf("Finished counting to %d", limit), nil
//		},
//	)
//
//	// Later, run the flow with streaming. Stream returns a range-over-func
//	// iterator, so the error arrives as the loop's second value.
//	for result, err := range counterFlow.Stream(ctx, 5) {
//		if err != nil {
//			log.Printf("Stream error: %v", err)
//			break
//		}
//		if result.Done {
//			fmt.Println("Final Output:", result.Output) // Output: Finished counting to 5
//		} else {
//			fmt.Println("Stream Chunk:", result.Stream) // Outputs: 1, 2, 3, 4, 5
//		}
//	}
func DefineStreamingFlow[In, Out, Stream any](g *Genkit, name string, fn core.StreamingFunc[In, Out, Stream]) *core.Flow[In, Out, Stream] {
	f := core.NewStreamingFlow(name, fn)
	f.Register(g.reg)
	return f
}

// NewFlow creates a [core.Flow] without registering it as an action.
// To register the flow later, call [RegisterAction].
func NewFlow[In, Out any](name string, fn core.Func[In, Out]) *core.Flow[In, Out, struct{}] {
	return core.NewFlow(name, fn)
}

// NewStreamingFlow creates a streaming [core.Flow] without registering it as an action.
// To register the flow later, call [RegisterAction].
func NewStreamingFlow[In, Out, Stream any](name string, fn core.StreamingFunc[In, Out, Stream]) *core.Flow[In, Out, Stream] {
	return core.NewStreamingFlow(name, fn)
}

// Run executes the given function `fn` within the context of the current flow run,
// creating a distinct trace span for this step. It's used to add observability
// to specific sub-operations within a flow defined by [DefineFlow] or [DefineStreamingFlow].
// The `name` parameter provides a label for the trace span.
// It returns the output of `fn` and any error it produces.
//
// Example (within a DefineFlow function):
//
//	complexFlow := genkit.DefineFlow(g, "complexTask",
//		func(ctx context.Context, input string) (string, error) {
//			// Step 1: Process input (traced as "process-input")
//			processedInput, err := genkit.Run(ctx, "process-input", func() (string, error) {
//				// ... some processing ...
//				return strings.ToUpper(input), nil
//			})
//			if err != nil {
//				return "", err
//			}
//
//			// Step 2: Generate response (traced as "generate-response")
//			response, err := genkit.Run(ctx, "generate-response", func() (string, error) {
//				// ... call an AI model or another service ...
//				return "Response for " + processedInput, nil
//			})
//			if err != nil {
//				return "", err
//			}
//
//			return response, nil
//		},
//	)
//
// The step's context is not available to `fn`, so anything inside it that takes
// a context and traces its own work, such as an HTTP client or a database call,
// reports against the enclosing flow rather than against this step. Use
// [RunWithContext] for those; keep Run for pure work that traces nothing.
func Run[Out any](ctx context.Context, name string, fn func() (Out, error)) (Out, error) {
	return core.Run(ctx, name, fn)
}

// RunWithContext is [Run] with the step's own context passed to `fn`.
//
// Work that `fn` starts with that context nests under the step in the trace
// instead of under the flow, which is what makes a step's span cover the calls
// it is timing:
//
//	genkit.DefineFlow(g, "describe",
//		func(ctx context.Context, path string) (string, error) {
//			// The upload's own HTTP spans nest under "upload-image".
//			file, err := genkit.RunWithContext(ctx, "upload-image",
//				func(ctx context.Context) (*genai.File, error) {
//					return client.Files.UploadFromPath(ctx, path, nil)
//				})
//			if err != nil {
//				return "", err
//			}
//			// ... use file.URI in a request ...
//		},
//	)
//
// Passing the enclosing context instead of the one supplied here is the whole
// difference, and it is silent: the step still records the right duration while
// the calls it made appear beside it rather than beneath it.
func RunWithContext[Out any](ctx context.Context, name string, fn func(context.Context) (Out, error)) (Out, error) {
	return core.RunWithContext(ctx, name, fn)
}

// ListFlows returns a slice of all [api.Action] instances that represent
// flows registered with the Genkit instance `g`.
// This is useful for introspection or for dynamically exposing flow endpoints,
// for example, in an HTTP server.
func ListFlows(g *Genkit) []api.Action {
	acts := listActions(g)
	flows := []api.Action{}
	for _, act := range acts {
		if act.Type == api.ActionTypeFlow {
			flows = append(flows, g.reg.LookupAction(act.Key))
		}
	}
	return flows
}

// ListTools returns a slice of all [ai.Tool] instances that are registered
// with the Genkit instance `g`. This is useful for introspection and for
// exposing tools to external systems like MCP servers. Each tool appears once,
// sorted by name.
func ListTools(g *Genkit) []ai.Tool {
	tools := []ai.Tool{}
	seen := map[string]bool{}
	for _, desc := range listActions(g) {
		// A non-multipart tool is registered under both the "tool.v2" and the
		// legacy "tool" key, so the same name comes up twice.
		if desc.Type != api.ActionTypeToolV2 && desc.Type != api.ActionTypeTool {
			continue
		}
		if seen[desc.Name] {
			continue
		}
		seen[desc.Name] = true
		if tool := LookupTool(g, desc.Name); tool != nil {
			tools = append(tools, tool)
		}
	}
	return tools
}

// DefineModelAction defines a custom model implementation, registers it as a
// [core.Action] of type Model, and returns the concrete [ai.ModelAction].
//
// name identifies the model (e.g. "myProvider/myModel"), opts describes what it
// supports, and fn implements generation, streaming chunks through its callback.
//
// Config is the model's typed configuration; it is usually inferred from fn's
// signature. See [ai.NewModelAction] for how the request's config is
// deserialized and validated.
//
// For models that don't need to be registered (e.g., for plugin development or
// testing), use [ai.NewModelAction] instead.
//
// Example:
//
//	echoModel := genkit.DefineModelAction(g, "custom/echo",
//		&ai.ModelOptions{Supports: &ai.ModelSupports{Multiturn: true}},
//		func(ctx context.Context, req *ai.ModelRequest, cfg *echoConfig, cb ai.ModelStreamCallback) (*ai.ModelResponse, error) {
//			text := req.Messages[len(req.Messages)-1].Text()
//			if cb != nil {
//				cb(ctx, &ai.ModelResponseChunk{Content: []*ai.Part{ai.NewTextPart(text)}})
//			}
//			return &ai.ModelResponse{
//				Message:      ai.NewModelTextMessage(text),
//				FinishReason: ai.FinishReasonStop,
//			}, nil
//		})
func DefineModelAction[Config any](
	g *Genkit,
	name string,
	opts *ai.ModelOptions,
	fn ai.ModelActionFunc[Config],
) *ai.ModelAction {
	m := ai.NewModelAction(name, opts, fn)
	m.Register(g.reg)
	return m
}

// DefineModel defines a custom model implementation, registers it as a [core.Action]
// of type Model, and returns an [ai.Model] interface.
//
// Deprecated: Use [DefineModelAction], which passes the request's config
// to fn as a typed value instead of leaving it type-erased on the request.
func DefineModel(g *Genkit, name string, opts *ai.ModelOptions, fn ai.ModelFunc) ai.Model {
	m := ai.NewModel(name, opts, fn)
	m.Register(g.reg)
	return m
}

// DefineBackgroundModelAction defines a background model, registers it, and
// returns the concrete [ai.BackgroundModelAction].
//
// The `name` is the identifier the model uses to request the background model. The `opts`
// are the options for the background model. The `startFn` is the function that starts the background model.
// The `checkFn` is the function that checks the status of the background model.
//
// Config is the model's typed configuration; it is usually inferred from
// startFn's signature. See [ai.NewModelAction] for how the request's config is
// deserialized and validated.
//
// For background models that don't need to be registered (e.g., for plugin
// development), use [ai.NewBackgroundModelAction] instead.
func DefineBackgroundModelAction[Config any](
	g *Genkit,
	name string,
	opts *ai.BackgroundModelOptions,
	startFn ai.BackgroundModelActionFunc[Config],
	checkFn ai.CheckModelOpFunc,
) *ai.BackgroundModelAction {
	m := ai.NewBackgroundModelAction(name, opts, startFn, checkFn)
	m.Register(g.reg)
	return m
}

// DefineBackgroundModel defines a background model, registers it as a [ai.BackgroundModel],
// and returns an [ai.BackgroundModel].
//
// Deprecated: Use [DefineBackgroundModelAction], which passes the
// request's config to startFn as a typed value instead of leaving it
// type-erased on the request.
func DefineBackgroundModel(g *Genkit, name string, opts *ai.BackgroundModelOptions, startFn ai.StartModelOpFunc, checkFn ai.CheckModelOpFunc) ai.BackgroundModel {
	m := ai.NewBackgroundModel(name, opts, startFn, checkFn)
	m.Register(g.reg)
	return m
}

// LookupModel retrieves a registered [ai.Model] by its "<provider>/<model-id>"
// name (for example, "googleai/gemini-flash-latest"). It returns the model
// instance if found, or `nil` if no model with the given identifier is
// registered (e.g., via [DefineModelAction] or a plugin). It will try to
// resolve the model dynamically by matching the provider prefix; this does not
// necessarily mean the model ID is valid.
func LookupModel(g *Genkit, name string) ai.Model {
	return ai.LookupModel(g.reg, name)
}

// LookupBackgroundModel retrieves a registered background model by its provider and name.
// It returns the background action instance if found, or `nil` if no background model with the
// given identifier is registered.
func LookupBackgroundModel(g *Genkit, name string) ai.BackgroundModel {
	return ai.LookupBackgroundModel(g.reg, name)
}

// DefineTool defines a tool that can be used by models during generation,
// registers it as a [core.Action] of type Tool, and returns the concrete
// [ai.ToolAction].
// Tools allow models to interact with external systems or perform specific computations.
//
// The `name` is the identifier the model uses to request the tool. The `description`
// helps the model understand when to use the tool. The function `fn` implements
// the tool's logic, taking an [ai.ToolContext] and an input of type `In`, and
// returning an output of type `Out`. The input and output types determine the
// `inputSchema` and `outputSchema` in the tool's definition, which guide the model
// on how to provide input and interpret output.
//
// A tool that pauses generation to ask the caller something is defined with
// [DefineResumableTool] instead, which hands it the caller's answer.
//
// For tools that don't need to be registered (e.g., dynamically created tools),
// use [ai.NewTool] instead.
//
// # Options
//
// An explicit schema stands in for a type parameter, so the input options
// require In to be any and the output options require Out to be any; any
// other type panics here.
//
//   - [ai.WithInputSchema]: Provide a JSON schema for the input
//   - [ai.WithInputSchemaName]: Reference a pre-registered input schema by name
//   - [ai.WithInputType]: Derive the input schema from a Go value (prefer the In type parameter)
//   - [ai.WithOutputSchema]: Provide a JSON schema for the output
//   - [ai.WithOutputSchemaName]: Reference a pre-registered output schema by name
//   - [ai.WithStrictSchema]: Have the provider enforce the input schema strictly, where supported
//
// Example:
//
//	weatherTool := genkit.DefineTool(g, "getWeather", "Fetches the weather for a given city",
//		func(ctx *ai.ToolContext, city string) (string, error) {
//			// In a real scenario, call a weather API
//			log.Printf("Tool: Fetching weather for %s", city)
//			if city == "Paris" {
//				return "Sunny, 25°C", nil
//			}
//			return "Cloudy, 18°C", nil
//		},
//	)
//
//	// Use the tool in a generation request:
//	resp, err := genkit.Generate(ctx, g,
//		ai.WithPrompt("What's the weather like in Paris?"),
//		ai.WithTools(weatherTool), // Make the tool available
//		// Optionally use ai.WithToolChoice(...)
//	)
//	if err != nil {
//		log.Fatalf("Generate failed: %v", err)
//	}
//
//	fmt.Println(resp.Text()) // Might output something like "The weather in Paris is Sunny, 25°C."
func DefineTool[In, Out any](g *Genkit, name, description string, fn ai.ToolFunc[In, Out], opts ...ai.ToolOption) *ai.ToolAction[In, Out] {
	t := ai.NewTool(name, description, fn, opts...)
	t.Register(g.reg)
	return t
}

// DefineResumableTool defines a tool that can pause generation to ask the
// caller something and resume with the caller's answer, typed as Res,
// registers it as a [core.Action] of type Tool, and returns the concrete
// [ai.ResumableToolAction].
//
// Unlike [DefineTool], the function receives a plain [context.Context] and a
// third parameter for the resume payload: nil on the first call, and set to
// what the caller sent when the tool is re-executed after an interrupt. Inside
// the function, return [github.com/firebase/genkit/go/ai/tool.Interrupt] to
// pause, with typed data if there is something to say about the pause. Res must
// be a struct or a map with string keys, so that the payload serializes to a
// JSON object; any other type panics here. The schema inferred from Res is
// advertised on the tool's definition as the "resumeSchema" metadata. A
// payload built as Res reaches the function as is; any other, such as one
// that crossed the wire, is validated against that schema before the tool
// re-executes, as the model's input is against In.
//
// The caller claims the interrupted part with
// [ai.ResumableToolAction.Interrupted], which decodes the input to In,
// then re-executes the tool with [ai.InterruptedCall.Restart] or answers the
// call outright with [ai.InterruptedCall.Respond], and resumes generation
// with [ai.WithResume].
//
// # Options
//
// An explicit schema stands in for a type parameter, so the input options
// require In to be any and the output options require Out to be any; any
// other type panics here.
//
//   - [ai.WithInputSchema]: Provide a JSON schema for the input
//   - [ai.WithInputSchemaName]: Reference a pre-registered input schema by name
//   - [ai.WithInputType]: Derive the input schema from a Go value (prefer the In type parameter)
//   - [ai.WithOutputSchema]: Provide a JSON schema for the output
//   - [ai.WithOutputSchemaName]: Reference a pre-registered output schema by name
//   - [ai.WithStrictSchema]: Have the provider enforce the input schema strictly, where supported
//
// Example:
//
//	type TransferInput struct {
//		ToAccount string  `json:"toAccount"`
//		Amount    float64 `json:"amount"`
//	}
//
//	type Confirmation struct {
//		Approved bool `json:"approved"`
//	}
//
//	transferMoney := genkit.DefineResumableTool(g, "transferMoney",
//		"Transfers money to another account.",
//		func(ctx context.Context, input TransferInput, confirm *Confirmation) (string, error) {
//			if confirm == nil && input.Amount > 100 {
//				return "", tool.Interrupt(ctx, nil) // Pause; the input says what to approve.
//			}
//			if confirm != nil && !confirm.Approved {
//				return "Transfer cancelled.", nil
//			}
//			return "Transfer completed.", nil
//		},
//	)
//
//	resp, _ := genkit.Generate(ctx, g,
//		ai.WithPrompt("Transfer $200 to Alice"),
//		ai.WithTools(transferMoney),
//	)
//
//	var parts []*ai.Part
//	for _, part := range resp.Interrupts() {
//		if call, ok := transferMoney.Interrupted(part); ok {
//			// Ask the person, then re-execute the tool with their answer. It
//			// arrives as the tool's *Confirmation parameter.
//			approved := askHuman(call.Input.Amount, call.Input.ToAccount)
//			parts = append(parts, call.Restart(Confirmation{Approved: approved}))
//		}
//	}
//	if len(parts) > 0 {
//		resp, _ = genkit.Generate(ctx, g,
//			ai.WithMessages(resp.History()...),
//			ai.WithTools(transferMoney),
//			ai.WithResume(parts...),
//		)
//	}
func DefineResumableTool[In, Out, Res any](g *Genkit, name, description string, fn ai.ResumableToolFunc[In, Out, Res], opts ...ai.ToolOption) *ai.ResumableToolAction[In, Out, Res] {
	t := ai.NewResumableTool(name, description, fn, opts...)
	t.Register(g.reg)
	return t
}

// DefineToolWithInputSchema defines a tool with a custom input schema that can be used by models during generation,
// registers it as a [core.Action] of type Tool, and returns the concrete [ai.ToolAction].
//
// This variant of [DefineTool] allows specifying a JSON Schema for the tool's input, providing more
// control over input validation and model guidance. The input parameter to the tool function will be
// of type `any` and should be validated/processed according to the schema.
//
// The `name` is the identifier the model uses to request the tool. The `description` helps the model
// understand when to use the tool. The `inputSchema` defines the expected structure and constraints
// of the input. The function `fn` implements the tool's logic, taking an [ai.ToolContext] and an
// input of type `any`, and returning an output of type `Out`.
//
// Deprecated: Use [DefineTool] with [ai.WithInputSchema] instead.
//
// Example:
//
//	// Define a custom input schema
//	inputSchema := map[string]any{
//		"type": "object",
//		"properties": map[string]any{
//			"city": map[string]any{"type": "string"},
//			"unit": map[string]any{
//				"type": "string",
//				"enum": []any{"C", "F"},
//			},
//		},
//		"required": []string{"city"},
//	}
//
//	// Define the tool with the schema
//	weatherTool := genkit.DefineTool(g, "getWeather",
//		"Fetches the weather for a given city with unit preference",
//		func(ctx *ai.ToolContext, input any) (string, error) {
//			// Parse and validate input
//			data := input.(map[string]any)
//			city := data["city"].(string)
//			unit := "C" // default
//			if u, ok := data["unit"].(string); ok {
//				unit = u
//			}
//			// Implementation...
//			return fmt.Sprintf("Weather in %s: 25°%s", city, unit), nil
//		},
//		ai.WithInputSchema(inputSchema),
//	)
func DefineToolWithInputSchema[Out any](g *Genkit, name, description string, inputSchema map[string]any, fn ai.ToolFunc[any, Out]) *ai.ToolAction[any, Out] {
	t := ai.NewTool(name, description, fn, ai.WithInputSchema(inputSchema))
	t.Register(g.reg)
	return t
}

// DefineMultipartTool defines a multipart tool that can be used by models during generation,
// registers it as a [core.Action] of type Tool, and returns the concrete
// [ai.ToolAction].
// Unlike regular tools that return just an output value, multipart tools can return
// both an output value and additional content parts (like images or other media).
//
// The `name` is the identifier the model uses to request the tool. The `description`
// helps the model understand when to use the tool. The function `fn` implements
// the tool's logic, taking an [ai.ToolContext] and an input of type `In`, and
// returning an [ai.MultipartToolResponse] which contains both the output and optional
// content parts.
//
// For multipart tools that don't need to be registered (e.g., dynamically created tools),
// use [ai.NewMultipartTool] instead.
//
// # Options
//
// An explicit input schema stands in for In, which must then be any; the
// output options describe the logical output (the envelope's output field)
// the tool advertises, and carry no such constraint.
//
//   - [ai.WithInputSchema]: Provide a JSON schema for the input
//   - [ai.WithInputSchemaName]: Reference a pre-registered input schema by name
//   - [ai.WithInputType]: Derive the input schema from a Go value
//   - [ai.WithOutputSchema]: Provide a JSON schema for the advertised output
//   - [ai.WithOutputSchemaName]: Reference a pre-registered output schema by name
//   - [ai.WithStrictSchema]: Have the provider enforce the input schema strictly, where supported
//
// Example:
//
//	type ImageGenInput struct {
//		Prompt string `json:"prompt"`
//		Style  string `json:"style,omitempty"`
//	}
//
//	imageGenTool := genkit.DefineMultipartTool(g, "generateImage", "Generates an image from a text prompt",
//		func(ctx *ai.ToolContext, input ImageGenInput) (*ai.MultipartToolResponse, error) {
//			// In a real scenario, call an image generation API
//			log.Printf("Tool: Generating image for prompt: %s", input.Prompt)
//
//			// Generate image bytes (placeholder)
//			imageBytes := []byte{...}
//
//			return &ai.MultipartToolResponse{
//				Output: map[string]any{
//					"status": "success",
//					"prompt": input.Prompt,
//				},
//				Content: []*ai.Part{
//					ai.NewMediaPart("image/png", string(imageBytes)),
//				},
//			}, nil
//		},
//	)
//
//	// Use the tool in a generation request:
//	resp, err := genkit.Generate(ctx, g,
//		ai.WithPrompt("Create an image of a sunset over mountains"),
//		ai.WithTools(imageGenTool),
//	)
//	if err != nil {
//		log.Fatalf("Generate failed: %v", err)
//	}
//
//	fmt.Println(resp.Text())
//
// Deprecated: Use [DefineTool] and attach content parts with
// [github.com/firebase/genkit/go/ai/tool.AttachParts], which keeps the output
// type (and therefore the advertised output schema).
func DefineMultipartTool[In any](g *Genkit, name, description string, fn ai.MultipartToolFunc[In], opts ...ai.ToolOption) *ai.ToolAction[In, *ai.MultipartToolResponse] {
	t := ai.NewMultipartTool(name, description, fn, opts...)
	t.Register(g.reg)
	return t
}

// LookupTool retrieves a registered tool by its name.
// It returns the tool instance if found, or `nil` if no tool with the
// given name is registered (e.g., via [DefineTool]).
// Since the types are not known at lookup time, it returns a type-erased tool;
// an interrupt it raised is resolved on the part, with [ai.Part.ToToolRestart]
// and [ai.Part.ToToolResponse], and generation resumes with
// [ai.WithResume].
func LookupTool(g *Genkit, name string) ai.Tool {
	return ai.LookupTool(g.reg, name)
}

// DefineMiddleware registers a middleware descriptor with the Genkit instance
// and returns the resulting [*ai.MiddlewareDesc]. Registered middleware is
// surfaced to the Dev UI and addressable by name for cross-runtime dispatch.
//
// This is the path for application code that declares its own middleware
// directly. Plugins should instead construct descriptors with [ai.NewMiddleware]
// (no registration) and return them from [ai.MiddlewarePlugin.Middlewares];
// [Init] registers those descriptors during plugin setup.
//
// The `description` is a human-readable explanation shown in the Dev UI. The
// `prototype` is a value of a type that implements [ai.Middleware]. Its
// [ai.Middleware.Name] method supplies the registered name, and each
// JSON-dispatched invocation copies it so unexported plugin-level state
// carries into the call while the call's own config is unmarshalled over the
// exported fields (see [ai.Middleware] for what belongs where).
//
// For pure Go use, registration is not strictly required: passing a middleware
// config directly to [ai.WithUse] invokes its [ai.Middleware.New] method on
// the local fast path without a registry lookup. Registration is what makes
// the middleware visible to the Dev UI and callable from other runtimes. For
// ad-hoc one-off middleware that doesn't need Dev UI visibility, use
// [ai.MiddlewareFunc] instead of defining a type.
//
// Example:
//
//	type Trace struct {
//		Label string `json:"label,omitempty"`
//	}
//
//	func (Trace) Name() string { return "mine/trace" }
//
//	func (t Trace) New(ctx context.Context) (*ai.Hooks, error) {
//		return &ai.Hooks{
//			WrapModel: func(ctx context.Context, p *ai.ModelParams, next ai.ModelNext) (*ai.ModelResponse, error) {
//				start := time.Now()
//				resp, err := next(ctx, p)
//				log.Printf("[%s] model call took %s", t.Label, time.Since(start))
//				return resp, err
//			},
//		}, nil
//	}
//
//	// Register so it appears in the Dev UI and can be called by name:
//	genkit.DefineMiddleware(g, "logs model call latency", Trace{})
//
//	// Use it per-call:
//	resp, err := genkit.Generate(ctx, g,
//		ai.WithPrompt("hello"),
//		ai.WithUse(Trace{Label: "debug"}),
//	)
func DefineMiddleware[M ai.Middleware](g *Genkit, description string, prototype M) *ai.MiddlewareDesc {
	d := ai.NewMiddleware(description, prototype)
	d.Register(g.reg)
	return d
}

// LookupMiddleware retrieves a registered middleware descriptor by its name.
// It returns the descriptor if found, or `nil` if no middleware with the
// given name is registered (e.g., via [DefineMiddleware] or through a
// plugin's [ai.MiddlewarePlugin.Middlewares] method).
func LookupMiddleware(g *Genkit, name string) *ai.MiddlewareDesc {
	return ai.LookupMiddleware(g.reg, name)
}

// DefinePrompt defines a prompt programmatically, registers it as a [core.Action]
// of type Prompt, and returns an executable [ai.Prompt].
//
// This provides an alternative to defining prompts in `.prompt` files, offering
// more flexibility through Go code. Prompts encapsulate configuration (model, parameters),
// message templates (system, user, history), input/output schemas, and associated tools.
//
// Prompts can be executed in two main ways:
//  1. Render + Generate: Call [ai.Prompt.Render] to get [ai.GenerateActionOptions],
//     modify them if needed, and pass them to [GenerateWithRequest].
//  2. Execute: Call [ai.Prompt.Execute] directly, passing input and execution options.
//
// For prompts that don't need to be registered (e.g., for single-use or testing),
// use [ai.NewPrompt] instead.
//
// # Options
//
// Model and Configuration:
//   - [ai.WithModel]: Specify the model (accepts [ai.Model] or [ai.ModelRef])
//   - [ai.WithModelName]: Specify model by name string
//   - [ai.WithConfig]: Set generation parameters (temperature, max tokens, etc.)
//
// Prompt Content:
//
// Only [ai.WithSystem], [ai.WithPrompt], and [ai.WithMessagesTemplate] take
// dotprompt templates. Everything else is content the caller already produced
// and is used verbatim, so it may hold user data and literal braces. The first
// two each fill a single message whose role is fixed, so a {{role}} marker in
// either is an error; [ai.WithMessagesTemplate] is where turns with their own
// roles belong.
//
// The ...Fn options take a function that declares its own input type. Genkit
// converts whatever the caller supplied, so one function serves an in-process
// call, the default from [ai.WithInputType], and the reflection API alike. An
// input that cannot be converted fails with [ai.ErrInputTypeMismatch].
//
//   - [ai.WithPrompt]: Set the user prompt template (supports {{variable}} syntax)
//   - [ai.WithPromptFn]: Set a function that generates the user prompt from the input
//   - [ai.WithPromptParts]: Set fixed multi-part user content, such as text plus media
//   - [ai.WithPromptPartsFn]: As above, derived from the input
//   - [ai.WithSystem]: Set system instructions template
//   - [ai.WithSystemFn]: Set a function that generates system instructions from the input
//   - [ai.WithSystemParts]: Set fixed multi-part system content, such as text plus media
//   - [ai.WithSystemPartsFn]: As above, derived from the input
//   - [ai.WithMessages]: Provide static conversation history
//   - [ai.WithMessagesTemplate]: Provide the conversation as a multi-turn template
//   - [ai.WithMessagesFn]: Provide a function that generates conversation history
//
// Setting any of the three makes the prompt responsible for the conversation
// passed to [ai.Prompt.Execute]: it is no longer spliced in automatically, and
// the prompt places it with {{history}} in the template or
// [ai.HistoryFromContext] in the function. A prompt that sets none of them has
// the caller's conversation used directly, between the system message and the
// user prompt.
//
// Repeats merge by the rules in the [ai] package doc: the four system options
// share one message and the four prompt options share another, so the last one
// set in each group wins, while documents and messages accumulate. The one
// refused combination is [ai.WithMessagesTemplate] alongside [ai.WithMessages]
// or [ai.WithMessagesFn], which panics here.
//
// Context Documents:
//   - [ai.WithDocs]: Attach a fixed set of context documents
//   - [ai.WithDocsFn]: Select context documents from the input, e.g. via a retriever
//
// Input Schema:
//   - [ai.WithInputType]: Set input schema from a Go type (provides default values)
//   - [ai.WithInputSchema]: Provide a custom JSON schema for input
//   - [ai.WithInputSchemaName]: Reference a pre-registered schema by name
//
// Output Schema:
//   - [ai.WithOutputType]: Set output schema from a Go type
//   - [ai.WithOutputSchema]: Provide a custom JSON schema for output
//   - [ai.WithOutputSchemaName]: Reference a pre-registered schema by name
//   - [ai.WithOutputFormat]: Specify output format (json, text, etc.)
//
// Tools and Resources:
//   - [ai.WithTools]: Enable tools the model can call
//   - [ai.WithToolChoice]: Control whether tool calls are required, optional, or disabled
//   - [ai.WithMaxTurns]: Set maximum tool call iterations
//   - [ai.WithResources]: Attach resources available during generation
//
// Metadata:
//   - [ai.WithDescription]: Set a description for the prompt
//   - [ai.WithMetadata]: Set arbitrary metadata
//
// Example:
//
//	type GeoInput struct {
//		Country string `json:"country"`
//	}
//
//	type GeoOutput struct {
//		Capital string `json:"capital"`
//	}
//
//	// Define the prompt
//	capitalPrompt := genkit.DefinePrompt(g, "findCapital",
//		ai.WithDescription("Finds the capital of a country."),
//		ai.WithModelName("googleai/gemini-3-flash-preview"),
//		ai.WithSystem("You are a helpful geography assistant."),
//		ai.WithPrompt("What is the capital of {{country}}?"),
//		ai.WithInputType(GeoInput{Country: "USA"}),
//		ai.WithOutputType(GeoOutput{}),
//		// Config is provider-specific, e.g., genai.GenerateContentConfig for Google AI
//	)
//
//	// Option 1: Render + Generate (using default input "USA")
//	actionOpts, err := capitalPrompt.Render(ctx, nil) // nil input uses default
//	if err != nil {
//		log.Fatalf("Render failed: %v", err)
//	}
//	resp1, err := genkit.GenerateWithRequest(ctx, g, actionOpts, nil, nil)
//	if err != nil {
//		log.Fatalf("GenerateWithRequest failed: %v", err)
//	}
//	var out1 GeoOutput
//	if err = resp1.Output(&out1); err != nil {
//		log.Fatalf("Output failed: %v", err)
//	}
//	fmt.Printf("Capital of USA: %s\n", out1.Capital) // Output: Capital of USA: Washington D.C.
//
//	// Option 2: Execute directly (with new input)
//	resp2, err := capitalPrompt.Execute(ctx, ai.WithInput(GeoInput{Country: "France"}))
//	if err != nil {
//		log.Fatalf("Execute failed: %v", err)
//	}
//	var out2 GeoOutput
//	if err = resp2.Output(&out2); err != nil {
//		log.Fatalf("Output failed: %v", err)
//	}
//	fmt.Printf("Capital of France: %s\n", out2.Capital) // Output: Capital of France: Paris
func DefinePrompt(g *Genkit, name string, opts ...ai.PromptOption) ai.Prompt {
	return ai.DefinePrompt(g.reg, name, opts...)
}

// LookupPrompt retrieves a registered [ai.Prompt] by its name.
// Prompts can be registered via [DefinePrompt] or loaded automatically from
// `.prompt` files in the directory specified by [WithPromptDir] or [LoadPromptDir].
// It returns the prompt instance if found, or `nil` otherwise. See
// [ai.LookupPrompt] for how prompts loaded from subdirectories are found.
func LookupPrompt(g *Genkit, name string) ai.Prompt {
	return ai.LookupPrompt(g.reg, name)
}

// ListPromptDescriptors returns descriptors for executable prompts registered
// with g, including prompts defined in Go and loaded from .prompt files, sorted
// by name. Named input schemas are resolved where possible.
func ListPromptDescriptors(g *Genkit) []api.ActionDesc {
	var prompts []api.ActionDesc
	for _, desc := range listActions(g) {
		if desc.Type == api.ActionTypeExecutablePrompt {
			prompts = append(prompts, desc)
		}
	}
	return prompts
}

// DefineSchema defines a named JSON schema and registers it in the registry.
//
// Registered schemas can be referenced by name in prompts (both `.prompt` files
// and programmatic definitions) to define input or output structures.
// The `schema` argument must be a JSON schema definition represented as a map.
//
// Example:
//
//	genkit.DefineSchema(g, "User", map[string]any{
//	    "type": "object",
//	    "properties": map[string]any{
//	        "name": map[string]any{"type": "string"},
//	        "age":  map[string]any{"type": "integer"},
//	    },
//	    "required": []string{"name"}
//	})
//
//	genkit.Generate(ctx, g, ai.WithOutputSchemaName("User"), ai.WithPrompt("What is your name?"))
func DefineSchema(g *Genkit, name string, schema map[string]any) {
	g.reg.RegisterSchema(name, schema)
}

// DefineSchemasFor defines named JSON schemas derived from the given values'
// Go types and registers them, each under its type's name.
//
// This is an alternative to [DefineSchema] for schemas that mirror existing Go
// types. Applications commonly register several schemas up front for `.prompt`
// files to reference, so it takes one or many in a single call. It panics if a
// value is a map, nil, or of an unnamed type; use [DefineSchema] to register a
// raw JSON schema under an explicit name.
//
// Example:
//
//	type User struct {
//	    Name string `json:"name"`
//	    Age int `json:"age"`
//	}
//
//	genkit.DefineSchemasFor(g, User{}, Order{})
//
//	genkit.Generate(ctx, g, ai.WithOutputSchemaName("User"), ai.WithPrompt("What is your name?"))
func DefineSchemasFor(g *Genkit, values ...any) {
	defineSchemasFor(g, "genkit.DefineSchemasFor", values...)
}

// defineSchemasFor implements [DefineSchemasFor]; fnName attributes the guard
// panics to the exported function the caller actually used.
func defineSchemasFor(g *Genkit, fnName string, values ...any) {
	for _, v := range values {
		t := reflect.TypeOf(v)
		for t != nil && t.Kind() == reflect.Ptr {
			t = t.Elem()
		}
		switch {
		case t != nil && t.Kind() == reflect.Map:
			panic(fnName + ": got a map; use DefineSchema(name, schema) to register a raw JSON schema")
		case t == nil || t.Name() == "":
			panic(fnName + ": value must be of a named type; use DefineSchema(name, schema) to name it explicitly")
		}
		g.reg.RegisterSchema(t.Name(), core.InferSchemaMap(v))
	}
}

// DefineSchemaFor defines a named JSON schema derived from a Go type
// and registers it under that type's name.
//
// It is the single-type form of [DefineSchemasFor], for when naming the type is
// more natural than constructing a value of it. Both register the same schema
// under the same name; prefer [DefineSchemasFor] when registering several.
//
// Example:
//
//	type User struct {
//	    Name string `json:"name"`
//	    Age int `json:"age"`
//	}
//
//	genkit.DefineSchemaFor[User](g)
//
//	genkit.Generate(ctx, g, ai.WithOutputSchemaName("User"), ai.WithPrompt("What is your name?"))
func DefineSchemaFor[T any](g *Genkit) {
	var v T
	defineSchemasFor(g, "genkit.DefineSchemaFor", v)
}

// DefineDataPrompt creates a new [ai.DataPrompt] with strongly-typed input and output.
// It automatically infers input schema from the In type parameter and configures
// output schema and JSON format from the Out type parameter (unless Out is string).
//
// This is a convenience wrapper around [DefinePrompt] that provides compile-time
// type safety for both input and output. For prompts that don't need to be registered,
// use [ai.NewDataPrompt] instead.
//
// DefineDataPrompt accepts the same options as [DefinePrompt]. See [DefinePrompt] for
// the full list of available options. Note that input and output schemas are automatically
// inferred from the type parameters.
//
// Example:
//
//	type GeoInput struct {
//		Country string `json:"country"`
//	}
//
//	type GeoOutput struct {
//		Capital string `json:"capital"`
//	}
//
//	capitalPrompt := genkit.DefineDataPrompt[GeoInput, GeoOutput](g, "findCapital",
//		ai.WithModelName("googleai/gemini-3-flash-preview"),
//		ai.WithSystem("You are a helpful geography assistant."),
//		ai.WithPrompt("What is the capital of {{country}}?"),
//	)
//
//	output, resp, err := capitalPrompt.Execute(ctx, GeoInput{Country: "France"})
//	if err != nil {
//		log.Fatalf("Execute failed: %v", err)
//	}
//	fmt.Printf("Capital: %s\n", output.Capital)
func DefineDataPrompt[In, Out any](g *Genkit, name string, opts ...ai.PromptOption) *ai.DataPrompt[In, Out] {
	return ai.DefineDataPrompt[In, Out](g.reg, name, opts...)
}

// LookupDataPrompt looks up a prompt by name and wraps it with type information.
// This is useful for wrapping prompts loaded from .prompt files with strong types.
// It returns nil if the prompt was not found.
func LookupDataPrompt[In, Out any](g *Genkit, name string) *ai.DataPrompt[In, Out] {
	return ai.LookupDataPrompt[In, Out](g.reg, name)
}

// GenerateWithRequest performs a model generation request using explicitly provided
// [ai.GenerateActionOptions]. This function is typically used in conjunction with
// prompts defined via [DefinePrompt], where [ai.Prompt.Render] produces the
// `actionOpts`. It allows fine-grained control over the request sent to the model.
//
// It accepts optional model middleware (`mw`) for intercepting/modifying the request/response,
// and an optional streaming callback (`cb`) of type [ai.ModelStreamCallback] to receive
// response chunks as they arrive.
//
// [ai.Prompt.Execute] attaches the conversation for the render; pairing Render
// with this function does not, so a prompt that places the conversation itself
// sees none unless the render context carries one. Pass it with
// [ai.NewHistoryContext], which is how the agent runtime drives a prompt.
//
// Example (using options rendered from a prompt):
//
//	myPrompt := genkit.LookupPrompt(g, "myDefinedPrompt")
//	actionOpts, err := myPrompt.Render(ctx, map[string]any{"topic": "go programming"})
//	if err != nil {
//		// handle error
//	}
//
//	// Optional: Modify actionOpts here if needed (config is provider-specific)
//
//	resp, err := genkit.GenerateWithRequest(ctx, g, actionOpts, nil, nil) // No middleware or streaming
//	if err != nil {
//		// handle error
//	}
//	fmt.Println(resp.Text())
func GenerateWithRequest(ctx context.Context, g *Genkit, actionOpts *ai.GenerateActionOptions, mw []ai.ModelMiddleware, cb ai.ModelStreamCallback) (*ai.ModelResponse, error) {
	return ai.GenerateWithRequest(ctx, g.reg, actionOpts, mw, cb)
}

// Generate performs a model generation request using a flexible set of options
// provided via [ai.GenerateOption] arguments. It's a convenient way to make
// generation calls without pre-defining a prompt object.
//
// A generation failure returns the classified error together with a partial
// [ai.ModelResponse] that preserves the progress the tool loop made before
// failing; see [ai.Generate] for the contract.
//
// # Options
//
// Model and Configuration:
//   - [ai.WithModel]: Specify the model (accepts [ai.Model] or [ai.ModelRef])
//   - [ai.WithModelName]: Specify model by name string (e.g., "googleai/gemini-3-flash-preview")
//   - [ai.WithConfig]: Set generation parameters (temperature, max tokens, etc.)
//
// Prompting:
//
// Nothing here is templated: Generate has no prompt input to render against, so
// content functions receive the zero value of their input type. Use
// [DefinePrompt] for templates and input-driven content.
//
//   - [ai.WithPrompt]: Set the user prompt (supports format strings)
//   - [ai.WithPromptFn]: Set a function that generates the user prompt dynamically
//   - [ai.WithPromptParts]: Set fixed multi-part user content, such as text plus media
//   - [ai.WithPromptPartsFn]: As above, from a function
//   - [ai.WithSystem]: Set system instructions
//   - [ai.WithSystemFn]: Set a function that generates system instructions dynamically
//   - [ai.WithSystemParts]: Set fixed multi-part system content, such as text plus media
//   - [ai.WithSystemPartsFn]: As above, from a function
//   - [ai.WithMessages]: Provide conversation history
//   - [ai.WithMessagesFn]: Provide a function that generates conversation history
//
// [ai.WithMessagesTemplate] is absent by design: compiling a template needs a
// prompt, so it is a [ai.PromptOption] and passing it here does not compile.
//
// Tools and Resources:
//   - [ai.WithTools]: Enable tools the model can call
//   - [ai.WithToolChoice]: Control whether tool calls are required, optional, or disabled
//   - [ai.WithMaxTurns]: Set maximum tool call iterations
//   - [ai.WithReturnToolRequests]: Return tool requests instead of executing them
//   - [ai.WithResources]: Attach resources available during generation
//
// Output:
//   - [ai.WithOutputType]: Request structured output matching a Go type
//   - [ai.WithOutputSchema]: Provide a custom JSON schema for output
//   - [ai.WithOutputSchemaName]: Reference a pre-registered schema by name
//   - [ai.WithOutputFormat]: Specify output format (json, text, etc.)
//   - [ai.WithOutputEnums]: Constrain output to specific enum values
//
// Context and Streaming:
//   - [ai.WithDocs]: Provide context documents
//   - [ai.WithTextDocs]: Provide context as text strings
//   - [ai.WithStreaming]: Enable streaming with a callback function
//   - [ai.WithMiddleware]: Apply middleware to the model request/response
//
// Tool Continuation:
//   - [ai.WithResume]: Resume generation after an interrupt with the parts that resolve it
//
// Example:
//
//	resp, err := genkit.Generate(ctx, g,
//		ai.WithModelName("googleai/gemini-3-flash-preview"),
//		ai.WithPrompt("Write a short poem about clouds."),
//	)
//	if err != nil {
//		log.Fatalf("Generate failed: %v", err)
//	}
//
//	fmt.Println(resp.Text())
func Generate(ctx context.Context, g *Genkit, opts ...ai.GenerateOption) (*ai.ModelResponse, error) {
	return ai.Generate(genkitCtxKey.NewContext(ctx, g), g.reg, opts...)
}

// GenerateStream generates a model response and streams the output.
// It returns an iterator that yields streaming results.
//
// If the yield function is passed a non-nil error, generation has failed with that
// error; the yield function will not be called again.
//
// If the yield function's [ai.ModelStreamValue] argument has Done == true, the value's
// Response field contains the final response; the yield function will not be called again.
//
// Otherwise the Chunk field of the passed [ai.ModelStreamValue] holds a streamed chunk.
//
// GenerateStream accepts the same options as [Generate]. See [Generate] for the full
// list of available options.
//
// Example:
//
//	for result, err := range genkit.GenerateStream(ctx, g,
//		ai.WithPrompt("Tell me a story about a brave knight."),
//	) {
//		if err != nil {
//			log.Fatalf("Stream error: %v", err)
//		}
//		if result.Done {
//			fmt.Println("\nFinal response:", result.Response.Text())
//		} else {
//			fmt.Print(result.Chunk.Text())
//		}
//	}
func GenerateStream(ctx context.Context, g *Genkit, opts ...ai.GenerateOption) iter.Seq2[*ai.ModelStreamValue, error] {
	return ai.GenerateStream(genkitCtxKey.NewContext(ctx, g), g.reg, opts...)
}

// GenerateOperation performs a model generation request using a flexible set of options
// provided via [ai.GenerateOption] arguments. It's designed for long-running generation
// tasks that may not complete immediately.
//
// Unlike [Generate], this function returns a [ai.ModelOperation] which can be used to
// check the status of the operation and get the result. Use [CheckModelOperation] to
// poll for completion.
//
// GenerateOperation accepts the same options as [Generate]. See [Generate] for the full
// list of available options.
//
// Example:
//
//	op, err := genkit.GenerateOperation(ctx, g,
//		ai.WithModelName("googleai/veo-3.1-generate-preview"),
//		ai.WithPrompt("A banana riding a bicycle."),
//	)
//	if err != nil {
//		log.Fatalf("GenerateOperation failed: %v", err)
//	}
//
//	fmt.Println(op.ID)
//
//	// Check the status of the operation
//	op, err = genkit.CheckModelOperation(ctx, g, op)
//	if err != nil {
//		log.Fatalf("failed to check operation status: %v", err)
//	}
//
//	fmt.Println(op.Done)
//
//	// Get the result of the operation
//	fmt.Println(op.Output.Text())
func GenerateOperation(ctx context.Context, g *Genkit, opts ...ai.GenerateOption) (*ai.ModelOperation, error) {
	return ai.GenerateOperation(genkitCtxKey.NewContext(ctx, g), g.reg, opts...)
}

// CheckModelOperation checks the status of a background model operation by looking up the model and calling its Check method.
func CheckModelOperation(ctx context.Context, g *Genkit, op *ai.ModelOperation) (*ai.ModelOperation, error) {
	return ai.CheckModelOperation(ctx, g.reg, op)
}

// GenerateText performs a model generation request similar to [Generate], but
// directly returns the generated text content as a string. It's a convenience
// wrapper for cases where only the textual output is needed. On error, the
// text of the partial response (usually empty) is returned with the error.
//
// GenerateText accepts the same options as [Generate]. See [Generate] for the full
// list of available options.
//
// Example:
//
//	joke, err := genkit.GenerateText(ctx, g,
//		ai.WithPrompt("Tell me a funny programming joke."),
//	)
//	if err != nil {
//		log.Fatalf("GenerateText failed: %v", err)
//	}
//	fmt.Println(joke)
func GenerateText(ctx context.Context, g *Genkit, opts ...ai.GenerateOption) (string, error) {
	return ai.GenerateText(genkitCtxKey.NewContext(ctx, g), g.reg, opts...)
}

// GenerateData performs a model generation request, expecting structured output
// (typically JSON) that conforms to the schema inferred from the Out type parameter.
// It automatically sets output type and JSON format, unmarshals the response, and
// returns the typed result.
//
// GenerateData accepts the same options as [Generate]. See [Generate] for the full
// list of available options. Note that output options like [ai.WithOutputType] are
// automatically applied based on the Out type parameter.
//
// A refusal fails with [ai.ErrGenerationBlocked]. When the response carries no
// text output (tool requests or interrupts instead), or generation ended
// aborted, interrupted, or other, the typed output is nil and no error is
// returned; check the returned response's FinishReason, Interrupts(), and
// ToolRequests() to handle those. A generation failure returns its error
// alongside the partial response [ai.Generate] documents, with a nil output.
//
// Example:
//
//	type BookInfo struct {
//		Title  string `json:"title"`
//		Author string `json:"author"`
//		Year   int    `json:"year"`
//	}
//
//	book, _, err := genkit.GenerateData[BookInfo](ctx, g,
//		ai.WithPrompt("Tell me about 'The Hitchhiker's Guide to the Galaxy'."),
//	)
//	if err != nil {
//		log.Fatalf("GenerateData failed: %v", err)
//	}
//
//	log.Printf("Book: %+v\n", book) // Output: Book: {Title:The Hitchhiker's Guide to the Galaxy Author:Douglas Adams Year:1979}
func GenerateData[Out any](ctx context.Context, g *Genkit, opts ...ai.GenerateOption) (*Out, *ai.ModelResponse, error) {
	return ai.GenerateData[Out](genkitCtxKey.NewContext(ctx, g), g.reg, opts...)
}

// GenerateDataStream generates a model response with streaming and returns strongly-typed output.
// It returns an iterator that yields streaming results.
//
// If the yield function is passed a non-nil error, generation has failed with that
// error; the yield function will not be called again.
//
// If the yield function's [ai.StreamValue] argument has Done == true, the value's
// Output and Response fields contain the final typed output and response; the yield function
// will not be called again.
//
// Otherwise the Chunk field of the passed [ai.StreamValue] holds a streamed chunk.
//
// GenerateDataStream accepts the same options as [Generate]. See [Generate] for the full
// list of available options. Note that output options are automatically applied based on
// the Out type parameter.
//
// Like [GenerateData], a refusal fails with [ai.ErrGenerationBlocked], while a
// response with no text output or one that ended aborted, interrupted, or
// other yields zero-value Output and no error. Chunks are parsed before the
// finish reason exists, so the Done value is the authoritative one.
//
// Example:
//
//	type Story struct {
//		Title   string `json:"title"`
//		Content string `json:"content"`
//	}
//
//	for result, err := range genkit.GenerateDataStream[Story](ctx, g,
//		ai.WithPrompt("Write a short story about a brave knight."),
//	) {
//		if err != nil {
//			log.Fatalf("Stream error: %v", err)
//		}
//		if result.Done {
//			fmt.Printf("Story: %+v\n", result.Output)
//		} else {
//			fmt.Print(result.Chunk.Text())
//		}
//	}
func GenerateDataStream[Out any](ctx context.Context, g *Genkit, opts ...ai.GenerateOption) iter.Seq2[*ai.StreamValue[Out, Out], error] {
	return ai.GenerateDataStream[Out](genkitCtxKey.NewContext(ctx, g), g.reg, opts...)
}

// Retrieve performs a document retrieval request using a flexible set of options
// provided via [ai.RetrieverOption] arguments. It's a convenient way to retrieve
// relevant documents from registered retrievers without directly calling the
// retriever instance.
//
// # Options
//
//   - [ai.WithRetriever]: Specify the retriever (accepts [ai.Retriever] or [ai.RetrieverRef])
//   - [ai.WithRetrieverName]: Specify retriever by name string
//   - [ai.WithConfig]: Set retriever-specific configuration
//   - [ai.WithTextDocs]: Provide query text as documents
//   - [ai.WithDocs]: Provide query as [ai.Document] instances
//
// Example:
//
//	resp, err := genkit.Retrieve(ctx, g,
//		ai.WithRetrieverName("myRetriever"),
//		ai.WithTextDocs("What is the capital of France?"),
//	)
//	if err != nil {
//		log.Fatalf("Retrieve failed: %v", err)
//	}
//
//	for _, doc := range resp.Documents {
//		fmt.Printf("Document: %+v\n", doc)
//	}
func Retrieve(ctx context.Context, g *Genkit, opts ...ai.RetrieverOption) (*ai.RetrieverResponse, error) {
	return ai.Retrieve(ctx, g.reg, opts...)
}

// Embed performs an embedding request using a flexible set of options
// provided via [ai.EmbedderOption] arguments. It's a convenient way to generate
// embeddings from registered embedders without directly calling the embedder instance.
//
// # Options
//
//   - [ai.WithEmbedder]: Specify the embedder (accepts [ai.Embedder] or [ai.EmbedderRef])
//   - [ai.WithEmbedderName]: Specify embedder by name string
//   - [ai.WithConfig]: Set embedder-specific configuration
//   - [ai.WithTextDocs]: Provide text to embed
//   - [ai.WithDocs]: Provide [ai.Document] instances to embed
//
// Example:
//
//	resp, err := genkit.Embed(ctx, g,
//		ai.WithEmbedderName("myEmbedder"),
//		ai.WithTextDocs("Hello, world!"),
//	)
//	if err != nil {
//		log.Fatalf("Embed failed: %v", err)
//	}
//
//	for i, embedding := range resp.Embeddings {
//		fmt.Printf("Embedding %d: %v\n", i, embedding.Embedding)
//	}
func Embed(ctx context.Context, g *Genkit, opts ...ai.EmbedderOption) (*ai.EmbedResponse, error) {
	return ai.Embed(ctx, g.reg, opts...)
}

// DefineRetrieverAction defines a custom retriever implementation, registers it
// as a [core.Action] of type Retriever, and returns the concrete
// [ai.RetrieverAction].
// Retrievers are used to find documents relevant to a given query, often by
// performing similarity searches in a vector database.
//
// The `name` is the unique identifier for the retriever. The `fn` function
// contains the logic to process an [ai.RetrieverRequest] (containing the query)
// and return an [ai.RetrieverResponse] (containing the relevant documents).
//
// Config is the retriever's typed configuration; it is usually inferred from
// fn's signature. See [ai.NewRetrieverAction] for how the request's options are
// deserialized.
//
// For retrievers that don't need to be registered (e.g., for plugin development),
// use [ai.NewRetrieverAction] instead.
func DefineRetrieverAction[Config any](
	g *Genkit,
	name string,
	opts *ai.RetrieverOptions,
	fn ai.RetrieverActionFunc[Config],
) *ai.RetrieverAction {
	ret := ai.NewRetrieverAction(name, opts, fn)
	ret.Register(g.reg)
	return ret
}

// DefineRetriever defines a custom retriever implementation, registers it as a
// [core.Action] of type Retriever, and returns an [ai.Retriever].
//
// Deprecated: Use [DefineRetrieverAction], which passes the request's options
// to fn as a typed value instead of leaving them type-erased on the request.
func DefineRetriever(g *Genkit, name string, opts *ai.RetrieverOptions, fn ai.RetrieverFunc) ai.Retriever {
	ret := ai.NewRetriever(name, opts, fn)
	ret.Register(g.reg)
	return ret
}

// LookupRetriever retrieves a registered [ai.Retriever] by its provider and name.
// It returns the retriever instance if found, or `nil` if no retriever with the
// given identifier is registered (e.g., via [DefineRetriever] or a plugin).
func LookupRetriever(g *Genkit, name string) ai.Retriever {
	return ai.LookupRetriever(g.reg, name)
}

// DefineEmbedderAction defines a custom text embedding implementation,
// registers it as a [core.Action] of type Embedder, and returns the concrete
// [ai.EmbedderAction]. Embedders convert text documents or queries into
// numerical vector representations (embeddings).
//
// The `name` is the unique identifier for the embedder.
// The `fn` function contains the logic to process an [ai.EmbedRequest] (containing documents or a query)
// and return an [ai.EmbedResponse] (containing the corresponding embeddings).
//
// Config is the embedder's typed configuration; it is usually inferred from
// fn's signature. See [ai.NewEmbedderAction] for how the request's
// options are deserialized.
//
// For embedders that don't need to be registered (e.g., for plugin development),
// use [ai.NewEmbedderAction] instead.
func DefineEmbedderAction[Config any](
	g *Genkit,
	name string,
	opts *ai.EmbedderOptions,
	fn ai.EmbedderActionFunc[Config],
) *ai.EmbedderAction {
	e := ai.NewEmbedderAction(name, opts, fn)
	e.Register(g.reg)
	return e
}

// DefineEmbedder defines a custom text embedding implementation, registers it as a
// [core.Action] of type Embedder, and returns an [ai.Embedder].
//
// Deprecated: Use [DefineEmbedderAction], which passes the request's
// options to fn as a typed value instead of leaving them type-erased on the
// request.
func DefineEmbedder(g *Genkit, name string, opts *ai.EmbedderOptions, fn ai.EmbedderFunc) ai.Embedder {
	e := ai.NewEmbedder(name, opts, fn)
	e.Register(g.reg)
	return e
}

// LookupEmbedder retrieves a registered [ai.Embedder] by its provider and name.
// It returns the embedder instance if found, or `nil` if no embedder with the
// given identifier is registered (e.g., via [DefineEmbedder] or a plugin).
// It will try to resolve the embedder dynamically if the embedder is not found.
func LookupEmbedder(g *Genkit, name string) ai.Embedder {
	return ai.LookupEmbedder(g.reg, name)
}

// LookupPlugin retrieves a registered plugin instance by its name.
// Plugins are registered during initialization via [WithPlugins].
// It returns the plugin instance as `Plugin` if found, or `nil` otherwise.
// The caller is responsible for type-asserting the returned value to the
// specific plugin api.
func LookupPlugin(g *Genkit, name string) api.Plugin {
	return g.reg.LookupPlugin(name)
}

// DefineEvaluatorAction defines an evaluator that processes test cases
// one by one, registers it as a [core.Action] of type Evaluator, and returns
// the concrete [ai.EvaluatorAction]. Evaluators are used to assess the quality
// or performance of AI models or flows based on a dataset of test cases.
//
// This variant calls the provided `fn` function for each individual test case
// ([ai.EvaluatorCallbackRequest]) in the evaluation dataset.
//
// Config is the evaluator's typed configuration; it is usually inferred from
// fn's signature. See [ai.NewEvaluatorAction] for how the request's options are
// deserialized.
//
// For evaluators that don't need to be registered (e.g., for plugin
// development), use [ai.NewEvaluatorAction] instead.
func DefineEvaluatorAction[Config any](
	g *Genkit,
	name string,
	opts *ai.EvaluatorOptions,
	fn ai.EvaluatorActionFunc[Config],
) *ai.EvaluatorAction {
	e := ai.NewEvaluatorAction(name, opts, fn)
	e.Register(g.reg)
	return e
}

// DefineEvaluator defines an evaluator that processes test cases one by one,
// registers it as a [core.Action] of type Evaluator, and returns an [ai.Evaluator].
//
// Deprecated: Use [DefineEvaluatorAction], which passes the request's
// options to fn as a typed value instead of leaving them type-erased on the
// request.
func DefineEvaluator(g *Genkit, name string, opts *ai.EvaluatorOptions, fn ai.EvaluatorFunc) ai.Evaluator {
	e := ai.NewEvaluator(name, opts, fn)
	e.Register(g.reg)
	return e
}

// DefineBatchEvaluatorAction defines an evaluator that processes the
// entire dataset at once, registers it as a [core.Action] of type Evaluator,
// and returns the concrete [ai.EvaluatorAction].
//
// This variant provides the full evaluation request ([ai.EvaluatorRequest]), including
// the entire dataset, to the `fn` function. This allows for more flexible processing,
// such as batching calls to external services or parallelizing computations.
//
// Config is the evaluator's typed configuration; it is usually inferred from
// fn's signature. See [ai.NewEvaluatorAction] for how the request's options are
// deserialized.
//
// For evaluators that don't need to be registered (e.g., for plugin
// development), use [ai.NewBatchEvaluatorAction] instead.
func DefineBatchEvaluatorAction[Config any](
	g *Genkit,
	name string,
	opts *ai.EvaluatorOptions,
	fn ai.BatchEvaluatorActionFunc[Config],
) *ai.EvaluatorAction {
	e := ai.NewBatchEvaluatorAction(name, opts, fn)
	e.Register(g.reg)
	return e
}

// DefineBatchEvaluator defines an evaluator that processes the entire dataset at once,
// registers it as a [core.Action] of type Evaluator, and returns an [ai.Evaluator].
//
// Deprecated: Use [DefineBatchEvaluatorAction], which passes the
// request's options to fn as a typed value instead of leaving them
// type-erased on the request.
func DefineBatchEvaluator(g *Genkit, name string, opts *ai.EvaluatorOptions, fn ai.BatchEvaluatorFunc) ai.Evaluator {
	e := ai.NewBatchEvaluator(name, opts, fn)
	e.Register(g.reg)
	return e
}

// LookupEvaluator retrieves a registered [ai.Evaluator] by its provider and name.
// It returns the evaluator instance if found, or `nil` if no evaluator with the
// given identifier is registered (e.g., via [DefineEvaluator], [DefineBatchEvaluator],
// or a plugin).
func LookupEvaluator(g *Genkit, name string) ai.Evaluator {
	return ai.LookupEvaluator(g.reg, name)
}

// Evaluate performs an evaluation request using a flexible set of options
// provided via [ai.EvaluatorOption] arguments. It's a convenient way to run
// evaluations using registered evaluators without directly calling the
// evaluator instance.
//
// # Options
//
//   - [ai.WithEvaluator]: Specify the evaluator (accepts [ai.Evaluator] or [ai.EvaluatorRef])
//   - [ai.WithEvaluatorName]: Specify evaluator by name string
//   - [ai.WithDataset]: Provide the dataset of examples to evaluate
//   - [ai.WithID]: Set a unique identifier for this evaluation run
//   - [ai.WithConfig]: Set evaluator-specific configuration
//
// Example:
//
//	dataset := []*ai.Example{
//		{
//			Input: "What is the capital of France?",
//			Reference: "Paris",
//		},
//	}
//
//	resp, err := genkit.Evaluate(ctx, g,
//		ai.WithEvaluatorName("myEvaluator"),
//		ai.WithDataset(dataset...),
//	)
//	if err != nil {
//		log.Fatalf("Evaluate failed: %v", err)
//	}
//
//	for _, result := range *resp {
//		fmt.Printf("Evaluation result: %+v\n", result)
//	}
func Evaluate(ctx context.Context, g *Genkit, opts ...ai.EvaluatorOption) (*ai.EvaluatorResponse, error) {
	return ai.Evaluate(ctx, g.reg, opts...)
}

// LoadPromptDir loads all `.prompt` files from the specified directory `dir`
// into the registry, associating them with the given `namespace`.
// Files starting with `_` are treated as partials and are not registered as
// executable prompts but can be included in other prompts.
//
// If `dir` is empty, it defaults to "./prompts". If the directory doesn't exist,
// it logs a debug message (if using the default) or panics (if specified).
// The `namespace` acts as a prefix to the prompt name (e.g., namespace "myApp" and
// file "greeting.prompt" results in prompt name "myApp/greeting"). Use an empty
// string for no namespace. A file in a subdirectory is named after its path:
// "support/greeting.prompt" results in "myApp/support/greeting".
//
// This function is often called implicitly by [Init] using the directory specified
// by [WithPromptDir], but can be called explicitly to load prompts from other
// locations or with different namespaces.
func LoadPromptDir(g *Genkit, dir, namespace string) {
	loadPromptDirOS(g.reg, dir, namespace)
}

// loadPromptDirOS loads prompts from an OS directory by converting to os.DirFS.
func loadPromptDirOS(r api.Registry, dir, namespace string) {
	useDefaultDir := false
	if dir == "" {
		dir = "./prompts"
		useDefaultDir = true
	}

	absPath, err := filepath.Abs(dir)
	if err != nil {
		if !useDefaultDir {
			panic(fmt.Errorf("failed to resolve prompt directory %q: %w", dir, err))
		}
		slog.Debug("default prompt directory not found, skipping prompt loading", "dir", dir)
		return
	}

	if _, err := os.Stat(absPath); os.IsNotExist(err) {
		if !useDefaultDir {
			panic(fmt.Errorf("failed to resolve prompt directory %q: %w", dir, err))
		}
		slog.Debug("default prompt directory not found, skipping prompt loading", "dir", dir)
		return
	}

	ai.LoadPromptDirFromFS(r, os.DirFS(absPath), ".", namespace)
}

// LoadPromptDirFromFS loads all `.prompt` files from the specified embedded filesystem `fsys`
// into the registry, associating them with the given `namespace`.
// Files starting with `_` are treated as partials and are not registered as
// executable prompts but can be included in other prompts.
//
// The `fsys` parameter should be an [fs.FS] implementation (e.g., [embed.FS]).
// The `dir` parameter specifies the directory within the filesystem where
// prompts are located (e.g., "prompts" if using `//go:embed prompts/*`).
// The `namespace` acts as a prefix to the prompt name (e.g., namespace "myApp" and
// file "greeting.prompt" results in prompt name "myApp/greeting"). Use an empty
// string for no namespace. A file in a subdirectory is named after its path:
// "support/greeting.prompt" results in "myApp/support/greeting".
//
// This function provides an alternative to [LoadPromptDir] for loading prompts
// from embedded filesystems, enabling self-contained binaries without external
// prompt files.
//
// Example:
//
//	import "embed"
//
//	//go:embed prompts/*
//	var promptsFS embed.FS
//
//	func main() {
//		g := genkit.Init(ctx)
//		genkit.LoadPromptDirFromFS(g, promptsFS, "prompts", "myNamespace")
//	}
func LoadPromptDirFromFS(g *Genkit, fsys fs.FS, dir, namespace string) {
	ai.LoadPromptDirFromFS(g.reg, fsys, dir, namespace)
}

// LoadPrompt loads a single `.prompt` file specified by `path` into the registry,
// associating it with the given `namespace`, and returns the resulting [ai.Prompt].
//
// The `path` should be the full path to the `.prompt` file.
// The `namespace` acts as a prefix to the prompt name (e.g., namespace "myApp" and
// path "/path/to/greeting.prompt" results in prompt name "myApp/greeting"). Use an
// empty string for no namespace.
//
// This provides a way to load specific prompt files programmatically, outside of the
// automatic loading done by [Init] or [LoadPromptDir].
//
// Example:
//
//	// Load a specific prompt file with a namespace
//	customPrompt := genkit.LoadPrompt(g, "./prompts/analyzer.prompt", "analysis")
//	if customPrompt == nil {
//		log.Fatal("Custom prompt not found or failed to parse.")
//	}
//
//	// Execute the loaded prompt
//	resp, err := customPrompt.Execute(ctx, ai.WithInput(map[string]any{"text": "some data"}))
//	// ... handle response and error ...
func LoadPrompt(g *Genkit, path, namespace string) ai.Prompt {
	dir, filename := filepath.Split(path)
	if dir == "" {
		dir = "."
	} else {
		dir = filepath.Clean(dir)
	}

	return ai.LoadPromptFromFS(g.reg, os.DirFS(dir), ".", filename, namespace)
}

// LoadPromptFromSource loads a prompt from raw `.prompt` file content (frontmatter + template)
// into the registry and returns the resulting [ai.Prompt].
//
// The `source` parameter should contain the complete `.prompt` file text, including
// the YAML frontmatter (delimited by `---`) and the template body.
// The `name` parameter is the prompt name, which may include a variant suffix
// (e.g., "greeting" or "greeting.formal").
// The `namespace` acts as a prefix to the prompt name. Use an empty string for no namespace.
//
// This is useful for loading prompts from sources other than the filesystem,
// such as databases, environment variables, or embedded strings.
//
// Example:
//
//	promptSource := `---
//	model: googleai/gemini-3-flash-preview
//	input:
//	  schema:
//	    name: string
//	---
//	Hello, {{name}}!
//	`
//
//	prompt, err := genkit.LoadPromptFromSource(g, promptSource, "greeting", "myApp")
//	if err != nil {
//		log.Fatalf("Failed to load prompt: %v", err)
//	}
//
//	resp, err := prompt.Execute(ctx, ai.WithInput(map[string]any{"name": "World"}))
//	// ...
func LoadPromptFromSource(g *Genkit, source, name, namespace string) (ai.Prompt, error) {
	return ai.LoadPromptFromSource(g.reg, source, name, namespace)
}

// DefinePartial wraps DefinePartial to register a partial template with the given name and source.
// Partials can be referenced in templates with the syntax {{>partialName}}.
func DefinePartial(g *Genkit, name string, source string) {
	g.reg.RegisterPartial(name, source)
}

// DefineHelper wraps DefineHelper to register a helper function with the given name.
// This allows for extending the templating capabilities with custom logic.
//
// Example usage:
//
//	genkit.DefineHelper(g, "uppercase", func(s string) string {
//		return strings.ToUpper(s)
//	})
//
// In a template, you would use it as:
//
//	{{uppercase "hello"}} => "HELLO"
func DefineHelper(g *Genkit, name string, fn any) {
	g.reg.RegisterHelper(name, fn)
}

// DefineFormats defines new formatters ([ai.Formatter]) and registers them in
// the registry, each under the name returned by its Name method.
// Formatters control how model responses are structured and parsed.
//
// Formatters can be used with [ai.WithOutputFormat] to inject specific formatting
// instructions into prompts and automatically format the model response according
// to the desired output structure.
//
// Built-in formatters include:
//   - "text": Plain text output (default if no format specified)
//   - "json": Structured JSON output (default when an output schema is provided)
//   - "jsonl": JSON Lines format for streaming structured data
//
// Example:
//
//	// Define a custom formatter
//	type csvFormatter struct{}
//	func (f csvFormatter) Name() string { return "csv" }
//	func (f csvFormatter) Handler(schema map[string]any) (ai.FormatHandler, error) {
//		// Implementation details...
//	}
//
//	// Register the formatter
//	genkit.DefineFormats(g, csvFormatter{})
//
//	// Use the formatter in a generation request
//	resp, err := genkit.Generate(ctx, g,
//		ai.WithPrompt("List 3 countries and their capitals"),
//		ai.WithOutputFormat("csv"), // Use the custom formatter
//	)
//
// It panics if a format with the same name is already registered, which
// includes the built-in names above. Formats cannot be overridden.
func DefineFormats(g *Genkit, formatters ...ai.Formatter) {
	ai.DefineFormats(g.reg, formatters...)
}

// DefineFormat defines a new [ai.Formatter] and registers it in the registry
// under the given name, which may optionally carry the "/format/" prefix.
//
// It panics if a format with the same name is already registered, including
// the built-in "text", "json", "jsonl", "array", and "enum" formats.
//
// Deprecated: Use [DefineFormats] instead, which takes the name from the
// Formatter's Name method.
func DefineFormat(g *Genkit, name string, formatter ai.Formatter) {
	ai.DefineFormats(g.reg, renamedFormatter{Formatter: formatter, name: formatName(name)})
}

// IsDefinedFormat checks if a formatter with the given name is registered in
// the registry. The name may optionally carry the "/format/" prefix, matching
// what [DefineFormat] accepts.
func IsDefinedFormat(g *Genkit, name string) bool {
	return g.reg.LookupValue("/format/"+formatName(name)) != nil
}

// formatName normalizes a caller-supplied format name to its bare form. Before
// custom formats resolved correctly, passing an already-prefixed name was the
// only way to make one work, so both spellings have to keep resolving.
func formatName(name string) string {
	return strings.TrimPrefix(name, "/format/")
}

// renamedFormatter overrides a Formatter's Name so [DefineFormat] can honor an
// explicit name while still registering through [ai.DefineFormats], which owns
// the mapping from format name to registry key.
type renamedFormatter struct {
	ai.Formatter
	name string
}

func (f renamedFormatter) Name() string { return f.name }

// DefineResource defines a resource and registers it with the Genkit instance.
// Resources provide content that can be referenced in prompts via URI.
//
// Example:
//
//	DefineResource(g, "company-docs", &ai.ResourceOptions{
//	  URI: "file:///docs/handbook.pdf",
//	  Description: "Company handbook",
//	}, func(ctx context.Context, input *ai.ResourceInput) (*ai.ResourceOutput, error) {
//	  content, err := os.ReadFile("/docs/handbook.pdf")
//	  if err != nil {
//	    return nil, err
//	  }
//	  return &ai.ResourceOutput{
//	    Content: []*ai.Part{ai.NewTextPart(string(content))},
//	  }, nil
//	})
func DefineResource(g *Genkit, name string, opts *ai.ResourceOptions, fn ai.ResourceFunc) ai.Resource {
	res := ai.NewResource(name, opts, fn)
	res.Register(g.reg)
	return res
}

// FindMatchingResource finds a resource that matches the given URI.
func FindMatchingResource(g *Genkit, uri string) (ai.Resource, *ai.ResourceInput, error) {
	return ai.FindMatchingResource(g.reg, uri)
}

// NewResource creates an unregistered resource action that can be temporarily
// attached during generation via WithResources option.
//
// Example:
//
//	resource := NewResource("user-data", &ai.ResourceOptions{
//	  Template: "user://profile/{id}",
//	}, func(ctx context.Context, input *ai.ResourceInput) (*ai.ResourceOutput, error) {
//	  userID := input.Variables["id"]
//	  // Load user data dynamically...
//	  return &ai.ResourceOutput{Content: []*ai.Part{ai.NewTextPart(userData)}}, nil
//	})
//
//	// Use in generation:
//	ai.Generate(ctx, g,
//	  ai.WithPrompt([]*ai.Part{
//	    ai.NewTextPart("Analyze this user:"),
//	    ai.NewResourcePart("user://profile/123"),
//	  }),
//	  ai.WithResources(resource),
//	)
func NewResource(name string, opts *ai.ResourceOptions, fn ai.ResourceFunc) ai.Resource {
	return ai.NewResource(name, opts, fn)
}

// ListResources returns a slice of all resource actions
func ListResources(g *Genkit) []ai.Resource {
	acts := g.reg.ListActions()
	resources := []ai.Resource{}
	for _, action := range acts {
		actionDesc := action.Desc()
		if actionDesc.Type == api.ActionTypeResource {
			resource := ai.LookupResource(g.reg, actionDesc.Name)
			if resource != nil {
				resources = append(resources, resource)
			}
		}
	}
	return resources
}
