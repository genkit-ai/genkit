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

// Run the npm script that generates JSON Schemas from the zod types
// in the *.ts files. It writes the result to genkit-tools/genkit-schema.json
//go:generate npm --prefix ../genkit-tools run export:schemas

// Run the Go code generator on the file just created.
//go:generate go run ./internal/cmd/jsonschemagen -outdir . -config schemas.config ../genkit-tools/genkit-schema.json .

package genkit

import (
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"log/slog"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/genkit-ai/genkit-go/v2/internal"
	"github.com/genkit-ai/genkit-go/v2/internal/base"
	"github.com/genkit-ai/genkit-go/v2/internal/tracingbridge"
	"github.com/genkit-ai/genkit-go/v2/logger"
	"github.com/genkit-ai/genkit-go/v2/schema"
	"github.com/genkit-ai/genkit-go/v2/status"
	"github.com/genkit-ai/genkit-go/v2/tracing"
)

// configureLoggingOnce guards configureLogging: Init may run more than once
// (commonly in tests), but log handlers must only be installed once.
var configureLoggingOnce sync.Once

// defaultShutdownTimeout bounds [Genkit.Close] when the caller does not supply
// a shutdown context, matching the reflection server's drain budget.
const defaultShutdownTimeout = 5 * time.Second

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
	if base.CurrentEnvironment() == base.EnvironmentDev || reflectionOn {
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
// [github.com/genkit-ai/genkit-go/v2/exp]. Middleware implementations can
// use this to access the Genkit instance during generation.
func FromContext(ctx context.Context) *Genkit {
	g, _ := base.GenkitCtxKey.FromContext(ctx).(*Genkit)
	return g
}

func withGenkit(ctx context.Context, g *Genkit) context.Context {
	return base.GenkitCtxKey.NewContext(ctx, g)
}

// Genkit encapsulates a Genkit instance, providing access to its registry,
// configuration, and core functionalities. It serves as the central hub for
// defining and managing Genkit resources like flows, models, tools, and prompts.
//
// A Genkit instance is created using [Init] and stopped with [Genkit.Close] or
// [Genkit.Shutdown].
type Genkit struct {
	reg *registry // Registry for actions, values, and other resources.

	// listFailing holds the names of the dynamic plugins whose last
	// ListActions failed, so that a failure the Dev UI polls into is logged
	// once at warning level rather than on every poll.
	listFailing sync.Map

	// shutdownMu guards reflectionStop and closePlugins so Close/Shutdown
	// stops each at most once.
	shutdownMu     sync.Mutex
	reflectionStop func(context.Context) error
	// closePlugins are the initialized plugins, in initialization order,
	// that Shutdown stops (see [shutdownPlugin]).
	closePlugins []Plugin
}

var _ io.Closer = (*Genkit)(nil)

func (g *Genkit) newChild() *Genkit {
	return &Genkit{reg: g.reg.newChild()}
}

func (g *Genkit) isChild() bool {
	return g.reg.isChild()
}

// genkitOptions are options for configuring the Genkit instance.
type genkitOptions struct {
	DefaultModel string   // Default model to use if no other model is specified.
	PromptDir    string   // Directory where dotprompts are stored. Will be loaded automatically on initialization.
	PromptFS     fs.FS    // Embedded filesystem containing prompts (alternative to PromptDir).
	Plugins      []Plugin // Plugin to initialize automatically.
	Experimental bool     // Whether the experimental genkitx surface is allowed to be used.
	// ReflectionPort is the exact reflection API port; nil means unset (probe
	// from 3100) and 0 lets the OS pick. A pointer so that 0 is not mistaken
	// for unset. See [WithReflectionPort].
	ReflectionPort *int
}

type InitOption interface {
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

	// Plugins accumulate, so a helper can add to a base option list.
	gOpts.Plugins = append(gOpts.Plugins, o.Plugins...)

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
// Each plugin's [Plugin.Init] method will be called sequentially during [Init].
// Plugins from repeated WithPlugins options are added in order.
func WithPlugins(plugins ...Plugin) InitOption {
	return &genkitOptions{Plugins: plugins}
}

// WithDefaultModel sets the default model name to use for generation tasks
// when no specific model is provided in the request options, typically
// formatted as "<provider>/<model-id>" (for example,
// "googleai/gemini-flash-latest").
//
// The name may refer to a model registered via [DefineModel] or one
// resolved on demand by a dynamic plugin via its provider prefix. This option
// can only be applied once.
func WithDefaultModel(model string) InitOption {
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
// A prompt file that cannot be read or parsed makes [Init] return an error.
func WithPromptDir(dir string) InitOption {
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
//		g, err := genkit.Init(ctx,
//			genkit.WithPromptFS(promptsFS),
//			genkit.WithPromptDir("prompts"),
//		)
//		if err != nil {
//			log.Fatal(err)
//		}
//	}
//
// A prompt file that cannot be read or parsed makes [Init] return an error.
func WithPromptFS(fsys fs.FS) InitOption {
	return &genkitOptions{PromptFS: fsys}
}

// WithExperimental opts the Genkit instance into its experimental surface: the
// constructors in the genkitx package, such as DefineAgent, DefineTool, and
// DefineStreamingFlow. Without this option, calling any of those constructors
// panics with a message pointing back here.
//
// These features are in preview and/or under active development. Their APIs are
// still taking shape, so opting in means accepting that they may have breaking
// or backward-incompatible changes between minor releases, without the
// source-stability guarantees that apply to the rest of Genkit. Pin your Genkit
// version if you build on them.
func WithExperimental() InitOption {
	return &genkitOptions{Experimental: true}
}

// WithReflectionPort sets the exact port for the Reflection API server; [Init]
// returns an error if it cannot be bound. Port 0 lets the OS pick, as with
// [net.Listen]. Without this option the server probes upward from 3100.
//
// The GENKIT_REFLECTION_PORT environment variable overrides this. The option
// does not start the server by itself: the server runs under GENKIT_ENV=dev
// or with GENKIT_REFLECTION_ENABLED=true.
// This option can only be applied once.
func WithReflectionPort(port int) InitOption {
	return &genkitOptions{ReflectionPort: &port}
}

// Init creates and initializes a new [Genkit] instance with the provided options.
// It sets up the registry, initializes plugins ([WithPlugins]), loads prompts
// ([WithPromptDir]), and configures other settings like the default model
// ([WithDefaultModel]).
//
// During local development (when `GENKIT_ENV=dev` or
// `GENKIT_REFLECTION_ENABLED=true` is set), Init also starts the Reflection API
// server in the background so developer tools can discover and invoke registered
// actions. By default, it probes upward from port 3100.
//
// The provided context bounds initialization only (plugin setup and initial
// reflection bind or dial); Init does not install OS signal handlers and does
// not tie the reflection server's lifetime to ctx. Call [Genkit.Close] or
// [Genkit.Shutdown] to drain the reflection server and remove its runtime
// discovery file cleanly on exit.
//
// Init returns an error, and no [Genkit], when any part of initialization
// fails: an option, a plugin's Init, a prompt file, or the reflection server.
// A panic during initialization, such as a duplicate action name, is also
// returned as an error. Use [MustInit] to panic instead.
//
// Example:
//
//	package main
//
//	import (
//		"context"
//		"log"
//
//		genkit "github.com/genkit-ai/genkit-go/v2"
//		"github.com/genkit-ai/genkit-go/plugins/googlegenai" // Example plugin
//	)
//
//	func main() {
//		ctx := context.Background()
//
//		// Assumes a prompt file at ./prompts/jokePrompt.prompt
//		g, err := genkit.Init(ctx,
//			genkit.WithPlugins(&googlegenai.GoogleAI{}),
//			genkit.WithDefaultModel("googleai/gemini-flash-latest"),
//			genkit.WithPromptDir("./prompts"),
//		)
//		if err != nil {
//			log.Fatalf("genkit.Init failed: %v", err)
//		}
//		defer g.Close()
//
//		// Generate text using the default model
//		funFact, err := genkit.GenerateText(ctx, g, genkit.WithPrompt("Tell me a fake fun fact!"))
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
//		joke, _, err := jokePrompt.Execute(ctx, nil) // Execute with default input (if any)
//		if err != nil {
//			log.Fatalf("jokePrompt.Execute failed: %v", err)
//		}
//		log.Println("Generated joke:", joke)
//	}
func Init(ctx context.Context, opts ...InitOption) (g *Genkit, err error) {
	// Registration reports a conflict such as a duplicate action name by
	// panicking, and a plugin can panic on a bug. Recover here so that every
	// initialization failure on this goroutine comes back as an error.
	defer func() {
		if rec := recover(); rec != nil {
			if g != nil {
				_ = g.Close()
				g = nil
			}
			if e, ok := rec.(error); ok {
				err = fmt.Errorf("Init: %w", e)
			} else {
				err = fmt.Errorf("Init: %v", rec)
			}
		}
	}()

	start := time.Now()

	gOpts := &genkitOptions{}
	for _, opt := range opts {
		if err := opt.apply(gOpts); err != nil {
			return nil, fmt.Errorf("Init: error applying options: %w", err)
		}
	}

	// The reflection API runs under GENKIT_ENV=dev, or in any environment with
	// GENKIT_REFLECTION_ENABLED=true. An invalid setting fails Init rather than
	// silently falling back. Resolved once here and shared with logging setup.
	reflectCfg, err := resolveReflectionConfig(os.Getenv, gOpts.ReflectionPort)
	if err != nil {
		return nil, fmt.Errorf("Init: %w", err)
	}
	configureLoggingOnce.Do(func() { configureLogging(reflectCfg.enabled()) })

	r := newRegistry()
	g = &Genkit{reg: r}

	// A failed Init stops what it started: the plugins initialized so far and
	// the reflection server. A panic is recovered above, after this runs.
	started := g
	defer func() {
		if err != nil {
			_ = started.Close()
		}
	}()

	for _, plugin := range gOpts.Plugins {
		logger.Debug(ctx, "initializing plugin", "plugin", plugin.Name())
		pluginStart := time.Now()
		actions, err := plugin.Init(ctx)
		if err != nil {
			return nil, fmt.Errorf("Init: plugin %q: %w", plugin.Name(), err)
		}
		g.closePlugins = append(g.closePlugins, plugin)
		for _, action := range actions {
			registerAction(g, action)
		}
		r.registerPlugin(plugin.Name(), plugin)

		if mp, ok := plugin.(MiddlewarePlugin); ok {
			descs, err := mp.Middlewares(ctx)
			if err != nil {
				return nil, fmt.Errorf("Init: plugin %q Middlewares failed: %w", plugin.Name(), err)
			}
			for _, d := range descs {
				r.registerValue(base.MiddlewareRegistryPrefix+d.Name, d)
			}
		}
		logger.Debug(ctx, "initialized plugin",
			"plugin", plugin.Name(),
			"actions", len(actions),
			"duration", time.Since(pluginStart).Round(time.Millisecond))
	}

	configureFormats(g)
	defineGenerateAction(g)
	if gOpts.PromptFS != nil {
		dir := gOpts.PromptDir
		if dir == "" {
			dir = "prompts"
		}
		if err := LoadPromptDirFromFS(g, gOpts.PromptFS, dir, ""); err != nil {
			return nil, fmt.Errorf("Init: %w", err)
		}
	} else if err := loadPromptDirOS(g, gOpts.PromptDir, ""); err != nil {
		return nil, fmt.Errorf("Init: %w", err)
	}

	r.registerValue(base.DefaultModelKey, gOpts.DefaultModel)
	r.registerValue(base.PromptDirKey, gOpts.PromptDir)
	r.registerValue(base.ExperimentalKey, gOpts.Experimental)

	if reflectCfg.enabled() {
		if reflectCfg.mode == reflectionV2 {
			srv, err := startReflectionServerV2(ctx, g, reflectionServerV2Options{
				URL:    reflectCfg.v2URL,
				Secret: reflectCfg.secret,
			})
			if err != nil {
				return nil, fmt.Errorf("Init: reflection server startup failed: %w", err)
			}
			g.reflectionStop = srv.shutdown
		} else {
			srv, err := startReflectionServer(ctx, g, reflectCfg)
			if err != nil {
				return nil, fmt.Errorf("Init: reflection server startup failed: %w", err)
			}
			g.reflectionStop = srv.shutdown
		}
	}

	logger.Info(ctx, "Genkit initialized",
		"env", base.CurrentEnvironment(),
		"plugins", pluginNames(gOpts.Plugins),
		"duration", time.Since(start).Round(time.Millisecond))

	return g, nil
}

// Shutdown gracefully stops background resources owned by g, waiting until
// shutdown finishes or ctx expires: the Reflection API server and its runtime
// discovery file, and then the plugins, in the reverse of the order they were
// initialized in. A plugin takes part by implementing
// Shutdown(context.Context) error, or [io.Closer] when it needs no deadline;
// an MCP client, for example, stops the server processes it started. Calling
// Shutdown more than once is a no-op.
func (g *Genkit) Shutdown(ctx context.Context) error {
	if g == nil {
		return nil
	}
	g.shutdownMu.Lock()
	stop := g.reflectionStop
	g.reflectionStop = nil
	plugins := g.closePlugins
	g.closePlugins = nil
	g.shutdownMu.Unlock()

	var errs []error
	if stop != nil {
		errs = append(errs, stop(ctx))
	}
	for _, p := range slices.Backward(plugins) {
		if err := shutdownPlugin(ctx, p); err != nil {
			errs = append(errs, fmt.Errorf("plugin %q: %w", p.Name(), err))
		}
	}
	return errors.Join(errs...)
}

// pluginShutdowner is implemented by plugins that release resources with a
// deadline when Genkit shuts down.
type pluginShutdowner interface {
	Shutdown(ctx context.Context) error
}

// shutdownPlugin shuts p down, if it has anything to release.
func shutdownPlugin(ctx context.Context, p Plugin) error {
	switch p := p.(type) {
	case pluginShutdowner:
		return p.Shutdown(ctx)
	case io.Closer:
		return p.Close()
	}
	return nil
}

// Close gracefully stops background resources owned by g using a 5-second drain
// timeout. It satisfies [io.Closer] for one-line cleanup (`defer g.Close()`).
// Use [Genkit.Shutdown] to supply a custom timeout or deadline.
func (g *Genkit) Close() error {
	ctx, cancel := context.WithTimeout(context.Background(), defaultShutdownTimeout)
	defer cancel()
	return g.Shutdown(ctx)
}

// MustInit is like [Init] but panics if initialization fails. It suits tests,
// examples, and programs that cannot run without Genkit.
//
//	g := genkit.MustInit(ctx, genkit.WithPlugins(&googlegenai.GoogleAI{}))
func MustInit(ctx context.Context, opts ...InitOption) *Genkit {
	g, err := Init(ctx, opts...)
	if err != nil {
		panic(err)
	}
	return g
}

// pluginNames returns the names of the given plugins for the init log line.
func pluginNames(plugins []Plugin) []string {
	names := make([]string, len(plugins))
	for i, p := range plugins {
		names[i] = p.Name()
	}
	return names
}

// RegisterAction registers a [AnyAction] that was previously created by
// calling NewX instead of DefineX. A Genkit primitive also registers the keys
// that go with it, such as a background model's check and cancel actions or
// an agent's snapshot actions. A type of your own that implements
// [AnyAction] is registered under its descriptor's key.
//
// It panics if an action is already registered under the same key, or if
// action is a type of your own that embeds a Genkit primitive: register the
// primitive itself, or implement [AnyAction] without embedding one.
//
// Example:
//
//	model := genkit.NewModel(...)
//	genkit.RegisterAction(g, model)
func RegisterAction(g *Genkit, action AnyAction) {
	registerAction(g, action)
}

// LookupAction returns the action registered with g under key, or nil if
// none is registered. key is an action's fully qualified
// "/type/provider/name" identifier; build it with [NewKey] or
// [KeyFromName]. For example, an agent's getSnapshot companion is keyed
// by KeyFromName(ActionTypeAgentSnapshot, agentName).
//
// This is the generic, type-agnostic lookup. Prefer a typed accessor
// ([LookupModel], [LookupPrompt], etc.) when one exists for the kind of
// action you need.
func LookupAction(g *Genkit, key string) AnyAction {
	return g.reg.lookupAction(key)
}

// ListActions returns all actions registered with g.
func ListActions(g *Genkit) []AnyAction {
	return g.reg.listActions()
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
	g.reg.registerValue(name, value)
}

// DefineValueIfAbsent registers value under name only if nothing is already
// registered under it in g's own registry, returning true if the value was
// stored and false if an entry already existed. Unlike [DefineValue] it never
// panics on a duplicate, so it is safe for concurrent register-if-absent
// callers (e.g. plugins seeding a shared resource) racing on the same key.
func DefineValueIfAbsent(g *Genkit, name string, value any) bool {
	return g.reg.registerValueIfAbsent(name, value)
}

// LookupValue returns the value registered with g under name, or nil if none
// is registered. It checks the current registry then falls back to the parent
// hierarchy.
func LookupValue(g *Genkit, name string) any {
	return g.reg.lookupValue(name)
}

// ListValues returns all values registered with g, keyed by their registration
// name. This includes values from the parent registry hierarchy.
func ListValues(g *Genkit) map[string]any {
	return g.reg.listValues()
}

// DefineFlow defines a non-streaming flow, registers it by name as a
// [Action] of type Flow on g (making it discoverable by the Genkit CLI,
// Developer UI, and Reflection API), and returns a [Flow] runner for
// invoking the flow directly from Go via [Flow.Run]. When a flow is only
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
func DefineFlow[In, Out any](g *Genkit, name string, fn ActionFunc[In, Out]) *Flow[In, Out, struct{}] {
	f := NewFlow(name, fn)
	registerAction(g, f)
	return f
}

// DefineStreamingFlow defines a streaming flow, registers it by name as a
// [Action] of type Flow on g (making it discoverable by the Genkit CLI,
// Developer UI, and Reflection API), and returns a [Flow] runner capable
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
//		func(ctx context.Context, limit int, stream genkit.StreamCallback[int]) (string, error) {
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
func DefineStreamingFlow[In, Out, Stream any](g *Genkit, name string, fn StreamingActionFunc[In, Out, Stream]) *Flow[In, Out, Stream] {
	f := NewStreamingFlow(name, fn)
	registerAction(g, f)
	return f
}

// ListFlows returns a slice of all [AnyFlow] instances that represent
// flows registered with the Genkit instance `g`.
// This is useful for introspection or for dynamically exposing flow endpoints,
// for example, in an HTTP or MCP server.
func ListFlows(g *Genkit) []AnyFlow {
	acts := listActions(g)
	flows := []AnyFlow{}
	for _, act := range acts {
		if act.Type == ActionTypeFlow {
			if f, ok := AsFlow(g.reg.lookupAction(act.Key)); ok {
				flows = append(flows, f)
			}
		}
	}
	return flows
}

// ListTools returns a slice of all [AnyTool] instances that are registered
// with the Genkit instance `g`. This is useful for introspection and for
// exposing tools to external systems like MCP servers. Each tool appears once,
// sorted by name.
func ListTools(g *Genkit) []AnyTool {
	tools := []AnyTool{}
	seen := map[string]bool{}
	for _, desc := range listActions(g) {
		// A non-multipart tool is registered under both the "tool.v2" and the
		// legacy "tool" key, so the same name comes up twice.
		if desc.Type != ActionTypeToolV2 && desc.Type != ActionTypeTool {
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

// DefineModel defines a custom model implementation, registers it as a
// [Action] of type Model, and returns the concrete [Model].
//
// name identifies the model (e.g. "myProvider/myModel"), opts describes what it
// supports, and fn implements generation, streaming chunks through its callback.
//
// Config is the model's typed configuration; it is usually inferred from fn's
// signature. See [NewModel] for how the request's config is
// deserialized and validated.
//
// For models that don't need to be registered (e.g., for plugin development or
// testing), use [NewModel] instead.
//
// Example:
//
//	echoModel := genkit.DefineModel(g, "custom/echo",
//		&genkit.ModelOptions{Supports: &genkit.ModelSupports{Multiturn: true}},
//		func(ctx context.Context, req *genkit.ModelRequest, cfg *echoConfig, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
//			text := req.Messages[len(req.Messages)-1].Text()
//			if cb != nil {
//				cb(ctx, &genkit.ModelResponseChunk{Content: []*genkit.Part{genkit.NewTextPart(text)}})
//			}
//			return &genkit.ModelResponse{
//				Message:      genkit.NewModelTextMessage(text),
//				FinishReason: genkit.FinishReasonStop,
//			}, nil
//		})
func DefineModel[Config any](
	g *Genkit,
	name string,
	opts *ModelOptions,
	fn ModelFunc[Config],
) *Model {
	m := NewModel(name, opts, fn)
	registerAction(g, m)
	return m
}

// DefineBackgroundModel defines a background model, registers it, and
// returns the concrete [BackgroundModel].
//
// The `name` is the identifier the model uses to request the background model. The `opts`
// are the options for the background model. The `startFn` is the function that starts the background model.
// The `checkFn` is the function that checks the status of the background model.
//
// Config is the model's typed configuration; it is usually inferred from
// startFn's signature. See [NewModel] for how the request's config is
// deserialized and validated.
//
// For background models that don't need to be registered (e.g., for plugin
// development), use [NewBackgroundModel] instead.
func DefineBackgroundModel[Config any](
	g *Genkit,
	name string,
	opts *BackgroundModelOptions,
	startFn BackgroundModelFunc[Config],
	checkFn CheckModelOpFunc,
) *BackgroundModel {
	m := NewBackgroundModel(name, opts, startFn, checkFn)
	registerAction(g, m)
	return m
}

// DefineTool defines a tool that can be used by models during generation,
// registers it as a [Action] of type Tool, and returns the concrete
// [Tool].
// Tools allow models to interact with external systems or perform specific computations.
//
// The `name` is the identifier the model uses to request the tool. The `description`
// helps the model understand when to use the tool. The function `fn` implements
// the tool's logic, taking a [context.Context] and an input of type `In`, and
// returning an output of type `Out`. The input and output types determine the
// `inputSchema` and `outputSchema` in the tool's definition, which guide the model
// on how to provide input and interpret output.
//
// Inside fn, the verbs of package [github.com/genkit-ai/genkit-go/v2/tool]
// act on the running call through ctx, for example to attach media to the
// response or to stream progress.
//
// A tool that pauses generation to ask the caller something is defined with
// [DefineResumableTool] instead, which hands it the caller's answer.
//
// For tools that don't need to be registered (e.g., dynamically created tools),
// use [NewTool] instead.
//
// # Options
//
// An explicit schema stands in for a type parameter, so the input options
// require In to be any and the output options require Out to be any; any
// other type panics here.
//
//   - [WithInputSchema]: Provide a JSON schema for the input
//   - [WithInputSchemaName]: Reference a pre-registered input schema by name
//   - [WithInputType]: Derive the input schema from a Go value (prefer the In type parameter)
//   - [WithOutputSchema]: Provide a JSON schema for the output
//   - [WithOutputSchemaName]: Reference a pre-registered output schema by name
//   - [WithStrictSchema]: Have the provider enforce the input schema strictly, where supported
//
// Example:
//
//	weatherTool := genkit.DefineTool(g, "getWeather", "Fetches the weather for a given city",
//		func(ctx context.Context, city string) (string, error) {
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
//		genkit.WithPrompt("What's the weather like in Paris?"),
//		genkit.WithTools(weatherTool), // Make the tool available
//		// Optionally use WithToolChoice(...)
//	)
//	if err != nil {
//		log.Fatalf("Generate failed: %v", err)
//	}
//
//	fmt.Println(resp.Text()) // Might output something like "The weather in Paris is Sunny, 25°C."
func DefineTool[In, Out any](g *Genkit, name, description string, fn ToolFunc[In, Out], opts ...ToolOption) *Tool[In, Out] {
	t := NewTool(name, description, fn, opts...)
	registerAction(g, t)
	return t
}

// DefineResumableTool defines a tool that can pause generation to ask the
// caller something and resume with the caller's answer, typed as Res,
// registers it as a [Action] of type Tool, and returns the concrete
// [ResumableTool].
//
// Unlike [DefineTool], the function receives a plain [context.Context] and a
// third parameter for the resume payload: nil on the first call, and set to
// what the caller sent when the tool is re-executed after an interrupt. Inside
// the function, return [github.com/genkit-ai/genkit-go/v2/tool.Interrupt] to
// pause, with typed data if there is something to say about the pause. Res must
// be a struct or a map with string keys, so that the payload serializes to a
// JSON object; any other type panics here. The schema inferred from Res is
// advertised on the tool's definition as the "resumeSchema" metadata. A
// payload built as Res reaches the function as is; any other, such as one
// that crossed the wire, is validated against that schema before the tool
// re-executes, as the model's input is against In.
//
// The caller claims the interrupted part with
// [ResumableTool.Interrupted], which decodes the input to In,
// then re-executes the tool with [InterruptedCall.Restart] or answers the
// call outright with [InterruptedCall.Respond], and resumes generation
// with [WithResume].
//
// # Options
//
// An explicit schema stands in for a type parameter, so the input options
// require In to be any and the output options require Out to be any; any
// other type panics here.
//
//   - [WithInputSchema]: Provide a JSON schema for the input
//   - [WithInputSchemaName]: Reference a pre-registered input schema by name
//   - [WithInputType]: Derive the input schema from a Go value (prefer the In type parameter)
//   - [WithOutputSchema]: Provide a JSON schema for the output
//   - [WithOutputSchemaName]: Reference a pre-registered output schema by name
//   - [WithStrictSchema]: Have the provider enforce the input schema strictly, where supported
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
//		genkit.WithPrompt("Transfer $200 to Alice"),
//		genkit.WithTools(transferMoney),
//	)
//
//	var parts []*genkit.Part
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
//			genkit.WithMessages(resp.History()...),
//			genkit.WithTools(transferMoney),
//			genkit.WithResume(parts...),
//		)
//	}
func DefineResumableTool[In, Out, Res any](g *Genkit, name, description string, fn ResumableToolFunc[In, Out, Res], opts ...ToolOption) *ResumableTool[In, Out, Res] {
	t := NewResumableTool(name, description, fn, opts...)
	registerAction(g, t)
	return t
}

// DefineMiddleware registers a middleware descriptor with the Genkit instance
// and returns the resulting [*MiddlewareDesc]. Registered middleware is
// surfaced to the Dev UI and addressable by name for cross-runtime dispatch.
//
// This is the path for application code that declares its own middleware
// directly. Plugins should instead construct descriptors with [NewMiddleware]
// (no registration) and return them from [MiddlewarePlugin.Middlewares];
// [Init] registers those descriptors during plugin setup.
//
// The `description` is a human-readable explanation shown in the Dev UI. The
// `prototype` is a value of a type that implements [Middleware]. Its
// [Middleware.Name] method supplies the registered name, and each
// JSON-dispatched invocation copies it so unexported plugin-level state
// carries into the call while the call's own config is unmarshalled over the
// exported fields (see [Middleware] for what belongs where).
//
// For pure Go use, registration is not strictly required: passing a middleware
// config directly to [WithUse] invokes its [Middleware.New] method on
// the local fast path without a registry lookup. Registration is what makes
// the middleware visible to the Dev UI and callable from other runtimes. For
// ad-hoc one-off middleware that doesn't need Dev UI visibility, use
// [MiddlewareFunc] instead of defining a type.
//
// Example:
//
//	type Trace struct {
//		Label string `json:"label,omitempty"`
//	}
//
//	func (Trace) Name() string { return "mine/trace" }
//
//	func (t Trace) New(ctx context.Context) (*genkit.Hooks, error) {
//		return &genkit.Hooks{
//			WrapModel: func(ctx context.Context, p *genkit.ModelParams, next genkit.ModelNext) (*genkit.ModelResponse, error) {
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
//		genkit.WithPrompt("hello"),
//		genkit.WithUse(Trace{Label: "debug"}),
//	)
func DefineMiddleware[M Middleware](g *Genkit, description string, prototype M) *MiddlewareDesc {
	d := NewMiddleware(description, prototype)
	g.reg.registerValue(base.MiddlewareRegistryPrefix+d.Name, d)
	return d
}

// ListPrompts returns the prompts registered with g, defined with
// [DefinePrompt] or loaded from .prompt files, sorted by name. Like
// [LookupPrompt], it returns them untyped. This is useful for exposing
// prompts to external systems like MCP servers.
func ListPrompts(g *Genkit) []*TextPrompt[any] {
	var names []string
	for _, a := range g.reg.listActions() {
		if desc := a.Desc(); desc.Type == ActionTypeExecutablePrompt {
			names = append(names, desc.Name)
		}
	}
	slices.Sort(names)
	prompts := make([]*TextPrompt[any], 0, len(names))
	for _, name := range names {
		if p := LookupPrompt(g, name); p != nil {
			prompts = append(prompts, p)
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
//	genkit.Generate(ctx, g, genkit.WithOutputSchemaName("User"), genkit.WithPrompt("What is your name?"))
func DefineSchema(g *Genkit, name string, schema map[string]any) {
	g.reg.registerSchema(name, schema)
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
//	genkit.Generate(ctx, g, genkit.WithOutputSchemaName("User"), genkit.WithPrompt("What is your name?"))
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
		g.reg.registerSchema(t.Name(), schema.Infer(v))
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
//	genkit.Generate(ctx, g, genkit.WithOutputSchemaName("User"), genkit.WithPrompt("What is your name?"))
func DefineSchemaFor[T any](g *Genkit) {
	var v T
	defineSchemasFor(g, "genkit.DefineSchemaFor", v)
}

// DefineEmbedder defines a custom text embedding implementation,
// registers it as a [Action] of type Embedder, and returns the concrete
// [Embedder]. Embedders convert text documents or queries into
// numerical vector representations (embeddings).
//
// The `name` is the unique identifier for the embedder.
// The `fn` function contains the logic to process an [EmbedRequest] (containing documents or a query)
// and return an [EmbedResponse] (containing the corresponding embeddings).
//
// Config is the embedder's typed configuration; it is usually inferred from
// fn's signature. See [NewEmbedder] for how the request's
// options are deserialized.
//
// For embedders that don't need to be registered (e.g., for plugin development),
// use [NewEmbedder] instead.
func DefineEmbedder[Config any](
	g *Genkit,
	name string,
	opts *EmbedderOptions,
	fn EmbedderFunc[Config],
) *Embedder {
	e := NewEmbedder(name, opts, fn)
	registerAction(g, e)
	return e
}

// LookupPlugin retrieves a registered plugin instance by its name.
// Plugins are registered during initialization via [WithPlugins].
// It returns the plugin instance as `Plugin` if found, or `nil` otherwise.
// The caller is responsible for type-asserting the returned value to the
// specific plugin api.
func LookupPlugin(g *Genkit, name string) Plugin {
	return g.reg.lookupPlugin(name)
}

// loadPromptDirOS loads prompts from an OS directory by converting to os.DirFS.
// A missing default directory is skipped; a missing explicit one is an error.
func loadPromptDirOS(g *Genkit, dir, namespace string) error {
	useDefaultDir := false
	if dir == "" {
		dir = "./prompts"
		useDefaultDir = true
	}

	absPath, err := filepath.Abs(dir)
	if err != nil {
		if !useDefaultDir {
			return fmt.Errorf("failed to resolve prompt directory %q: %w", dir, err)
		}
		slog.Debug("default prompt directory not found, skipping prompt loading", "dir", dir)
		return nil
	}

	if _, err := os.Stat(absPath); os.IsNotExist(err) {
		if !useDefaultDir {
			return fmt.Errorf("failed to resolve prompt directory %q: %w", dir, err)
		}
		slog.Debug("default prompt directory not found, skipping prompt loading", "dir", dir)
		return nil
	}

	return LoadPromptDirFromFS(g, os.DirFS(absPath), ".", namespace)
}

// DefinePartial wraps DefinePartial to register a partial template with the given name and source.
// Partials can be referenced in templates with the syntax {{>partialName}}.
func DefinePartial(g *Genkit, name string, source string) {
	g.reg.registerPartial(name, source)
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
	g.reg.registerHelper(name, fn)
}

// IsDefinedFormat checks if a formatter with the given name is registered in
// the registry. The name may optionally carry the "/format/" prefix.
func IsDefinedFormat(g *Genkit, name string) bool {
	return g.reg.lookupValue("/format/"+formatName(name)) != nil
}

// formatName normalizes a caller-supplied format name to its bare form. Before
// custom formats resolved correctly, passing an already-prefixed name was the
// only way to make one work, so both spellings have to keep resolving.
func formatName(name string) string {
	return strings.TrimPrefix(name, "/format/")
}

// DefineResource defines a static URI resource and registers it with the
// Genkit instance. Resources provide content that can be referenced in prompts
// via [NewResourcePart].
//
// For resources that match a URI pattern with variables, use
// [DefineResourceTemplate]. For unregistered resources passed per call via
// [WithResources], use [NewResource].
//
// # Options
//
//   - [WithDescription]: Set a human-readable description
//   - [WithMetadata]: Attach arbitrary metadata to the action descriptor
//
// Example:
//
//	genkit.DefineResource(g, "company-docs", "file:///docs/handbook.txt",
//		func(ctx context.Context, input *genkit.ResourceInput) (*genkit.ResourceOutput, error) {
//			content, err := os.ReadFile("/docs/handbook.txt")
//			if err != nil {
//				return nil, err
//			}
//			return &genkit.ResourceOutput{
//				Content: []*genkit.Part{genkit.NewTextPart(string(content))},
//			}, nil
//		},
//		genkit.WithDescription("Company handbook"),
//	)
func DefineResource(g *Genkit, name, uri string, fn ResourceFunc, opts ...ResourceOption) *Resource {
	res := NewResource(name, uri, fn, opts...)
	registerAction(g, res)
	return res
}

// DefineResourceTemplate defines a resource matching an RFC 6570 URI template
// (for example "user://profile/{id}") and registers it with the Genkit
// instance. Matched template variables are passed to fn in
// [ResourceInput.Variables].
//
// For unregistered template resources passed per call via [WithResources],
// use [NewResourceTemplate].
//
// # Options
//
//   - [WithDescription]: Set a human-readable description
//   - [WithMetadata]: Attach arbitrary metadata to the action descriptor
func DefineResourceTemplate(g *Genkit, name, template string, fn ResourceFunc, opts ...ResourceOption) *Resource {
	res := NewResourceTemplate(name, template, fn, opts...)
	registerAction(g, res)
	return res
}

// ListResources returns all registered resources, sorted by name.
func ListResources(g *Genkit) []*Resource {
	var names []string
	for _, action := range g.reg.listActions() {
		if desc := action.Desc(); desc.Type == ActionTypeResource {
			names = append(names, desc.Name)
		}
	}
	slices.Sort(names)
	resources := make([]*Resource, 0, len(names))
	for _, name := range names {
		if resource := LookupResource(g, name); resource != nil {
			resources = append(resources, resource)
		}
	}
	return resources
}

// Version returns the version of the Genkit module the running program was
// built with, without the "v" prefix (for example "2.1.0"). It is read from
// the binary's build info, so it follows the program's go.mod. It is "dev"
// when Genkit is built from source: from within its own repository, or
// through a directory replace directive.
func Version() string {
	return internal.Version
}

// Plugin is the interface implemented by types that extend Genkit's functionality.
// Plugins are typically used to integrate external services like model providers,
// vector databases, or monitoring tools.
// They are registered and initialized via genkit.WithPlugins during genkit.Init.
//
// A plugin that holds resources, such as connections or child processes,
// releases them when Genkit shuts down by also implementing
// Shutdown(context.Context) error, or io.Closer when it needs no deadline.
// [Genkit.Shutdown] calls it on each initialized plugin, in the reverse of
// the order they were initialized in, and so does an [Init] that fails
// after the plugin was initialized.
type Plugin interface {
	// Name returns the unique identifier for the plugin.
	// This name is used for registration and lookup.
	Name() string
	// Init initializes the plugin and returns the actions to register. It is
	// called once during genkit.Init, which fails with any error it returns.
	// Report configuration problems, such as a missing API key, as errors.
	// A plugin whose Init fails is not shut down: release anything it
	// started before returning the error.
	Init(ctx context.Context) ([]AnyAction, error)
}

// DynamicPlugin is a [Plugin] that can dynamically resolve actions.
type DynamicPlugin interface {
	Plugin
	// ListActions returns descriptors of the actions the plugin can resolve
	// to [AnyAction]s. It may call the provider's API, for example to list its
	// models. When it returns an error, the descriptors it returns with the
	// error are still listed, so a plugin can report a failed listing and
	// still describe the actions it knows without one.
	ListActions(ctx context.Context) ([]ActionDesc, error)
	// ResolveAction resolves an action type and ID to an [AnyAction]. id is the
	// bare action ID: the registry has already parsed the key and matched the
	// provider to this plugin, so the prefix is gone by the time it arrives.
	// It returns nil when the plugin does not serve the action.
	//
	// ResolveAction only builds the action. It has no context and must not
	// call the network: the provider decides whether an ID exists when the
	// action runs, with the request's context.
	//
	// The registry registers the returned action and then looks up the
	// requested key, so the action's registration may cover sibling keys beyond
	// the requested one. In particular, an action bundle (e.g. a background
	// action, whose registration covers its start, check, and cancel actions)
	// is the correct return value for a request for any of its component types;
	// do not hand-roll a standalone action per component type.
	ResolveAction(atype ActionType, id string) AnyAction
}

// Failure modes generation reports. Match them with errors.Is rather than by
// inspecting message text:
//
//	if errors.Is(err, genkit.ErrMaxTurnsExceeded) { ... }
//
// Each also matches the base sentinel it derives from, so
// errors.Is(err, status.ErrNotFound) still catches a missing model or tool.
var (
	// ErrModelNotFound means the named model is not registered. Usually the
	// providing plugin is missing from genkit.Init.
	ErrModelNotFound = status.ErrNotFound.Subtype("model not found")

	// ErrToolNotFound means the named tool is not registered, either on the
	// request or in the registry the model's tool call resolved against.
	ErrToolNotFound = status.ErrNotFound.Subtype("tool not found")

	// ErrResourceNotFound means a named resource is not registered, or no
	// available resource matches a resource part's URI.
	ErrResourceNotFound = status.ErrNotFound.Subtype("resource not found")

	// ErrMaxTurnsExceeded means the tool-calling loop hit its turn limit before
	// the model produced a final response. Raise the limit with WithMaxTurns, or
	// look for a tool the model keeps retrying. The loop's partial
	// [ModelResponse] rides alongside this error (see [Generate]).
	ErrMaxTurnsExceeded = status.ErrAborted.Subtype("max turns exceeded")

	// ErrBudgetExceeded means a limit on what the run may consume, such as a
	// token budget that middleware enforces, stopped the run. Like
	// [ErrMaxTurnsExceeded], it is a limit the caller set, so the loop's
	// partial [ModelResponse] reports [FinishReasonAborted], not
	// [FinishReasonFailed].
	ErrBudgetExceeded = status.ErrAborted.Subtype("budget exceeded")

	// ErrToolFailed means a tool returned an error or produced output that does
	// not match its declared schema. The tool's own error is wrapped, so
	// errors.Is and errors.As still reach it; the status is INTERNAL because a
	// tool's failure is not a failure of the caller's request. The loop's
	// partial [ModelResponse] rides alongside this error (see [Generate]).
	//
	// A tool that stopped because the call's context ended is not a tool
	// failure: that error carries CANCELLED instead, so the partial response
	// reports [FinishReasonAborted].
	ErrToolFailed = status.ErrInternal.Subtype("tool failed")

	// ErrUnsupportedByModel means the request used a capability the model does
	// not advertise (media, tools, tool choice, a system role, ...).
	ErrUnsupportedByModel = status.ErrInvalidArgument.Subtype("unsupported by model")

	// ErrInvalidPart means a Part is malformed for the operation at hand: the
	// wrong kind, missing a required field, or carrying a field its kind does
	// not allow.
	ErrInvalidPart = status.ErrInvalidArgument.Subtype("invalid part")

	// ErrInputTypeMismatch means a prompt's input could not be interpreted as
	// the type a content function declared, so the function was never called.
	// The input may have come from [WithInput], the default recorded by
	// [WithInputType], or the wire.
	ErrInputTypeMismatch = status.ErrInvalidArgument.Subtype("input type mismatch")

	// ErrUnresolvedToolRequest means a resumed generation left an interrupted
	// tool request without a Respond or Restart directive.
	ErrUnresolvedToolRequest = status.ErrInvalidArgument.Subtype("unresolved tool request")

	// ErrGenerationBlocked means the provider refused to generate, which is
	// usually a safety filter firing. Only the typed helpers report it
	// ([GenerateData], [GenerateDataStream], [DataPrompt.Execute],
	// [DataPrompt.ExecuteStream]): a refusal cannot produce the value they
	// promise, so returning a zero value with no error would read as success.
	// [Generate] still hands the response back unwrapped, so read
	// FinishReason there. The status is FAILED_PRECONDITION, matching the
	// GenerationBlockedError that JS and Python raise on the same event.
	ErrGenerationBlocked = status.ErrFailedPrecondition.Subtype("generation blocked")
)
