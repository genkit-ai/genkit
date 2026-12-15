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

// Generate Go types from the shared Genkit JSON Schema.
// Pass a local path or URL (including github.com /blob/ links) via GENKIT_SCHEMA.
// Fetching a remote URL also writes genkit-schema.json locally for offline builds.
//go:generate go run ./internal/cmd/jsonschemagen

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
	"sync"
	"time"

	"genkit.dev/genkit/v2/action"
	"genkit.dev/genkit/v2/internal"
	"genkit.dev/genkit/v2/internal/base"
	"genkit.dev/genkit/v2/internal/tracingbridge"
	"genkit.dev/genkit/v2/logger"
	"genkit.dev/genkit/v2/schema"
	"genkit.dev/genkit/v2/status"
	"genkit.dev/genkit/v2/tracing"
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
// [Genkit.Generate] and related functions, a prompt's Execute, or the generate action
// that the Dev UI runs, and in each agent turn by the agent constructors in
// [genkit.dev/genkit/v2/exp]. Middleware implementations can
// use this to access the Genkit instance during generation.
func FromContext(ctx context.Context) *Genkit {
	g, _ := base.GenkitCtxKey.FromContext(ctx).(*Genkit)
	return g
}

func withGenkit(ctx context.Context, g *Genkit) context.Context {
	ctx = base.GenkitCtxKey.NewContext(ctx, g)
	if g != nil {
		ctx = base.SchemaLookupKey.NewContext(ctx, registrarAdapter{r: g.reg})
	}
	return ctx
}

// Genkit encapsulates a Genkit instance, providing access to its registry,
// configuration, and core functionalities. It serves as the central hub for
// defining and managing Genkit resources like flows, models, tools, and prompts.
//
// A Genkit instance is created using [Init] and stopped with [Genkit.Close] or
// [Genkit.Shutdown].
type Genkit struct {
	reg    *registry // Registry for actions, values, and other resources.
	parent *Genkit   // Parent instance for child registries; nil on root.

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
	return &Genkit{reg: g.reg.newChild(), parent: g}
}

func (g *Genkit) isChild() bool {
	return g.reg.isChild()
}

// genkitOptions are options for configuring the Genkit instance.
type genkitOptions struct {
	DefaultModel    ModelArg     // Default model to use if no other model is specified.
	DefaultUse      []Middleware // Default middleware to apply to every generation.
	PromptDir       string       // Directory where dotprompts are stored. Will be loaded automatically on initialization.
	PromptFS        fs.FS        // Embedded filesystem containing prompts (alternative to PromptDir).
	PromptNamespace string       // Namespace prefix for prompts loaded during initialization.
	Plugins         []Plugin     // Plugin to initialize automatically.
	Experimental    bool         // Whether the experimental genkitx surface is allowed to be used.
	// ReflectionPort is the exact reflection API port; nil means unset (probe
	// from 3100) and 0 lets the OS pick. A pointer so that 0 is not mistaken
	// for unset. See [WithReflectionPort].
	ReflectionPort *int
}

// InitOption configures a [Genkit] instance created with [Init] or [MustInit].
type InitOption interface {
	apply(g *genkitOptions) error
}

type loadPromptOptions struct {
	fsys      fs.FS
	fsSet     bool
	namespace string
}

// LoadPromptOption configures [Genkit.LoadPrompt] and [Genkit.LoadPromptDir].
type LoadPromptOption interface {
	applyLoadPrompt(opts *loadPromptOptions) error
}

// PromptFSOption sets the prompt filesystem for [Init], [Genkit.LoadPrompt],
// and [Genkit.LoadPromptDir].
type PromptFSOption interface {
	InitOption
	LoadPromptOption
	promptFSOption()
}

// PromptNamespaceOption sets the prompt namespace prefix for [Init],
// [Genkit.LoadPrompt], [Genkit.LoadPromptDir], and [Genkit.LoadPromptFromSource].
type PromptNamespaceOption interface {
	InitOption
	LoadPromptOption
	promptNamespaceOption()
}

type promptFSOption struct {
	fsys fs.FS
}

func (promptFSOption) promptFSOption() {}

func (o promptFSOption) apply(gOpts *genkitOptions) error {
	if o.fsys == nil {
		return errors.New("WithPromptFS: no prompt filesystem provided")
	}
	gOpts.PromptFS = o.fsys
	return nil
}

func (o promptFSOption) applyLoadPrompt(lOpts *loadPromptOptions) error {
	if lOpts.fsSet {
		return errors.New("cannot set prompt filesystem more than once (WithPromptFS)")
	}
	if o.fsys == nil {
		return errors.New("WithPromptFS: no prompt filesystem provided")
	}
	lOpts.fsys = o.fsys
	lOpts.fsSet = true
	return nil
}

type promptNamespaceOption string

func (promptNamespaceOption) promptNamespaceOption() {}

func (o promptNamespaceOption) apply(gOpts *genkitOptions) error {
	if o != "" {
		gOpts.PromptNamespace = string(o)
	}
	return nil
}

func (o promptNamespaceOption) applyLoadPrompt(lOpts *loadPromptOptions) error {
	if o != "" {
		if lOpts.namespace != "" {
			return errors.New("cannot set prompt namespace more than once (WithPromptNamespace)")
		}
		lOpts.namespace = string(o)
	}
	return nil
}

func applyLoadPromptOptions[O LoadPromptOption](opts []O) (*loadPromptOptions, error) {
	lOpts := &loadPromptOptions{}
	for _, opt := range opts {
		if base.IsNil(opt) {
			continue
		}
		if err := opt.applyLoadPrompt(lOpts); err != nil {
			return nil, err
		}
	}
	return lOpts, nil
}

// apply applies the options to the Genkit options. Single-value options take
// the last value set; collection options (Plugins, DefaultUse) append in order.
func (o *genkitOptions) apply(gOpts *genkitOptions) error {
	if o.DefaultModel != nil {
		gOpts.DefaultModel = o.DefaultModel
	}

	gOpts.DefaultUse = append(gOpts.DefaultUse, o.DefaultUse...)

	if o.PromptDir != "" {
		gOpts.PromptDir = o.PromptDir
	}

	// Plugins accumulate, so a helper can add to a base option list.
	gOpts.Plugins = append(gOpts.Plugins, o.Plugins...)

	if o.Experimental {
		gOpts.Experimental = true
	}

	if o.ReflectionPort != nil {
		gOpts.ReflectionPort = o.ReflectionPort
	}

	return nil
}

// WithPlugins provides a list of plugins to initialize when creating the Genkit instance.
// Each plugin's [Plugin.Init] method will be called sequentially during [Init].
// Plugins from repeated WithPlugins options are added in order. Nil plugins are skipped.
func WithPlugins(plugins ...Plugin) InitOption {
	return &genkitOptions{Plugins: compactNonNil(plugins)}
}

// WithDefaultModel sets the default model to use for generation tasks when no
// model is provided in the request options. Accepts a [*Model],
// [*BackgroundModel], or [ModelRef] (whose default config also applies when the
// request sets no [WithConfig]).
//
// Repeating this option, or mixing it with [WithDefaultModelName], takes the
// last model set. A nil model sets no default and does not replace an earlier
// one.
func WithDefaultModel(model ModelArg) InitOption {
	if base.IsNil(model) {
		model = nil
	}
	return &genkitOptions{DefaultModel: model}
}

// WithDefaultModelName sets the default model name to use for generation tasks
// when no model is provided in the request options, typically formatted as
// "<provider>/<model-id>" (for example, "googlegenai/gemini-flash-latest").
//
// Repeating this option, or mixing it with [WithDefaultModel], takes the last
// model set.
func WithDefaultModelName(name string) InitOption {
	if name == "" {
		return &genkitOptions{}
	}
	return WithDefaultModel(NewModelRef(name, nil))
}

// WithDefaultUse configures middleware applied automatically to every
// generation run on this [Genkit] instance (via [Generate], [Prompt.Execute],
// [GenerateWithRequest], or the generate action). Repeating this option appends
// in order.
//
// Default middleware runs outermost, wrapping prompt-level and per-call [WithUse]
// middleware (Init defaults -> Prompt -> Call). Nil middleware values are skipped.
func WithDefaultUse(middleware ...Middleware) InitOption {
	return &genkitOptions{DefaultUse: compactNonNil(middleware)}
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
// In [Init], use [WithPromptDir] to specify the root directory within the filesystem where
// prompts are located (defaults to "prompts"). In [Genkit.LoadPrompt] and
// [Genkit.LoadPromptDir], paths are resolved within fsys instead of the OS filesystem.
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
func WithPromptFS(fsys fs.FS) PromptFSOption {
	return promptFSOption{fsys: fsys}
}

// WithPromptNamespace sets a namespace prefix for loaded prompts (for example,
// namespace "myApp" registers "greeting.prompt" as "myApp/greeting").
// Works with [Init], [Genkit.LoadPrompt], [Genkit.LoadPromptDir], and
// [Genkit.LoadPromptFromSource].
func WithPromptNamespace(namespace string) PromptNamespaceOption {
	return promptNamespaceOption(namespace)
}

// WithExperimental opts the Genkit instance into the experimental APIs in
// [genkit.dev/genkit/v2/exp] (such as DefineAgent,
// DefinePromptAgent, DefineCustomAgent, and DefineRemoteAgent). Without this
// option, calling those constructors panics.
//
// Experimental features may have breaking changes between minor releases. Pin
// your Genkit version if you build on them.
func WithExperimental() InitOption {
	return &genkitOptions{Experimental: true}
}

// WithReflectionPort sets the exact port for the Reflection API server; [Init]
// returns an error if it cannot be bound. Port 0 lets the OS pick, as with
// [net.Listen]. Without this option the server probes upward from 3100.
//
// The GENKIT_REFLECTION_PORT environment variable overrides this. The option
// does not start the server by itself: the server runs under GENKIT_ENV=dev
// or with GENKIT_REFLECTION_ENABLED=true. Repeating this option takes the last
// port set.
func WithReflectionPort(port int) InitOption {
	return &genkitOptions{ReflectionPort: &port}
}

// Init creates and initializes a new [Genkit] instance with the provided options.
// It sets up the registry, initializes plugins ([WithPlugins]), loads prompts
// ([WithPromptDir], [WithPromptFS]), and configures defaults such as the
// default model ([WithDefaultModel]).
//
// When GENKIT_ENV=dev or GENKIT_REFLECTION_ENABLED=true is set, Init also
// starts the Reflection API server in the background (probing upward from port
// 3100 unless [WithReflectionPort] is set) so developer tools can discover and
// invoke registered actions.
//
// ctx bounds initialization only (plugin setup and initial reflection startup);
// Init does not install OS signal handlers or tie the reflection server's
// lifetime to ctx. Call [Genkit.Close] or [Genkit.Shutdown] to stop the
// reflection server, remove its discovery file, and shut down plugins cleanly.
//
// Any initialization failure, including a recovered panic (such as a duplicate
// action name), is returned as an error with a nil [*Genkit]. Use [MustInit]
// to panic instead.
//
// Example:
//
//	g, err := genkit.Init(ctx,
//		genkit.WithPlugins(&googlegenai.GoogleGenAI{}),
//		genkit.WithDefaultModelName("googlegenai/gemini-flash-latest"),
//		genkit.WithPromptDir("./prompts"),
//	)
//	if err != nil {
//		log.Fatal(err)
//	}
//	defer g.Close()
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
		if base.IsNil(opt) {
			continue
		}
		if err := opt.apply(gOpts); err != nil {
			return nil, fmt.Errorf("Init: error applying options: %w", err)
		}
	}

	defaultUseRefs, err := configsToRefs(gOpts.DefaultUse)
	if err != nil {
		return nil, fmt.Errorf("Init: %w", err)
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
		if base.IsNil(plugin) {
			continue
		}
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
			g.RegisterMiddlewares(descs...)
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
		if err := loadPromptDirFS(g, gOpts.PromptFS, dir, gOpts.PromptNamespace); err != nil {
			return nil, fmt.Errorf("Init: %w", err)
		}
	} else if err := loadPromptDirOS(g, gOpts.PromptDir, gOpts.PromptNamespace); err != nil {
		return nil, fmt.Errorf("Init: %w", err)
	}

	r.registerValue(base.DefaultModelKey, gOpts.DefaultModel)
	r.registerValue(base.DefaultUseKey, defaultUseRefs)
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
//	g := genkit.MustInit(ctx, genkit.WithPlugins(&googlegenai.GoogleGenAI{}))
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

// RegisterActions registers one or more [action.Any] values created with New*
// constructors (such as [NewModel], [NewTool], or [NewFlow]). A Genkit
// primitive also registers its companion keys (for example, a background
// model's check and cancel actions). A custom [action.Any] implementation is
// registered under its descriptor's key.
//
// It panics if an action is already registered under the same key, or if an
// action is a custom type that embeds a Genkit primitive: register the
// primitive itself, or implement [action.Any] without embedding one.
//
// Example:
//
//	model := genkit.NewModel(...)
//	g.RegisterActions(model)
func (g *Genkit) RegisterActions(acts ...action.Any) {
	for _, act := range acts {
		registerAction(g, act)
	}
}

// LookupAction returns the action registered with g under key, or nil if
// none is registered. key is an action's fully qualified
// "/type/provider/name" identifier; build it with [action.NewKey] or
// [action.KeyFromName]. For example, an agent's getSnapshot companion is keyed
// by action.KeyFromName(action.TypeAgentSnapshot, agentName).
//
// This is the generic, type-agnostic lookup. Prefer a typed accessor
// ([Genkit.LookupModel], [Genkit.LookupPrompt], etc.) when one exists for the kind of
// action you need.
func (g *Genkit) LookupAction(key string) action.Any {
	return g.reg.lookupAction(key)
}

// ListActions returns all actions registered with g.
func (g *Genkit) ListActions() []action.Any {
	return g.reg.listActions()
}

// RegisterValue records an arbitrary value in the registry under name. Values
// are namespaced by convention with a "/type/name" key so tooling can list
// them by type (for example, the Dev UI's GET /api/values?type=). It panics if
// name is already registered; use [Genkit.RegisterValueIfAbsent] for idempotent
// registration and [Genkit.LookupValue] or [Genkit.ListValues] to read values back.
//
//	g.RegisterValue("/catalog/widgets", catalog)
func (g *Genkit) RegisterValue(name string, value any) {
	g.reg.registerValue(name, value)
}

// RegisterValueIfAbsent registers value under name only if nothing is already
// registered under it in g's own registry, returning true if the value was
// stored and false if an entry already existed. Unlike [Genkit.RegisterValue] it never
// panics on a duplicate, so it is safe for concurrent register-if-absent
// callers (e.g. plugins seeding a shared resource) racing on the same key.
func (g *Genkit) RegisterValueIfAbsent(name string, value any) bool {
	return g.reg.registerValueIfAbsent(name, value)
}

// LookupValue returns the value registered with g under name, or nil if none
// is registered. It checks the current registry then falls back to the parent
// hierarchy.
func (g *Genkit) LookupValue(name string) any {
	return g.reg.lookupValue(name)
}

// ListValues returns all values registered with g, keyed by their registration
// name. This includes values from the parent registry hierarchy.
func (g *Genkit) ListValues() map[string]any {
	return g.reg.listValues()
}

// DefineFlow defines a non-streaming flow, registers it on g as an [action.Action] of
// type [action.TypeFlow] (discoverable by the CLI, Dev UI, and Reflection API),
// and returns a [Flow] handle callable from Go via [Flow.Run].
//
// Each run is traced; use [Run] inside fn to record traced sub-steps. For
// unregistered flows, use [NewFlow]. See [FlowOption] for available options.
//
// Example:
//
//	greetFlow := g.DefineFlow("greet",
//		func(ctx context.Context, name string) (string, error) {
//			return fmt.Sprintf("Hello, %s!", name), nil
//		},
//	)
//	result, err := greetFlow.Run(ctx, "World")
func (g *Genkit) DefineFlow[In, Out any](name string, fn func(context.Context, In) (Out, error), opts ...FlowOption) *Flow[In, Out, struct{}] {
	f := NewFlow(name, fn, opts...)
	registerAction(g, f)
	return f
}

// DefineStreamingFlow defines a streaming flow, registers it on g as an
// [action.Action] of type [action.TypeFlow], and returns a [Flow] handle callable via
// [Flow.Stream] or [Flow.Run].
//
// fn streams intermediate chunks of type Stream by invoking the callback,
// then returns the final Out value (a no-op callback is supplied when called
// via [Flow.Run]). For unregistered streaming flows, use [NewStreamingFlow].
// See [FlowOption] for available options.
//
// Example:
//
//	counterFlow := g.DefineStreamingFlow("counter",
//		func(ctx context.Context, limit int, sendChunk genkit.StreamCallback[int]) (string, error) {
//			for i := 1; i <= limit; i++ {
//				if err := sendChunk(ctx, i); err != nil {
//					return "", err
//				}
//			}
//			return fmt.Sprintf("Finished counting to %d", limit), nil
//		},
//	)
//
//	for result, err := range counterFlow.Stream(ctx, 5) {
//		if err != nil {
//			log.Fatal(err)
//		}
//		if result.Done {
//			fmt.Println("Final:", result.Output)
//		} else {
//			fmt.Println("Chunk:", result.Chunk)
//		}
//	}
func (g *Genkit) DefineStreamingFlow[In, Out, Stream any](name string, fn func(context.Context, In, StreamCallback[Stream]) (Out, error), opts ...FlowOption) *Flow[In, Out, Stream] {
	f := NewStreamingFlow(name, fn, opts...)
	registerAction(g, f)
	return f
}

// ListFlows returns a slice of all [AnyFlow] instances that represent
// flows registered with the Genkit instance `g`.
// This is useful for introspection or for dynamically exposing flow endpoints,
// for example, in an HTTP or MCP server.
func (g *Genkit) ListFlows() []AnyFlow {
	acts := listActions(g)
	flows := []AnyFlow{}
	for _, act := range acts {
		if act.Type == action.TypeFlow {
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
func (g *Genkit) ListTools() []AnyTool {
	tools := []AnyTool{}
	for _, desc := range listActions(g) {
		if desc.Type != action.TypeToolV2 {
			continue
		}
		if tool := g.LookupTool(desc.Name); tool != nil {
			tools = append(tools, tool)
		}
	}
	return tools
}

// DefineModel defines a custom model, registers it on g as an [action.Action] of type
// [action.TypeModel], and returns the [Model].
//
// name identifies the model (e.g. "myProvider/myModel"), opts describes its
// capabilities, and fn implements generation, streaming chunks through cb when
// non-nil. Config is the model's typed configuration, usually inferred from fn
// (see [NewModel] for config deserialization and validation). For unregistered
// models (such as in plugins or tests), use [NewModel].
//
// Example:
//
//	echoModel := g.DefineModel("custom/echo",
//		&genkit.ModelOptions{Supports: &genkit.ModelSupports{Multiturn: true}},
//		func(ctx context.Context, req *genkit.ModelRequest, cfg any, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
//			text := req.Messages[len(req.Messages)-1].Text()
//			if cb != nil {
//				if err := cb(ctx, &genkit.ModelResponseChunk{Content: []*genkit.Part{genkit.NewTextPart(text)}}); err != nil {
//					return nil, err
//				}
//			}
//			return &genkit.ModelResponse{
//				Message:      genkit.NewModelTextMessage(text),
//				FinishReason: genkit.FinishReasonStop,
//			}, nil
//		},
//	)
func (g *Genkit) DefineModel[Config any](
	name string,
	opts *ModelOptions,
	fn ModelFunc[Config],
) *Model {
	m := NewModel(name, opts, fn)
	registerAction(g, m)
	return m
}

// DefineBackgroundModel defines a long-running model, registers it on g along
// with its check (and optional cancel) actions, and returns the
// [BackgroundModel]. Callers start operations with [Genkit.Generate] and
// [WithBackground], poll them with [Genkit.CheckOperation], wait for completion
// with [Genkit.WaitOperation], or cancel them with [Genkit.CancelOperation].
//
// name identifies the model (e.g. "myProvider/videoGen"), startFn initiates an
// operation, and checkFn returns its updated status. Set
// [BackgroundModelOptions.Cancel] to support cancellation. Config is usually
// inferred from startFn (see [NewModel] for config deserialization). For
// unregistered background models, use [NewBackgroundModel].
//
// Example:
//
//	g.DefineBackgroundModel("custom/async",
//		&genkit.BackgroundModelOptions{},
//		func(ctx context.Context, req *genkit.ModelRequest, cfg any) (*genkit.ModelOperation, error) {
//			return &genkit.ModelOperation{ID: "op-1", Done: false}, nil
//		},
//		func(ctx context.Context, op *genkit.ModelOperation) (*genkit.ModelOperation, error) {
//			return &genkit.ModelOperation{
//				ID:     op.ID,
//				Done:   true,
//				Output: &genkit.ModelResponse{Message: genkit.NewModelTextMessage("ready")},
//			}, nil
//		},
//	)
func (g *Genkit) DefineBackgroundModel[Config any](
	name string,
	opts *BackgroundModelOptions,
	startFn BackgroundModelFunc[Config],
	checkFn CheckModelOpFunc,
) *BackgroundModel {
	m := NewBackgroundModel(name, opts, startFn, checkFn)
	registerAction(g, m)
	return m
}

// DefineTool defines a tool that models can invoke during generation, registers
// it on g as an [action.Action], and returns the [Tool].
//
// name identifies the tool to the model and description tells the model when
// to call it. In and Out determine the tool's input and output JSON schemas.
// Inside fn, package [genkit.dev/genkit/v2/tool] provides runtime
// verbs (tool.AttachParts, tool.SendChunk, tool.Fail).
//
// For tools that pause generation and resume with typed caller data, use
// [Genkit.DefineResumableTool]. For unregistered tools passed directly to [WithTools],
// use [NewTool]. See [ToolOption] for available options.
//
// Example:
//
//	weatherTool := g.DefineTool("getWeather", "Fetches the weather for a city",
//		func(ctx context.Context, city string) (string, error) {
//			return "Sunny, 25°C", nil
//		},
//	)
//
//	resp, err := g.Generate(ctx,
//		genkit.WithPrompt("What's the weather in Paris?"),
//		genkit.WithTools(weatherTool),
//	)
func (g *Genkit) DefineTool[In, Out any](name, description string, fn ToolFunc[In, Out], opts ...ToolOption) *Tool[In, Out] {
	t := NewTool(name, description, fn, opts...)
	registerAction(g, t)
	return t
}

// DefineResumableTool defines a tool that can pause generation to ask the
// caller for input and resume with the caller's answer (typed as Res),
// registers it on g as an [action.Action], and returns the [ResumableTool].
//
// fn receives a third parameter for the resume payload: nil on the first call,
// and set to the caller's answer on re-execution. Inside fn, return
// [genkit.dev/genkit/v2/tool.Interrupt] to pause. Res must
// serialize to a JSON object (a struct or map with string keys), or definition
// panics; its inferred schema is advertised under "resumeSchema" in
// [ResumableTool.Definition] and validated on wire payloads.
//
// Callers claim paused parts from [ModelResponse.Interrupts] using
// [ResumableTool.Interrupted], resolve them with [InterruptedCall.Restart] or
// [InterruptedCall.Respond], and resume generation via [WithResume]. For
// unregistered resumable tools, use [NewResumableTool]. See [ToolOption] for
// available options.
//
// Example:
//
//	type TransferInput struct {
//		ToAccount string  `json:"toAccount"`
//		Amount    float64 `json:"amount"`
//	}
//	type Confirmation struct {
//		Approved bool `json:"approved"`
//	}
//
//	transferMoney := g.DefineResumableTool("transferMoney",
//		"Transfers money to another account.",
//		func(ctx context.Context, input TransferInput, confirm *Confirmation) (string, error) {
//			if confirm == nil && input.Amount > 100 {
//				return "", tool.Interrupt(ctx, nil)
//			}
//			if confirm != nil && !confirm.Approved {
//				return "Transfer cancelled.", nil
//			}
//			return "Transfer completed.", nil
//		},
//	)
//
//	resp, _ := g.Generate(ctx,
//		genkit.WithPrompt("Transfer $200 to Alice"),
//		genkit.WithTools(transferMoney),
//	)
//
//	var parts []*genkit.Part
//	for _, part := range resp.Interrupts() {
//		if call, ok := transferMoney.Interrupted(part); ok {
//			approved := askHuman(call.Input.Amount, call.Input.ToAccount)
//			parts = append(parts, call.Restart(Confirmation{Approved: approved}))
//		}
//	}
//	if len(parts) > 0 {
//		resp, _ = g.Generate(ctx,
//			genkit.WithMessages(resp.History()...),
//			genkit.WithTools(transferMoney),
//			genkit.WithResume(parts...),
//		)
//	}
func (g *Genkit) DefineResumableTool[In, Out, Res any](name, description string, fn ResumableToolFunc[In, Out, Res], opts ...ToolOption) *ResumableTool[In, Out, Res] {
	t := NewResumableTool(name, description, fn, opts...)
	registerAction(g, t)
	return t
}

// RegisterMiddlewares registers middleware descriptors (created with
// [NewMiddlewareDesc]) on g so they appear in the Dev UI and can be dispatched
// by name from JSON (for example, .prompt files). Plugins should instead return
// [NewMiddlewareDesc] descriptors from [MiddlewarePlugin.Middlewares].
//
// Pure-Go callers may pass any [Middleware] directly to [WithUse] without
// registering it, or use [MiddlewareFunc] for inline hooks.
//
// Example:
//
//	type Trace struct {
//		Label string `json:"label,omitempty"`
//	}
//	func (Trace) Name() string { return "mine/trace" }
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
//	g.RegisterMiddlewares(genkit.NewMiddlewareDesc(Trace{}, genkit.WithDescription("logs model call latency")))
//	resp, err := g.Generate(ctx,
//		genkit.WithPrompt("hello"),
//		genkit.WithUse(Trace{Label: "debug"}),
//	)
func (g *Genkit) RegisterMiddlewares(descs ...*MiddlewareDesc) {
	for _, d := range descs {
		if d == nil {
			panic("Genkit.RegisterMiddlewares: descriptor is nil")
		}
		if d.Name == "" {
			panic("Genkit.RegisterMiddlewares: descriptor name is required")
		}
		if d.buildFromJSON == nil {
			panic(fmt.Sprintf("Genkit.RegisterMiddlewares: descriptor %q has no factory; construct it with NewMiddlewareDesc", d.Name))
		}
		g.reg.registerValue(base.MiddlewareRegistryPrefix+d.Name, cloneMiddlewareDesc(d))
	}
}

// ListPrompts returns the prompts registered with g, defined with
// [Genkit.DefinePrompt] or loaded from .prompt files, sorted by name. Like
// [Genkit.LookupPrompt], it returns them untyped. This is useful for exposing
// prompts to external systems like MCP servers.
func (g *Genkit) ListPrompts() []*TextPrompt[any] {
	var names []string
	for _, a := range g.reg.listActions() {
		if desc := a.Desc(); desc.Type == action.TypeExecutablePrompt {
			names = append(names, desc.Name)
		}
	}
	slices.Sort(names)
	prompts := make([]*TextPrompt[any], 0, len(names))
	for _, name := range names {
		if p := g.LookupPrompt(name); p != nil {
			prompts = append(prompts, p)
		}
	}
	return prompts
}

// RegisterSchema registers a named JSON schema in the registry.
//
// Registered schemas can be referenced by name in prompts (both `.prompt` files
// and programmatic definitions) to define input or output structures.
// The `schema` argument must be a JSON schema definition represented as a map.
//
// Example:
//
//	g.RegisterSchema("User", map[string]any{
//	    "type": "object",
//	    "properties": map[string]any{
//	        "name": map[string]any{"type": "string"},
//	        "age":  map[string]any{"type": "integer"},
//	    },
//	    "required": []string{"name"}
//	})
//
//	g.Generate(ctx, genkit.WithOutputSchemaName("User"), genkit.WithPrompt("What is your name?"))
func (g *Genkit) RegisterSchema(name string, schema map[string]any) {
	g.reg.registerSchema(name, schema)
}

// RegisterSchemasFor registers named JSON schemas derived from the given
// values' Go types, each under its type's name.
//
// This is an alternative to [Genkit.RegisterSchema] for schemas that mirror existing Go
// types. Applications commonly register several schemas up front for `.prompt`
// files to reference, so it takes one or many in a single call. It panics if a
// value is a map, nil, or of an unnamed type; use [Genkit.RegisterSchema] to register a
// raw JSON schema under an explicit name.
//
// Example:
//
//	type User struct {
//	    Name string `json:"name"`
//	    Age int `json:"age"`
//	}
//
//	g.RegisterSchemasFor(User{}, Order{})
//
//	g.Generate(ctx, genkit.WithOutputSchemaName("User"), genkit.WithPrompt("What is your name?"))
func (g *Genkit) RegisterSchemasFor(values ...any) {
	registerSchemasFor(g, "Genkit.RegisterSchemasFor", values...)
}

// registerSchemasFor implements [Genkit.RegisterSchemasFor]; fnName attributes the guard
// panics to the exported method the caller actually used.
func registerSchemasFor(g *Genkit, fnName string, values ...any) {
	for _, v := range values {
		t := reflect.TypeOf(v)
		for t != nil && t.Kind() == reflect.Ptr {
			t = t.Elem()
		}
		switch {
		case t != nil && t.Kind() == reflect.Map:
			panic(fnName + ": got a map; use RegisterSchema(name, schema) to register a raw JSON schema")
		case t == nil || t.Name() == "":
			panic(fnName + ": value must be of a named type; use RegisterSchema(name, schema) to name it explicitly")
		}
		g.reg.registerSchema(t.Name(), schema.Infer(v))
	}
}

// RegisterSchemaFor registers a named JSON schema derived from a Go type
// under that type's name.
//
// It is the single-type form of [Genkit.RegisterSchemasFor], for when naming the type is
// more natural than constructing a value of it. Both register the same schema
// under the same name; prefer [Genkit.RegisterSchemasFor] when registering several.
//
// Example:
//
//	type User struct {
//	    Name string `json:"name"`
//	    Age int `json:"age"`
//	}
//
//	g.RegisterSchemaFor[User]()
//
//	g.Generate(ctx, genkit.WithOutputSchemaName("User"), genkit.WithPrompt("What is your name?"))
func (g *Genkit) RegisterSchemaFor[T any]() {
	var v T
	registerSchemasFor(g, "Genkit.RegisterSchemaFor", v)
}

// DefineEmbedder defines a custom embedder, registers it on g as an [action.Action]
// of type [action.TypeEmbedder], and returns the [Embedder]. Embedders convert
// [Document] inputs into vector embeddings (see [Genkit.Embed]).
//
// name identifies the embedder (e.g. "myProvider/embed-v1") and fn processes
// an [EmbedRequest] into an [EmbedResponse]. Config is usually inferred from
// fn (see [NewEmbedder] for config deserialization). For unregistered
// embedders, use [NewEmbedder].
//
// Example:
//
//	embedder := g.DefineEmbedder("custom/embed", nil,
//		func(ctx context.Context, req *genkit.EmbedRequest, cfg any) (*genkit.EmbedResponse, error) {
//			embeddings := make([]*genkit.Embedding, len(req.Input))
//			for i := range req.Input {
//				embeddings[i] = &genkit.Embedding{Embedding: []float32{0.1, 0.2, 0.3}}
//			}
//			return &genkit.EmbedResponse{Embeddings: embeddings}, nil
//		},
//	)
//	resp, err := g.Embed(ctx, genkit.WithEmbedder(embedder), genkit.WithTextDocs("hello"))
func (g *Genkit) DefineEmbedder[Config any](
	name string,
	opts *EmbedderOptions,
	fn EmbedderFunc[Config],
) *Embedder {
	e := NewEmbedder(name, opts, fn)
	registerAction(g, e)
	return e
}

// LookupPlugin retrieves a registered [Plugin] by name, or nil if not found.
// Plugins are registered during [Init] via [WithPlugins]. Type-assert the
// returned value to access plugin-specific methods.
func (g *Genkit) LookupPlugin(name string) Plugin {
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

	return loadPromptDirFS(g, os.DirFS(absPath), ".", namespace)
}

// RegisterPartial registers a reusable Dotprompt partial template under name.
// Include it in prompt templates with {{>partialName}}.
//
// Example:
//
//	g.RegisterPartial("disclaimer", "Responses may contain mistakes.")
//	// In a prompt template: "{{>disclaimer}}\nAnswer: {{question}}"
func (g *Genkit) RegisterPartial(name string, source string) {
	g.reg.registerPartial(name, source)
}

// RegisterHelper registers a custom Handlebars helper function under name for
// use in Dotprompt templates.
//
// Example:
//
//	g.RegisterHelper("uppercase", strings.ToUpper)
//	// In a prompt template: {{uppercase name}}
func (g *Genkit) RegisterHelper(name string, fn any) {
	g.reg.registerHelper(name, fn)
}

// DefineResource defines a static URI resource and registers it with the
// Genkit instance. Resources provide content that can be referenced in prompts
// via [NewResourcePart].
//
// For resources that match a URI pattern with variables, use
// [Genkit.DefineResourceTemplate]. For unregistered resources passed per call via
// [WithResources], use [NewResource].
//
// # Options
//
//   - [WithDescription]: Set a human-readable description
//   - [WithMetadata]: Attach arbitrary metadata to the action descriptor
//
// Example:
//
//	g.DefineResource("company-docs", "file:///docs/handbook.txt",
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
func (g *Genkit) DefineResource(name, uri string, fn ResourceFunc, opts ...ResourceOption) *Resource {
	res := NewResource(name, uri, fn, opts...)
	registerAction(g, res)
	return res
}

// DefineResourceTemplate defines a resource matching an RFC 6570 URI template
// (for example "user://profile/{id}") and registers it on g. Matched template
// variables are passed to fn in [ResourceInput.Variables].
//
// For unregistered template resources passed per call via [WithResources],
// use [NewResourceTemplate]. See [ResourceOption] for available options.
//
// Example:
//
//	g.DefineResourceTemplate("user-profile", "user://profile/{id}",
//		func(ctx context.Context, input *genkit.ResourceInput) (*genkit.ResourceOutput, error) {
//			id := input.Variables["id"]
//			return &genkit.ResourceOutput{
//				Content: []*genkit.Part{genkit.NewTextPart("Profile for " + id)},
//			}, nil
//		},
//		genkit.WithDescription("Looks up a user profile by ID"),
//	)
func (g *Genkit) DefineResourceTemplate(name, template string, fn ResourceFunc, opts ...ResourceOption) *Resource {
	res := NewResourceTemplate(name, template, fn, opts...)
	registerAction(g, res)
	return res
}

// ListResources returns all registered resources, sorted by name.
func (g *Genkit) ListResources() []*Resource {
	var names []string
	for _, act := range g.reg.listActions() {
		if desc := act.Desc(); desc.Type == action.TypeResource {
			names = append(names, desc.Name)
		}
	}
	slices.Sort(names)
	resources := make([]*Resource, 0, len(names))
	for _, name := range names {
		if resource := g.LookupResource(name); resource != nil {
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

// Plugin is the interface implemented by types that extend Genkit's
// functionality (such as model providers, MCP clients, or telemetry exporters).
// Pass plugins to [Init] via [WithPlugins].
//
// A plugin that holds resources, such as connections or child processes,
// releases them when Genkit shuts down by also implementing
// Shutdown(context.Context) error, or [io.Closer] when it needs no deadline.
// [Genkit.Shutdown] calls it on each initialized plugin in reverse
// initialization order, and so does an [Init] that fails after the plugin
// initialized.
type Plugin interface {
	// Name returns the unique identifier for the plugin, used for registration
	// and [Genkit.LookupPlugin].
	Name() string
	// Init initializes the plugin and returns the actions to register. It is
	// called once during [Init], which fails with any error it returns.
	// Report configuration problems, such as a missing API key, as errors.
	// A plugin whose Init fails is not shut down: release anything it
	// started before returning the error.
	Init(ctx context.Context) ([]action.Any, error)
}

// DynamicPlugin is a [Plugin] that can dynamically resolve actions.
type DynamicPlugin interface {
	Plugin
	// ListActions returns descriptors of the actions the plugin can resolve
	// to [action.Any] values. It may call the provider's API, for example to list
	// its models. When it returns an error, the descriptors returned alongside
	// the error are still listed, so a plugin can report a failed listing and
	// still describe the actions it knows without one.
	ListActions(ctx context.Context) ([]action.Desc, error)
	// ResolveAction resolves an action type and ID to an [action.Any]. id is the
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
	ResolveAction(atype action.Type, id string) action.Any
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
	// [ModelResponse] rides alongside this error (see [Genkit.Generate]).
	ErrMaxTurnsExceeded = status.ErrAborted.Subtype("max turns exceeded")

	// ErrBudgetExceeded means a limit on what the run may consume, such as a
	// token budget that middleware enforces, stopped the run. Like
	// [ErrMaxTurnsExceeded], it is a limit the caller set, so the loop's
	// partial [ModelResponse] reports [FinishReasonAborted], not
	// [FinishReasonFailed].
	ErrBudgetExceeded = status.ErrAborted.Subtype("budget exceeded")

	// ErrToolFailed means a tool failed the generation loop (via tool.Fail,
	// WithFailOnToolError, or a panic in a WrapTool hook). The tool's own error
	// is wrapped, so errors.Is and errors.As still reach it; the status is
	// INTERNAL because a tool's failure is not a failure of the caller's
	// request. The loop's partial [ModelResponse] rides alongside this error
	// (see [Genkit.Generate]).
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
	// The input may have come from [Prompt.Execute], [Prompt.Render], the
	// default recorded by [WithInputType], or the wire.
	ErrInputTypeMismatch = status.ErrInvalidArgument.Subtype("input type mismatch")

	// ErrUnresolvedToolRequest means a resumed generation left an interrupted
	// tool request without a Respond or Restart directive.
	ErrUnresolvedToolRequest = status.ErrInvalidArgument.Subtype("unresolved tool request")

	// ErrGenerationBlocked means the provider refused to generate, which is
	// usually a safety filter firing. Only the typed helpers report it
	// ([Genkit.GenerateData], [Genkit.GenerateDataStream], [DataPrompt.Execute],
	// [DataPrompt.ExecuteStream]): a refusal cannot produce the value they
	// promise, so returning a zero value with no error would read as success.
	// [Genkit.Generate] still hands the response back unwrapped, so read
	// FinishReason there. The status is FAILED_PRECONDITION, matching the
	// GenerationBlockedError that JS and Python raise on the same event.
	ErrGenerationBlocked = status.ErrFailedPrecondition.Subtype("generation blocked")
)
