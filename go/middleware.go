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

package genkit

import (
	"context"
	"encoding/json"
	"reflect"

	"genkit.dev/genkit/v2/internal/base"
	"genkit.dev/genkit/v2/logger"
	"genkit.dev/genkit/v2/schema"
	"genkit.dev/genkit/v2/status"
)

// Hooks is the per-call bundle of hook functions produced by a [Middleware]'s
// New method. Each field is optional; a nil hook is treated as a pass-through.
type Hooks struct {
	// Tools are additional tools to register during the generation this
	// middleware is attached to. They are available to the model alongside
	// any user-supplied tools. Every tool constructor satisfies [AnyTool],
	// so a middleware can contribute one that interrupts; the application,
	// which holds only the part, resolves the interrupt with
	// [Part.ToToolRestart] and [Part.ToToolResponse].
	Tools []AnyTool
	// WrapGenerate wraps each iteration of the tool loop. It sees the
	// accumulated request, the iteration index, and the streaming callback.
	// A single Generate() with N tool-call turns invokes this hook N+1 times.
	// Tool request parts in the response that next returns carry a Ref, even
	// when the model sent none, so the next iteration can match each tool
	// response to its request by Ref.
	WrapGenerate func(ctx context.Context, params *GenerateParams, next GenerateNext) (*ModelResponse, error)
	// WrapModel wraps each model API call. Retry, fallback, and caching
	// middleware typically hook here. It sees only the calls of the Generate
	// it is attached to; to watch every model call under a context, nested
	// generates and subagents included, add an
	// [genkit.dev/genkit/v2/exp.Observer] to the context with
	// [genkit.dev/genkit/v2/tracing.WithInstrumentation].
	//
	// Models record the request they ran on in the response's Request, and
	// [ModelResponse.History] reads the conversation from it. A hook that
	// sends the model different messages than it received must put the
	// original messages back on the response's Request. If it does not, the
	// caller's history becomes the messages the model saw.
	WrapModel func(ctx context.Context, params *ModelParams, next ModelNext) (*ModelResponse, error)
	// WrapTool wraps each tool execution. It may be called concurrently when
	// multiple tools execute in parallel for the same Generate() call; any
	// state closed over from the enclosing scope that this hook mutates must
	// be guarded with sync primitives.
	//
	// An interrupt the hook raises with tool.Interrupt, to hold the call
	// without running the tool, is the hook's own: the restart that answers
	// it reaches this hook through tool.ResumeDataAs, and the tool then runs
	// as a fresh call that may interrupt in turn. A restart answering a
	// later stage, such an interrupt of the tool's included, reports
	// tool.Released here when the interrupted call records that this hook
	// let it through and the restart keeps the call's input.
	WrapTool func(ctx context.Context, params *ToolParams, next ToolNext) (*ToolResult, error)
	// Close releases per-call resources opened in [Middleware.New] (such as
	// file handles or temporary directories). The engine invokes Close in
	// reverse order of New when the Generate call finishes, including when a
	// later middleware's New fails. Errors returned by Close are logged and do
	// not replace the Generate result.
	Close func() error
}

// Name returns the placeholder name ("inline") shared by all inline middleware.
func (Hooks) Name() string { return inlineMiddlewareName }

// New implements [Middleware] by returning a shallow copy of h. Because the
// hook closures and Tools slice are shared across calls, use [MiddlewareFunc]
// when a middleware needs fresh per-call state.
func (h Hooks) New(context.Context) (*Hooks, error) {
	cp := h
	return &cp, nil
}

// MarshalJSON encodes h as null: inline hooks have no config to serialize.
func (Hooks) MarshalJSON() ([]byte, error) { return []byte("null"), nil }

// GenerateParams holds params for the WrapGenerate hook.
type GenerateParams struct {
	// Options is a per-turn copy of the options [Genkit.Generate] was called with,
	// for the settings Request does not carry: model name, turn limit, resume
	// directives. Its Messages are the call's original ones; read
	// Request.Messages for the conversation as of this turn. Treat it as
	// read-only: the loop keeps its own copy, so writes here reach nothing.
	// The copy is shallow, so values it points at are still shared.
	Options *GenerateActionRequest
	// Request is the model request for this turn, with the messages
	// accumulated so far. Replace it, or edit it in place, to change what the
	// model receives. Each turn gets its own value, so an edit stays with this
	// turn unless it lands on a message shared with the next.
	Request *ModelRequest
	// Iteration is the current tool-loop iteration (0-indexed).
	Iteration int
	// MessageIndex is the index of the next message in the streamed response sequence.
	// Middleware that streams extra messages (e.g. injected user content) should emit
	// chunks at this index and advance it so downstream middleware and the model
	// receive the shifted value.
	MessageIndex int
	// Callback is the streaming callback supplied to [Genkit.Generate], or nil if not streaming.
	// Middleware may invoke it to emit chunks, setting [ModelResponseChunk.Role] and
	// [ModelResponseChunk.Index] explicitly.
	Callback ModelStreamCallback
}

// ModelParams holds params for the WrapModel hook.
type ModelParams struct {
	// Model is the model that will serve this call (a [*Model] or
	// [*BackgroundModel]). A hook may replace it with another [*Model],
	// [*BackgroundModel], or [ModelRef] to reroute the call through the rest
	// of the WrapModel chain. Replacing Model with a [ModelRef] routes by name
	// only; update Request.Config explicitly to apply the ref's config.
	Model ModelArg
	// Request is the model request about to be sent.
	Request *ModelRequest
	// Callback is the streaming callback, or nil if not streaming.
	Callback ModelStreamCallback
}

// ToolParams holds params for the WrapTool hook.
type ToolParams struct {
	// Request is the tool request about to be executed.
	Request *ToolRequest
	// Tool is the resolved tool being called.
	Tool AnyTool
}

// GenerateNext is the next function in the WrapGenerate hook chain.
type GenerateNext = func(ctx context.Context, params *GenerateParams) (*ModelResponse, error)

// ModelNext is the next function in the WrapModel hook chain.
type ModelNext = func(ctx context.Context, params *ModelParams) (*ModelResponse, error)

// ToolNext is the next function in the WrapTool hook chain.
type ToolNext = func(ctx context.Context, params *ToolParams) (*ToolResult, error)

// Middleware is the contract every value passed to [WithUse] satisfies. The
// config struct both identifies the middleware (via [Middleware.Name]) and
// produces a per-call [Hooks] bundle (via [Middleware.New]).
//
// Plugin-level state belongs on unexported fields of the config type. A
// plugin's [MiddlewarePlugin.Middlewares] sets those fields on a prototype,
// which every JSON-dispatched call copies before unmarshalling its own
// config over the exported fields. Unexported state therefore carries into
// each call, and state that must be shared across calls (a client, a cache)
// belongs behind a pointer, which survives the copy pointing at the same
// object.
//
// Exported fields are per-call user config, never plugin defaults: a call
// that omits one gets the zero value, so defaults belong in New. Leave them
// zero on the prototype, since a copy would otherwise share their slices and
// maps with it.
type Middleware interface {
	// Name returns the registered middleware's unique identifier. Must be a
	// stable constant, since it is read from a zero value of the config type
	// during descriptor creation.
	Name() string
	// New produces a fresh [Hooks] bundle for one Generate() call. It is
	// invoked per-Generate, so any state the bundle's hooks need to share
	// (counters, caches) may be allocated in this method and closed over by
	// the returned hooks.
	New(ctx context.Context) (*Hooks, error)
}

// middlewareFactoryFunc is the closure stored on [MiddlewareDesc] that
// materializes a [Hooks] bundle from JSON config. It is produced by
// [NewMiddlewareDesc] and copies the prototype per call so unexported
// plugin-level state carries into each JSON-dispatched invocation.
type middlewareFactoryFunc = func(ctx context.Context, configJSON []byte) (*Hooks, error)

func middlewareRegistryKey(name string) string {
	return base.MiddlewareRegistryPrefix + name
}

// NewMiddlewareDesc constructs a [MiddlewareDesc] without registering it. Pass
// the result to [Genkit.RegisterMiddlewares] or return it from
// [MiddlewarePlugin.Middlewares].
//
// The prototype argument supplies the registered name (via its
// [Middleware.Name] method), the config schema, and any plugin-level state on
// unexported fields; see [Middleware] for what belongs where.
//
// # Options
//
//   - [WithDescription]: Set a human-readable description
//   - [WithMetadata]: Attach arbitrary metadata to the descriptor
func NewMiddlewareDesc[M Middleware](prototype M, opts ...MiddlewareOption) *MiddlewareDesc {
	mOpts := &middlewareOptions{}
	for _, opt := range opts {
		if opt != nil {
			opt.applyMiddleware(mOpts)
		}
	}
	name := prototype.Name()
	return &MiddlewareDesc{
		Name:         name,
		Description:  mOpts.Description,
		Metadata:     base.CloneMap(mOpts.Metadata),
		ConfigSchema: schema.Infer(prototype),
		buildFromJSON: func(ctx context.Context, configJSON []byte) (*Hooks, error) {
			cfg := isolate(prototype)
			if len(configJSON) > 0 {
				if err := json.Unmarshal(configJSON, &cfg); err != nil {
					return nil, status.Errorf(status.ErrInvalidArgument, "middleware %q: %w", name, err)
				}
			}
			return cfg.New(ctx)
		},
	}
}

// isolate returns a copy of prototype that a call's config can be
// unmarshalled into without writing through to the registered prototype.
// Assignment already copies a value prototype; a pointer one would share its
// pointee, so the struct behind it is copied into a fresh allocation.
func isolate[M Middleware](prototype M) M {
	v := reflect.ValueOf(prototype)
	if v.Kind() != reflect.Pointer {
		return prototype
	}
	fresh := reflect.New(v.Type().Elem())
	if !v.IsNil() {
		fresh.Elem().Set(v.Elem())
	}
	// A nil prototype has no state to copy, but New still needs a receiver:
	// a call that sends no config unmarshals nothing and would get the nil.
	return fresh.Interface().(M)
}

// MiddlewareFunc adapts a per-call factory closure to the [Middleware]
// interface for ad-hoc inline use, without a registered descriptor or plugin
// wiring. It works anywhere [WithUse] does, including the options of
// [Genkit.DefinePrompt] and an agent's inline prompt.
//
// A closure has no JSON form, so a MiddlewareFunc lives only in the Go
// process that created it. Wherever the request is serialized (prompt
// metadata, trace spans, the Dev UI) it shows as a reference named "inline"
// with no config, and a request replayed from that JSON (for example, a
// prompt run from the Dev UI) fails because nothing can rebuild the closure.
// The name "inline" is reserved for this reason: a middleware registered
// under it is never resolved from JSON. For middleware that must run from
// JSON, define a named struct that implements [Middleware] and register it
// with [Genkit.RegisterMiddlewares] and [NewMiddlewareDesc] (or return [NewMiddlewareDesc] from
// [MiddlewarePlugin.Middlewares]).
//
// Example:
//
//	genkit.WithUse(genkit.MiddlewareFunc(func(ctx context.Context) (*genkit.Hooks, error) {
//	    return &genkit.Hooks{WrapModel: ...}, nil
//	}))
type MiddlewareFunc func(ctx context.Context) (*Hooks, error)

// inlineMiddlewareName is the name every [MiddlewareFunc] reports.
const inlineMiddlewareName = "inline"

// Name returns the placeholder name ("inline") shared by all [MiddlewareFunc]
// values. Uniqueness is unnecessary because inline middleware runs via the
// local fast path rather than a registry lookup.
func (MiddlewareFunc) Name() string { return inlineMiddlewareName }

// New implements [Middleware] by calling f.
func (f MiddlewareFunc) New(ctx context.Context) (*Hooks, error) { return f(ctx) }

// MarshalJSON encodes f as null: a closure has no config to serialize. It lets
// a request carrying f in [MiddlewareRef.Config] still encode for trace spans
// and validation while the Go value stays on the ref for in-process execution.
func (MiddlewareFunc) MarshalJSON() ([]byte, error) { return []byte("null"), nil }

// middlewareRefArg is a lazy [Middleware] that carries only a registered
// name and an opaque config payload. It exists so data-driven sources (most
// notably dotprompt `use:` entries) can populate the same `[]Middleware`
// channel that [WithUse] uses, while [configsToRefs] strips the adapter out
// and routes resolution through the registry rather than the local fast
// path. The type is unexported on purpose: users who want this shape should
// build a [GenerateActionRequest] with [MiddlewareRef]s directly.
type middlewareRefArg struct {
	name   string
	config any
}

func (r middlewareRefArg) Name() string { return r.name }

// New is unreachable in normal use because [configsToRefs] swaps the adapter
// for a name-only [MiddlewareRef] before [resolveRefs] sees it; the error
// here surfaces a routing bug instead of returning nil hooks.
func (middlewareRefArg) New(context.Context) (*Hooks, error) {
	return nil, status.Errorf(status.ErrInternal, "ai: middlewareRefArg must be resolved via the registry")
}

// cloneMiddlewareDesc returns a copy of d with isolated Metadata and
// ConfigSchema maps.
func cloneMiddlewareDesc(d *MiddlewareDesc) *MiddlewareDesc {
	if d == nil {
		return nil
	}
	cp := *d
	cp.Metadata = base.CloneMap(d.Metadata)
	cp.ConfigSchema = base.CloneMap(d.ConfigSchema)
	return &cp
}

// lookupMiddleware returns the registered middleware descriptor without cloning,
// for internal read-only dispatch. Accepts a plain name or full
// "/middleware/<name>" key.
func (g *Genkit) lookupMiddleware(name string) *MiddlewareDesc {
	bare, ok := base.NormalizeLookupName(name, "middleware")
	if !ok {
		return nil
	}
	v := g.reg.lookupValue(middlewareRegistryKey(bare))
	if v == nil {
		return nil
	}
	d, _ := v.(*MiddlewareDesc)
	return d
}

// LookupMiddleware returns a copy of the registered middleware descriptor with
// the given name (or full "/middleware/<name>" key), or nil if no such
// descriptor exists in the registry or any ancestor. Primarily useful for
// inspection and for the reflection API; callers dispatching middleware should
// do so through [WithUse].
func (g *Genkit) LookupMiddleware(name string) *MiddlewareDesc {
	return cloneMiddlewareDesc(g.lookupMiddleware(name))
}

// MiddlewarePlugin is implemented by plugins that provide middleware. The
// returned descriptors are registered in the registry during [Init],
// with any plugin-level state captured by the descriptor's build closure via
// the prototype passed to [NewMiddlewareDesc].
type MiddlewarePlugin interface {
	Middlewares(ctx context.Context) ([]*MiddlewareDesc, error)
}

// cloneMiddlewareArgs copies mws and deep-clones the raw config of any lazy
// [middlewareRefArg] entries so caller mutations cannot leak into stored options.
func cloneMiddlewareArgs(mws []Middleware) []Middleware {
	if len(mws) == 0 {
		return nil
	}
	out := make([]Middleware, len(mws))
	for i, c := range mws {
		if lazy, ok := c.(middlewareRefArg); ok {
			lazy.config = base.CloneValue(lazy.config)
			out[i] = lazy
			continue
		}
		out[i] = c
	}
	return out
}

// configsToRefs converts a user-supplied slice of [Middleware] values into
// the [MiddlewareRef] entries carried on [GenerateActionRequest.Use]. For
// regular middleware the Go value is stored on each ref so [resolveRefs] can
// build the hooks bundle directly without a registry round trip. For
// [middlewareRefArg] only the name and raw config travel; this routes
// [resolveRefs] through the registry-lookup path so dotprompt-supplied
// middleware resolves like any other JSON-dispatched call.
func configsToRefs(configs []Middleware) ([]*MiddlewareRef, error) {
	if len(configs) == 0 {
		return nil, nil
	}
	refs := make([]*MiddlewareRef, 0, len(configs))
	for _, c := range configs {
		if base.IsNil(c) {
			continue
		}
		if lazy, ok := c.(middlewareRefArg); ok {
			refs = append(refs, &MiddlewareRef{Name: lazy.name, Config: base.CloneValue(lazy.config)})
			continue
		}
		refs = append(refs, &MiddlewareRef{Name: c.Name(), Config: c})
	}
	if len(refs) == 0 {
		return nil, nil
	}
	return refs, nil
}

// namedHooks pairs a middleware's registered name with the per-call [Hooks]
// bundle it produced. Middleware gets no spans of its own (its hooks wrap
// spans other actions create), so the name travels with the hooks to let the
// chain builders attribute log records to the middleware that ran.
type namedHooks struct {
	name  string
	hooks *Hooks
}

// wrapBuildError prefixes a middleware build failure with the middleware's
// name. An error the middleware's New already classified keeps its status
// (status.Of reports the outermost classified error, so reclassifying here
// would rebrand e.g. an UNAVAILABLE from a network-backed New, a disk error
// from a file-reading New, or a cancelled context as a caller mistake). Only
// unclassified errors default to INVALID_ARGUMENT, since a bare error from a
// New is overwhelmingly config validation.
//
// The classified case re-states the message on a status error of its own rather
// than wrapping with fmt.Errorf. Serialization resolves to the outermost
// *status.Error, so a plain wrap would hand the client the inner message alone,
// with nothing naming the middleware that failed. Building the envelope here
// also keeps it non-public, so a New that returns a PublicErrorf does not have
// its text forwarded to clients by a path that never chose to publish it. The
// cause stays reachable, so errors.Is still matches the middleware's sentinel.
func wrapBuildError(name string, err error) error {
	s, ok := status.Classified(err)
	if !ok {
		// Unclassified build failures are overwhelmingly config validation.
		s = status.InvalidArgument
	}
	// status.Base is the sanctioned constructor for a status known only at
	// runtime. Building the error by hand would leave it without a stack and
	// without a sentinel to match on, and would drop any Details the cause
	// carries, since Convert resolves to the outermost classified error.
	return status.Errorf(status.Base(s), "ai: failed to build middleware %q: %w", name, err)
}

// closeMiddlewares invokes each bundle's Close hook in reverse order of New.
// Each hook runs in its own defer so a panic in one does not skip earlier
// cleanups. Returned errors are logged and discarded.
func closeMiddlewares(ctx context.Context, mws []namedHooks) {
	for _, mw := range mws {
		if mw.hooks == nil || mw.hooks.Close == nil {
			continue
		}
		name := mw.name
		closeFn := mw.hooks.Close
		defer func() {
			if err := closeFn(); err != nil {
				logger.Warn(ctx, "middleware close failed", "middleware", name, "error", err)
			}
		}()
	}
}

// resolveRefs resolves [MiddlewareRef] entries to named [Hooks] bundles. If
// ref.Config is a [Middleware] value, its New method is invoked directly
// (local fast path). Otherwise the descriptor is looked up in the registry
// and its build closure is invoked with the marshaled config (JSON dispatch,
// used for cross-runtime / Dev UI calls).
//
// If any ref fails to build or panics, every bundle already built is closed
// before resolveRefs returns.
func resolveRefs(ctx context.Context, g *Genkit, refs []*MiddlewareRef) ([]namedHooks, error) {
	if len(refs) == 0 {
		return nil, nil
	}
	bundles := make([]namedHooks, 0, len(refs))
	committed := false
	defer func() {
		if !committed {
			closeMiddlewares(ctx, bundles)
		}
	}()
	for _, ref := range refs {
		if mw, ok := ref.Config.(Middleware); ok {
			h, err := mw.New(ctx)
			if err != nil {
				return nil, wrapBuildError(ref.Name, err)
			}
			if h == nil {
				return nil, status.Errorf(status.ErrInternal, "genkit: middleware %q returned nil hooks", ref.Name)
			}
			bundles = append(bundles, namedHooks{name: ref.Name, hooks: h})
			continue
		}
		if bare, ok := base.NormalizeLookupName(ref.Name, "middleware"); ok && bare == inlineMiddlewareName {
			// Inline middleware (Hooks or MiddlewareFunc) that went through JSON
			// (e.g. a prompt run from the Dev UI) arrives here as a name with no
			// closure behind it. The name is checked before the registry so a
			// middleware registered as "inline" cannot stand in for the lost hooks.
			return nil, status.Errorf(status.ErrFailedPrecondition, "genkit: inline middleware (Hooks or MiddlewareFunc) cannot run from a serialized request, and the name %q is reserved for it; define a named struct that implements Middleware and register it with RegisterMiddlewares and NewMiddlewareDesc", inlineMiddlewareName)
		}
		d := g.lookupMiddleware(ref.Name)
		if d == nil {
			return nil, status.Errorf(status.ErrNotFound, "ai: middleware %q not registered (is the providing plugin installed?)", ref.Name)
		}
		var configJSON []byte
		if ref.Config != nil {
			b, err := json.Marshal(ref.Config)
			if err != nil {
				return nil, status.Errorf(status.ErrInternal, "ai: failed to marshal config for middleware %q: %w", ref.Name, err)
			}
			configJSON = b
		}
		h, err := d.buildFromJSON(ctx, configJSON)
		if err != nil {
			return nil, wrapBuildError(ref.Name, err)
		}
		if h == nil {
			return nil, status.Errorf(status.ErrInternal, "ai: middleware %q factory returned nil", ref.Name)
		}
		bundles = append(bundles, namedHooks{name: ref.Name, hooks: h})
	}
	committed = true
	return bundles, nil
}
