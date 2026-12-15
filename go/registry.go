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
	"fmt"
	"log/slog"
	"maps"
	"slices"
	"sync"

	"genkit.dev/genkit/v2/action"
	"genkit.dev/genkit/v2/internal/base"
	"genkit.dev/genkit/v2/status"
	"github.com/google/dotprompt/go/dotprompt"
	"github.com/invopop/jsonschema"
)

// regBinder is an unexported alias of [base.RegisterBinder] embedded in
// concrete primitive types so internal registration never leaks into godoc.
type regBinder = base.RegisterBinder

// registry holds all registered actions, plugins, schemas, and values for a
// [Genkit] instance.
type registry struct {
	mu        sync.RWMutex
	resolveMu sync.RWMutex
	parent    *registry
	actions   map[string]action.Any
	plugins   map[string]Plugin
	schemas   map[string]map[string]any
	values    map[string]any // Values can truly be anything.
	dotprompt *dotprompt.Dotprompt
	partials  map[string]string // Child-local dotprompt partials (nil on root).
	helpers   map[string]any    // Child-local dotprompt helpers (nil on root).
}

// registrarAdapter adapts *registry to [base.ActionRegistrar] without
// exporting methods on registry.
type registrarAdapter struct {
	r *registry
}

func (a registrarAdapter) IsChild() bool                           { return a.r.isChild() }
func (a registrarAdapter) LookupSchema(name string) map[string]any { return a.r.lookupSchema(name) }
func (a registrarAdapter) RegisterAction(key string, act any) {
	a.r.registerAction(key, act.(action.Any))
}

// newRegistry creates a new root registry.
func newRegistry() *registry {
	r := &registry{
		actions: map[string]action.Any{},
		plugins: map[string]Plugin{},
		values:  map[string]any{},
		schemas: make(map[string]map[string]any),
	}
	r.dotprompt = dotprompt.NewDotprompt(&dotprompt.DotpromptOptions{
		Helpers:  make(map[string]any),
		Partials: make(map[string]string),
		SchemaResolver: func(name string) (*jsonschema.Schema, error) {
			s := r.lookupSchema(name)
			if s == nil {
				// Schema not found - return a reference schema with just the name.
				// The caller (LoadPrompt) will detect this and store the name
				// for lazy resolution at execution time.
				return &jsonschema.Schema{
					Ref: name,
				}, nil
			}
			var s2 jsonschema.Schema
			schemaBytes, err := json.Marshal(s)
			if err != nil {
				return nil, fmt.Errorf("failed to marshal schema map for %q: %w", name, err)
			}
			if err := json.Unmarshal(schemaBytes, &s2); err != nil {
				slog.Error("failed to unmarshal schema from registry", "name", name, "error", err)
				return nil, fmt.Errorf("failed to unmarshal schema(%q) from registry", name)
			}
			return &s2, nil
		},
	})
	return r
}

// registerAction registers act with g. First-party actions carrying an
// internal [base.RegisterBinder] run their full registration hook (binding
// schema lookup, stripping dynamic markers, and registering companion keys);
// any other [action.Any] is registered directly under its descriptor key.
//
// It panics if act is a type of its own that embeds a first-party
// primitive. The registry must hold the primitive itself, because typed
// lookups and companion keys depend on it, and holding the primitive would
// silently drop the embedding type's own methods.
func registerAction(g *Genkit, act action.Any) {
	if rb, ok := act.(base.Registerable); ok {
		if !base.Register(g, registrarAdapter{r: g.reg}, rb) {
			panic(fmt.Sprintf("cannot register %T: it embeds a Genkit primitive; register the primitive itself, or implement action.Any without embedding one", act))
		}
		return
	}
	g.reg.registerAction(act.Desc().Key, act)
}

// newChild creates a new child registry that inherits from this registry.
// Child registries are cheap to create and will fall back to the parent
// for lookups if a value is not found in the child.
func (r *registry) newChild() *registry {
	return &registry{
		parent:  r,
		actions: map[string]action.Any{},
		plugins: map[string]Plugin{},
		values:  map[string]any{},
		schemas: make(map[string]map[string]any),
	}
}

// isChild returns true if the registry is a child of another registry.
func (r *registry) isChild() bool {
	return r.parent != nil
}

// registerPlugin records the plugin in the registry.
// It panics if a plugin with the same name is already registered.
func (r *registry) registerPlugin(name string, p Plugin) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if _, ok := r.plugins[name]; ok {
		panic(fmt.Sprintf("plugin %q is already registered", name))
	}
	r.plugins[name] = p
	slog.Debug("registered plugin", "plugin", name)
}

// registerAction records the action in the registry.
// It panics if an action with the same type, provider and name is already
// registered.
func (r *registry) registerAction(key string, act action.Any) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if _, ok := r.actions[key]; ok {
		panic(fmt.Sprintf("action %q is already registered", key))
	}
	r.actions[key] = act
	slog.Debug("registered action", "key", key)
}

// registerSchema records a copy of a JSON schema (as a map[string]any) in the
// registry. It panics if a schema with the same name is already registered.
func (r *registry) registerSchema(name string, schema map[string]any) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if _, ok := r.schemas[name]; ok {
		panic(fmt.Sprintf("schema %q is already registered", name))
	}
	r.schemas[name] = base.CloneMap(schema)
	slog.Debug("registered schema", "schema", name)
}

// lookupSchema returns a JSON schema (as a map[string]any) for the given name.
// It first checks the current registry, then falls back to the parent if not found.
// Returns nil if the schema is not found in the registry hierarchy.
func (r *registry) lookupSchema(name string) map[string]any {
	r.mu.RLock()
	defer r.mu.RUnlock()

	if schema, ok := r.schemas[name]; ok {
		return schema
	}

	if r.parent != nil {
		return r.parent.lookupSchema(name)
	}

	return nil
}

// lookupPlugin returns the plugin for the given name.
// It first checks the current registry, then falls back to the parent if not found.
// Returns nil if the plugin is not found in the registry hierarchy.
func (r *registry) lookupPlugin(name string) Plugin {
	r.mu.RLock()
	defer r.mu.RUnlock()

	if plugin, ok := r.plugins[name]; ok {
		return plugin
	}

	if r.parent != nil {
		return r.parent.lookupPlugin(name)
	}

	return nil
}

// registerValue records an arbitrary value in the registry.
// It panics if a value with the same name is already registered.
func (r *registry) registerValue(name string, value any) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if _, ok := r.values[name]; ok {
		panic(fmt.Sprintf("value %q is already registered", name))
	}
	r.values[name] = value
	slog.Debug("registered value", "name", name)
}

// registerValueIfAbsent records value under name only if name is not already
// present in this registry (it does not consult parents). It returns true if
// the value was stored, false if an entry already existed.
func (r *registry) registerValueIfAbsent(name string, value any) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	if _, ok := r.values[name]; ok {
		return false
	}
	r.values[name] = value
	slog.Debug("registerValueIfAbsent", "name", name)
	return true
}

// lookupValue returns the value for the given name.
// It first checks the current registry, then falls back to the parent if not found.
// Returns nil if the value is not found in the registry hierarchy.
func (r *registry) lookupValue(name string) any {
	r.mu.RLock()
	defer r.mu.RUnlock()

	if value, ok := r.values[name]; ok {
		return value
	}

	if r.parent != nil {
		return r.parent.lookupValue(name)
	}

	return nil
}

// lookupAction returns the action for the given key.
// It first checks the current registry, then falls back to the parent if not found.
func (r *registry) lookupAction(key string) action.Any {
	r.mu.RLock()
	defer r.mu.RUnlock()

	if act, ok := r.actions[key]; ok {
		return act
	}

	if r.parent != nil {
		return r.parent.lookupAction(key)
	}

	return nil
}

// ownerForDynamicPlugin finds the Genkit instance in g's hierarchy whose
// registry owns the named DynamicPlugin.
func (g *Genkit) ownerForDynamicPlugin(provider string) (*Genkit, DynamicPlugin) {
	for cur := g; cur != nil; cur = cur.parent {
		cur.reg.mu.RLock()
		p, ok := cur.reg.plugins[provider]
		cur.reg.mu.RUnlock()
		if ok {
			dp, _ := p.(DynamicPlugin)
			return cur, dp
		}
	}
	return nil, nil
}

// resolveAction looks up an action by key. If the action is not found, it attempts dynamic resolution.
// Returns the action if found, or nil if not found.
// This method is safe to call concurrently and serializes resolution on the
// registry that owns the matching DynamicPlugin so child registries share the
// resolved cache instead of racing or re-resolving per request.
func (g *Genkit) resolveAction(key string) action.Any {
	if act := g.reg.lookupAction(key); act != nil {
		return act
	}

	typ, provider, name := action.ParseKey(key)
	if typ == "" || name == "" {
		slog.Debug("cannot resolve action with malformed key", "key", key)
		return nil
	}
	if provider == "" {
		return nil
	}

	owner, dp := g.ownerForDynamicPlugin(provider)
	if dp == nil {
		return nil
	}

	owner.reg.resolveMu.Lock()
	defer owner.reg.resolveMu.Unlock()

	if act := owner.reg.lookupAction(key); act != nil {
		return act
	}

	if resolvedAction := dp.ResolveAction(typ, name); resolvedAction != nil {
		registerAction(owner, resolvedAction)
	}

	return owner.reg.lookupAction(key)
}

// resolveActionFor returns the typed action for the given type and name in g,
// or nil if there is none. It panics if the action is of the wrong type.
func resolveActionFor[In, Out, Stream any](g *Genkit, atype action.Type, name string) *action.Action[In, Out, Stream] {
	bare, ok := base.NormalizeLookupName(name, string(atype))
	if !ok {
		return nil
	}
	provider, id := action.ParseName(bare)
	key := action.NewKey(atype, provider, id)
	a := g.resolveAction(key)
	if a == nil {
		return nil
	}
	return a.(*action.Action[In, Out, Stream])
}

// lookupBackgroundAction looks up a background action by key (which includes
// the action type, provider, and name).
func lookupBackgroundAction[In, Out any](g *Genkit, key string) *action.Background[In, Out] {
	a := g.resolveAction(key)
	if a == nil {
		return nil
	}
	b, ok := a.(*action.Background[In, Out])
	if !ok {
		return nil
	}
	return b
}

// opChecker matches any *action.Background[In, Out] for a fixed Out regardless of In.
type opChecker[Out any] interface {
	Check(ctx context.Context, op *action.Operation[Out]) (*action.Operation[Out], error)
}

// opCanceller matches any *action.Background[In, Out] for a fixed Out regardless of In.
type opCanceller[Out any] interface {
	Cancel(ctx context.Context, op *action.Operation[Out]) (*action.Operation[Out], error)
}

// CheckOperation checks the status of a background operation by looking up the
// action and calling its Check method.
func (g *Genkit) CheckOperation[Out any](ctx context.Context, op *action.Operation[Out]) (*action.Operation[Out], error) {
	if op == nil {
		return nil, status.Errorf(status.ErrInvalidArgument, "CheckOperation: operation is nil")
	}

	if op.Action == "" {
		return nil, status.Errorf(status.ErrInvalidArgument, "CheckOperation: operation is missing original request information")
	}

	m, ok := g.resolveAction(op.Action).(opChecker[Out])
	if !ok {
		return nil, status.Errorf(status.ErrInvalidArgument, "CheckOperation: failed to resolve background action %q from original request", op.Action)
	}

	return m.Check(ctx, op)
}

// CancelOperation requests cancellation of a background operation by looking up
// the action and calling its Cancel method. It returns [status.ErrUnimplemented]
// when the background action does not support cancellation.
func (g *Genkit) CancelOperation[Out any](ctx context.Context, op *action.Operation[Out]) (*action.Operation[Out], error) {
	if op == nil {
		return nil, status.Errorf(status.ErrInvalidArgument, "CancelOperation: operation is nil")
	}

	if op.Action == "" {
		return nil, status.Errorf(status.ErrInvalidArgument, "CancelOperation: operation is missing original request information")
	}

	m, ok := g.resolveAction(op.Action).(opCanceller[Out])
	if !ok {
		return nil, status.Errorf(status.ErrInvalidArgument, "CancelOperation: failed to resolve background action %q from original request", op.Action)
	}

	return m.Cancel(ctx, op)
}

// listActionsMap returns all registered actions keyed by their full registry key.
// Child registry actions take precedence over parent actions with the same key.
func (r *registry) listActionsMap() map[string]action.Any {
	r.mu.RLock()
	defer r.mu.RUnlock()

	var all map[string]action.Any
	if r.parent != nil {
		all = r.parent.listActionsMap()
	} else {
		all = make(map[string]action.Any, len(r.actions))
	}
	maps.Copy(all, r.actions)
	return all
}

// listActions returns a list of all registered actions.
// This includes actions from both the current registry and its parent hierarchy.
// Child registry actions take precedence over parent actions with the same key.
func (r *registry) listActions() []action.Any {
	return slices.Collect(maps.Values(r.listActionsMap()))
}

// listPluginsMap returns all registered plugins keyed by name.
// Child registry plugins take precedence over parent plugins with the same name.
func (r *registry) listPluginsMap() map[string]Plugin {
	r.mu.RLock()
	defer r.mu.RUnlock()

	var all map[string]Plugin
	if r.parent != nil {
		all = r.parent.listPluginsMap()
	} else {
		all = make(map[string]Plugin, len(r.plugins))
	}
	maps.Copy(all, r.plugins)
	return all
}

// listPlugins returns a list of all registered plugins.
// This includes plugins from both the current registry and its parent hierarchy.
// Child registry plugins take precedence over parent plugins with the same key.
func (r *registry) listPlugins() []Plugin {
	return slices.Collect(maps.Values(r.listPluginsMap()))
}

// listValues returns a list of values of all registered values.
// This includes values from both the current registry and its parent hierarchy.
// Child registry values take precedence over parent values with the same key.
func (r *registry) listValues() map[string]any {
	r.mu.RLock()
	defer r.mu.RUnlock()

	allValues := make(map[string]any)

	if r.parent != nil {
		parentValues := r.parent.listValues()
		maps.Copy(allValues, parentValues)
	}

	maps.Copy(allValues, r.values)

	return allValues
}

// registerPartial adds the partial to the registry's dotprompt partials.
// On a child registry, the partial stays local to the child and does not
// mutate the parent or root dotprompt instance.
func (r *registry) registerPartial(name string, source string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.parent != nil {
		if r.partials == nil {
			r.partials = make(map[string]string)
		}
		if r.partials[name] != "" {
			panic(fmt.Sprintf("partial %q is already defined", name))
		}
		r.partials[name] = source
		return
	}
	if r.dotprompt == nil {
		r.dotprompt = dotprompt.NewDotprompt(nil)
	}
	if r.dotprompt.Partials == nil {
		r.dotprompt.Partials = make(map[string]string)
	}
	if r.dotprompt.Partials[name] != "" {
		panic(fmt.Sprintf("partial %q is already defined", name))
	}
	r.dotprompt.Partials[name] = source
}

// registerHelper adds a helper function to the registry's dotprompt helpers.
// On a child registry, the helper stays local to the child and does not
// mutate the parent or root dotprompt instance.
func (r *registry) registerHelper(name string, fn any) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.parent != nil {
		if r.helpers == nil {
			r.helpers = make(map[string]any)
		}
		if r.helpers[name] != nil {
			panic(fmt.Sprintf("helper %q is already defined", name))
		}
		r.helpers[name] = fn
		return
	}
	if r.dotprompt == nil {
		r.dotprompt = dotprompt.NewDotprompt(nil)
	}
	if r.dotprompt.Helpers == nil {
		r.dotprompt.Helpers = make(map[string]any)
	}
	if r.dotprompt.Helpers[name] != nil {
		panic(fmt.Sprintf("helper %q is already defined", name))
	}
	r.dotprompt.Helpers[name] = fn
}

// cloneDotprompt returns a clone of the Dotprompt instance with any child-local
// partials and helpers overlaid. Parent cloning runs before locking the child
// so root mutations and child clones synchronize cleanly on the root mutex.
func (r *registry) cloneDotprompt() *dotprompt.Dotprompt {
	if r.parent != nil {
		dp := r.parent.cloneDotprompt()
		r.mu.RLock()
		defer r.mu.RUnlock()
		if len(r.partials) > 0 {
			if dp.Partials == nil {
				dp.Partials = make(map[string]string, len(r.partials))
			}
			maps.Copy(dp.Partials, r.partials)
		}
		if len(r.helpers) > 0 {
			if dp.Helpers == nil {
				dp.Helpers = make(map[string]any, len(r.helpers))
			}
			maps.Copy(dp.Helpers, r.helpers)
		}
		return dp
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.dotprompt.Clone()
}

// resolveSchema returns schema with a "genkit:" $ref replaced by the schema
// registered under that name. A nil schema, or one without such a reference,
// is returned as it is. A reference to a name that is not registered is an
// error.
func resolveSchema(r *registry, schema map[string]any) (map[string]any, error) {
	if r == nil {
		return base.ResolveSchema(nil, schema)
	}
	return base.ResolveSchema(registrarAdapter{r: r}, schema)
}
