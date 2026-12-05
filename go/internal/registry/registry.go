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

package registry

import (
	"encoding/json"
	"fmt"
	"log/slog"
	"maps"
	"strings"
	"sync"

	"github.com/genkit-ai/genkit-go/v2/core"
	"github.com/genkit-ai/genkit-go/v2/internal/base"
	"github.com/google/dotprompt/go/dotprompt"
	"github.com/invopop/jsonschema"
)

// This file implements registries of actions and other values.

// Registry holds all registered actions and associated types,
// and provides methods to register, query, and look up actions.
type Registry struct {
	base.RegistrySeal
	mu        sync.RWMutex
	resolveMu sync.RWMutex
	parent    core.Registry
	actions   map[string]core.AnyAction
	plugins   map[string]core.Plugin
	schemas   map[string]map[string]any
	values    map[string]any // Values can truly be anything.
	dotprompt *dotprompt.Dotprompt
}

// New creates a new root registry.
func New() *Registry {
	r := &Registry{
		actions: map[string]core.AnyAction{},
		plugins: map[string]core.Plugin{},
		values:  map[string]any{},
		schemas: make(map[string]map[string]any),
	}
	r.dotprompt = dotprompt.NewDotprompt(&dotprompt.DotpromptOptions{
		Helpers:  make(map[string]any),
		Partials: make(map[string]string),
		SchemaResolver: func(name string) (*jsonschema.Schema, error) {
			s := r.LookupSchema(name)
			if s == nil {
				// Schema not found - return a reference schema with just the name.
				// The caller (LoadPrompt) will detect this and store the name
				// for lazy resolution at execution time.
				return &jsonschema.Schema{
					Ref: name,
				}, nil
			}
			var schema jsonschema.Schema
			schemaBytes, err := json.Marshal(s)
			if err != nil {
				return nil, fmt.Errorf("failed to marshal schema map for %q: %w", name, err)
			}
			if err := json.Unmarshal(schemaBytes, &schema); err != nil {
				slog.Error("failed to unmarshal schema from registry", "name", name, "error", err)
				return nil, fmt.Errorf("failed to unmarshal schema(%q) from registry", name)
			}
			return &schema, nil
		},
	})
	return r
}

// Register registers action with r. First-party actions carrying an internal
// [base.RegisterBinder] run their full registration hook (binding schema
// lookup, stripping dynamic markers, and registering companion keys); any other
// [core.AnyAction] is registered directly under its descriptor key.
//
// It panics if action is a type of its own that embeds a first-party
// primitive. The registry must hold the primitive itself, because typed
// lookups and companion keys depend on it, and holding the primitive would
// silently drop the embedding type's own methods.
func Register(r core.Registry, action core.AnyAction) {
	if rb, ok := action.(base.Registerable); ok {
		if !base.Register(r, rb) {
			panic(fmt.Sprintf("cannot register %T: it embeds a Genkit primitive; register the primitive itself, or implement core.AnyAction without embedding one", action))
		}
		return
	}
	r.RegisterAction(action.Desc().Key, action)
}

// NewChild creates a new child registry that inherits from this registry.
// Child registries are cheap to create and will fall back to the parent
// for lookups if a value is not found in the child.
func (r *Registry) NewChild() core.Registry {
	child := &Registry{
		parent:    r,
		actions:   map[string]core.AnyAction{},
		plugins:   map[string]core.Plugin{},
		values:    map[string]any{},
		schemas:   make(map[string]map[string]any),
		dotprompt: r.dotprompt,
	}
	return child
}

// IsChild returns true if the registry is a child of another registry.
func (r *Registry) IsChild() bool {
	return r.parent != nil
}

// RegisterPlugin records the plugin in the registry.
// It panics if a plugin with the same name is already registered.
func (r *Registry) RegisterPlugin(name string, p core.Plugin) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if _, ok := r.plugins[name]; ok {
		panic(fmt.Sprintf("plugin %q is already registered", name))
	}
	r.plugins[name] = p
	slog.Debug("registered plugin", "plugin", name)
}

// RegisterAction records the action in the registry.
// It panics if an action with the same type, provider and name is already
// registered.
func (r *Registry) RegisterAction(key string, action core.AnyAction) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if _, ok := r.actions[key]; ok {
		panic(fmt.Sprintf("action %q is already registered", key))
	}
	r.actions[key] = action
	slog.Debug("registered action", "key", key)
}

// RegisterSchema records a JSON schema (as a map[string]any) in the registry.
// It panics if a schema with the same name is already registered.
func (r *Registry) RegisterSchema(name string, schema map[string]any) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if _, ok := r.schemas[name]; ok {
		panic(fmt.Sprintf("schema %q is already registered", name))
	}
	r.schemas[name] = schema
	slog.Debug("registered schema", "schema", name)
}

// LookupSchema returns a JSON schema (as a map[string]any) for the given name.
// It first checks the current registry, then falls back to the parent if not found.
// Returns nil if the schema is not found in the registry hierarchy.
func (r *Registry) LookupSchema(name string) map[string]any {
	r.mu.RLock()
	defer r.mu.RUnlock()

	if schema, ok := r.schemas[name]; ok {
		return schema
	}

	if r.parent != nil {
		return r.parent.LookupSchema(name)
	}

	return nil
}

// LookupPlugin returns the plugin for the given name.
// It first checks the current registry, then falls back to the parent if not found.
// Returns nil if the plugin is not found in the registry hierarchy.
func (r *Registry) LookupPlugin(name string) core.Plugin {
	r.mu.RLock()
	defer r.mu.RUnlock()

	if plugin, ok := r.plugins[name]; ok {
		return plugin
	}

	if r.parent != nil {
		return r.parent.LookupPlugin(name)
	}

	return nil
}

// RegisterValue records an arbitrary value in the registry.
// It panics if a value with the same name is already registered.
func (r *Registry) RegisterValue(name string, value any) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if _, ok := r.values[name]; ok {
		panic(fmt.Sprintf("value %q is already registered", name))
	}
	r.values[name] = value
	slog.Debug("registered value", "name", name)
}

// RegisterValueIfAbsent records value under name only if name is not already
// present in this registry (it does not consult parents). It returns true if
// the value was stored, false if an entry already existed. Unlike
// [Registry.RegisterValue] it never panics on a duplicate, so it is safe for
// concurrent register-if-absent callers racing on the same key.
func (r *Registry) RegisterValueIfAbsent(name string, value any) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	if _, ok := r.values[name]; ok {
		return false
	}
	r.values[name] = value
	slog.Debug("RegisterValueIfAbsent", "name", name)
	return true
}

// LookupValue returns the value for the given name.
// It first checks the current registry, then falls back to the parent if not found.
// Returns nil if the value is not found in the registry hierarchy.
func (r *Registry) LookupValue(name string) any {
	r.mu.RLock()
	defer r.mu.RUnlock()

	if value, ok := r.values[name]; ok {
		return value
	}

	if r.parent != nil {
		return r.parent.LookupValue(name)
	}

	return nil
}

// LookupAction returns the action for the given key.
// It first checks the current registry, then falls back to the parent if not found.
func (r *Registry) LookupAction(key string) core.AnyAction {
	r.mu.RLock()
	defer r.mu.RUnlock()

	if action, ok := r.actions[key]; ok {
		return action
	}

	if r.parent != nil {
		return r.parent.LookupAction(key)
	}

	return nil
}

// ResolveAction looks up an action by key. If the action is not found, it attempts dynamic resolution.
// Returns the action if found, or nil if not found.
// This method is safe to call concurrently and uses a single mutex to serialize all resolution operations.
// The resolved action is registered and then the requested key is looked up
// again, so a plugin may return an action bundle whose registration covers the
// requested key among others (see [core.DynamicPlugin]).
func (r *Registry) ResolveAction(key string) core.AnyAction {
	action := r.LookupAction(key)
	if action != nil {
		return action
	}

	r.resolveMu.Lock()
	defer r.resolveMu.Unlock()

	action = r.LookupAction(key)
	if action != nil {
		return action
	}

	typ, provider, name := core.ParseKey(key)
	if typ == "" || name == "" {
		slog.Debug("cannot resolve action with malformed key", "key", key)
		return nil
	}

	plugins := r.ListPlugins()
	for _, plugin := range plugins {
		if dp, ok := plugin.(core.DynamicPlugin); ok && dp.Name() == provider {
			resolvedAction := dp.ResolveAction(typ, name)
			if resolvedAction != nil {
				Register(r, resolvedAction)
			}
			break
		}
	}

	return r.LookupAction(key)
}

// ResolveActionFor returns the typed action for the given type and name in r,
// or nil if there is none. It panics if the action is of the wrong type.
// Bidi actions are a distinct type; resolve those via [ResolveBidiActionFor].
func ResolveActionFor[In, Out, Stream any](r core.Registry, atype core.ActionType, name string) *core.Action[In, Out, Stream] {
	provider, id := core.ParseName(name)
	key := core.NewKey(atype, provider, id)
	a := r.ResolveAction(key)
	if a == nil {
		return nil
	}
	return a.(*core.Action[In, Out, Stream])
}

// ResolveBidiActionFor returns the bidi action for the given type and name in
// r, or nil if there is none. It panics if the action is of the wrong type.
func ResolveBidiActionFor[In, Out, Stream, Init any](r core.Registry, atype core.ActionType, name string) *core.BidiAction[In, Out, Stream, Init] {
	provider, id := core.ParseName(name)
	key := core.NewKey(atype, provider, id)
	a := r.ResolveAction(key)
	if a == nil {
		return nil
	}
	return a.(*core.BidiAction[In, Out, Stream, Init])
}

// ListActions returns a list of all registered actions.
// This includes actions from both the current registry and its parent hierarchy.
// Child registry actions take precedence over parent actions with the same key.
func (r *Registry) ListActions() []core.AnyAction {
	r.mu.RLock()
	defer r.mu.RUnlock()
	var actions []core.AnyAction

	// recursively check all the registry parents
	if r.parent != nil {
		parentValues := r.parent.ListActions()
		for _, pv := range parentValues {
			found := false
			for _, cv := range r.actions {
				if pv.Name() == cv.Name() {
					found = true
					break
				}
			}
			if !found {
				actions = append(actions, pv)
			}
		}
	}
	for _, v := range r.actions {
		actions = append(actions, v)
	}
	return actions
}

// ListPlugins returns a list of all registered plugins.
// This includes plugins from both the current registry and its parent hierarchy.
// Child registry plugins take precedence over parent plugins with the same key.
func (r *Registry) ListPlugins() []core.Plugin {
	r.mu.RLock()
	defer r.mu.RUnlock()
	var plugins []core.Plugin

	// recursively check all the registry parents
	if r.parent != nil {
		parentValues := r.parent.ListPlugins()
		for _, pv := range parentValues {
			found := false
			for _, cv := range r.plugins {
				if pv.Name() == cv.Name() {
					found = true
					break
				}
			}
			if !found {
				plugins = append(plugins, pv)
			}
		}
	}

	for _, p := range r.plugins {
		plugins = append(plugins, p)
	}
	return plugins
}

// ListValues returns a list of values of all registered values.
// This includes values from both the current registry and its parent hierarchy.
// Child registry values take precedence over parent values with the same key.
func (r *Registry) ListValues() map[string]any {
	r.mu.RLock()
	defer r.mu.RUnlock()

	allValues := make(map[string]any)

	if r.parent != nil {
		parentValues := r.parent.ListValues()
		maps.Copy(allValues, parentValues)
	}

	maps.Copy(allValues, r.values)

	return allValues
}

// RegisterPartial adds the partial to the list of partials to the dotprompt instance.
func (r *Registry) RegisterPartial(name string, source string) {
	r.mu.Lock()
	defer r.mu.Unlock()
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

// RegisterHelper adds a helper function to the dotprompt instance.
func (r *Registry) RegisterHelper(name string, fn any) {
	r.mu.Lock()
	defer r.mu.Unlock()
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

// Dotprompt returns a clone of the Dotprompt instance.
func (r *Registry) Dotprompt() *dotprompt.Dotprompt {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.dotprompt.Clone()
}

// Dotprompt returns a clone of r's Dotprompt instance. It is a function and
// not part of [core.Registry] so that the Dotprompt type stays out of the
// public API.
func Dotprompt(r core.Registry) *dotprompt.Dotprompt {
	reg, ok := r.(*Registry)
	if !ok {
		panic(fmt.Sprintf("registry.Dotprompt: unsupported registry type %T", r))
	}
	return reg.Dotprompt()
}

// ResolveSchema returns schema with a "genkit:" $ref replaced by the schema
// registered under that name. A nil schema, or one without such a reference,
// is returned as it is. A reference to a name that is not registered is an
// error.
func ResolveSchema(r core.Registry, schema map[string]any) (map[string]any, error) {
	if schema == nil {
		return nil, nil
	}
	ref, ok := schema["$ref"].(string)
	if !ok {
		return schema, nil
	}
	name, found := strings.CutPrefix(ref, "genkit:")
	if !found {
		return schema, nil
	}
	resolved := r.LookupSchema(name)
	if resolved == nil {
		return nil, fmt.Errorf("schema %q not found", name)
	}
	return resolved, nil
}
