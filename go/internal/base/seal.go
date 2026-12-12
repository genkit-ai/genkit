// Copyright 2026 Google LLC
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

package base

// SchemaLookup resolves a named JSON schema from a registry hierarchy.
type SchemaLookup interface {
	LookupSchema(name string) map[string]any
}

// ActionRegistrar is the internal registration surface that genkit's registry
// provides to actions when binding them to a Genkit instance.
type ActionRegistrar interface {
	SchemaLookup
	IsChild() bool
	RegisterAction(key string, a any)
}

// Registerable is implemented by Genkit primitives that bind to a Genkit
// instance and register one or more keys (for example, a background action's
// start, check, and cancel keys, a tool's tool.v2 and tool keys, or an agent's
// companion actions).
//
// Its method is unexported here so registration never appears in public godoc
// or public interfaces. First-party primitive structs satisfy it by embedding
// an unexported type alias of [RegisterBinder].
//
// A type that embeds a primitive satisfies it too, through the promoted
// method. The method therefore receives the value being registered, so the
// hook can refuse a value other than the primitive it was built for.
type Registerable interface {
	register(g any, r ActionRegistrar, self any) bool
}

// RegisterBinder implements [Registerable] by delegating to fn. Embed it via an
// unexported alias (`type regBinder = base.RegisterBinder`) on concrete
// primitive structs so registration stays an internal framework concern.
type RegisterBinder struct {
	owner    any
	fn       func(g any)
	actionFn func(r ActionRegistrar)
}

// NewRegisterBinder returns a [RegisterBinder] for owner, the pointer to the
// primitive that embeds it, that invokes fn with the *genkit.Genkit instance
// when owner is registered.
func NewRegisterBinder(owner any, fn func(g any)) RegisterBinder {
	return RegisterBinder{owner: owner, fn: fn}
}

// NewActionRegisterBinder returns a [RegisterBinder] for owner that invokes fn
// with the [ActionRegistrar] when owner is registered. Used by low-level
// action types in packages below genkit.
func NewActionRegisterBinder(owner any, fn func(r ActionRegistrar)) RegisterBinder {
	return RegisterBinder{owner: owner, actionFn: fn}
}

func (b RegisterBinder) register(g any, r ActionRegistrar, self any) bool {
	if b.fn == nil && b.actionFn == nil {
		panic("base.Register: cannot register zero-value primitive")
	}
	// owner is always a pointer, so the comparison cannot panic: values of
	// different dynamic types compare unequal.
	if self != b.owner {
		return false
	}
	if b.actionFn != nil {
		b.actionFn(r)
	} else {
		b.fn(g)
	}
	return true
}

// Register invokes x's internal registration hook with g and r. It reports
// false, and registers nothing, when the hook belongs to a primitive that x
// embeds rather than to x itself.
func Register(g any, r ActionRegistrar, x Registerable) bool {
	return x.register(g, r, x)
}
