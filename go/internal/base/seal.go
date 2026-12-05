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

// RegistrySealed is embedded in core.Registry so that only this module can
// implement it: its method is unexported here, and code outside the module
// cannot import this package to embed [RegistrySeal]. Genkit can then add a
// method to the registry in a minor release.
type RegistrySealed interface {
	sealedRegistry()
}

// RegistrySeal implements [RegistrySealed]. The registry implementation
// embeds it.
type RegistrySeal struct{}

func (RegistrySeal) sealedRegistry() {}

// Registerable is implemented by Genkit primitives that bind to a registry and
// register one or more keys (for example, a background action's start, check,
// and cancel keys, or a tool's tool.v2 and tool keys).
//
// Its method is unexported here so registration never appears in public godoc
// or public interfaces. First-party primitive structs satisfy it by embedding
// an unexported type alias of [RegisterBinder].
//
// A type that embeds a primitive satisfies it too, through the promoted
// method. The method therefore receives the value being registered, so the
// hook can refuse a value other than the primitive it was built for.
type Registerable interface {
	register(r, self any) bool
}

// RegisterBinder implements [Registerable] by delegating to fn. Embed it via an
// unexported alias (`type regBinder = base.RegisterBinder`) on concrete
// primitive structs so registration stays an internal framework concern.
type RegisterBinder struct {
	owner any
	fn    func(r any)
}

// NewRegisterBinder returns a [RegisterBinder] for owner, the pointer to the
// primitive that embeds it, that invokes fn when owner is registered.
func NewRegisterBinder(owner any, fn func(r any)) RegisterBinder {
	return RegisterBinder{owner: owner, fn: fn}
}

func (b RegisterBinder) register(r, self any) bool {
	if b.fn == nil {
		panic("base.Register: cannot register zero-value primitive")
	}
	// owner is always a pointer, so the comparison cannot panic: values of
	// different dynamic types compare unequal.
	if self != b.owner {
		return false
	}
	b.fn(r)
	return true
}

// Register invokes x's internal registration hook with r. It reports false,
// and registers nothing, when the hook belongs to a primitive that x embeds
// rather than to x itself.
func Register(r any, x Registerable) bool {
	return x.register(r, x)
}
