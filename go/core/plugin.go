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

package core

import "context"

// Plugin is the interface implemented by types that extend Genkit's functionality.
// Plugins are typically used to integrate external services like model providers,
// vector databases, or monitoring tools.
// They are registered and initialized via genkit.WithPlugins during genkit.Init.
//
// A plugin that holds resources, such as connections or child processes,
// releases them when Genkit shuts down by also implementing
// Shutdown(context.Context) error, or io.Closer when it needs no deadline.
// genkit.Genkit.Shutdown calls it on each initialized plugin, in the reverse of
// the order they were initialized in, and so does a genkit.Init that fails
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
