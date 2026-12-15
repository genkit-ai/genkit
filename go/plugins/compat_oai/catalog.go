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

package compat_oai

import (
	"strings"
)

// lookupOverride returns the caller's entry for id in a plugin's override map,
// accepting the key bare or provider-prefixed since both name the same model
// everywhere else. id may itself carry the prefix.
func lookupOverride[T any](overrides map[string]T, provider, id string) (T, bool) {
	id = strings.TrimPrefix(id, provider+"/")
	if o, ok := overrides[id]; ok {
		return o, true
	}
	o, ok := overrides[provider+"/"+id]
	return o, ok
}

// trimProvider returns id without its leading "provider/" prefix, leaving an
// id that does not carry the prefix unchanged. Only the prefix is removed, so
// an ID with slashes of its own survives intact.
func trimProvider(provider, id string) string {
	return strings.TrimPrefix(id, provider+"/")
}

// ProviderLabel is the label of a model the plugin for provider does not
// curate: "provider - name".
func ProviderLabel(provider, name string) string { return providerLabel(provider, name) }

// providerLabel joins a provider's display name and a model's into the label
// the dev UI lists a model under, e.g. "Anthropic - Claude Opus 5".
func providerLabel(provider, name string) string {
	if provider == "" {
		return name
	}
	return provider + " - " + name
}
