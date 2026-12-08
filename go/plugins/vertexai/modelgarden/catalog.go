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

package modelgarden

import (
	genkit "github.com/genkit-ai/genkit-go/v2"
)

var (
	// basicText describes the capabilities of a text-only model.
	basicText = genkit.ModelSupports{
		Multiturn:  true,
		Tools:      true,
		ToolChoice: true,
		SystemRole: true,
	}

	// multimodal describes the capabilities of a multimodal model.
	multimodal = genkit.ModelSupports{
		Multiturn:   true,
		Tools:       true,
		ToolChoice:  true,
		SystemRole:  true,
		Media:       true,
		Constrained: genkit.ConstrainedSupportNoTools,
	}
)

// providerLabel joins a provider's display name and a model's into the label
// the dev UI lists a model under, e.g. "Anthropic - Claude Opus 5".
func providerLabel(provider, name string) string {
	if provider == "" {
		return name
	}
	return provider + " - " + name
}
