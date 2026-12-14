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

package openai

import (
	"context"
	"strings"

	oai "genkit.dev/genkit/plugins/openai/internal/responses"
	"genkit.dev/genkit/v2"
	oa "github.com/openai/openai-go"
)

var defaultOpenAIOpts = genkit.ModelOptions{
	Supports: &genkit.ModelSupports{
		Multiturn:   true,
		Tools:       true,
		ToolChoice:  true,
		SystemRole:  true,
		Media:       true,
		Constrained: genkit.ConstrainedSupportAll,
	},
	Versions: []string{},
	Stage:    genkit.ModelStageStable,
}

// listModels returns model names that can be used for generation.
func listModels(ctx context.Context, client *oa.Client) ([]string, error) {
	iter := client.Models.ListAutoPaging(ctx)
	models := []string{}
	for iter.Next() {
		name := iter.Current().ID
		if isGenerativeModel(name) {
			models = append(models, name)
		}
	}
	if err := iter.Err(); err != nil {
		return nil, oai.WrapAPIError(err)
	}
	return models, nil
}

func isGenerativeModel(name string) bool {
	nonGenerative := []string{
		"embedding",
		"moderation",
		"whisper",
		"tts",
		"dall-e",
		"image",
		"transcribe",
		"realtime",
		"-search", // search-preview models; not "deep-research"
		"audio",
		"sora",
		// Legacy completions models; the Responses API doesn't serve them.
		"babbage",
		"davinci",
		"instruct",
	}
	for _, part := range nonGenerative {
		if strings.Contains(name, part) {
			return false
		}
	}
	return true
}
