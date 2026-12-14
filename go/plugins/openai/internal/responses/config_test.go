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

package responses

import (
	"encoding/json"
	"errors"
	"strings"
	"testing"

	oa "github.com/openai/openai-go"

	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/status"
	"github.com/openai/openai-go/responses"
)

func TestManagedConfigIsRejected(t *testing.T) {
	configs := map[string]responses.ResponseNewParams{
		"tools":       {Tools: []responses.ToolUnionParam{{OfFunction: &responses.FunctionToolParam{Name: "x"}}}},
		"tool_choice": {ToolChoice: responses.ResponseNewParamsToolChoiceUnion{OfToolChoiceMode: oa.Opt(responses.ToolChoiceOptionsRequired)}},
		"input":       {Input: responses.ResponseNewParamsInputUnion{OfString: oa.String("hi")}},
	}
	for name, c := range configs {
		t.Run(name, func(t *testing.T) {
			_, err := toOpenAIRequest(&genkit.ModelRequest{Config: c})
			if !errors.Is(err, status.ErrInvalidArgument) {
				t.Fatalf("err = %v, want INVALID_ARGUMENT", err)
			}
		})
	}
}

func TestConfigSchemaHidesManagedAndArtifactFields(t *testing.T) {
	s := ConfigSchema(responses.ResponseNewParams{})
	props := s["properties"].(map[string]any)
	if _, ok := props["any"]; ok {
		t.Error(`schema advertises the SDK's "any" artifact`)
	}
	for _, f := range []string{"input", "tools", "tool_choice", "text"} {
		if props[f] != true {
			t.Errorf("%s = %v, want the permissive true schema", f, props[f])
		}
	}
}

func TestBackgroundConfigIsRejected(t *testing.T) {
	_, err := toOpenAIRequest(&genkit.ModelRequest{Config: responses.ResponseNewParams{Background: oa.Bool(true)}})
	if !errors.Is(err, status.ErrInvalidArgument) {
		t.Fatalf("err = %v, want INVALID_ARGUMENT", err)
	}
}

func TestPromptVariablesAcceptStrings(t *testing.T) {
	s := ConfigSchema(responses.ResponseNewParams{})
	b, _ := json.Marshal(s["properties"].(map[string]any)["prompt"])
	if !strings.Contains(string(b), `"anyOf":[{"type":"string"},{"type":"object"}]`) {
		t.Fatalf("prompt schema = %s", b)
	}
}
