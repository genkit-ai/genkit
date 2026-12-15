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

package compat_oai

import (
	"net/url"
	"strings"
	"testing"

	"genkit.dev/genkit/v2"
	"github.com/openai/openai-go/responses"
)

// TestResponsesSystemOnlyRequest pins that a request with only system
// messages sends them as input: the API needs input, and rejects an empty
// list.
func TestResponsesSystemOnlyRequest(t *testing.T) {
	body, _ := requestBody(t, &genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewSystemTextMessage("Say hello in French.")}},
		responses.ResponseNewParams{})
	if _, ok := body["instructions"]; ok {
		t.Errorf("instructions = %v, want none", body["instructions"])
	}
	if got := asJSON(t, body["input"]); got != `[{"content":"Say hello in French.","role":"developer"}]` {
		t.Errorf("input = %s, want the system message as a developer message", got)
	}
}

// TestResponsesSchemaOverridePathsResolve catches an entry of
// responsesSchemaOverrides left stale by a renamed or removed SDK field.
func TestResponsesSchemaOverridePathsResolve(t *testing.T) {
	if stale := responsesSchemaOverrides.Unresolved(responsesConfigSchema()); len(stale) > 0 {
		t.Errorf("responsesSchemaOverrides paths resolve to nothing: %v", stale)
	}
}

// TestResponsesMediaErrors pins that audio and video are refused as the
// Responses API refuses them, even when the plugin's accepted types list
// them for Chat Completions, and that the accepted types reported leave
// them out.
func TestResponsesMediaErrors(t *testing.T) {
	types := []string{"image/*", "audio/*", "application/pdf"}
	if _, err := toResponsesMedia(genkit.NewMediaPart("video/mp4", "data:video/mp4;base64,AAAA"), types); err == nil || !strings.Contains(err.Error(), "does not take audio or video") {
		t.Errorf("video: error = %v", err)
	}
	_, err := toResponsesMedia(genkit.NewMediaPart("application/zip", "data:application/zip;base64,UEsDB"), types)
	if err == nil || strings.Contains(err.Error(), "audio") {
		t.Errorf("zip: error = %v, want the accepted types without audio", err)
	}
}

func TestIsOpenAIHostDefaultPort(t *testing.T) {
	u, _ := url.Parse("https://api.openai.com:443/v1")
	if !isOpenAIHost(u) {
		t.Error("isOpenAIHost(https://api.openai.com:443/v1) = false, want the default port accepted")
	}
}
