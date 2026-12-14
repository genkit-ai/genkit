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
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/status"
)

// fakeAPI serves /models and records the last /responses body.
func fakeAPI(t *testing.T, last *map[string]any) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/models":
			io.WriteString(w, `{"object":"list","data":[{"id":"gpt-test","object":"model"},{"id":"davinci-002","object":"model"},{"id":"text-embedding-3-small","object":"model"},{"id":"gpt-4o-audio-preview","object":"model"},{"id":"gpt-3.5-turbo-instruct","object":"model"},{"id":"o3-deep-research","object":"model"}]}`)
		case "/responses":
			b, _ := io.ReadAll(r.Body)
			*last = map[string]any{}
			json.Unmarshal(b, last)
			io.WriteString(w, `{"id":"resp_1","status":"completed","output":[{"type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":"hello"}]}]}`)
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(srv.Close)
	return srv
}

func TestPluginListsAndGenerates(t *testing.T) {
	var last map[string]any
	srv := fakeAPI(t, &last)
	p := &OpenAI{APIKey: "k", BaseURL: srv.URL}
	ctx := context.Background()
	g, err := genkit.Init(ctx, genkit.WithPlugins(p))
	if err != nil {
		t.Fatal(err)
	}

	descs, err := p.ListActions(ctx)
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, d := range descs {
		names = append(names, d.Name)
	}
	if strings.Join(names, ",") != "openai/gpt-test,openai/o3-deep-research" {
		t.Fatalf("listed %v", names)
	}

	// A config from the Dev UI arrives as a map with SDK Opt fields.
	resp, err := g.Generate(ctx,
		genkit.WithModelName("openai/gpt-test"),
		genkit.WithPrompt("hi"),
		genkit.WithConfig(map[string]any{"temperature": 0.5, "max_output_tokens": 10}),
	)
	if err != nil {
		t.Fatal(err)
	}
	if resp.Text() != "hello" {
		t.Errorf("text = %q", resp.Text())
	}
	if last["model"] != "gpt-test" || last["temperature"] != 0.5 || last["max_output_tokens"] != float64(10) {
		t.Errorf("request body = %v", last)
	}

	// Prompt variables are strings or input objects.
	if _, err := g.Generate(ctx,
		genkit.WithModelName("openai/gpt-test"),
		genkit.WithPrompt("hi"),
		genkit.WithConfig(map[string]any{"prompt": map[string]any{"id": "pmpt_1", "variables": map[string]any{"x": "y"}}}),
	); err != nil {
		t.Errorf("prompt variables config: %v", err)
	}

	// A field a Genkit option owns is refused, naming the option.
	_, err = g.Generate(ctx,
		genkit.WithModelName("openai/gpt-test"),
		genkit.WithPrompt("hi"),
		genkit.WithConfig(map[string]any{"tool_choice": "auto"}),
	)
	if !errors.Is(err, status.ErrInvalidArgument) {
		t.Errorf("tool_choice config err = %v, want INVALID_ARGUMENT", err)
	}
}

func TestNewModelBeforeInitPanics(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Fatal("NewModel before Init did not panic")
		}
	}()
	(&OpenAI{}).NewModel("gpt-test", genkit.ModelOptions{})
}

func TestInitWithoutAPIKeyFails(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "")
	if _, err := genkit.Init(context.Background(), genkit.WithPlugins(&OpenAI{})); err == nil {
		t.Fatal("Init without an API key succeeded")
	}
}
