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

package systemonex

import (
	"encoding/json"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/genkit-ai/genkit-go/plugins/internal/plugintest"

	systemone "github.com/genkit-ai/genkit-go/plugins/systemone/internal"
	"github.com/genkit-ai/genkit-go/plugins/systemone/internal/systemonetest"
	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/action"
)

// newGenkit starts a fake endpoint and a Genkit with the TypeSafe plugin
// pointed at it.
func newGenkit(t *testing.T, fake *systemonetest.Server) *genkit.Genkit {
	t.Helper()
	srv := httptest.NewServer(fake)
	t.Cleanup(srv.Close)
	return genkit.MustInit(t.Context(), genkit.WithPlugins(testTypeSafe(srv.URL)))
}

// testTypeSafe is the TypeSafe plugin pointed at a fake endpoint.
func testTypeSafe(baseURL string) *SystemOne {
	p := TypeSafe()
	p.APIKey = "test-key"
	p.BaseURL = baseURL
	return p
}

func TestGenerateData(t *testing.T) {
	// The documented call: the model, the state, and the type. The
	// questions ride on the output schema, so no format is named.
	fake := &systemonetest.Server{}
	g := newGenkit(t, fake)
	out, resp, err := genkit.GenerateData[triage](t.Context(), g,
		genkit.WithModelName("typesafe/jev-1.13.0"),
		genkit.WithPrompt("I was charged twice and need the duplicate refunded today."))
	if err != nil {
		t.Fatal(err)
	}

	// What went over the wire.
	_, body := fake.Last(t)
	if body["model"] != "jev-1.13.0" {
		t.Errorf("model = %v", body["model"])
	}
	if body["state"] != "I was charged twice and need the duplicate refunded today." {
		t.Errorf("state = %v: a single text part is the string state, nothing added", body["state"])
	}
	var questions map[string]systemone.Question
	if err := json.Unmarshal([]byte(plugintest.JSONString(body["questions"])), &questions); err != nil {
		t.Fatal(err)
	}
	// Compared as JSON: the round trip turns a []string into []any.
	if got, want := plugintest.JSONString(questions), plugintest.JSONString(triageQuestions); got != want {
		t.Errorf("questions on the wire:\n got %s\nwant %s", got, want)
	}

	// What came back, typed.
	if out.Department.Choice != "billing" || out.Department.Confidence != 0.6 || out.Department.Probabilities["billing"] != 0.8 {
		t.Errorf("department = %+v", out.Department)
	}
	if out.IsUrgent.Probability != 0.93 {
		t.Errorf("is_urgent = %+v", out.IsUrgent)
	}
	if out.Frustration.Score != 1.3 || out.Frustration.Legend["2"] != "Very angry" {
		t.Errorf("frustration = %+v", out.Frustration)
	}

	// What the trace and the caller see on the response.
	if resp.Usage == nil || resp.Usage.InputTokens != 312 || resp.Usage.OutputTokens != 48 || resp.Usage.TotalTokens != 360 {
		t.Errorf("usage = %+v", resp.Usage)
	}
	if info := ResponseInfo(resp); info.Model != "jev-1.13.0" || info.Answers["department"]["choice"] != "billing" {
		t.Errorf("info = %+v", info)
	}
	if resp.FinishReason != genkit.FinishReasonStop {
		t.Errorf("finish reason = %v", resp.FinishReason)
	}

	// A response that travelled as JSON, as a flow's output or a trace
	// does, keeps the same info.
	var decoded genkit.ModelResponse
	if err := json.Unmarshal([]byte(plugintest.JSONString(resp)), &decoded); err != nil {
		t.Fatal(err)
	}
	if info := ResponseInfo(&decoded); info.Model != "jev-1.13.0" || info.Answers["department"]["choice"] != "billing" {
		t.Errorf("info after a JSON round trip = %+v", info)
	}
	if info := ResponseInfo(&genkit.ModelResponse{Raw: "another model's"}); info.Model != "" {
		t.Errorf("info of another model's response = %+v, want zero", info)
	}
}

func TestStateShapes(t *testing.T) {
	fake := &systemonetest.Server{}
	g := newGenkit(t, fake)
	const model = "typesafe/jev-latest"
	decide := func(t *testing.T, opts ...genkit.GenerateOption) any {
		t.Helper()
		opts = append(opts, genkit.WithModelName(model), genkit.WithOutputType(triage{}))
		if _, err := genkit.Generate(t.Context(), g, opts...); err != nil {
			t.Fatal(err)
		}
		_, body := fake.Last(t)
		return body["state"]
	}

	t.Run("object", func(t *testing.T) {
		state := decide(t, genkit.WithPromptParts(genkit.NewDataPart(map[string]any{"ticket": "hi", "tier": "business"})))
		if want := map[string]any{"ticket": "hi", "tier": "business"}; !reflect.DeepEqual(state, want) {
			t.Errorf("state = %v, want the object itself", state)
		}
	})
	t.Run("history", func(t *testing.T) {
		state := decide(t, genkit.WithMessages(
			genkit.NewSystemMessage(genkit.NewTextPart("Be terse.")),
			genkit.NewUserMessage(genkit.NewTextPart("Hi")),
			genkit.NewModelMessage(genkit.NewTextPart("Hello. How can I help?")),
			genkit.NewUserMessage(genkit.NewTextPart("My card was charged twice.")),
		))
		// The system message is instructions, not a record of the state.
		want := []any{
			map[string]any{"role": "user", "content": "Hi"},
			map[string]any{"role": "model", "content": "Hello. How can I help?"},
			map[string]any{"role": "user", "content": "My card was charged twice."},
		}
		if !reflect.DeepEqual(state, want) {
			t.Errorf("state = %v, want records with roles", state)
		}
	})
	t.Run("history with loop plumbing", func(t *testing.T) {
		// A history recorded from another model's turn keeps the output
		// instructions the loop injected for that model. They are plumbing,
		// not something anyone said, so they reach neither the state nor
		// the questions.
		plumbing := genkit.NewTextPart("Output should be in JSON format.")
		plumbing.Metadata = map[string]any{"purpose": "output"}
		state := decide(t, genkit.WithMessages(
			genkit.NewSystemMessage(plumbing),
			genkit.NewUserMessage(genkit.NewTextPart("My card was charged twice."), plumbing),
			genkit.NewModelMessage(genkit.NewTextPart(`{"refund": true}`)),
		))
		want := []any{
			map[string]any{"role": "user", "content": "My card was charged twice."},
			map[string]any{"role": "model", "content": `{"refund": true}`},
		}
		if !reflect.DeepEqual(state, want) {
			t.Errorf("state = %v, want the plumbing left out", state)
		}
		_, body := fake.Last(t)
		if got := plugintest.JSONString(body["questions"]); strings.Contains(got, "JSON format") {
			t.Errorf("the plumbing reached the questions: %s", got)
		}
	})
	t.Run("documents", func(t *testing.T) {
		state := decide(t,
			genkit.WithPrompt("Is the refund policy 30 days?"),
			genkit.WithDocs(
				genkit.DocumentFromText("Refunds within 30 days.", map[string]any{"id": "policy-1"}),
				genkit.DocumentFromText("Shipping takes a week.", nil),
				&genkit.Document{Content: []*genkit.Part{genkit.NewDataPart(map[string]any{"sku": "A-1", "stock": 3})}},
			))
		want := map[string]any{
			"messages": []any{map[string]any{"role": "user", "content": "Is the refund policy 30 days?"}},
			"context": []any{
				map[string]any{"content": "Refunds within 30 days.", "metadata": map[string]any{"id": "policy-1"}},
				"Shipping takes a week.",
				map[string]any{"sku": "A-1", "stock": float64(3)},
			},
		}
		if !reflect.DeepEqual(state, want) {
			t.Errorf("state = %s, want %s", plugintest.JSONString(state), plugintest.JSONString(want))
		}
	})
	t.Run("document with media", func(t *testing.T) {
		_, err := genkit.Generate(t.Context(), g, genkit.WithModelName(model), genkit.WithOutputType(triage{}),
			genkit.WithPrompt("Is this the product?"),
			genkit.WithDocs(&genkit.Document{Content: []*genkit.Part{genkit.NewMediaPart("image/png", "data:image/png;base64,AAAA")}}))
		if err == nil || !strings.Contains(err.Error(), "media") {
			t.Errorf("error = %v, want the media part refused", err)
		}
	})
	t.Run("stateJSON", func(t *testing.T) {
		state := decide(t, genkit.WithPrompt(`{"ticket": "hi"}`), genkit.WithConfig(&Config{StateJSON: true}))
		if want := map[string]any{"ticket": "hi"}; !reflect.DeepEqual(state, want) {
			t.Errorf("state = %v, want the parsed object", state)
		}

	})
	t.Run("extra", func(t *testing.T) {
		decide(t, genkit.WithPrompt("hi"), genkit.WithConfig(&Config{Extra: map[string]any{"session_id": "s-1"}}))
		_, body := fake.Last(t)
		if body["session_id"] != "s-1" {
			t.Errorf("session_id = %v", body["session_id"])
		}
	})
}

func TestRefusals(t *testing.T) {
	fake := &systemonetest.Server{}
	g := newGenkit(t, fake)
	const model = "typesafe/jev-latest"

	t.Run("no output type", func(t *testing.T) {
		_, err := genkit.Generate(t.Context(), g, genkit.WithModelName(model), genkit.WithPrompt("hi"))
		if err == nil || !strings.Contains(err.Error(), "output type") {
			t.Errorf("error = %v", err)
		}
	})
	t.Run("plain output type", func(t *testing.T) {
		type mood struct {
			Mood string `json:"mood" jsonschema_description:"How does the customer feel?"`
		}
		_, _, err := genkit.GenerateData[mood](t.Context(), g, genkit.WithModelName(model), genkit.WithPrompt("hi"))
		if err == nil || !strings.Contains(err.Error(), "not a question") {
			t.Errorf("error = %v", err)
		}
		if fake.Calls() != 0 {
			t.Error("the endpoint was called for a type that is not a question set")
		}
	})
	t.Run("media", func(t *testing.T) {
		_, err := genkit.Generate(t.Context(), g, genkit.WithModelName(model), genkit.WithOutputType(triage{}),
			genkit.WithMessages(genkit.NewUserMessage(genkit.NewMediaPart("image/png", "data:image/png;base64,AAAA"))))
		if err == nil || !strings.Contains(err.Error(), "media") {
			t.Errorf("error = %v", err)
		}
	})
	t.Run("stateJSON on prose", func(t *testing.T) {
		_, err := genkit.Generate(t.Context(), g, genkit.WithModelName(model), genkit.WithOutputType(triage{}),
			genkit.WithPrompt("not json"), genkit.WithConfig(&Config{StateJSON: true}))
		if err == nil || !strings.Contains(err.Error(), "not JSON") {
			t.Errorf("error = %v", err)
		}
	})
}

func TestEnumFormat(t *testing.T) {
	fake := &systemonetest.Server{}
	g := newGenkit(t, fake)

	// The enum option carries no description, so the question gets the
	// default instructions.
	resp, err := genkit.Generate(t.Context(), g,
		genkit.WithModelName("typesafe/jev-latest"),
		genkit.WithOutputEnums("technical", "billing"),
		genkit.WithPrompt("My card was charged twice."))
	if err != nil {
		t.Fatal(err)
	}
	if resp.Text() != "billing" {
		t.Errorf("text = %q, want the chosen option", resp.Text())
	}
	_, body := fake.Last(t)
	q := body["questions"].(map[string]any)[systemone.EnumQuestionID].(map[string]any)
	if q["type"] != systemone.KindChoice || q["instructions"] == "" {
		t.Errorf("enum question on the wire = %v", q)
	}

	// A schema with a description names the instructions.
	if _, err := genkit.Generate(t.Context(), g,
		genkit.WithModelName("typesafe/jev-latest"),
		genkit.WithOutputSchema(map[string]any{"description": "Which team should handle this?", "enum": []string{"technical", "billing"}}),
		genkit.WithOutputFormat(genkit.OutputFormatEnum),
		genkit.WithPrompt("My card was charged twice.")); err != nil {
		t.Fatal(err)
	}
	_, body = fake.Last(t)
	q = body["questions"].(map[string]any)[systemone.EnumQuestionID].(map[string]any)
	if q["instructions"] != "Which team should handle this?" {
		t.Errorf("enum question on the wire = %v", q)
	}

	// The system message is the question, and it leaves the state alone.
	if _, err := genkit.Generate(t.Context(), g,
		genkit.WithModelName("typesafe/jev-latest"),
		genkit.WithSystem("Which team should handle this?"),
		genkit.WithOutputEnums("technical", "billing"),
		genkit.WithPrompt("My card was charged twice.")); err != nil {
		t.Fatal(err)
	}
	_, body = fake.Last(t)
	q = body["questions"].(map[string]any)[systemone.EnumQuestionID].(map[string]any)
	if q["instructions"] != "Which team should handle this?" {
		t.Errorf("enum question on the wire = %v", q)
	}
	if body["state"] != "My card was charged twice." {
		t.Errorf("state = %v, want the prompt alone", body["state"])
	}
}

func TestSystemMessageIsInstructions(t *testing.T) {
	fake := &systemonetest.Server{}
	g := newGenkit(t, fake)
	const model = "typesafe/jev-latest"

	t.Run("preamble on every question", func(t *testing.T) {
		if _, _, err := genkit.GenerateData[triage](t.Context(), g,
			genkit.WithModelName(model),
			genkit.WithSystem("The state is a support ticket."),
			genkit.WithPrompt("My card was charged twice.")); err != nil {
			t.Fatal(err)
		}
		_, body := fake.Last(t)
		if body["state"] != "My card was charged twice." {
			t.Errorf("state = %v, want the prompt alone", body["state"])
		}
		for id, raw := range body["questions"].(map[string]any) {
			q := raw.(map[string]any)
			if want := "The state is a support ticket.\n\n" + triageQuestions[id].Instructions.(string); q["instructions"] != want {
				t.Errorf("%s instructions = %q, want %q", id, q["instructions"], want)
			}
		}
	})
	t.Run("system alone is not state", func(t *testing.T) {
		_, _, err := genkit.GenerateData[triage](t.Context(), g,
			genkit.WithModelName(model),
			genkit.WithMessages(genkit.NewSystemMessage(genkit.NewTextPart("The state is a support ticket."))))
		if err == nil || !strings.Contains(err.Error(), "no state") {
			t.Errorf("error = %v", err)
		}
	})
	t.Run("system is text only", func(t *testing.T) {
		_, _, err := genkit.GenerateData[triage](t.Context(), g,
			genkit.WithModelName(model),
			genkit.WithMessages(
				genkit.NewSystemMessage(genkit.NewDataPart(map[string]any{"tier": "business"})),
				genkit.NewUserMessage(genkit.NewTextPart("hi"))))
		if err == nil || !strings.Contains(err.Error(), "text only") {
			t.Errorf("error = %v", err)
		}
	})
}

func TestRuntimeQuestionsThroughGenerate(t *testing.T) {
	// Options known only at run time: the schema is built from data, and
	// the answers come back as a map of Answer.
	fake := &systemonetest.Server{}
	g := newGenkit(t, fake)
	tools := []struct{ name, description string }{
		{"search", "Look something up on the web"},
		{"calendar", "Read or change the user's calendar"},
	}
	options := make([]ChoiceOption, 0, len(tools))
	for _, tool := range tools {
		options = append(options, ChoiceOption{Name: tool.name, Criteria: tool.description})
	}
	answers, _, err := genkit.GenerateData[map[string]Answer](t.Context(), g,
		genkit.WithModelName("typesafe/jev-latest"),
		genkit.WithOutputSchema(Schema(map[string]Question{
			"tool":     ChoiceQuestion{Instructions: "Which tool serves the request?", Options: options},
			"personal": NoulQuestion{Instructions: "Does the request involve the user's own data?"},
		})),
		genkit.WithPrompt("What is on my calendar tomorrow?"))
	if err != nil {
		t.Fatal(err)
	}
	_, body := fake.Last(t)
	tool, _ := body["questions"].(map[string]any)["tool"].(map[string]any)
	if got := plugintest.JSONString(tool["criteria"]); got != `{"calendar":"Read or change the user's calendar","search":"Look something up on the web"}` {
		t.Errorf("tool criteria on the wire = %s", got)
	}
	// The fake picks the first option by name.
	if a := answers["tool"]; a.Choice != "calendar" || a.Confidence != 0.6 {
		t.Errorf("tool = %+v", a)
	}
	if a := answers["personal"]; a.Probability != 0.93 {
		t.Errorf("personal = %+v", a)
	}
}

func TestListActions(t *testing.T) {
	names := func(g *genkit.Genkit) []string {
		var names []string
		// A failed listing still returns the configured models.
		gotDescs, _ := genkit.LookupPlugin(g, "typesafe").(*SystemOne).ListActions(t.Context())
		for _, desc := range gotDescs {
			if desc.Type != action.TypeModel {
				t.Errorf("listed a %s action", desc.Type)
			}
			names = append(names, desc.Name)
		}
		return names
	}
	t.Run("listed by the API", func(t *testing.T) {
		// The listing adds to the models known ahead, without repeats.
		g := newGenkit(t, &systemonetest.Server{Models: `{"models":[{"name":"jev-1.13.0","description":"Current"},{"name":"jev-1.14.0-preview"}]}`})
		if got, want := names(g), []string{"typesafe/jev-1.13.0", "typesafe/jev-1.14.0-preview", "typesafe/jev-latest"}; !reflect.DeepEqual(got, want) {
			t.Errorf("listed %v, want %v", got, want)
		}
	})
	t.Run("listing unavailable", func(t *testing.T) {
		g := newGenkit(t, &systemonetest.Server{})
		if got, want := names(g), []string{"typesafe/jev-1.13.0", "typesafe/jev-latest"}; !reflect.DeepEqual(got, want) {
			t.Errorf("listed %v, want the known models %v", got, want)
		}
	})
	t.Run("listing kept", func(t *testing.T) {
		// The Dev UI lists actions often; the server is asked once.
		fake := &systemonetest.Server{Models: `{"models":[{"name":"jev-1.13.0"},{"name":""}]}`}
		g := newGenkit(t, fake)
		names(g)
		if got, want := names(g), []string{"typesafe/jev-1.13.0", "typesafe/jev-latest"}; !reflect.DeepEqual(got, want) {
			t.Errorf("listed %v, want %v without the entry that has no ID", got, want)
		}
		if n := len(fake.Listings()); n != 1 {
			t.Errorf("the server was asked for %d listings, want 1", n)
		}
	})
	t.Run("models read at Init", func(t *testing.T) {
		// Keys may carry the prefix, and a change after Init has no
		// effect, so it cannot race with a listing.
		srv := httptest.NewServer(&systemonetest.Server{})
		t.Cleanup(srv.Close)
		p := testTypeSafe(srv.URL)
		p.Models = map[string]ModelSpec{"typesafe/jev-1.13.0": {Label: "Pinned"}}
		g := genkit.MustInit(t.Context(), genkit.WithPlugins(p))
		p.Models["jev-1.14.0"] = ModelSpec{}
		p.Provider = "renamed"
		if got, want := names(g), []string{"typesafe/jev-1.13.0"}; !reflect.DeepEqual(got, want) {
			t.Fatalf("listed %v, want %v", got, want)
		}
		if ref := p.ModelRef("jev-1.13.0", nil); ref.Name() != "typesafe/jev-1.13.0" {
			t.Errorf("ModelRef after a rename = %q, want the name Init read", ref.Name())
		}
		gotDescs, _ := p.ListActions(t.Context()) // the server's listing fails
		if desc := gotDescs[0]; !strings.Contains(plugintest.JSONString(desc.Metadata), `"label":"Pinned"`) {
			t.Errorf("the label from the prefixed key was not used")
		}
	})
	t.Run("resolves any id", func(t *testing.T) {
		g := newGenkit(t, &systemonetest.Server{})
		if m := genkit.LookupModel(g, "typesafe/jev-9.9.9"); m == nil {
			t.Error("an unlisted version did not resolve")
		}
		if ref := TypeSafe().ModelRef("jev-latest", nil); ref.Name() != "typesafe/jev-latest" || ref.Config() != nil {
			t.Errorf("ModelRef = %q with config %v, want typesafe/jev-latest with none", ref.Name(), ref.Config())
		}
		if ref := TypeSafe().ModelRef("typesafe/jev-latest", nil); ref.Name() != "typesafe/jev-latest" {
			t.Errorf("ModelRef of the full name = %q, want it taken as Models takes it", ref.Name())
		}
	})
}

func TestInitRequiresAKey(t *testing.T) {
	t.Setenv("TYPESAFE_API_KEY", "")
	if _, err := TypeSafe().Init(t.Context()); err == nil || !strings.Contains(err.Error(), "TYPESAFE_API_KEY") {
		t.Errorf("Init without a key: error = %v, want one naming the variable", err)
	}
}

func TestInitRequires(t *testing.T) {
	for _, tt := range []struct {
		name   string
		plugin *SystemOne
		want   string
	}{
		{"a provider", &SystemOne{BaseURL: "http://localhost:11434"}, "Provider"},
		{"a base URL", &SystemOne{Provider: "local"}, "BaseURL"},
		{"one key per model", &SystemOne{Provider: "local", BaseURL: "http://localhost:11434",
			Models: map[string]ModelSpec{"d1": {}, "local/d1": {}}}, "twice"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := tt.plugin.Init(t.Context()); err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("Init() error = %v, want one naming %s", err, tt.want)
			}
		})
	}
}

func TestGenericServer(t *testing.T) {
	// A server with no constructor: the fields are the whole setup, and a
	// local one takes no key.
	fake := &systemonetest.Server{}
	srv := httptest.NewServer(fake)
	t.Cleanup(srv.Close)
	g := genkit.MustInit(t.Context(), genkit.WithPlugins(
		&SystemOne{Provider: "local", BaseURL: srv.URL + "/decisions/"},
		&SystemOne{Provider: "custom", BaseURL: srv.URL, Path: "decide"},
		&SystemOne{Provider: "whole", BaseURL: srv.URL + "/endpoint", Path: "/"},
	))

	if _, _, err := genkit.GenerateData[triage](t.Context(), g, genkit.WithModelName("local/vendor/d1"), genkit.WithPrompt("hi")); err != nil {
		t.Fatal(err)
	}
	req, body := fake.Last(t)
	if req.URL.Path != "/decisions/v1/systemone" {
		t.Errorf("path = %s, want the default path under the base URL", req.URL.Path)
	}
	if body["model"] != "vendor/d1" {
		t.Errorf("model = %v, want the server's ID as given", body["model"])
	}
	if got := req.Header.Values("Authorization"); got != nil {
		t.Errorf("Authorization = %q, want none without a key", got)
	}

	// A server's ID is kept whole, even one that starts with the provider.
	if _, _, err := genkit.GenerateData[triage](t.Context(), g, genkit.WithModelName("local/local/clef"), genkit.WithPrompt("hi")); err != nil {
		t.Fatal(err)
	}
	if _, body := fake.Last(t); body["model"] != "local/clef" {
		t.Errorf("model = %v, want local/clef", body["model"])
	}

	// A path without a leading slash still joins the base URL.
	if _, _, err := genkit.GenerateData[triage](t.Context(), g, genkit.WithModelName("custom/d1"), genkit.WithPrompt("hi")); err != nil {
		t.Fatal(err)
	}
	if req, _ := fake.Last(t); req.URL.Path != "/decide" {
		t.Errorf("path = %s, want /decide", req.URL.Path)
	}

	// A path of "/" posts to the base URL itself.
	if _, _, err := genkit.GenerateData[triage](t.Context(), g, genkit.WithModelName("whole/d1"), genkit.WithPrompt("hi")); err != nil {
		t.Fatal(err)
	}
	if req, _ := fake.Last(t); req.URL.Path != "/endpoint" {
		t.Errorf("path = %s, want the base URL itself", req.URL.Path)
	}
}

func TestWireHooks(t *testing.T) {
	// A server whose wire is not the native one is served from the
	// fields: Route wraps the request, and Unwrap takes the response out
	// of the server's envelope.
	fake := &systemonetest.Server{Wrap: func(reply map[string]any) any {
		return map[string]any{"result": reply}
	}}
	srv := httptest.NewServer(fake)
	t.Cleanup(srv.Close)
	g := genkit.MustInit(t.Context(), genkit.WithPlugins(&SystemOne{
		Provider: "wrapped",
		BaseURL:  srv.URL,
		Path:     "/run",
		Route: func(model string, body map[string]any) (string, any, error) {
			delete(body, "model")
			return "/" + model, map[string]any{"input": body}, nil
		},
		Unwrap: func(body []byte) ([]byte, error) {
			var envelope struct{ Result json.RawMessage }
			err := json.Unmarshal(body, &envelope)
			return envelope.Result, err
		},
	}))

	out, _, err := genkit.GenerateData[triage](t.Context(), g, genkit.WithModelName("wrapped/d1"), genkit.WithPrompt("hi"))
	if err != nil {
		t.Fatal(err)
	}
	req, body := fake.Last(t)
	if req.URL.Path != "/run/d1" {
		t.Errorf("path = %s, want the route's path after Path", req.URL.Path)
	}
	if input, _ := body["input"].(map[string]any); input["state"] != "hi" || input["model"] != nil {
		t.Errorf("body = %v, want the native body under input, without a model", body)
	}
	if out.Department.Choice != "billing" {
		t.Errorf("the envelope was not unwrapped: %+v", out)
	}
}

func TestExtraCannotReplaceTheRequest(t *testing.T) {
	fake := &systemonetest.Server{}
	g := newGenkit(t, fake)
	for _, field := range []string{"model", "state", "questions", "images", "audio", "videos"} {
		_, _, err := genkit.GenerateData[triage](t.Context(), g,
			genkit.WithModelName("typesafe/jev-latest"),
			genkit.WithPrompt("hi"),
			genkit.WithConfig(&Config{Extra: map[string]any{field: "x"}}))
		if err == nil || !strings.Contains(err.Error(), field) {
			t.Errorf("extra %s: error = %v, want it refused", field, err)
		}
	}
	if fake.Calls() != 0 {
		t.Error("a request with a reserved extra field was sent")
	}
}

func TestPromptFile(t *testing.T) {
	// A prompt file names the decision type as a registered schema and
	// renders the state as JSON. The registered schema keeps the question
	// keywords through the registry, and no output format needs naming.
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "triage.prompt"), []byte(`---
model: typesafe/jev-1.13.0
config:
  stateJSON: true
input:
  schema: ticketInput
output:
  schema: triage
---
{{role "system"}}
The state is a support ticket.

{{role "user"}}
{
  "ticket": {{json ticket}}
}
`), 0o644); err != nil {
		t.Fatal(err)
	}
	type ticketInput struct {
		Ticket string `json:"ticket"`
	}
	fake := &systemonetest.Server{}
	srv := httptest.NewServer(fake)
	t.Cleanup(srv.Close)
	g := genkit.MustInit(t.Context(),
		genkit.WithPlugins(testTypeSafe(srv.URL)),
		genkit.WithPromptDir(dir))
	genkit.DefineSchemasFor(g, ticketInput{}, triage{})

	prompt := genkit.LookupPrompt(g, "triage")
	if prompt == nil {
		t.Fatal("triage.prompt was not loaded")
	}
	_, resp, err := prompt.Execute(t.Context(), ticketInput{Ticket: "charged twice"})
	if err != nil {
		t.Fatal(err)
	}
	var out triage
	if err := resp.Output(&out); err != nil {
		t.Fatal(err)
	}
	if out.Department.Choice != "billing" || out.Frustration.Score != 1.3 {
		t.Errorf("out = %+v", out)
	}
	_, body := fake.Last(t)
	if !reflect.DeepEqual(body["state"], map[string]any{"ticket": "charged twice"}) {
		t.Errorf("state = %v, want the rendered JSON as an object", body["state"])
	}
	questions, _ := body["questions"].(map[string]any)
	department, _ := questions["department"].(map[string]any)
	if got, _ := department["instructions"].(string); !strings.HasPrefix(got, "The state is a support ticket.") {
		t.Errorf("instructions = %q, want the system message in front", got)
	}
}

func TestOpenRouter(t *testing.T) {
	fake := &systemonetest.Server{
		Models: `{"data":[{"id":"liquid/d1","name":"Liquid: d1"},{"id":"typesafe/jev-1.13","name":"TypeSafe: Jev 1.13"}]}`,
		Usage:  map[string]any{"input_tokens": 10, "output_tokens": 0, "cost": 0.0004},
	}
	srv := httptest.NewServer(fake)
	t.Cleanup(srv.Close)
	p := OpenRouter()
	p.APIKey = "test-key"
	p.BaseURL = srv.URL
	g := genkit.MustInit(t.Context(), genkit.WithPlugins(p))

	// Any ID OpenRouter serves goes out as it is, alias marks included.
	for _, id := range []string{"liquid/d1", "~typesafe/jev-latest"} {
		_, resp, err := genkit.GenerateData[triage](t.Context(), g, genkit.WithModelName("openrouter-decisions/"+id), genkit.WithPrompt("hi"))
		if err != nil {
			t.Fatal(err)
		}
		req, body := fake.Last(t)
		if req.URL.Path != "/api/alpha/decisions" || body["model"] != id {
			t.Errorf("request = %s model=%v, want the Decisions API with %s", req.URL.Path, body["model"], id)
		}
		if resp.Usage.Custom["cost"] != 0.0004 {
			t.Errorf("usage = %+v, want the gateway's cost", resp.Usage)
		}
	}

	// Its models are text only, so an image is refused before sending.
	calls := fake.Calls()
	for _, id := range []string{"cloudflare/clef-flash", "liquid/d1"} {
		_, _, err := genkit.GenerateData[triage](t.Context(), g, genkit.WithModelName("openrouter-decisions/"+id),
			genkit.WithMessages(genkit.NewUserMessage(genkit.NewTextPart("hi"), genkit.NewMediaPart("image/png", "data:image/png;base64,iVBORw0KGgo="))))
		if err == nil || !strings.Contains(err.Error(), "media") {
			t.Errorf("%s: error = %v, want the image refused", id, err)
		}
	}
	if fake.Calls() != calls {
		t.Error("an image was sent to OpenRouter")
	}

	// The listing is OpenRouter's models filtered to decision models, by
	// ID, with the known models beside them.
	known := []string{
		"openrouter-decisions/cloudflare/clef", "openrouter-decisions/cloudflare/clef-flash",
		"openrouter-decisions/liquid/d1", "openrouter-decisions/typesafe/jev-1.13",
		"openrouter-decisions/~typesafe/jev-latest",
	}
	fake.Models = `{"data":[{"id":"liquid/d1","name":"Liquid: d1"},{"id":"upstage/solar-decide"}]}`
	names := func(p *SystemOne) []string {
		var names []string
		// A failed listing still returns the configured models.
		gotDescs, _ := p.ListActions(t.Context())
		for _, desc := range gotDescs {
			names = append(names, desc.Name)
		}
		return names
	}
	if got, want := names(p), slices.Sorted(slices.Values(append(slices.Clone(known), "openrouter-decisions/upstage/solar-decide"))); !reflect.DeepEqual(got, want) {
		t.Errorf("listed %v, want %v", got, want)
	}
	if got := fake.Listings(); len(got) == 0 || got[len(got)-1] != "/api/v1/models?output_modalities=decisions" {
		t.Errorf("listings = %v, want OpenRouter's models filtered to decision models", got)
	}

	// With the listing down, the Dev UI still shows the known models.
	down := httptest.NewServer(&systemonetest.Server{})
	t.Cleanup(down.Close)
	offline := OpenRouter()
	offline.APIKey = "test-key"
	offline.BaseURL = down.URL
	genkit.MustInit(t.Context(), genkit.WithPlugins(offline))
	if got := names(offline); !reflect.DeepEqual(got, known) {
		t.Errorf("listed %v while offline, want the known models %v", got, known)
	}
}

func TestOpenRouterRequiresAKey(t *testing.T) {
	t.Setenv("OPENROUTER_API_KEY", "")
	if _, err := OpenRouter().Init(t.Context()); err == nil || !strings.Contains(err.Error(), "OPENROUTER_API_KEY") {
		t.Errorf("Init without a key: error = %v, want one naming the variable", err)
	}
}

func TestMedia(t *testing.T) {
	fake := &systemonetest.Server{}
	srv := httptest.NewServer(fake)
	t.Cleanup(srv.Close)
	g := genkit.MustInit(t.Context(), genkit.WithPlugins(&SystemOne{
		Provider: "local",
		BaseURL:  srv.URL,
		Images:   MediaSupported,
		Models: map[string]ModelSpec{
			"text-model": {Images: MediaUnsupported},
			"omni-model": {Audio: MediaSupported, Video: MediaSupported},
		},
	}, &SystemOne{
		// A server not known to take images.
		Provider: "proxy",
		BaseURL:  srv.URL,
		Models:   map[string]ModelSpec{"vision-model": {Images: MediaSupported}, "labeled": {Label: "Labeled"}},
	}))
	const png = "data:image/png;base64,iVBORw0KGgo="
	photo := genkit.WithMessages(genkit.NewUserMessage(genkit.NewTextPart("Is the parcel damaged?"), genkit.NewMediaPart("image/png", png)))

	// A model with no description on a plugin that takes images is sent
	// the image, ahead of the state.
	if _, _, err := genkit.GenerateData[triage](t.Context(), g, genkit.WithModelName("local/vision-model"), photo); err != nil {
		t.Fatal(err)
	}
	_, body := fake.Last(t)
	if !reflect.DeepEqual(body["images"], []any{png}) || body["state"] != "Is the parcel damaged?" {
		t.Errorf("body images = %v, state = %v, want the image apart from the text", body["images"], body["state"])
	}

	// A model described as text only refuses it before sending.
	calls := fake.Calls()
	if _, _, err := genkit.GenerateData[triage](t.Context(), g, genkit.WithModelName("local/text-model"), photo); err == nil || !strings.Contains(err.Error(), "media") {
		t.Errorf("text-only model: error = %v, want the image refused", err)
	}
	if fake.Calls() != calls {
		t.Error("an image was sent to a text-only model")
	}

	// By default a plugin refuses images, for every model but the ones
	// that opt in; an entry that only sets a label keeps the default.
	for _, model := range []string{"proxy/new-model", "proxy/labeled"} {
		if _, _, err := genkit.GenerateData[triage](t.Context(), g, genkit.WithModelName(model), photo); err == nil || !strings.Contains(err.Error(), "media") {
			t.Errorf("%s: error = %v, want the image refused", model, err)
		}
	}
	if _, _, err := genkit.GenerateData[triage](t.Context(), g, genkit.WithModelName("proxy/vision-model"), photo); err != nil {
		t.Errorf("model that opts in: %v", err)
	}

	// Each kind is set apart: audio and video go to a model that reads
	// them, in their own fields, and a model that reads images only
	// refuses them.
	const wav, mp4 = "data:audio/wav;base64,UklGRg==", "data:video/mp4;base64,AAAAIGZ0eXA="
	clip := genkit.WithMessages(genkit.NewUserMessage(genkit.NewTextPart("Is the fan running?"), genkit.NewMediaPart("audio/wav", wav), genkit.NewMediaPart("video/mp4", mp4)))
	if _, _, err := genkit.GenerateData[triage](t.Context(), g, genkit.WithModelName("local/omni-model"), clip); err != nil {
		t.Fatal(err)
	}
	if _, body = fake.Last(t); !reflect.DeepEqual(body["audio"], []any{wav}) || !reflect.DeepEqual(body["videos"], []any{mp4}) || body["images"] != nil {
		t.Errorf("body = %v, want the audio and the video in their own fields", body)
	}
	if _, _, err := genkit.GenerateData[triage](t.Context(), g, genkit.WithModelName("local/vision-model"), clip); err == nil || !strings.Contains(err.Error(), "audio/wav media") {
		t.Errorf("audio to a vision model: error = %v, want it refused", err)
	}
}
