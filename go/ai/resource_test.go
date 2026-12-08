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

package ai

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/genkit-ai/genkit-go/v2/core"
	"github.com/genkit-ai/genkit-go/v2/core/status"
	"github.com/genkit-ai/genkit-go/v2/internal/registry"
	"github.com/google/go-cmp/cmp"
)

func echoPartsModel(r core.Registry, name string) *Model {
	return defineModel(r, name, nil, func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
		var parts []string
		for _, msg := range req.Messages {
			for _, part := range msg.Content {
				if part.Text != "" {
					parts = append(parts, part.Text)
				}
			}
		}
		return &ModelResponse{
			Request: req,
			Message: NewModelTextMessage(strings.Join(parts, "|")),
		}, nil
	})
}

func TestStaticResource(t *testing.T) {
	r := registry.New()

	res := defineResource(r, "test-doc", "file:///test.txt",
		func(ctx context.Context, input *ResourceInput) (*ResourceOutput, error) {
			return &ResourceOutput{
				Content: []*Part{NewTextPart("test content")},
			}, nil
		},
		WithDescription("A test document."),
		WithMetadata(map[string]any{
			"custom":   "kept",
			"type":     "spoofed",
			"resource": "spoofed",
		}),
	)

	if res.URI() != "file:///test.txt" || res.Template() != "" {
		t.Errorf("URI/Template = (%q, %q), want (%q, %q)", res.URI(), res.Template(), "file:///test.txt", "")
	}
	if res.Description() != "A test document." || res.Desc().Description != "A test document." {
		t.Errorf("Description = (%q, %q), want %q", res.Description(), res.Desc().Description, "A test document.")
	}
	desc := res.Desc()
	if desc.Metadata["custom"] != "kept" {
		t.Errorf("Metadata[custom] = %v, want %q", desc.Metadata["custom"], "kept")
	}
	if desc.Metadata["type"] != core.ActionTypeResource {
		t.Errorf("Metadata[type] = %v, want %q", desc.Metadata["type"], core.ActionTypeResource)
	}
	if _, ok := desc.Metadata["resource"].(map[string]any); !ok {
		t.Errorf("Metadata[resource] = %T, want map[string]any", desc.Metadata["resource"])
	}
	if _, hasDynamic := desc.Metadata["dynamic"]; hasDynamic {
		t.Errorf("registered resource should not have dynamic marker")
	}

	found := FindMatchingResource(r, "file:///test.txt")
	if found == nil {
		t.Fatal("FindMatchingResource returned nil")
	}

	output, err := found.Execute(context.Background(), &ResourceInput{URI: "file:///test.txt"})
	if err != nil {
		t.Fatalf("Execute failed: %v", err)
	}
	if len(output.Content) != 1 || output.Content[0].Text != "test content" {
		t.Fatalf("unexpected output: %v", output.Content)
	}
	wantMeta := map[string]any{"uri": "file:///test.txt"}
	if diff := cmp.Diff(wantMeta, output.Content[0].Metadata["resource"]); diff != "" {
		t.Errorf("part resource metadata mismatch (-want +got):\n%s", diff)
	}
}

func TestResourceTemplateAndAutoVariables(t *testing.T) {
	r := registry.New()

	res := defineResourceTemplate(r, "user-profile", "user://profile/{userID}",
		func(ctx context.Context, input *ResourceInput) (*ResourceOutput, error) {
			return &ResourceOutput{
				Content: []*Part{NewTextPart("User: " + input.Variables["userID"])},
			}, nil
		},
		WithDescription("User profile by ID."),
	)

	if res.URI() != "" || res.Template() != "user://profile/{userID}" {
		t.Errorf("URI/Template = (%q, %q), want (%q, %q)", res.URI(), res.Template(), "", "user://profile/{userID}")
	}
	if !res.Matches("user://profile/123") {
		t.Error("Matches(user://profile/123) = false, want true")
	}
	if res.Matches("user://different/123") {
		t.Error("Matches(user://different/123) = true, want false")
	}

	vars, ok := res.ExtractVariables("user://profile/alice")
	if !ok || vars["userID"] != "alice" {
		t.Fatalf("ExtractVariables = (%v, %v), want ({userID:alice}, true)", vars, ok)
	}
	if _, ok := res.ExtractVariables("user://other/alice"); ok {
		t.Error("ExtractVariables matched non-matching URI")
	}

	// Execute populates Variables automatically without caller passing them.
	out, err := res.Execute(context.Background(), &ResourceInput{URI: "user://profile/alice"})
	if err != nil {
		t.Fatalf("Execute failed: %v", err)
	}
	if len(out.Content) != 1 || out.Content[0].Text != "User: alice" {
		t.Fatalf("output = %v, want User: alice", out.Content)
	}
	wantMeta := map[string]any{"uri": "user://profile/alice", "template": "user://profile/{userID}"}
	if diff := cmp.Diff(wantMeta, out.Content[0].Metadata["resource"]); diff != "" {
		t.Errorf("part resource metadata mismatch (-want +got):\n%s", diff)
	}

	// RunJSON (Dev UI / reflection API path) also extracts Variables automatically.
	rr, err := res.RunJSON(context.Background(), []byte(`{"uri":"user://profile/bob"}`), nil)
	if err != nil {
		t.Fatalf("RunJSON failed: %v", err)
	}
	var decoded ResourceOutput
	if err := json.Unmarshal(rr.Output, &decoded); err != nil {
		t.Fatalf("unmarshal output: %v", err)
	}
	if len(decoded.Content) != 1 || decoded.Content[0].Text != "User: bob" {
		t.Fatalf("RunJSON output = %v, want User: bob", decoded.Content)
	}

	// Non-matching URI fails with ErrInvalidArgument.
	if _, err := res.Execute(context.Background(), &ResourceInput{URI: "user://wrong/bob"}); !errors.Is(err, status.ErrInvalidArgument) {
		t.Errorf("Execute mismatch err = %v, want ErrInvalidArgument", err)
	}
}

func TestResourceTemplateQueryAndFragment(t *testing.T) {
	queryRes := NewResourceTemplate("search", "docs://search{?q,limit}",
		func(ctx context.Context, in *ResourceInput) (*ResourceOutput, error) {
			return &ResourceOutput{Content: []*Part{NewTextPart(in.Variables["q"] + ":" + in.Variables["limit"])}}, nil
		},
	)

	// Query variables must be preserved, not stripped.
	out, err := queryRes.Execute(context.Background(), &ResourceInput{URI: "docs://search?q=go&limit=5"})
	if err != nil {
		t.Fatalf("query template Execute failed: %v", err)
	}
	if got := out.Content[0].Text; got != "go:5" {
		t.Errorf("query output = %q, want %q", got, "go:5")
	}

	// Optional query variables omitted: 0 captured vars must still match.
	if !queryRes.Matches("docs://search") {
		t.Error("optional query template should match docs://search with 0 variables")
	}
	if vars, ok := queryRes.ExtractVariables("docs://search"); !ok || len(vars) != 0 {
		t.Errorf("ExtractVariables(docs://search) = (%v, %v), want (empty, true)", vars, ok)
	}

	// Fragment template must preserve fragment.
	fragRes := NewResourceTemplate("section", "docs://guide{#section}",
		func(ctx context.Context, in *ResourceInput) (*ResourceOutput, error) {
			return &ResourceOutput{Content: []*Part{NewTextPart(in.Variables["section"])}}, nil
		},
	)
	out, err = fragRes.Execute(context.Background(), &ResourceInput{URI: "docs://guide#intro"})
	if err != nil {
		t.Fatalf("fragment template Execute failed: %v", err)
	}
	if got := out.Content[0].Text; got != "intro" {
		t.Errorf("fragment output = %q, want %q", got, "intro")
	}
}

func TestResourceMetadataNestingAndNoMutation(t *testing.T) {
	shared := NewTextPart("inner")
	shared.Metadata = map[string]any{"resource": map[string]any{"uri": "inner://doc"}}

	outer := NewResource("outer", "outer://doc", func(ctx context.Context, in *ResourceInput) (*ResourceOutput, error) {
		return &ResourceOutput{Content: []*Part{shared}}, nil
	})
	out, err := outer.Execute(context.Background(), &ResourceInput{URI: "outer://doc"})
	if err != nil {
		t.Fatal(err)
	}
	// Shared caller part must not be mutated.
	if _, hasParent := shared.Metadata["resource"].(map[string]any)["parent"]; hasParent {
		t.Error("outer Execute mutated caller's shared Part")
	}
	want := map[string]any{
		"uri":    "inner://doc",
		"parent": map[string]any{"uri": "outer://doc"},
	}
	if diff := cmp.Diff(want, out.Content[0].Metadata["resource"]); diff != "" {
		t.Errorf("nested resource metadata mismatch (-want +got):\n%s", diff)
	}
}

func TestResourceNilAndEdgeCases(t *testing.T) {
	var nilRes *Resource
	if nilRes.Name() != "" || nilRes.URI() != "" || nilRes.Template() != "" || nilRes.Description() != "" {
		t.Error("nil Resource getters should return empty strings")
	}
	if nilRes.Matches("a://b") {
		t.Error("nil Resource.Matches = true, want false")
	}
	if _, ok := nilRes.ExtractVariables("a://b"); ok {
		t.Error("nil Resource.ExtractVariables = true, want false")
	}
	if _, err := nilRes.Execute(context.Background(), &ResourceInput{URI: "a://b"}); !errors.Is(err, status.ErrInvalidArgument) {
		t.Errorf("nil Resource.Execute err = %v, want ErrInvalidArgument", err)
	}
	if _, err := nilRes.RunJSON(context.Background(), []byte(`{"uri":"a://b"}`), nil); !errors.Is(err, status.ErrInvalidArgument) {
		t.Errorf("nil Resource.RunJSON err = %v, want ErrInvalidArgument", err)
	}

	// Nil output from handler is tolerated safely.
	empty := NewResource("empty", "empty://doc", func(ctx context.Context, in *ResourceInput) (*ResourceOutput, error) {
		return nil, nil
	})
	out, err := empty.Execute(context.Background(), &ResourceInput{URI: "empty://doc"})
	if err != nil {
		t.Fatalf("nil output Execute err = %v", err)
	}
	if out == nil || len(out.Content) != 0 {
		t.Errorf("nil output Execute = %+v, want empty ResourceOutput", out)
	}
	if _, err := empty.Execute(context.Background(), nil); !errors.Is(err, status.ErrInvalidArgument) {
		t.Errorf("Execute(nil) err = %v, want ErrInvalidArgument", err)
	}
}

func TestResourceConstructorPanics(t *testing.T) {
	noop := func(ctx context.Context, in *ResourceInput) (*ResourceOutput, error) { return nil, nil }
	cases := []struct {
		name string
		fn   func()
	}{
		{"empty name", func() { NewResource("", "a://b", noop) }},
		{"empty uri", func() { NewResource("a", "", noop) }},
		{"nil fn", func() { NewResource("a", "a://b", nil) }},
		{"template empty name", func() { NewResourceTemplate("", "a://{id}", noop) }},
		{"template empty pattern", func() { NewResourceTemplate("a", "", noop) }},
		{"template nil fn", func() { NewResourceTemplate("a", "a://{id}", nil) }},
		{"invalid template", func() { NewResourceTemplate("a", "a://{unclosed", noop) }},
		{"resource set empty name", func() { NewResourceSet("", func(context.Context) ([]*Resource, error) { return nil, nil }) }},
		{"resource set nil fn", func() { NewResourceSet("s", nil) }},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			defer func() {
				if recover() == nil {
					t.Errorf("%s: expected panic", tc.name)
				}
			}()
			tc.fn()
		})
	}
}

func TestFindMatchingResourcePrecedence(t *testing.T) {
	r := registry.New()

	defineResourceTemplate(r, "aaa-template", "docs://pages/{name}",
		func(ctx context.Context, in *ResourceInput) (*ResourceOutput, error) {
			return &ResourceOutput{Content: []*Part{NewTextPart("from-template")}}, nil
		})
	defineResource(r, "zzz-static", "docs://pages/index",
		func(ctx context.Context, in *ResourceInput) (*ResourceOutput, error) {
			return &ResourceOutput{Content: []*Part{NewTextPart("from-static")}}, nil
		})

	// Static URI must win over template even when template sorts first by name.
	got := FindMatchingResource(r, "docs://pages/index")
	if got == nil || got.Name() != "zzz-static" {
		t.Fatalf("FindMatchingResource(index) = %v, want zzz-static", got)
	}
	got = FindMatchingResource(r, "docs://pages/about")
	if got == nil || got.Name() != "aaa-template" {
		t.Fatalf("FindMatchingResource(about) = %v, want aaa-template", got)
	}
	if got := FindMatchingResource(r, "docs://other"); got != nil {
		t.Errorf("FindMatchingResource(other) = %v, want nil", got)
	}
}

func TestResourceInGeneration(t *testing.T) {
	r := registry.New()
	ConfigureFormats(r)
	echoPartsModel(r, "test")

	defineResource(r, "policy", "file:///policy.txt",
		func(ctx context.Context, input *ResourceInput) (*ResourceOutput, error) {
			return &ResourceOutput{Content: []*Part{NewTextPart("POLICY_CONTENT")}}, nil
		})

	resp, err := Generate(context.Background(), r,
		WithModelName("test"),
		WithPromptParts(
			NewTextPart("Read:"),
			NewResourcePart("file:///policy.txt"),
			NewTextPart("Done."),
		),
	)
	if err != nil {
		t.Fatalf("Generate failed: %v", err)
	}
	if resp.Text() != "Read:|POLICY_CONTENT|Done." {
		t.Errorf("model received %q, want %q", resp.Text(), "Read:|POLICY_CONTENT|Done.")
	}
}

func TestWithResourcesOverrideAndResourceSet(t *testing.T) {
	r := registry.New()
	ConfigureFormats(r)
	echoPartsModel(r, "test")

	defineResource(r, "policy", "app://policy",
		func(ctx context.Context, input *ResourceInput) (*ResourceOutput, error) {
			return &ResourceOutput{Content: []*Part{NewTextPart("REGISTERED")}}, nil
		})

	override := NewResource("policy-override", "app://policy",
		func(ctx context.Context, input *ResourceInput) (*ResourceOutput, error) {
			return &ResourceOutput{Content: []*Part{NewTextPart("OVERRIDE")}}, nil
		})

	// Explicit WithResources beats registered resource, and repeating the same
	// resource does not panic.
	resp, err := Generate(context.Background(), r,
		WithModelName("test"),
		WithPromptParts(NewResourcePart("app://policy")),
		WithResources(override, override),
	)
	if err != nil {
		t.Fatalf("Generate failed: %v", err)
	}
	if resp.Text() != "OVERRIDE" {
		t.Errorf("model received %q, want %q", resp.Text(), "OVERRIDE")
	}

	// ResourceSet is lazy: not called when messages have no resource parts.
	calls := 0
	set := NewResourceSet("docs", func(ctx context.Context) ([]*Resource, error) {
		calls++
		return []*Resource{
			NewResourceTemplate("page", "docs://page/{id}", func(ctx context.Context, in *ResourceInput) (*ResourceOutput, error) {
				return &ResourceOutput{Content: []*Part{NewTextPart("PAGE:" + in.Variables["id"])}}, nil
			}),
		}, nil
	})

	if _, err := Generate(context.Background(), r,
		WithModelName("test"),
		WithPrompt("plain text"),
		WithResources(set),
	); err != nil {
		t.Fatalf("Generate without resource part failed: %v", err)
	}
	if calls != 0 {
		t.Errorf("ResourceSet called %d times when no resource part present, want 0", calls)
	}

	resp, err = Generate(context.Background(), r,
		WithModelName("test"),
		WithPromptParts(NewResourcePart("docs://page/7")),
		WithResources(set),
	)
	if err != nil {
		t.Fatalf("Generate with ResourceSet failed: %v", err)
	}
	if resp.Text() != "PAGE:7" || calls != 1 {
		t.Errorf("got (%q, calls=%d), want (%q, calls=1)", resp.Text(), calls, "PAGE:7")
	}
}

func TestResourceErrorsInGeneration(t *testing.T) {
	r := registry.New()
	ConfigureFormats(r)
	echoPartsModel(r, "test")

	// Missing ResourceName fails fast even without resource parts.
	_, err := Generate(context.Background(), r,
		WithModelName("test"),
		WithPrompt("hello"),
		WithResources(ResourceName("does-not-exist")),
	)
	if !errors.Is(err, ErrResourceNotFound) {
		t.Errorf("missing ResourceName err = %v, want ErrResourceNotFound", err)
	}

	// Nil *Resource returns ErrInvalidArgument instead of panicking.
	var nilRes *Resource
	_, err = Generate(context.Background(), r,
		WithModelName("test"),
		WithPrompt("hello"),
		WithResources(nilRes),
	)
	if !errors.Is(err, status.ErrInvalidArgument) {
		t.Errorf("nil resource err = %v, want ErrInvalidArgument", err)
	}

	// Malformed PartResource with nil Resource returns ErrInvalidPart.
	_, err = Generate(context.Background(), r,
		WithModelName("test"),
		WithMessages(NewUserMessage(&Part{Kind: PartResource})),
	)
	if !errors.Is(err, ErrInvalidPart) {
		t.Errorf("malformed resource part err = %v, want ErrInvalidPart", err)
	}

	// Missing URI returns ErrResourceNotFound.
	_, err = Generate(context.Background(), r,
		WithModelName("test"),
		WithPromptParts(NewResourcePart("missing://doc")),
	)
	if !errors.Is(err, ErrResourceNotFound) {
		t.Errorf("missing URI err = %v, want ErrResourceNotFound", err)
	}
}

func TestGenerateWithRequestProcessesResources(t *testing.T) {
	r := registry.New()
	ConfigureFormats(r)
	echoPartsModel(r, "test")

	defineResource(r, "handbook", "file:///handbook.txt",
		func(ctx context.Context, in *ResourceInput) (*ResourceOutput, error) {
			return &ResourceOutput{Content: []*Part{NewTextPart("HANDBOOK")}}, nil
		})

	resp, err := GenerateWithRequest(context.Background(), r, &GenerateActionOptions{
		Model:     "test",
		Resources: []string{"handbook"},
		Messages:  []*Message{NewUserMessage(NewResourcePart("file:///handbook.txt"))},
	}, nil)
	if err != nil {
		t.Fatalf("GenerateWithRequest failed: %v", err)
	}
	if resp.Text() != "HANDBOOK" {
		t.Errorf("model received %q, want %q", resp.Text(), "HANDBOOK")
	}

	// Unknown resource name in actionOpts.Resources fails with ErrResourceNotFound.
	_, err = GenerateWithRequest(context.Background(), r, &GenerateActionOptions{
		Model:     "test",
		Resources: []string{"missing"},
		Messages:  []*Message{NewUserTextMessage("hi")},
	}, nil)
	if !errors.Is(err, ErrResourceNotFound) {
		t.Errorf("unknown actionOpts.Resources err = %v, want ErrResourceNotFound", err)
	}
}

func TestPromptWithResources(t *testing.T) {
	r := registry.New()
	ConfigureFormats(r)
	echoPartsModel(r, "test")

	set := NewResourceSet("kb", func(ctx context.Context) ([]*Resource, error) {
		return []*Resource{
			NewResource("faq", "kb://faq", func(ctx context.Context, in *ResourceInput) (*ResourceOutput, error) {
				return &ResourceOutput{Content: []*Part{NewTextPart("PROMPT_FAQ")}}, nil
			}),
		}, nil
	})

	p := DefinePrompt[any](r, "ask-faq",
		WithModelName("test"),
		WithPromptParts(NewTextPart("FAQ:"), NewResourcePart("kb://faq")),
		WithResources(set),
	)

	// Render includes the resource name.
	rendered, err := p.Render(context.Background(), nil)
	if err != nil {
		t.Fatalf("Render failed: %v", err)
	}
	if diff := cmp.Diff([]string{"kb"}, rendered.Resources); diff != "" {
		t.Errorf("rendered.Resources mismatch (-want +got):\n%s", diff)
	}

	// Execute on the original handle expands the resource set.
	text, _, err := p.Execute(context.Background(), nil)
	if err != nil {
		t.Fatalf("Execute failed: %v", err)
	}
	if text != "FAQ:|PROMPT_FAQ" {
		t.Errorf("Execute = %q, want %q", text, "FAQ:|PROMPT_FAQ")
	}

	// Execute on a looked-up handle preserves the prompt's ResourceSet too.
	lookedUp := LookupPrompt(r, "ask-faq")
	text, _, err = lookedUp.Execute(context.Background(), nil)
	if err != nil {
		t.Fatalf("LookupPrompt.Execute failed: %v", err)
	}
	if text != "FAQ:|PROMPT_FAQ" {
		t.Errorf("LookupPrompt.Execute = %q, want %q", text, "FAQ:|PROMPT_FAQ")
	}

	// Execution-time WithResources takes precedence over prompt-level resources.
	override := NewResource("faq-override", "kb://faq", func(ctx context.Context, in *ResourceInput) (*ResourceOutput, error) {
		return &ResourceOutput{Content: []*Part{NewTextPart("EXEC_FAQ")}}, nil
	})
	text, _, err = lookedUp.Execute(context.Background(), nil, WithResources(override))
	if err != nil {
		t.Fatalf("Execute with override failed: %v", err)
	}
	if text != "FAQ:|EXEC_FAQ" {
		t.Errorf("Execute with override = %q, want %q", text, "FAQ:|EXEC_FAQ")
	}
}

func TestDotpromptFrontmatterResources(t *testing.T) {
	r := registry.New()
	ConfigureFormats(r)
	echoPartsModel(r, "test")

	defineResource(r, "handbook", "file:///handbook.txt",
		func(ctx context.Context, in *ResourceInput) (*ResourceOutput, error) {
			return &ResourceOutput{Content: []*Part{NewTextPart("HANDBOOK")}}, nil
		})

	source := `---
model: test
resources:
  - handbook
---
Hello!
`
	p, err := LoadPromptFromSource(r, source, "withRes", "")
	if err != nil {
		t.Fatalf("LoadPromptFromSource failed: %v", err)
	}
	rendered, err := p.Render(context.Background(), nil)
	if err != nil {
		t.Fatalf("Render failed: %v", err)
	}
	if diff := cmp.Diff([]string{"handbook"}, rendered.Resources); diff != "" {
		t.Errorf("rendered.Resources mismatch (-want +got):\n%s", diff)
	}
}

func TestLookupResource(t *testing.T) {
	t.Run("finds registered resource", func(t *testing.T) {
		r := registry.New()
		defineResource(r, "test/lookup", "lookup://test",
			func(ctx context.Context, input *ResourceInput) (*ResourceOutput, error) {
				return &ResourceOutput{Content: []*Part{NewTextPart("found")}}, nil
			},
			WithDescription("lookup desc"),
		)

		found := LookupResource(r, "test/lookup")
		if found == nil {
			t.Fatal("LookupResource returned nil")
		}
		if found.Name() != "test/lookup" || found.URI() != "lookup://test" || found.Description() != "lookup desc" {
			t.Errorf("got (%q, %q, %q), want (%q, %q, %q)", found.Name(), found.URI(), found.Description(), "test/lookup", "lookup://test", "lookup desc")
		}
	})

	t.Run("returns nil for non-existent resource", func(t *testing.T) {
		r := registry.New()
		if found := LookupResource(r, "test/nonexistent"); found != nil {
			t.Errorf("LookupResource returned %v, want nil", found)
		}
	})

	t.Run("resource matches and executes after lookup", func(t *testing.T) {
		r := registry.New()
		defineResourceTemplate(r, "test/template", "template://item/{id}",
			func(ctx context.Context, input *ResourceInput) (*ResourceOutput, error) {
				return &ResourceOutput{Content: []*Part{NewTextPart("item " + input.Variables["id"])}}, nil
			})

		found := LookupResource(r, "test/template")
		if found == nil {
			t.Fatal("LookupResource returned nil")
		}
		if !found.Matches("template://item/123") {
			t.Error("Matches() = false, want true")
		}
		vars, ok := found.ExtractVariables("template://item/456")
		if !ok || vars["id"] != "456" {
			t.Fatalf("ExtractVariables = (%v, %v), want ({id:456}, true)", vars, ok)
		}
		out, err := found.Execute(context.Background(), &ResourceInput{URI: "template://item/456"})
		if err != nil {
			t.Fatalf("Execute failed: %v", err)
		}
		if len(out.Content) != 1 || out.Content[0].Text != "item 456" {
			t.Errorf("output = %v, want item 456", out.Content)
		}
	})
}
