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

package googlegenai

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/action"
	"google.golang.org/genai"
)

// useFakeADC points Application Default Credentials at a throwaway file.
//
// VertexAI.Init detects ADC unconditionally and fails when it finds none, so
// a test that initializes that backend otherwise passes on a machine holding
// gcloud credentials and fails everywhere else, CI included. Detection stops at
// the first source it finds and GOOGLE_APPLICATION_CREDENTIALS is the first one
// consulted, so this decides the answer either way rather than only filling a
// gap.
//
// The file never authenticates anything: detection parses it, and none of the
// construction that follows issues a request. A test that reaches the API is a
// live test and takes real credentials.
func useFakeADC(t *testing.T) {
	t.Helper()
	const creds = `{
  "type": "authorized_user",
  "client_id": "fake-client-id.apps.googleusercontent.com",
  "client_secret": "fake-client-secret",
  "refresh_token": "fake-refresh-token",
  "quota_project_id": "test-project"
}`
	path := filepath.Join(t.TempDir(), "application_default_credentials.json")
	if err := os.WriteFile(path, []byte(creds), 0o600); err != nil {
		t.Fatalf("writing fake ADC: %v", err)
	}
	t.Setenv("GOOGLE_APPLICATION_CREDENTIALS", path)
}

// modelLabel reads the label an action advertises, which is where a caller's
// entry shows up once the plugin has described the model.
func modelLabel(t *testing.T, a action.Any) string {
	t.Helper()
	model, ok := a.Desc().Metadata["model"].(map[string]any)
	if !ok {
		t.Fatalf("model metadata missing: %v", a.Desc().Metadata)
	}
	label, _ := model["label"].(string)
	return label
}

// TestModelsOverrideReachesResolution is the reason capabilities live in plugin
// config. Nothing registers the model up front: the first lookup drives the
// plugin's ResolveAction, and the caller's entry is what describes what comes
// back. No ordering makes this miss, which is what a registration call could
// not promise, since resolving a name registers it and a later registration of
// the same name would panic.
func TestModelsOverrideReachesResolution(t *testing.T) {
	t.Setenv("GOOGLE_GENAI_USE_ENTERPRISE", "")
	t.Setenv("GEMINI_API_KEY", "test-key")

	const id = "gemini-not-yet-released"
	p := &GoogleGenAI{Models: map[string]genkit.ModelOptions{
		id: {Label: "Custom Gemini", Supports: &genkit.ModelSupports{Multiturn: true, Tools: true}},
	}}
	g := genkit.MustInit(context.Background(), genkit.WithPlugins(p))

	m := g.LookupModel("googlegenai/" + id)
	if m == nil {
		t.Fatal("LookupModel() = nil, want the plugin to resolve the model")
	}
	if got := modelLabel(t, m); got != "Custom Gemini" {
		t.Errorf("label = %q, want the entry's capabilities to describe the resolved model", got)
	}
}

// TestEmbeddersOverrideReachesResolution pins the same for embedders.
func TestEmbeddersOverrideReachesResolution(t *testing.T) {
	t.Setenv("GOOGLE_GENAI_USE_ENTERPRISE", "")
	t.Setenv("GEMINI_API_KEY", "test-key")

	const id = "gemini-embedding-not-yet-released"
	p := &GoogleGenAI{Embedders: map[string]genkit.EmbedderOptions{
		id: {Label: "Custom Embedder", Dimensions: 256},
	}}
	g := genkit.MustInit(context.Background(), genkit.WithPlugins(p))

	e := g.LookupEmbedder("googlegenai/" + id)
	if e == nil {
		t.Fatal("LookupEmbedder() = nil, want the plugin to resolve the embedder")
	}
	// An embedder's label rides under "info", which is the shape JS settled on.
	info, ok := e.Desc().Metadata["info"].(map[string]any)
	if !ok {
		t.Fatalf("embedder info metadata missing: %v", e.Desc().Metadata)
	}
	if info["label"] != "Custom Embedder" {
		t.Errorf("label = %v, want the entry's label", info["label"])
	}
	if info["dimensions"] != 256 {
		t.Errorf("dimensions = %v, want the entry's 256", info["dimensions"])
	}
}

// TestVeoOverrideReachesResolution pins that a background model is described
// from the same entry, so Veo is not a hole in the config.
func TestVeoOverrideReachesResolution(t *testing.T) {
	t.Setenv("GOOGLE_GENAI_USE_ENTERPRISE", "")
	t.Setenv("GEMINI_API_KEY", "test-key")

	const id = "veo-not-yet-released"
	p := &GoogleGenAI{Models: map[string]genkit.ModelOptions{
		id: {Label: "Custom Veo"},
	}}
	g := genkit.MustInit(context.Background(), genkit.WithPlugins(p))

	m := g.LookupBackgroundModel("googlegenai/" + id)
	if m == nil {
		t.Fatal("LookupBackgroundModel() = nil, want the plugin to resolve the background model")
	}
	if got := modelLabel(t, m); got != "Custom Veo" {
		t.Errorf("label = %q, want the entry's label", got)
	}
}

// TestEnterpriseOverrideReachesResolution pins that the Enterprise backend
// reads the same config, since both backends share every resolution path.
func TestEnterpriseOverrideReachesResolution(t *testing.T) {
	t.Setenv("GOOGLE_CLOUD_PROJECT", "test-project")
	t.Setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
	useFakeADC(t)

	const id = "gemini-not-yet-released"
	p := &GoogleGenAI{
		ClientConfig: &genai.ClientConfig{Backend: genai.BackendEnterprise},
		Models: map[string]genkit.ModelOptions{
			id: {Label: "Custom Vertex Gemini"},
		},
	}
	g := genkit.MustInit(context.Background(), genkit.WithPlugins(p))

	m := g.LookupModel("googlegenai/" + id)
	if m == nil {
		t.Fatal("LookupModel() = nil, want the plugin to resolve the model")
	}
	if got := modelLabel(t, m); got != "Custom Vertex Gemini" {
		t.Errorf("label = %q, want the entry's label", got)
	}
}

// TestCatalogOverlaysRatherThanReplaces pins the merge rule: an entry replaces
// only the fields it sets, so pinning one capability keeps the config schema
// the model needs to accept a request at all.
func TestCatalogOverlaysRatherThanReplaces(t *testing.T) {
	const id = "gemini-flash-latest"
	base := getModelOptions(id, genai.BackendGeminiAPI)

	c := catalog{backend: genai.BackendGeminiAPI, models: map[string]genkit.ModelOptions{
		id: {Label: "Custom Gemini"},
	}}
	got := c.modelOptions(id)

	if got.Label != "Custom Gemini" {
		t.Errorf("Label = %q, want the entry's", got.Label)
	}
	if got.ConfigSchema == nil {
		t.Error("ConfigSchema = nil, want the resolved schema kept by an entry that does not set one")
	}
	if got.Supports != base.Supports {
		t.Error("Supports replaced, want the resolved value kept by an entry that does not set one")
	}
}

// TestCatalogWithoutOverridesMatchesPlugin pins that an empty config changes
// nothing, so the fields are additive for every application that ignores them.
func TestCatalogWithoutOverridesMatchesPlugin(t *testing.T) {
	const id = "gemini-flash-latest"
	c := catalog{backend: genai.BackendGeminiAPI}

	if got, want := c.modelOptions(id), getModelOptions(id, genai.BackendGeminiAPI); got.Label != want.Label {
		t.Errorf("modelOptions(%q).Label = %q, want %q", id, got.Label, want.Label)
	}
	const embedder = "gemini-embedding-001"
	if got, want := c.embedderOptions(embedder), getEmbedderOptions(embedder, genai.BackendGeminiAPI); got.Label != want.Label {
		t.Errorf("embedderOptions(%q).Label = %q, want %q", embedder, got.Label, want.Label)
	}
}

// TestOverrideKeysAcceptProviderPrefix pins that both spellings of a model ID
// reach the same entry. Callers write the prefixed form everywhere else
// (genkit.WithModelName("googlegenai/...")), and an ignored key is a silent
// no-op, the worst way for a config map to fail.
func TestOverrideKeysAcceptProviderPrefix(t *testing.T) {
	for _, key := range []string{"gemini-flash-latest", "googlegenai/gemini-flash-latest"} {
		p := &GoogleGenAI{Models: map[string]genkit.ModelOptions{key: {Label: "custom"}}}
		for _, id := range []string{"gemini-flash-latest", "googlegenai/gemini-flash-latest"} {
			if got := p.catalog().modelOptions(id).Label; got != "custom" {
				t.Errorf("Models[%q] did not apply to %q: label = %q", key, id, got)
			}
			if !p.catalog().modelOverridden(id) {
				t.Errorf("Models[%q] not reported as overriding %q", key, id)
			}
		}
	}
	p := &GoogleGenAI{
		ClientConfig: &genai.ClientConfig{Backend: genai.BackendEnterprise},
		Embedders:    map[string]genkit.EmbedderOptions{"googlegenai/text-embedding-005": {Label: "custom"}},
	}
	if got := p.catalog().embedderOptions("text-embedding-005").Label; got != "custom" {
		t.Errorf("prefixed embedder key did not apply: label = %q", got)
	}
}
