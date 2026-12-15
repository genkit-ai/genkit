// Copyright 2025 Google LLC
// SPDX-License-Identifier: Apache-2.0

package googlegenai_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"cloud.google.com/go/auth"
	"genkit.dev/genkit/plugins/googlegenai"
	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/action"
	"genkit.dev/genkit/v2/status"
	"google.golang.org/genai"
)

// clearEnv blanks every environment variable GoogleGenAI.Init or genai.NewClient
// consults so each test runs from a known state regardless of ambient shell or
// CI variables.
func clearEnv(t *testing.T) {
	t.Helper()
	for _, name := range []string{
		"GOOGLE_GENAI_USE_ENTERPRISE", "GOOGLE_GENAI_USE_VERTEXAI",
		"GOOGLE_GENAI_API_VERSION",
		"GOOGLE_CLOUD_PROJECT",
		"GOOGLE_CLOUD_LOCATION", "GOOGLE_CLOUD_REGION",
		"GOOGLE_API_KEY", "GEMINI_API_KEY",
		"GOOGLE_GEMINI_BASE_URL", "GOOGLE_VERTEX_BASE_URL",
	} {
		t.Setenv(name, "")
		_ = os.Unsetenv(name)
	}
}

// initErr runs Init on p and returns its error, failing the test if Init
// succeeds.
func initErr(t *testing.T, p genkit.Plugin) error {
	t.Helper()
	_, err := p.Init(context.Background())
	if err == nil {
		t.Fatal("Init() succeeded, want an error")
	}
	return err
}

func mustClient(t *testing.T, p *googlegenai.GoogleGenAI) *genai.Client {
	t.Helper()
	c, err := p.Client()
	if err != nil {
		t.Fatalf("Client: %v", err)
	}
	return c
}

// fakeADC points Application Default Credentials at a fabricated
// authorized-user credential file.
func fakeADC(t *testing.T) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "adc.json")
	const cred = `{"type":"authorized_user","client_id":"id.apps.googleusercontent.com",` +
		`"client_secret":"secret","refresh_token":"refresh","quota_project_id":"quota-project"}`
	if err := os.WriteFile(path, []byte(cred), 0o600); err != nil {
		t.Fatalf("writing fake ADC file: %v", err)
	}
	t.Setenv("GOOGLE_APPLICATION_CREDENTIALS", path)
}

func testCredentials() *auth.Credentials {
	return auth.NewCredentials(&auth.CredentialsOptions{
		TokenProvider: auth.NewCachedTokenProvider(tokenProviderFunc(func(ctx context.Context) (*auth.Token, error) {
			return &auth.Token{Value: "token", Expiry: time.Now().Add(time.Hour)}, nil
		}), nil),
	})
}

type tokenProviderFunc func(context.Context) (*auth.Token, error)

func (f tokenProviderFunc) Token(ctx context.Context) (*auth.Token, error) { return f(ctx) }

func TestGoogleGenAI_Name(t *testing.T) {
	if got := (&googlegenai.GoogleGenAI{}).Name(); got != "googlegenai" {
		t.Errorf("Name() = %q, want %q", got, "googlegenai")
	}
}

func TestGoogleGenAIInit_BackendSelection(t *testing.T) {
	t.Run("default selects Developer API", func(t *testing.T) {
		clearEnv(t)
		p := &googlegenai.GoogleGenAI{ClientConfig: &genai.ClientConfig{APIKey: "dev-key"}}
		if _, err := p.Init(context.Background()); err != nil {
			t.Fatalf("Init: %v", err)
		}
		if got := mustClient(t, p).ClientConfig().Backend; got != genai.BackendGeminiAPI {
			t.Errorf("Backend = %v, want BackendGeminiAPI", got)
		}
	})

	t.Run("BackendEnterprise selects Vertex AI", func(t *testing.T) {
		clearEnv(t)
		p := &googlegenai.GoogleGenAI{
			ClientConfig: &genai.ClientConfig{Backend: genai.BackendEnterprise, APIKey: "express-key"},
		}
		if _, err := p.Init(context.Background()); err != nil {
			t.Fatalf("Init: %v", err)
		}
		if got := mustClient(t, p).ClientConfig().Backend; got != genai.BackendVertexAI {
			t.Errorf("Backend = %v, want BackendVertexAI", got)
		}
	})

	t.Run("BackendVertexAI selects Vertex AI", func(t *testing.T) {
		clearEnv(t)
		p := &googlegenai.GoogleGenAI{
			ClientConfig: &genai.ClientConfig{Backend: genai.BackendVertexAI, APIKey: "express-key"},
		}
		if _, err := p.Init(context.Background()); err != nil {
			t.Fatalf("Init: %v", err)
		}
		if got := mustClient(t, p).ClientConfig().Backend; got != genai.BackendVertexAI {
			t.Errorf("Backend = %v, want BackendVertexAI", got)
		}
	})

	t.Run("GOOGLE_GENAI_USE_ENTERPRISE selects Vertex AI", func(t *testing.T) {
		for _, val := range []string{"true", "TRUE", "1"} {
			t.Run(val, func(t *testing.T) {
				clearEnv(t)
				t.Setenv("GOOGLE_GENAI_USE_ENTERPRISE", val)
				p := &googlegenai.GoogleGenAI{ClientConfig: &genai.ClientConfig{APIKey: "express-key"}}
				if _, err := p.Init(context.Background()); err != nil {
					t.Fatalf("Init: %v", err)
				}
				if got := mustClient(t, p).ClientConfig().Backend; got != genai.BackendVertexAI {
					t.Errorf("Backend = %v, want BackendVertexAI", got)
				}
			})
		}
	})

	t.Run("GOOGLE_GENAI_USE_VERTEXAI selects Vertex AI via SDK", func(t *testing.T) {
		clearEnv(t)
		t.Setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
		p := &googlegenai.GoogleGenAI{ClientConfig: &genai.ClientConfig{APIKey: "express-key"}}
		if _, err := p.Init(context.Background()); err != nil {
			t.Fatalf("Init: %v", err)
		}
		if got := mustClient(t, p).ClientConfig().Backend; got != genai.BackendVertexAI {
			t.Errorf("Backend = %v, want BackendVertexAI", got)
		}
	})

	t.Run("GOOGLE_GENAI_USE_ENTERPRISE overrides GOOGLE_GENAI_USE_VERTEXAI", func(t *testing.T) {
		clearEnv(t)
		t.Setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
		t.Setenv("GOOGLE_GENAI_USE_ENTERPRISE", "false")
		p := &googlegenai.GoogleGenAI{ClientConfig: &genai.ClientConfig{APIKey: "dev-key"}}
		if _, err := p.Init(context.Background()); err != nil {
			t.Fatalf("Init: %v", err)
		}
		if got := mustClient(t, p).ClientConfig().Backend; got != genai.BackendGeminiAPI {
			t.Errorf("Backend = %v, want BackendGeminiAPI", got)
		}
	})
}

func TestGoogleGenAIInit_ValidationGuards(t *testing.T) {
	for _, tc := range []struct {
		name   string
		envKey string
		apiKey string
	}{
		{"no API key", "", ""},
		{"env API key", "dev-key", ""},
		{"explicit API key", "", "dev-key"},
	} {
		t.Run("Developer rejects Credentials with "+tc.name, func(t *testing.T) {
			clearEnv(t)
			if tc.envKey != "" {
				t.Setenv("GEMINI_API_KEY", tc.envKey)
			}
			err := initErr(t, &googlegenai.GoogleGenAI{
				ClientConfig: &genai.ClientConfig{APIKey: tc.apiKey, Credentials: testCredentials()},
			})
			if !errors.Is(err, status.ErrInvalidArgument) || !strings.Contains(err.Error(), "Credentials") {
				t.Errorf("error = %v, want INVALID_ARGUMENT mentioning Credentials", err)
			}
		})
	}

	t.Run("HTTPClient and Credentials are mutually exclusive", func(t *testing.T) {
		clearEnv(t)
		err := initErr(t, &googlegenai.GoogleGenAI{
			ClientConfig: &genai.ClientConfig{
				Backend:     genai.BackendEnterprise,
				Project:     "my-project",
				Credentials: testCredentials(),
				HTTPClient:  &http.Client{},
			},
		})
		if !errors.Is(err, status.ErrInvalidArgument) || !strings.Contains(err.Error(), "mutually exclusive") {
			t.Errorf("error = %v, want INVALID_ARGUMENT mentioning mutually exclusive", err)
		}
	})

	t.Run("Enterprise rejects ambient GEMINI_API_KEY at Init", func(t *testing.T) {
		clearEnv(t)
		t.Setenv("GEMINI_API_KEY", "developer-api-key")
		err := initErr(t, &googlegenai.GoogleGenAI{
			ClientConfig: &genai.ClientConfig{Backend: genai.BackendEnterprise},
		})
		if !errors.Is(err, status.ErrFailedPrecondition) || !strings.Contains(err.Error(), "GEMINI_API_KEY") {
			t.Errorf("error = %v, want FAILED_PRECONDITION mentioning GEMINI_API_KEY", err)
		}
	})

	t.Run("Enterprise custom BaseURL succeeds when GEMINI_API_KEY is set", func(t *testing.T) {
		for _, tc := range []struct {
			name    string
			baseURL string
			envURL  string
		}{
			{"explicit BaseURL", "https://gateway.example.com", ""},
			{"GOOGLE_VERTEX_BASE_URL", "", "https://gateway.example.com"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				clearEnv(t)
				t.Setenv("GEMINI_API_KEY", "developer-api-key")
				if tc.envURL != "" {
					t.Setenv("GOOGLE_VERTEX_BASE_URL", tc.envURL)
				}
				p := &googlegenai.GoogleGenAI{
					ClientConfig: &genai.ClientConfig{
						Backend:     genai.BackendEnterprise,
						HTTPOptions: genai.HTTPOptions{BaseURL: tc.baseURL},
					},
				}
				if _, err := p.Init(context.Background()); err != nil {
					t.Fatalf("Init: %v", err)
				}
				if got := mustClient(t, p).ClientConfig().HTTPOptions.BaseURL; got != "https://gateway.example.com" {
					t.Errorf("BaseURL = %q, want https://gateway.example.com", got)
				}
			})
		}
	})

	t.Run("Enterprise allows GOOGLE_API_KEY Express Mode when GEMINI_API_KEY also set", func(t *testing.T) {
		clearEnv(t)
		t.Setenv("GOOGLE_API_KEY", "vertex-express-key")
		t.Setenv("GEMINI_API_KEY", "developer-api-key")
		p := &googlegenai.GoogleGenAI{
			ClientConfig: &genai.ClientConfig{Backend: genai.BackendEnterprise},
		}
		if _, err := p.Init(context.Background()); err != nil {
			t.Fatalf("Init: %v", err)
		}
		if got := mustClient(t, p).ClientConfig().APIKey; got != "vertex-express-key" {
			t.Errorf("APIKey = %q, want vertex-express-key", got)
		}
	})

	t.Run("Enterprise allows GOOGLE_CLOUD_PROJECT when GEMINI_API_KEY also set", func(t *testing.T) {
		clearEnv(t)
		fakeADC(t)
		t.Setenv("GOOGLE_CLOUD_PROJECT", "env-project")
		t.Setenv("GEMINI_API_KEY", "developer-api-key")
		p := &googlegenai.GoogleGenAI{
			ClientConfig: &genai.ClientConfig{Backend: genai.BackendEnterprise},
		}
		if _, err := p.Init(context.Background()); err != nil {
			t.Fatalf("Init: %v", err)
		}
		cc := mustClient(t, p).ClientConfig()
		if cc.Project != "env-project" || cc.Location != "global" || cc.APIKey != "" {
			t.Errorf("Project=%q Location=%q APIKey=%q, want env-project / global / empty", cc.Project, cc.Location, cc.APIKey)
		}
	})
}

func TestGoogleGenAIInit_ClientConfigPassThroughAndNoMutation(t *testing.T) {
	clearEnv(t)
	custom := &http.Client{}
	timeout := 15 * time.Second
	callerHeaders := http.Header{"X-Test-Header": {"yes"}}
	callerCfg := &genai.ClientConfig{
		APIKey:     "test-api-key",
		HTTPClient: custom,
		HTTPOptions: genai.HTTPOptions{
			BaseURL:    "https://gateway.example.com",
			APIVersion: "v1alpha",
			Headers:    callerHeaders,
			Timeout:    &timeout,
		},
	}

	p := &googlegenai.GoogleGenAI{ClientConfig: callerCfg}
	if _, err := p.Init(context.Background()); err != nil {
		t.Fatalf("Init: %v", err)
	}

	cc := mustClient(t, p).ClientConfig()
	if cc.HTTPOptions.BaseURL != "https://gateway.example.com" {
		t.Errorf("BaseURL = %q, want the configured gateway", cc.HTTPOptions.BaseURL)
	}
	if cc.HTTPOptions.APIVersion != "v1alpha" {
		t.Errorf("APIVersion = %q, want v1alpha", cc.HTTPOptions.APIVersion)
	}
	if cc.HTTPOptions.Timeout == nil || *cc.HTTPOptions.Timeout != timeout {
		t.Errorf("Timeout = %v, want %v", cc.HTTPOptions.Timeout, timeout)
	}
	if got := cc.HTTPOptions.Headers.Get("X-Test-Header"); got != "yes" {
		t.Errorf("custom header = %q, want yes", got)
	}
	if got := cc.HTTPOptions.Headers.Get("x-goog-api-client"); !strings.Contains(got, "genkit-go") {
		t.Errorf("attribution header = %q, want it to carry genkit-go", got)
	}
	if cc.HTTPClient != custom {
		t.Error("HTTPClient was not used verbatim")
	}
	if callerCfg.Backend != genai.BackendUnspecified {
		t.Errorf("caller ClientConfig.Backend mutated to %v", callerCfg.Backend)
	}
	if callerHeaders.Get("x-goog-api-client") != "" {
		t.Error("caller Headers map was mutated")
	}
}

func TestGoogleGenAIInit_SDKDefaults(t *testing.T) {
	t.Run("Developer API defaults to v1 and respects GOOGLE_GENAI_API_VERSION", func(t *testing.T) {
		for _, tt := range []struct{ env, want string }{{"", "v1"}, {"v1beta", "v1beta"}, {"beta", "v1beta"}} {
			clearEnv(t)
			t.Setenv("GOOGLE_GENAI_API_VERSION", tt.env)
			p := &googlegenai.GoogleGenAI{ClientConfig: &genai.ClientConfig{APIKey: "test-api-key"}}
			if _, err := p.Init(context.Background()); err != nil {
				t.Fatalf("Init: %v", err)
			}
			if got := mustClient(t, p).ClientConfig().HTTPOptions.APIVersion; got != tt.want {
				t.Errorf("GOOGLE_GENAI_API_VERSION=%q: APIVersion = %q, want %q", tt.env, got, tt.want)
			}
		}
	})

	t.Run("Enterprise defaults Location to global and APIVersion to v1beta1", func(t *testing.T) {
		clearEnv(t)
		fakeADC(t)
		t.Setenv("GOOGLE_CLOUD_PROJECT", "env-project")
		p := &googlegenai.GoogleGenAI{
			ClientConfig: &genai.ClientConfig{Backend: genai.BackendEnterprise},
		}
		if _, err := p.Init(context.Background()); err != nil {
			t.Fatalf("Init: %v", err)
		}
		cc := mustClient(t, p).ClientConfig()
		if cc.Location != "global" {
			t.Errorf("Location = %q, want global", cc.Location)
		}
		if cc.HTTPOptions.APIVersion != "v1beta1" {
			t.Errorf("APIVersion = %q, want v1beta1", cc.HTTPOptions.APIVersion)
		}
	})

	t.Run("Enterprise custom BaseURL works without project or key", func(t *testing.T) {
		clearEnv(t)
		p := &googlegenai.GoogleGenAI{
			ClientConfig: &genai.ClientConfig{
				Backend:     genai.BackendEnterprise,
				HTTPOptions: genai.HTTPOptions{BaseURL: "https://my-gateway.example.com"},
			},
		}
		if _, err := p.Init(context.Background()); err != nil {
			t.Fatalf("Init: %v", err)
		}
		cc := mustClient(t, p).ClientConfig()
		if cc.HTTPOptions.BaseURL != "https://my-gateway.example.com" || cc.Project != "" || cc.APIKey != "" {
			t.Errorf("BaseURL=%q Project=%q APIKey=%q", cc.HTTPOptions.BaseURL, cc.Project, cc.APIKey)
		}
	})
}

func TestClient_RequiresInit(t *testing.T) {
	p := &googlegenai.GoogleGenAI{}
	if _, err := p.Client(); err == nil {
		t.Error("GoogleGenAI.Client before Init = nil error, want error")
	}
	if _, err := p.ListActions(context.Background()); !errors.Is(err, status.ErrFailedPrecondition) {
		t.Errorf("GoogleGenAI.ListActions before Init = %v, want FAILED_PRECONDITION", err)
	}
	if got := p.ResolveAction(action.TypeModel, "gemini-flash-latest"); got != nil {
		t.Errorf("GoogleGenAI.ResolveAction before Init = %v, want nil", got)
	}
}

func TestRefs_AcceptBareOrPrefixed(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		got, want string
	}{
		{googlegenai.ModelRef("gemini-flash-latest", nil).Name(), "googlegenai/gemini-flash-latest"},
		{googlegenai.ModelRef("googlegenai/gemini-flash-latest", nil).Name(), "googlegenai/gemini-flash-latest"},
		{googlegenai.ModelRef("endpoints/123", nil).Name(), "googlegenai/endpoints/123"},
		{googlegenai.ModelRef("googlegenai/endpoints/123", nil).Name(), "googlegenai/endpoints/123"},
		{googlegenai.ImageModelRef("imagen-4.0-generate-001", nil).Name(), "googlegenai/imagen-4.0-generate-001"},
		{googlegenai.ImageModelRef("googlegenai/imagen-4.0-generate-001", nil).Name(), "googlegenai/imagen-4.0-generate-001"},
		{googlegenai.VideoModelRef("veo-3.1-generate-001", nil).Name(), "googlegenai/veo-3.1-generate-001"},
		{googlegenai.VideoModelRef("googlegenai/veo-3.1-generate-001", nil).Name(), "googlegenai/veo-3.1-generate-001"},
		{googlegenai.EmbedderRef("gemini-embedding-001", nil).Name(), "googlegenai/gemini-embedding-001"},
		{googlegenai.EmbedderRef("googlegenai/gemini-embedding-001", nil).Name(), "googlegenai/gemini-embedding-001"},
	} {
		if tc.got != tc.want {
			t.Errorf("ref name = %q, want %q", tc.got, tc.want)
		}
	}
}

func TestGoogleGenAI_BackendOnlyModelsAndEmbedders(t *testing.T) {
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		http.Error(w, "unexpected network call", http.StatusTeapot)
	}))
	t.Cleanup(srv.Close)

	clearEnv(t)
	gDev := genkit.MustInit(t.Context(), genkit.WithPlugins(&googlegenai.GoogleGenAI{
		ClientConfig: &genai.ClientConfig{
			APIKey:      "dev-key",
			HTTPClient:  srv.Client(),
			HTTPOptions: genai.HTTPOptions{BaseURL: srv.URL},
		},
	}))
	t.Cleanup(func() { _ = gDev.Close() })

	gEnt := genkit.MustInit(t.Context(), genkit.WithPlugins(&googlegenai.GoogleGenAI{
		ClientConfig: &genai.ClientConfig{
			Backend:     genai.BackendEnterprise,
			APIKey:      "express-key",
			HTTPClient:  srv.Client(),
			HTTPOptions: genai.HTTPOptions{BaseURL: srv.URL},
		},
	}))
	t.Cleanup(func() { _ = gEnt.Close() })

	for _, id := range []string{
		"imagen-4.0-generate-001",
		"models/imagen-4.0-generate-001",
		"endpoints/123456",
		"projects/p/locations/us-central1/endpoints/123456",
		"lyria-002",
	} {
		t.Run("developer rejects model "+id, func(t *testing.T) {
			_, err := gDev.Generate(t.Context(), genkit.WithModelName("googlegenai/"+id), genkit.WithPrompt("hi"))
			if !errors.Is(err, status.ErrNotFound) || !strings.Contains(err.Error(), "BackendEnterprise") {
				t.Errorf("error = %v, want NOT_FOUND naming BackendEnterprise", err)
			}
		})
	}

	for _, id := range []string{"veo-3.1-generate-001", "models/veo-3.1-generate-001"} {
		t.Run("developer rejects veo background model "+id, func(t *testing.T) {
			_, err := gDev.Generate(t.Context(),
				genkit.WithModelName("googlegenai/"+id),
				genkit.WithBackground(),
				genkit.WithPrompt("a cat"),
			)
			if !errors.Is(err, status.ErrNotFound) || !strings.Contains(err.Error(), "BackendEnterprise") {
				t.Errorf("error = %v, want NOT_FOUND naming BackendEnterprise", err)
			}
		})
	}

	t.Run("resource-qualified Imagen and Veo resolve to their own model types", func(t *testing.T) {
		if got := gEnt.LookupModel("googlegenai/models/veo-3.1-generate-001"); got != nil {
			t.Errorf("LookupModel(models/veo-3.1-generate-001) = %v, want nil", got)
		}
		if got := gEnt.LookupBackgroundModel("googlegenai/models/veo-3.1-generate-001"); got == nil {
			t.Error("LookupBackgroundModel(models/veo-3.1-generate-001) = nil, want background model")
		}
		imagen := gEnt.LookupModel("googlegenai/models/imagen-4.0-generate-001")
		if imagen == nil {
			t.Fatal("LookupModel(models/imagen-4.0-generate-001) = nil")
		}
		modelMeta, _ := imagen.Desc().Metadata["model"].(map[string]any)
		cfgSchema, _ := modelMeta["customOptions"].(map[string]any)
		props, _ := cfgSchema["properties"].(map[string]any)
		if _, ok := props["numberOfImages"]; !ok {
			t.Errorf("models/imagen-4.0-generate-001 schema missing numberOfImages (got %v), want GenerateImagesConfig", props)
		}
	})

	for _, id := range []string{"text-embedding-005", "multimodalembedding"} {
		t.Run("developer rejects embedder "+id, func(t *testing.T) {
			_, err := gDev.Embed(t.Context(), genkit.WithEmbedderName("googlegenai/"+id), genkit.WithTextDocs("hi"))
			if !errors.Is(err, status.ErrNotFound) || !strings.Contains(err.Error(), "BackendEnterprise") {
				t.Errorf("error = %v, want NOT_FOUND naming BackendEnterprise", err)
			}
		})
	}

	for _, id := range []string{"gemma-3-27b-it", "models/gemma-3-27b-it", "gemini-3.5-transcribe", "antigravity-1"} {
		t.Run("enterprise rejects model "+id, func(t *testing.T) {
			_, err := gEnt.Generate(t.Context(), genkit.WithModelName("googlegenai/"+id), genkit.WithPrompt("hi"))
			if !errors.Is(err, status.ErrNotFound) || !strings.Contains(err.Error(), "BackendGeminiAPI") {
				t.Errorf("error = %v, want NOT_FOUND naming BackendGeminiAPI", err)
			}
		})
	}

	if got := hits.Load(); got != 0 {
		t.Errorf("server received %d unexpected requests, want 0", got)
	}
}

// TestGoogleGenAI_ConcurrentGenerate sends parallel Generate requests through
// shared GoogleGenAI plugin instances to verify thread safety and response
// isolation across both the Interactions and generateContent wire paths.
func TestGoogleGenAI_ConcurrentGenerate(t *testing.T) {
	t.Parallel()
	var interactionsHits, genContentHits atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, err := io.ReadAll(r.Body)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		var body map[string]any
		if err := json.Unmarshal(raw, &body); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		var prompt string
		if input, ok := body["input"].([]any); ok && len(input) > 0 {
			if turn, ok := input[0].(map[string]any); ok {
				if content, ok := turn["content"].([]any); ok && len(content) > 0 {
					if part, ok := content[0].(map[string]any); ok {
						prompt, _ = part["text"].(string)
					}
				}
			}
		} else if contents, ok := body["contents"].([]any); ok && len(contents) > 0 {
			if c, ok := contents[0].(map[string]any); ok {
				if parts, ok := c["parts"].([]any); ok && len(parts) > 0 {
					if part, ok := parts[0].(map[string]any); ok {
						prompt, _ = part["text"].(string)
					}
				}
			}
		}

		w.Header().Set("Content-Type", "application/json")
		if strings.Contains(r.URL.Path, "interactions") {
			interactionsHits.Add(1)
			resp, _ := json.Marshal(map[string]any{
				"id":     "int-" + prompt,
				"status": "completed",
				"steps": []map[string]any{
					{
						"type": "model_output",
						"content": []map[string]any{
							{"type": "text", "text": "echo:" + prompt},
						},
					},
				},
				"usage": map[string]any{"total_input_tokens": 1, "total_output_tokens": 1, "total_tokens": 2},
			})
			_, _ = w.Write(resp)
			return
		}
		genContentHits.Add(1)
		resp, _ := json.Marshal(map[string]any{
			"candidates": []map[string]any{{
				"content":      map[string]any{"role": "model", "parts": []map[string]any{{"text": "echo:" + prompt}}},
				"finishReason": "STOP",
			}},
		})
		_, _ = w.Write(resp)
	}))
	t.Cleanup(srv.Close)

	gInteractions := genkit.MustInit(t.Context(),
		genkit.WithPlugins(&googlegenai.GoogleGenAI{
			ClientConfig: &genai.ClientConfig{
				APIKey:      "test-key",
				HTTPClient:  srv.Client(),
				HTTPOptions: genai.HTTPOptions{BaseURL: srv.URL},
			},
		}),
	)
	t.Cleanup(func() { _ = gInteractions.Close() })

	gGenContent := genkit.MustInit(t.Context(),
		genkit.WithPlugins(&googlegenai.GoogleGenAI{
			ClientConfig: &genai.ClientConfig{
				APIKey:      "test-key",
				HTTPClient:  srv.Client(),
				HTTPOptions: genai.HTTPOptions{BaseURL: srv.URL},
			},
			UseGenerateContent: true,
		}),
	)
	t.Cleanup(func() { _ = gGenContent.Close() })

	const workers = 16
	start := make(chan struct{})
	errCh := make(chan error, workers)
	var wg sync.WaitGroup
	wg.Add(workers)
	for i := range workers {
		go func(id int) {
			defer wg.Done()
			<-start
			g := gInteractions
			if id%2 == 1 {
				g = gGenContent
			}
			tag := fmt.Sprintf("g-%d", id)
			resp, err := g.Generate(t.Context(), genkit.WithModelName("googlegenai/gemini-flash-latest"),
				genkit.WithPrompt(tag),
			)
			if err != nil {
				errCh <- fmt.Errorf("worker %d: %w", id, err)
				return
			}
			if got, want := resp.Text(), "echo:"+tag; got != want {
				errCh <- fmt.Errorf("worker %d: text = %q, want %q", id, got, want)
			}
		}(i)
	}
	close(start)
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Error(err)
	}
	if got := interactionsHits.Load(); got != workers/2 {
		t.Errorf("interactions hits = %d, want %d", got, workers/2)
	}
	if got := genContentHits.Load(); got != workers/2 {
		t.Errorf("generateContent hits = %d, want %d", got, workers/2)
	}
}
