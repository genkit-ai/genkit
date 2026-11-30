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

package compat_oai

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	genkit "github.com/firebase/genkit/go/v2"
	"github.com/firebase/genkit/go/v2/ai"
	"github.com/firebase/genkit/go/v2/core/api"
	"github.com/firebase/genkit/go/v2/core/logger"
	"github.com/openai/openai-go"
	"github.com/openai/openai-go/option"
)

// headerRecordingServer serves one chat completion and reports the headers of
// the last request it answered.
func headerRecordingServer(t *testing.T) (url string, lastHeader func() http.Header) {
	t.Helper()
	var mu sync.Mutex
	var header http.Header
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		header = r.Header.Clone()
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{
			"id":"c1","object":"chat.completion","created":1,"model":"m",
			"choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],
			"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}
		}`)
	}))
	t.Cleanup(server.Close)
	return server.URL, func() http.Header {
		mu.Lock()
		defer mu.Unlock()
		return header
	}
}

// assertHeaderAbsent fails unless the header carries no values at all.
// [http.Header.Get] cannot tell an absent header from one sent with an empty
// value, and clearing the identity without a WithHeaderDel leaves exactly
// that on the wire, so asserting on Get would pass either way.
func assertHeaderAbsent(t *testing.T, header http.Header, name string) {
	t.Helper()
	if values := header.Values(name); len(values) != 0 {
		t.Errorf("%s = %q, want the header dropped rather than blanked", name, values)
	}
}

// generateOnce runs one request through an initialized plugin.
func generateOnce(t *testing.T, o *OpenAICompatible) {
	t.Helper()
	ctx := context.Background()
	g := genkit.MustInit(ctx)
	genkit.RegisterAction(g, o.NewModel("m", ai.ModelOptions{}))
	if _, err := genkit.Generate(ctx, g, ai.WithModelName(o.Provider+"/m"), ai.WithPrompt("hi")); err != nil {
		t.Fatalf("Generate() error = %v", err)
	}
}

// TestInitDropsInheritedOpenAIIdentity pins the boundary the OpenAI SDK does
// not draw for us: openai.NewClient prepends OPENAI_API_KEY, OPENAI_ORG_ID,
// and OPENAI_PROJECT_ID to every client, so a plugin serving another provider
// would forward OpenAI's identity to that provider's endpoint. None of the
// three may reach the wire, whether the plugin configures a key of its own or
// not, and the plugin's own key must survive the scrub.
func TestInitDropsInheritedOpenAIIdentity(t *testing.T) {
	tests := []struct {
		name     string
		apiKey   string
		wantAuth string
	}{
		{
			name:     "provider key wins",
			apiKey:   "provider-key",
			wantAuth: "Bearer provider-key",
		},
		{
			// The plugins that panic on a missing key never get here; a
			// plugin that instead authenticates out of Opts, or not at all,
			// must send nothing rather than OpenAI's key.
			name:     "no key sends none",
			apiKey:   "",
			wantAuth: "",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("OPENAI_API_KEY", "sk-must-not-leak")
			t.Setenv("OPENAI_ORG_ID", "org-must-not-leak")
			t.Setenv("OPENAI_PROJECT_ID", "proj-must-not-leak")

			url, lastHeader := headerRecordingServer(t)
			o := &OpenAICompatible{Provider: "testprovider", APIKey: tt.apiKey, BaseURL: url}
			o.Init(context.Background())
			generateOnce(t, o)

			got := lastHeader()
			if tt.wantAuth == "" {
				assertHeaderAbsent(t, got, "Authorization")
			} else if auth := got.Get("Authorization"); auth != tt.wantAuth {
				t.Errorf("Authorization = %q, want %q", auth, tt.wantAuth)
			}
			assertHeaderAbsent(t, got, "OpenAI-Organization")
			assertHeaderAbsent(t, got, "OpenAI-Project")
		})
	}
}

// TestInitOptsOverrideTheIdentityScrub pins the scrub as a floor rather than a
// ban: it applies before what the plugin composes, so a plugin that wants an
// OpenAI-shaped header sets it and wins. This is how the openai plugin keeps
// serving its own organization and project.
func TestInitOptsOverrideTheIdentityScrub(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "sk-must-not-leak")
	t.Setenv("OPENAI_ORG_ID", "org-must-not-leak")
	t.Setenv("OPENAI_PROJECT_ID", "proj-must-not-leak")

	url, lastHeader := headerRecordingServer(t)
	o := &OpenAICompatible{
		Provider: "testprovider",
		APIKey:   "provider-key",
		BaseURL:  url,
		Opts: []option.RequestOption{
			option.WithOrganization("org-chosen"),
			option.WithProject("proj-chosen"),
		},
	}
	o.Init(context.Background())
	generateOnce(t, o)

	got := lastHeader()
	if org := got.Get("OpenAI-Organization"); org != "org-chosen" {
		t.Errorf("OpenAI-Organization = %q, want the configured organization", org)
	}
	if project := got.Get("OpenAI-Project"); project != "proj-chosen" {
		t.Errorf("OpenAI-Project = %q, want the configured project", project)
	}
	if auth := got.Get("Authorization"); auth != "Bearer provider-key" {
		t.Errorf("Authorization = %q, want the plugin's own key", auth)
	}
}

// TestClientForKeyKeepsTheIdentityScrub pins the scrub on the second place a
// client is built. A per-request key override clones the plugin's options, so
// the scrub has to live in them rather than only in the client Init makes.
func TestClientForKeyKeepsTheIdentityScrub(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "sk-must-not-leak")
	t.Setenv("OPENAI_ORG_ID", "org-must-not-leak")
	t.Setenv("OPENAI_PROJECT_ID", "proj-must-not-leak")

	url, lastHeader := headerRecordingServer(t)
	o := &OpenAICompatible{Provider: "testprovider", APIKey: "provider-key", BaseURL: url}
	o.Init(context.Background())

	client := o.clientForKey("request-key")
	if _, err := client.Chat.Completions.New(context.Background(), openai.ChatCompletionNewParams{
		Model:    "m",
		Messages: []openai.ChatCompletionMessageParamUnion{openai.UserMessage("hi")},
	}); err != nil {
		t.Fatalf("Completions.New() error = %v", err)
	}

	got := lastHeader()
	if auth := got.Get("Authorization"); auth != "Bearer request-key" {
		t.Errorf("Authorization = %q, want the per-request key", auth)
	}
	assertHeaderAbsent(t, got, "OpenAI-Organization")
	assertHeaderAbsent(t, got, "OpenAI-Project")
}

// TestSDKModelsCountReasoningApart pins that every path to a model whose
// config is the SDK's request type reads usage by the plugin's
// SeparateReasoningTokens. A response with no total_tokens leaves nothing
// else to decide by, so a path that drops the flag subtracts reasoning the
// provider counted apart from the completion.
func TestSDKModelsCountReasoningApart(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{
			"id":"c1","object":"chat.completion","created":1,"model":"m",
			"choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],
			"usage":{"prompt_tokens":10,"completion_tokens":7,"completion_tokens_details":{"reasoning_tokens":5}}
		}`)
	}))
	t.Cleanup(server.Close)
	o := &OpenAICompatible{Provider: "testprovider", APIKey: "stub", BaseURL: server.URL, SeparateReasoningTokens: true}
	o.Init(context.Background())

	for name, m := range map[string]api.Action{
		"NewModel":           o.NewModel("m", ai.ModelOptions{}),
		"ResolveAction":      o.ResolveAction(api.ActionTypeModel, "m"),
		"ResolveModelAction": ResolveModelAction(o, api.ActionTypeModel, "m", func(string) ai.ModelOptions { return ai.ModelOptions{} }),
	} {
		t.Run(name, func(t *testing.T) {
			resp, err := m.(*ai.ModelAction).Generate(context.Background(), &ai.ModelRequest{Messages: []*ai.Message{ai.NewUserTextMessage("hi")}}, nil)
			if err != nil {
				t.Fatalf("Generate() error = %v", err)
			}
			if got := resp.Usage.OutputTokens; got != 7 {
				t.Errorf("OutputTokens = %d, want 7, the reasoning counted apart", got)
			}
		})
	}
}

// TestListActionsWarnsOncePerFailingStreak pins that a listing failure warns
// once, each repeat logs at debug level instead, and a success re-arms the
// warning.
func TestListActionsWarnsOncePerFailingStreak(t *testing.T) {
	fail := true
	o := &OpenAICompatible{
		Provider: "test",
		ListModels: func(context.Context, *openai.Client) ([]string, error) {
			if fail {
				return nil, errors.New("listing broke")
			}
			return []string{"m1"}, nil
		},
	}
	var logged bytes.Buffer
	handler := slog.NewTextHandler(&logged, &slog.HandlerOptions{Level: slog.LevelDebug})
	ctx := logger.WithContext(context.Background(), slog.New(handler))
	list := func() []api.ActionDesc {
		logged.Reset()
		return listActions(ctx, o, func(id string) api.ActionDesc { return api.ActionDesc{Name: id} })
	}
	check := func(step string, warns, debugs int) {
		t.Helper()
		log := logged.String()
		if got := strings.Count(log, "level=WARN"); got != warns {
			t.Errorf("%s: %d warn records, want %d; log %q", step, got, warns, log)
		}
		if got := strings.Count(log, "level=DEBUG"); got != debugs {
			t.Errorf("%s: %d debug records, want %d; log %q", step, got, debugs, log)
		}
		if warns+debugs > 0 && strings.Count(log, "listing broke") != warns+debugs {
			t.Errorf("%s: log %q does not carry the listing error on every record", step, log)
		}
	}

	if got := list(); len(got) != 0 {
		t.Fatalf("first failure listed %v, want nothing", got)
	}
	check("first failure", 1, 0)
	for i := range 2 {
		list()
		check(fmt.Sprintf("repeat failure %d", i+1), 0, 1)
	}
	fail = false
	if got := list(); len(got) != 1 {
		t.Fatalf("success listed %v, want m1", got)
	}
	check("success", 0, 0)
	fail = true
	list()
	check("failure after a success", 1, 0)
}

// TestListActionsCancelledRequestDoesNotWarn pins that a listing that fails
// because its context was cancelled logs at debug level and leaves the warning
// armed for a real failure.
func TestListActionsCancelledRequestDoesNotWarn(t *testing.T) {
	o := &OpenAICompatible{
		Provider: "test",
		ListModels: func(ctx context.Context, _ *openai.Client) ([]string, error) {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			return nil, errors.New("listing broke")
		},
	}
	var logged bytes.Buffer
	handler := slog.NewTextHandler(&logged, &slog.HandlerOptions{Level: slog.LevelDebug})
	base := logger.WithContext(context.Background(), slog.New(handler))
	desc := func(id string) api.ActionDesc { return api.ActionDesc{Name: id} }

	cancelled, cancel := context.WithCancel(base)
	cancel()
	listActions(cancelled, o, desc)
	if log := logged.String(); strings.Contains(log, "level=WARN") || !strings.Contains(log, "level=DEBUG") {
		t.Errorf("cancelled listing logged %q, want one debug record and no warning", log)
	}

	logged.Reset()
	listActions(base, o, desc)
	if log := logged.String(); !strings.Contains(log, "level=WARN") {
		t.Errorf("failure after a cancelled listing logged %q, want a warning", log)
	}
}

// TestListActionsExpiredDeadlineWarns pins that a listing that fails because
// its deadline passed warns, so a hung endpoint is not silent.
func TestListActionsExpiredDeadlineWarns(t *testing.T) {
	o := &OpenAICompatible{
		Provider: "test",
		ListModels: func(ctx context.Context, _ *openai.Client) ([]string, error) {
			return nil, ctx.Err()
		},
	}
	var logged bytes.Buffer
	handler := slog.NewTextHandler(&logged, &slog.HandlerOptions{Level: slog.LevelDebug})
	base := logger.WithContext(context.Background(), slog.New(handler))

	expired, cancel := context.WithDeadline(base, time.Now().Add(-time.Second))
	defer cancel()
	listActions(expired, o, func(id string) api.ActionDesc { return api.ActionDesc{Name: id} })
	if log := logged.String(); !strings.Contains(log, "level=WARN") || !strings.Contains(log, context.DeadlineExceeded.Error()) {
		t.Errorf("listing past its deadline logged %q, want a warning carrying the deadline error", log)
	}
}
