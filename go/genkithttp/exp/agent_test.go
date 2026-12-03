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

package exp_test

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync/atomic"
	"testing"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/ai"
	aix "github.com/genkit-ai/genkit-go/v2/ai/exp"
	"github.com/genkit-ai/genkit-go/v2/ai/exp/localstore"
	"github.com/genkit-ai/genkit-go/v2/core/status"
	"github.com/genkit-ai/genkit-go/v2/core/x/streaming"
	genkitx "github.com/genkit-ai/genkit-go/v2/exp"
	"github.com/genkit-ai/genkit-go/v2/genkithttp"
	genkithttpx "github.com/genkit-ai/genkit-go/v2/genkithttp/exp"
)

type agentHTTPResult struct {
	FinishReason string          `json:"finishReason"`
	SessionID    string          `json:"sessionId"`
	SnapshotID   string          `json:"snapshotId"`
	Message      *ai.Message     `json:"message"`
	State        json.RawMessage `json:"state"`
	Error        *struct {
		Status  string         `json:"status"`
		Message string         `json:"message"`
		Details map[string]any `json:"details"`
	} `json:"error"`
}

type snapshotHTTPResult struct {
	SnapshotID string          `json:"snapshotId"`
	SessionID  string          `json:"sessionId"`
	Status     string          `json:"status"`
	State      json.RawMessage `json:"state"`
}

// nonAbortableStore wraps a SessionStore without exposing SnapshotSubscriber,
// so agents using it have getSnapshot/waitForSnapshot but no abort companion.
type nonAbortableStore[S any] struct {
	inner aix.SessionStore[S]
}

func (s *nonAbortableStore[S]) GetSnapshot(ctx context.Context, snapshotID string) (*aix.SessionSnapshot[S], error) {
	return s.inner.GetSnapshot(ctx, snapshotID)
}
func (s *nonAbortableStore[S]) GetLatestSnapshot(ctx context.Context, sessionID string) (*aix.SessionSnapshot[S], error) {
	return s.inner.GetLatestSnapshot(ctx, sessionID)
}
func (s *nonAbortableStore[S]) SaveSnapshot(ctx context.Context, snapshotID string, fn func(existing *aix.SessionSnapshot[S]) (*aix.SessionSnapshot[S], error)) (*aix.SessionSnapshot[S], error) {
	return s.inner.SaveSnapshot(ctx, snapshotID, fn)
}

func routePatterns(routes []genkithttp.Route) []string {
	out := make([]string, len(routes))
	for i, r := range routes {
		out[i] = r.Pattern()
	}
	return out
}

func TestHandleAgent_RoutesAndOptions(t *testing.T) {
	g := genkit.MustInit(context.Background(), genkit.WithExperimental())
	genkit.DefineModel(g, "test/echo", &ai.ModelOptions{Supports: &ai.ModelSupports{Multiturn: true}},
		func(ctx context.Context, req *ai.ModelRequest, _ any, cb ai.ModelStreamCallback) (*ai.ModelResponse, error) {
			return &ai.ModelResponse{
				Message:      ai.NewModelTextMessage("ok"),
				FinishReason: ai.FinishReasonStop,
			}, nil
		})

	clientAgent := genkitx.DefineAgent[any](g, "clientAgent", aix.InlinePrompt{ai.WithModelName("test/echo")})

	abortableStore, err := localstore.NewFileSessionStore[any](t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	serverAgent := genkitx.DefineAgent(g, "serverAgent", aix.InlinePrompt{ai.WithModelName("test/echo")},
		aix.WithSessionStore(abortableStore))

	nonAbortAgent := genkitx.DefineAgent(g, "nonAbortAgent", aix.InlinePrompt{ai.WithModelName("test/echo")},
		aix.WithSessionStore[any](&nonAbortableStore[any]{inner: localstore.NewInMemorySessionStore[any]()}))

	t.Run("client-managed registers turn route only", func(t *testing.T) {
		m := genkithttp.NewMux()
		genkithttpx.HandleAgent(m, clientAgent)

		want := []string{"POST /clientAgent"}
		if got := routePatterns(m.Routes()); !slices.Equal(got, want) {
			t.Errorf("routes = %v, want %v", got, want)
		}
	})

	t.Run("abortable store-backed registers turn + all companions", func(t *testing.T) {
		m := genkithttp.NewMux(genkithttp.WithBasePath("/api"))
		genkithttpx.HandleAgent(m, serverAgent)

		want := []string{
			"POST /api/serverAgent",
			"POST /api/serverAgent/getSnapshot",
			"POST /api/serverAgent/waitForSnapshot",
			"POST /api/serverAgent/abort",
		}
		if got := routePatterns(m.Routes()); !slices.Equal(got, want) {
			t.Errorf("routes = %v, want %v", got, want)
		}
	})

	t.Run("non-abortable store-backed omits abort route", func(t *testing.T) {
		m := genkithttp.NewMux()
		genkithttpx.HandleAgent(m, nonAbortAgent)

		want := []string{
			"POST /nonAbortAgent",
			"POST /nonAbortAgent/getSnapshot",
			"POST /nonAbortAgent/waitForSnapshot",
		}
		if got := routePatterns(m.Routes()); !slices.Equal(got, want) {
			t.Errorf("routes = %v, want %v", got, want)
		}
	})

	t.Run("Hide options and WithPath control mounted routes", func(t *testing.T) {
		m := genkithttp.NewMux()
		genkithttpx.HandleAgent(m, serverAgent,
			genkithttpx.WithPath("/chat"),
			genkithttpx.HideGetSnapshot(),
			genkithttpx.HideWaitForSnapshot(),
		)
		want := []string{"POST /chat", "POST /chat/abort"}
		if got := routePatterns(m.Routes()); !slices.Equal(got, want) {
			t.Errorf("routes = %v, want %v", got, want)
		}

		m2 := genkithttp.NewMux()
		genkithttpx.HandleAgent(m2, serverAgent,
			genkithttpx.WithPath("/"),
			genkithttpx.HideAbort(),
		)
		want2 := []string{"POST /", "POST /getSnapshot", "POST /waitForSnapshot"}
		if got := routePatterns(m2.Routes()); !slices.Equal(got, want2) {
			t.Errorf("root routes = %v, want %v", got, want2)
		}
	})

	t.Run("WithRouteOptions applies StreamManager only to turn route", func(t *testing.T) {
		sm := streaming.NewInMemoryStreamManager()
		defer sm.Close()

		m := genkithttp.NewMux()
		genkithttpx.HandleAgent(m, serverAgent,
			genkithttpx.WithRouteOptions(
				genkithttp.WithStreamManager(sm),
				genkithttp.WithHeartbeat(0),
			),
		)

		// Primary turn route receives X-Genkit-Stream-Id on SSE.
		turnReq := httptest.NewRequest(http.MethodPost, "/serverAgent?stream=true",
			strings.NewReader(`{"data":{"message":{"role":"user","content":[{"text":"hi"}]}}}`))
		wTurn := httptest.NewRecorder()
		m.ServeHTTP(wTurn, turnReq)
		if wTurn.Code != http.StatusOK {
			t.Fatalf("turn status = %d, body = %s", wTurn.Code, wTurn.Body.String())
		}
		if wTurn.Header().Get(genkithttp.HeaderStreamID) == "" {
			t.Error("expected X-Genkit-Stream-Id on primary turn route")
		}

		// Companion route does NOT open a durable stream.
		snapReq := httptest.NewRequest(http.MethodPost, "/serverAgent/getSnapshot?stream=true",
			strings.NewReader(`{"data":{"snapshotId":"nope"}}`))
		wSnap := httptest.NewRecorder()
		m.ServeHTTP(wSnap, snapReq)
		if wSnap.Header().Get(genkithttp.HeaderStreamID) != "" {
			t.Errorf("companion route unexpectedly set X-Genkit-Stream-Id = %q", wSnap.Header().Get(genkithttp.HeaderStreamID))
		}
	})
}

type ctxRecordingStore struct {
	inner       *localstore.InMemorySessionStore[any]
	key         genkit.ContextKey[string]
	lastSaveUID atomic.Value
	lastGetUID  atomic.Value
}

func (s *ctxRecordingStore) SaveSnapshot(ctx context.Context, snapshotID string, fn func(existing *aix.SessionSnapshot[any]) (*aix.SessionSnapshot[any], error)) (*aix.SessionSnapshot[any], error) {
	if uid, ok := s.key.FromContext(ctx); ok {
		s.lastSaveUID.Store(uid)
	}
	return s.inner.SaveSnapshot(ctx, snapshotID, fn)
}

func (s *ctxRecordingStore) GetSnapshot(ctx context.Context, snapshotID string) (*aix.SessionSnapshot[any], error) {
	if uid, ok := s.key.FromContext(ctx); ok {
		s.lastGetUID.Store(uid)
	}
	return s.inner.GetSnapshot(ctx, snapshotID)
}

func (s *ctxRecordingStore) GetLatestSnapshot(ctx context.Context, sessionID string) (*aix.SessionSnapshot[any], error) {
	return s.inner.GetLatestSnapshot(ctx, sessionID)
}

func TestHandleAgent_EndToEndLifecycleAndAuth(t *testing.T) {
	g := genkit.MustInit(context.Background(), genkit.WithExperimental())
	var modelCalls atomic.Int64
	userKey := genkit.NewContextKey[string]("uid")

	recStore := &ctxRecordingStore{
		inner: localstore.NewInMemorySessionStore[any](),
		key:   userKey,
	}

	genkit.DefineModel(g, "test/echo", &ai.ModelOptions{Supports: &ai.ModelSupports{Multiturn: true}},
		func(ctx context.Context, req *ai.ModelRequest, _ any, cb ai.ModelStreamCallback) (*ai.ModelResponse, error) {
			modelCalls.Add(1)
			last := req.Messages[len(req.Messages)-1]
			if last.Role == ai.RoleUser && strings.Contains(last.Text(), "fail") {
				return nil, status.Errorf(status.ErrResourceExhausted, "model on fire")
			}
			uid, _ := userKey.FromContext(ctx)
			if cb != nil {
				_ = cb(ctx, &ai.ModelResponseChunk{Content: []*ai.Part{ai.NewTextPart("chunk")}})
			}
			return &ai.ModelResponse{
				Message:      ai.NewModelTextMessage(fmt.Sprintf("echo %d (%s)", len(req.Messages), uid)),
				FinishReason: ai.FinishReasonStop,
			}, nil
		})

	clientAgent := genkitx.DefineAgent[any](g, "agentClient", aix.InlinePrompt{ai.WithModelName("test/echo")})

	fileStore, err := localstore.NewFileSessionStore[any](t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	serverAgent := genkitx.DefineAgent(g, "agentServer", aix.InlinePrompt{ai.WithModelName("test/echo")},
		aix.WithSessionStore(fileStore))
	ctxAgent := genkitx.DefineAgent(g, "agentCtx", aix.InlinePrompt{ai.WithModelName("test/echo")},
		aix.WithSessionStore[any](recStore))

	apiMux := genkithttp.NewMux(genkithttp.WithBasePath("/api"))
	genkithttpx.HandleAgent(apiMux, clientAgent)
	genkithttpx.HandleAgent(apiMux, serverAgent)
	genkithttpx.HandleAgent(apiMux, ctxAgent)

	// Wrapping Mux with auth middleware protects turn AND all companion routes.
	requireAuth := func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			tok := r.Header.Get("Authorization")
			if !strings.HasPrefix(tok, "Bearer ") {
				genkithttp.WriteError(w, status.PublicErrorf(status.ErrUnauthenticated, "sign in required"))
				return
			}
			uid := strings.TrimPrefix(tok, "Bearer ")
			next.ServeHTTP(w, r.WithContext(userKey.WithValue(r.Context(), uid)))
		})
	}
	handler := requireAuth(apiMux)

	post := func(t *testing.T, path, body, token string, stream bool) (int, http.Header, string) {
		t.Helper()
		req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(body))
		if token != "" {
			req.Header.Set("Authorization", "Bearer "+token)
		}
		if stream {
			req.Header.Set("Accept", "text/event-stream")
		}
		w := httptest.NewRecorder()
		handler.ServeHTTP(w, req)
		resp := w.Result()
		b, _ := io.ReadAll(resp.Body)
		return resp.StatusCode, resp.Header, string(b)
	}

	parseResult := func(t *testing.T, body string) agentHTTPResult {
		t.Helper()
		var env struct {
			Result agentHTTPResult `json:"result"`
		}
		if err := json.Unmarshal([]byte(body), &env); err != nil {
			t.Fatalf("unmarshal %q: %v", body, err)
		}
		return env.Result
	}

	parseSnapshot := func(t *testing.T, body string) snapshotHTTPResult {
		t.Helper()
		var env struct {
			Result snapshotHTTPResult `json:"result"`
		}
		if err := json.Unmarshal([]byte(body), &env); err != nil {
			t.Fatalf("unmarshal %q: %v", body, err)
		}
		return env.Result
	}

	turn := func(text string) string {
		return `{"data":{"message":{"role":"user","content":[{"text":"` + text + `"}]}}}`
	}
	turnWithInit := func(text, init string) string {
		return `{"data":{"message":{"role":"user","content":[{"text":"` + text + `"}]}},"init":` + init + `}`
	}

	t.Run("auth middleware protects turn and all companion routes", func(t *testing.T) {
		for _, path := range []string{
			"/api/agentServer",
			"/api/agentServer/getSnapshot",
			"/api/agentServer/waitForSnapshot",
			"/api/agentServer/abort",
		} {
			code, _, body := post(t, path, `{"data":{}}`, "", false)
			if code != http.StatusUnauthorized {
				t.Errorf("%s without auth: status = %d, want 401; body = %s", path, code, body)
			}
		}
	})

	t.Run("client-managed conversation resumes across requests with auth context", func(t *testing.T) {
		code, _, body := post(t, "/api/agentClient", turn("hello"), "alice", false)
		if code != http.StatusOK {
			t.Fatalf("status = %d, body = %s", code, body)
		}
		res := parseResult(t, body)
		if res.Message.Text() != "echo 1 (alice)" || len(res.State) == 0 {
			t.Fatalf("unexpected first turn: %+v", res)
		}

		code, _, body = post(t, "/api/agentClient", turnWithInit("again", `{"state":`+string(res.State)+`}`), "alice", false)
		if code != http.StatusOK {
			t.Fatalf("resume status = %d, body = %s", code, body)
		}
		res2 := parseResult(t, body)
		if res2.Message.Text() != "echo 3 (alice)" {
			t.Errorf("resumed message = %q, want %q", res2.Message.Text(), "echo 3 (alice)")
		}
	})

	t.Run("server-managed detached turn, getSnapshot, waitForSnapshot, abort, and redaction", func(t *testing.T) {
		t.Setenv("GENKIT_ENV", "prod")

		// Failure redaction on served turn & snapshot.
		code, _, body := post(t, "/api/agentServer", turn("fail"), "bob", false)
		if code != http.StatusOK {
			t.Fatalf("fail turn status = %d, body = %s", code, body)
		}
		failed := parseResult(t, body)
		if failed.Error == nil || failed.Error.Status != "RESOURCE_EXHAUSTED" {
			t.Fatalf("error = %+v, want RESOURCE_EXHAUSTED", failed.Error)
		}
		if strings.Contains(failed.Error.Message, "model on fire") {
			t.Errorf("turn output leaked internal error: %q", failed.Error.Message)
		}
		_, _, snapBody := post(t, "/api/agentServer/getSnapshot", `{"data":{"snapshotId":"`+failed.SnapshotID+`"}}`, "bob", false)
		if strings.Contains(snapBody, "model on fire") || !strings.Contains(snapBody, "RESOURCE_EXHAUSTED") {
			t.Errorf("getSnapshot leaked internal error: %s", snapBody)
		}

		// Detached turn followed via waitForSnapshot and abort (no-op on terminal).
		code, _, body = post(t, "/api/agentServer",
			`{"data":{"detach":true,"message":{"role":"user","content":[{"text":"work"}]}}}`, "bob", false)
		if code != http.StatusOK {
			t.Fatalf("detach status = %d, body = %s", code, body)
		}
		det := parseResult(t, body)
		if det.FinishReason != "detached" || det.SnapshotID == "" {
			t.Fatalf("detached = %+v", det)
		}

		code, _, body = post(t, "/api/agentServer/waitForSnapshot", `{"data":{"snapshotId":"`+det.SnapshotID+`"}}`, "bob", false)
		if code != http.StatusOK {
			t.Fatalf("waitForSnapshot status = %d, body = %s", code, body)
		}
		snap := parseSnapshot(t, body)
		if snap.Status != "completed" {
			t.Errorf("waitForSnapshot status = %q, want completed", snap.Status)
		}

		code, _, body = post(t, "/api/agentServer/abort", `{"data":{"snapshotId":"`+det.SnapshotID+`"}}`, "bob", false)
		if code != http.StatusOK {
			t.Fatalf("abort status = %d, body = %s", code, body)
		}
		if got := parseSnapshot(t, body).Status; got != "completed" {
			t.Errorf("abort terminal status = %q, want completed", got)
		}
	})

	t.Run("streaming turn delivers chunks and trace headers", func(t *testing.T) {
		code, hdr, body := post(t, "/api/agentClient", turn("stream"), "carol", true)
		if code != http.StatusOK {
			t.Fatalf("status = %d, body = %s", code, body)
		}
		if hdr.Get(genkithttp.HeaderTraceID) == "" || hdr.Get(genkithttp.HeaderSpanID) == "" {
			t.Error("missing trace/span headers on streaming agent turn")
		}
		if !strings.Contains(body, "modelChunk") || !strings.Contains(body, `"result"`) {
			t.Errorf("unexpected SSE body: %s", body)
		}
	})

	t.Run("auth context propagates into SessionStore Save and Get", func(t *testing.T) {
		code, _, body := post(t, "/api/agentCtx", turn("store-check"), "dana", false)
		if code != http.StatusOK {
			t.Fatalf("turn status = %d, body = %s", code, body)
		}
		res := parseResult(t, body)
		if got, _ := recStore.lastSaveUID.Load().(string); got != "dana" {
			t.Errorf("SessionStore.Save saw uid = %q, want dana", got)
		}

		code, _, body = post(t, "/api/agentCtx/getSnapshot", `{"data":{"snapshotId":"`+res.SnapshotID+`"}}`, "dana", false)
		if code != http.StatusOK {
			t.Fatalf("getSnapshot status = %d, body = %s", code, body)
		}
		if got, _ := recStore.lastGetUID.Load().(string); got != "dana" {
			t.Errorf("SessionStore.Get saw uid = %q, want dana", got)
		}
	})
}

func TestHandleAgent_Panics(t *testing.T) {
	g := genkit.MustInit(context.Background(), genkit.WithExperimental())
	genkit.DefineModel(g, "test/echo", &ai.ModelOptions{},
		func(ctx context.Context, req *ai.ModelRequest, _ any, _ ai.ModelStreamCallback) (*ai.ModelResponse, error) {
			return &ai.ModelResponse{Message: ai.NewModelTextMessage("ok"), FinishReason: ai.FinishReasonStop}, nil
		})
	agent := genkitx.DefineAgent[any](g, "a", aix.InlinePrompt{ai.WithModelName("test/echo")})

	cases := []struct {
		name string
		fn   func()
	}{
		{"nil mux", func() { genkithttpx.HandleAgent(nil, agent) }},
		{"nil agent", func() { genkithttpx.HandleAgent[any](genkithttp.NewMux(), nil) }},
		{"invalid path", func() { genkithttpx.HandleAgent(genkithttp.NewMux(), agent, genkithttpx.WithPath("bad")) }},
		{"trailing slash path", func() { genkithttpx.HandleAgent(genkithttp.NewMux(), agent, genkithttpx.WithPath("/bad/")) }},
		{"duplicate mount", func() {
			m := genkithttp.NewMux()
			genkithttpx.HandleAgent(m, agent)
			genkithttpx.HandleAgent(m, agent)
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			defer func() {
				if r := recover(); r == nil {
					t.Fatalf("expected panic for %s", tc.name)
				}
			}()
			tc.fn()
		})
	}
}
