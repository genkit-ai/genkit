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

package genkithttpx_test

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
	genkitx "github.com/genkit-ai/genkit-go/v2/exp"
	"github.com/genkit-ai/genkit-go/v2/exp/localstore"
	"github.com/genkit-ai/genkit-go/v2/genkithttp"
	genkithttpx "github.com/genkit-ai/genkit-go/v2/genkithttp/exp"
	"github.com/genkit-ai/genkit-go/v2/status"
)

type agentHTTPResult struct {
	FinishReason string          `json:"finishReason"`
	SessionID    string          `json:"sessionId"`
	SnapshotID   string          `json:"snapshotId"`
	Message      *genkit.Message `json:"message"`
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
	inner genkitx.SessionStore[S]
}

func (s *nonAbortableStore[S]) GetSnapshot(ctx context.Context, snapshotID string) (*genkitx.SessionSnapshot[S], error) {
	return s.inner.GetSnapshot(ctx, snapshotID)
}
func (s *nonAbortableStore[S]) GetLatestSnapshot(ctx context.Context, sessionID string) (*genkitx.SessionSnapshot[S], error) {
	return s.inner.GetLatestSnapshot(ctx, sessionID)
}
func (s *nonAbortableStore[S]) SaveSnapshot(ctx context.Context, snapshotID string, fn func(existing *genkitx.SessionSnapshot[S]) (*genkitx.SessionSnapshot[S], error)) (*genkitx.SessionSnapshot[S], error) {
	return s.inner.SaveSnapshot(ctx, snapshotID, fn)
}

// Every typed agent satisfies the interface AgentRoutes takes.
var _ genkithttpx.Agent = (*genkitx.Agent[struct{}])(nil)

func routePatterns(routes []genkithttpx.Route) []string {
	out := make([]string, len(routes))
	for i, r := range routes {
		out[i] = r.Pattern()
	}
	return out
}

func mount(mux *http.ServeMux, routes []genkithttpx.Route) {
	for _, rt := range routes {
		mux.Handle(rt.Pattern(), rt.Handler)
	}
}

func TestAgentRoutes(t *testing.T) {
	g := genkit.MustInit(context.Background(), genkit.WithExperimental())
	genkit.DefineModel(g, "test/echo", &genkit.ModelOptions{Supports: &genkit.ModelSupports{Multiturn: true}},
		func(ctx context.Context, req *genkit.ModelRequest, _ any, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			return &genkit.ModelResponse{
				Message:      genkit.NewModelTextMessage("ok"),
				FinishReason: genkit.FinishReasonStop,
			}, nil
		})

	clientAgent := genkitx.DefineAgent[any](g, "clientAgent", genkitx.InlinePrompt{genkit.WithModelName("test/echo")})

	abortableStore, err := localstore.NewFileSessionStore[any](t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	serverAgent := genkitx.DefineAgent(g, "serverAgent", genkitx.InlinePrompt{genkit.WithModelName("test/echo")},
		genkitx.WithSessionStore(abortableStore))

	nonAbortAgent := genkitx.DefineAgent(g, "nonAbortAgent", genkitx.InlinePrompt{genkit.WithModelName("test/echo")},
		genkitx.WithSessionStore[any](&nonAbortableStore[any]{inner: localstore.NewInMemorySessionStore[any]()}))

	t.Run("client-managed has the turn route only", func(t *testing.T) {
		want := []string{"POST /clientAgent"}
		if got := routePatterns(genkithttpx.AgentRoutes("/clientAgent", clientAgent)); !slices.Equal(got, want) {
			t.Errorf("routes = %v, want %v", got, want)
		}
	})

	t.Run("abortable store has the turn route and all companions with kinds", func(t *testing.T) {
		routes := genkithttpx.AgentRoutes("/api/serverAgent", serverAgent)
		want := []string{
			"POST /api/serverAgent",
			"POST /api/serverAgent/getSnapshot",
			"POST /api/serverAgent/waitForSnapshot",
			"POST /api/serverAgent/abort",
		}
		if got := routePatterns(routes); !slices.Equal(got, want) {
			t.Errorf("routes = %v, want %v", got, want)
		}
		wantKinds := []genkithttpx.RouteKind{
			genkithttpx.RouteKindTurn,
			genkithttpx.RouteKindGetSnapshot,
			genkithttpx.RouteKindWaitForSnapshot,
			genkithttpx.RouteKindAbort,
		}
		gotKinds := make([]genkithttpx.RouteKind, len(routes))
		for i, r := range routes {
			gotKinds[i] = r.Kind
			if r.Handler == nil || r.Handler.Action() == nil {
				t.Errorf("route %d missing concrete Handler/Action", i)
			}
		}
		if !slices.Equal(gotKinds, wantKinds) {
			t.Errorf("kinds = %v, want %v", gotKinds, wantKinds)
		}
	})

	t.Run("non-abortable store has no abort route", func(t *testing.T) {
		want := []string{
			"POST /nonAbortAgent",
			"POST /nonAbortAgent/getSnapshot",
			"POST /nonAbortAgent/waitForSnapshot",
		}
		if got := routePatterns(genkithttpx.AgentRoutes("/nonAbortAgent", nonAbortAgent)); !slices.Equal(got, want) {
			t.Errorf("routes = %v, want %v", got, want)
		}
	})

	t.Run("root path matches only the root on a ServeMux", func(t *testing.T) {
		routes := genkithttpx.AgentRoutes("/", serverAgent)
		want := []string{"POST /{$}", "POST /getSnapshot", "POST /waitForSnapshot", "POST /abort"}
		if got := routePatterns(routes); !slices.Equal(got, want) {
			t.Errorf("routes = %v, want %v", got, want)
		}
		mux := http.NewServeMux()
		mount(mux, routes)
		w := httptest.NewRecorder()
		mux.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/other", strings.NewReader(`{"data":{}}`)))
		if w.Code != http.StatusNotFound {
			t.Errorf("POST /other status = %d, want 404", w.Code)
		}
	})

	t.Run("stream manager applies to the turn route only", func(t *testing.T) {
		sm := genkitx.NewInMemoryStreamManager()
		defer sm.Close()

		mux := http.NewServeMux()
		mount(mux, genkithttpx.AgentRoutes("/serverAgent", serverAgent, genkithttpx.WithStreamManager(sm)))

		turnReq := httptest.NewRequest(http.MethodPost, "/serverAgent?stream=true",
			strings.NewReader(`{"data":{"message":{"role":"user","content":[{"text":"hi"}]}}}`))
		turnReq.Header.Set("Content-Type", "application/json")
		wTurn := httptest.NewRecorder()
		mux.ServeHTTP(wTurn, turnReq)
		if wTurn.Code != http.StatusOK {
			t.Fatalf("turn status = %d, body = %s", wTurn.Code, wTurn.Body.String())
		}
		if wTurn.Header().Get(genkithttpx.HeaderStreamID) == "" {
			t.Error("expected X-Genkit-Stream-Id on the turn route")
		}

		snapReq := httptest.NewRequest(http.MethodPost, "/serverAgent/getSnapshot?stream=true",
			strings.NewReader(`{"data":{"snapshotId":"nope"}}`))
		snapReq.Header.Set("Content-Type", "application/json")
		wSnap := httptest.NewRecorder()
		mux.ServeHTTP(wSnap, snapReq)
		if got := wSnap.Header().Get(genkithttpx.HeaderStreamID); got != "" {
			t.Errorf("companion route set X-Genkit-Stream-Id = %q, want none", got)
		}
	})
}

// uidCtxKey carries the user that test middleware authenticated.
type uidCtxKey struct{}

type ctxRecordingStore struct {
	inner       *localstore.InMemorySessionStore[any]
	lastSaveUID atomic.Value
	lastGetUID  atomic.Value
}

func (s *ctxRecordingStore) SaveSnapshot(ctx context.Context, snapshotID string, fn func(existing *genkitx.SessionSnapshot[any]) (*genkitx.SessionSnapshot[any], error)) (*genkitx.SessionSnapshot[any], error) {
	if uid, ok := ctx.Value(uidCtxKey{}).(string); ok {
		s.lastSaveUID.Store(uid)
	}
	return s.inner.SaveSnapshot(ctx, snapshotID, fn)
}

func (s *ctxRecordingStore) GetSnapshot(ctx context.Context, snapshotID string) (*genkitx.SessionSnapshot[any], error) {
	if uid, ok := ctx.Value(uidCtxKey{}).(string); ok {
		s.lastGetUID.Store(uid)
	}
	return s.inner.GetSnapshot(ctx, snapshotID)
}

func (s *ctxRecordingStore) GetLatestSnapshot(ctx context.Context, sessionID string) (*genkitx.SessionSnapshot[any], error) {
	return s.inner.GetLatestSnapshot(ctx, sessionID)
}

func TestAgentRoutes_EndToEndLifecycleAndAuth(t *testing.T) {
	g := genkit.MustInit(context.Background(), genkit.WithExperimental())
	var modelCalls atomic.Int64

	recStore := &ctxRecordingStore{
		inner: localstore.NewInMemorySessionStore[any](),
	}

	genkit.DefineModel(g, "test/echo", &genkit.ModelOptions{Supports: &genkit.ModelSupports{Multiturn: true}},
		func(ctx context.Context, req *genkit.ModelRequest, _ any, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			modelCalls.Add(1)
			last := req.Messages[len(req.Messages)-1]
			if last.Role == genkit.RoleUser && strings.Contains(last.Text(), "fail") {
				return nil, status.Errorf(status.ErrResourceExhausted, "model on fire")
			}
			uid, _ := ctx.Value(uidCtxKey{}).(string)
			if cb != nil {
				_ = cb(ctx, &genkit.ModelResponseChunk{Content: []*genkit.Part{genkit.NewTextPart("chunk")}})
			}
			return &genkit.ModelResponse{
				Message:      genkit.NewModelTextMessage(fmt.Sprintf("echo %d (%s)", len(req.Messages), uid)),
				FinishReason: genkit.FinishReasonStop,
			}, nil
		})

	clientAgent := genkitx.DefineAgent[any](g, "agentClient", genkitx.InlinePrompt{genkit.WithModelName("test/echo")})

	fileStore, err := localstore.NewFileSessionStore[any](t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	serverAgent := genkitx.DefineAgent(g, "agentServer", genkitx.InlinePrompt{genkit.WithModelName("test/echo")},
		genkitx.WithSessionStore(fileStore))
	ctxAgent := genkitx.DefineAgent(g, "agentCtx", genkitx.InlinePrompt{genkit.WithModelName("test/echo")},
		genkitx.WithSessionStore[any](recStore))

	apiMux := http.NewServeMux()
	mount(apiMux, genkithttpx.AgentRoutes("/api/agentClient", clientAgent))
	mount(apiMux, genkithttpx.AgentRoutes("/api/agentServer", serverAgent))
	mount(apiMux, genkithttpx.AgentRoutes("/api/agentCtx", ctxAgent))

	// Wrapping the mux with auth middleware protects the turn and all companion routes.
	requireAuth := func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			tok := r.Header.Get("Authorization")
			if !strings.HasPrefix(tok, "Bearer ") {
				genkithttp.WriteError(w, status.PublicErrorf(status.ErrUnauthenticated, "sign in required"))
				return
			}
			uid := strings.TrimPrefix(tok, "Bearer ")
			next.ServeHTTP(w, r.WithContext(context.WithValue(r.Context(), uidCtxKey{}, uid)))
		})
	}
	handler := requireAuth(apiMux)

	post := func(t *testing.T, path, body, token string, stream bool) (int, http.Header, string) {
		t.Helper()
		req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(body))
		if body != "" {
			req.Header.Set("Content-Type", "application/json")
		}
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

	t.Run("unknown snapshot on streaming turn returns 404 before SSE headers", func(t *testing.T) {
		code, hdr, body := post(t, "/api/agentServer",
			turnWithInit("hello", `{"snapshotId":"does-not-exist"}`), "carol", true)
		if code != http.StatusNotFound {
			t.Fatalf("status = %d, want 404; body = %s", code, body)
		}
		if ct := hdr.Get("Content-Type"); strings.Contains(ct, "text/event-stream") {
			t.Errorf("Content-Type = %q; must not commit SSE on pre-stream unknown snapshot", ct)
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

func TestAgentRoutes_Panics(t *testing.T) {
	g := genkit.MustInit(context.Background(), genkit.WithExperimental())
	genkit.DefineModel(g, "test/echo", &genkit.ModelOptions{},
		func(ctx context.Context, req *genkit.ModelRequest, _ any, _ genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			return &genkit.ModelResponse{Message: genkit.NewModelTextMessage("ok"), FinishReason: genkit.FinishReasonStop}, nil
		})
	agent := genkitx.DefineAgent[any](g, "a", genkitx.InlinePrompt{genkit.WithModelName("test/echo")})

	cases := []struct {
		name string
		fn   func()
	}{
		{"nil agent", func() { genkithttpx.AgentRoutes("/a", nil) }},
		{"typed nil agent", func() { genkithttpx.AgentRoutes("/a", (*genkitx.Agent[any])(nil)) }},
		{"empty path", func() { genkithttpx.AgentRoutes("", agent) }},
		{"relative path", func() { genkithttpx.AgentRoutes("bad", agent) }},
		{"trailing slash", func() { genkithttpx.AgentRoutes("/bad/", agent) }},
		{"double slash", func() { genkithttpx.AgentRoutes("/a//b", agent) }},
		{"pattern wildcard", func() { genkithttpx.AgentRoutes("/a/{id}", agent) }},
		{"whitespace", func() { genkithttpx.AgentRoutes("/a b", agent) }},
		{"negative stream timeout", func() { genkithttpx.AgentRoutes("/a", agent, genkithttpx.WithStreamTimeout(-1)) }},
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
