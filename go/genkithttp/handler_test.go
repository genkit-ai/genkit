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

package genkithttp

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"go.opentelemetry.io/otel"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"go.opentelemetry.io/otel/trace"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/core"
	"github.com/genkit-ai/genkit-go/v2/core/api"
	corex "github.com/genkit-ai/genkit-go/v2/core/exp"
	"github.com/genkit-ai/genkit-go/v2/core/status"
	"github.com/genkit-ai/genkit-go/v2/internal/wire"
)

func newJSONPost(target, body string) *http.Request {
	req := httptest.NewRequest(http.MethodPost, target, strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	return req
}

func newJSONPostWithContext(ctx context.Context, target, body string) *http.Request {
	req := httptest.NewRequestWithContext(ctx, http.MethodPost, target, strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	return req
}

func decodeWireError(t *testing.T, body []byte) wire.Error {
	t.Helper()
	var e wire.Error
	if err := json.Unmarshal(body, &e); err != nil {
		t.Fatalf("error body %q is not a JSON wire error: %v", body, err)
	}
	return e
}

func TestNewHandler_PanicsOnInvalidArgs(t *testing.T) {
	g := genkit.MustInit(context.Background())
	flow := genkit.DefineFlow(g, "validFlow", func(ctx context.Context, in string) (string, error) {
		return in, nil
	})

	cases := []struct {
		name string
		fn   func()
	}{
		{"nil action", func() { NewHandler(nil) }},
		{"negative heartbeat", func() { NewHandler(flow, WithHeartbeat(-time.Second)) }},
		{"negative stream timeout", func() { NewHandler(flow, withStreamTimeout(-time.Second)) }},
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

func TestHandler_RequestDecodingAndHTTPCompliance(t *testing.T) {
	g := genkit.MustInit(context.Background())

	echoFlow := genkit.DefineFlow(g, "echo", func(ctx context.Context, in string) (string, error) {
		return "echo:" + in, nil
	})
	emptyFlow := genkit.DefineFlow(g, "empty", func(ctx context.Context, _ struct{}) (string, error) {
		return "ok", nil
	})

	t.Run("unary POST with valid JSON returns 200 and trace headers", func(t *testing.T) {
		h := NewHandler(echoFlow)
		req := httptest.NewRequest(http.MethodPost, "/echo", strings.NewReader(`{"data":"hello"}`))
		req.Header.Set("Content-Type", "application/json")
		w := httptest.NewRecorder()

		h.ServeHTTP(w, req)

		resp := w.Result()
		body, _ := io.ReadAll(resp.Body)
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d, want 200; body = %s", resp.StatusCode, body)
		}
		if ct := resp.Header.Get("Content-Type"); ct != "application/json" {
			t.Errorf("Content-Type = %q, want application/json", ct)
		}
		if resp.Header.Get(HeaderTraceID) == "" {
			t.Error("missing X-Genkit-Trace-Id header on unary response")
		}
		if resp.Header.Get(HeaderSpanID) == "" {
			t.Error("missing X-Genkit-Span-Id header on unary response")
		}
		var out struct {
			Result string `json:"result"`
		}
		if err := json.Unmarshal(body, &out); err != nil {
			t.Fatalf("unmarshal response %q: %v", body, err)
		}
		if out.Result != "echo:hello" {
			t.Errorf("result = %q, want %q", out.Result, "echo:hello")
		}
	})

	t.Run("chunked / HTTP2 request body (ContentLength == -1) decodes properly", func(t *testing.T) {
		h := NewHandler(echoFlow)
		req := httptest.NewRequest(http.MethodPost, "/echo", io.NopCloser(strings.NewReader(`{"data":"chunked-payload"}`)))
		req.Header.Set("Content-Type", "application/json")
		req.ContentLength = -1
		w := httptest.NewRecorder()

		h.ServeHTTP(w, req)

		resp := w.Result()
		body, _ := io.ReadAll(resp.Body)
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d, want 200; body = %s", resp.StatusCode, body)
		}
		if !strings.Contains(string(body), `"echo:chunked-payload"`) {
			t.Errorf("body = %q, want chunked payload decoded", body)
		}
	})

	t.Run("empty bodies succeed", func(t *testing.T) {
		h := NewHandler(emptyFlow)
		for _, tc := range []struct {
			name string
			body io.Reader
		}{
			{"nil body", nil},
			{"http.NoBody", http.NoBody},
			{"0-byte body", strings.NewReader("")},
		} {
			t.Run(tc.name, func(t *testing.T) {
				req := httptest.NewRequest(http.MethodPost, "/empty", tc.body)
				if tc.body == nil {
					req.Body = nil
				}
				w := httptest.NewRecorder()
				h.ServeHTTP(w, req)
				if w.Code != http.StatusOK {
					t.Errorf("status = %d, want 200; body = %s", w.Code, w.Body.String())
				}
			})
		}
	})

	t.Run("oversized body exceeding WithMaxBodyBytes returns 413", func(t *testing.T) {
		h := NewHandler(echoFlow, WithMaxBodyBytes(16))
		req := newJSONPost("/echo", `{"data":"this payload is way over 16 bytes"}`)
		w := httptest.NewRecorder()

		h.ServeHTTP(w, req)

		if w.Code != http.StatusRequestEntityTooLarge {
			t.Fatalf("status = %d, want 413; body = %s", w.Code, w.Body.String())
		}
		wireErr := decodeWireError(t, w.Body.Bytes())
		if wireErr.Status != status.InvalidArgument {
			t.Errorf("wire status = %q, want INVALID_ARGUMENT", wireErr.Status)
		}
	})

	t.Run("WithMaxBodyBytes(0) disables limit", func(t *testing.T) {
		h := NewHandler(echoFlow, WithMaxBodyBytes(0))
		big := strings.Repeat("a", 1024)
		req := newJSONPost("/echo", `{"data":"`+big+`"}`)
		w := httptest.NewRecorder()

		h.ServeHTTP(w, req)
		if w.Code != http.StatusOK {
			t.Fatalf("status = %d, want 200; body = %s", w.Code, w.Body.String())
		}
	})

	t.Run("malformed JSON returns 400 INVALID_ARGUMENT", func(t *testing.T) {
		h := NewHandler(echoFlow)
		req := newJSONPost("/echo", `{"data":invalid}`)
		w := httptest.NewRecorder()

		h.ServeHTTP(w, req)

		if w.Code != http.StatusBadRequest {
			t.Fatalf("status = %d, want 400; body = %s", w.Code, w.Body.String())
		}
		wireErr := decodeWireError(t, w.Body.Bytes())
		if wireErr.Status != status.InvalidArgument {
			t.Errorf("wire status = %q, want INVALID_ARGUMENT", wireErr.Status)
		}
	})

	t.Run("non-POST methods return 405 with Allow: POST", func(t *testing.T) {
		h := NewHandler(echoFlow)
		for _, method := range []string{http.MethodGet, http.MethodPut, http.MethodDelete, http.MethodPatch} {
			t.Run(method, func(t *testing.T) {
				req := httptest.NewRequest(method, "/echo", nil)
				w := httptest.NewRecorder()
				h.ServeHTTP(w, req)

				if w.Code != http.StatusMethodNotAllowed {
					t.Errorf("status = %d, want 405", w.Code)
				}
				if got := w.Header().Get("Allow"); got != http.MethodPost {
					t.Errorf("Allow = %q, want POST", got)
				}
				wireErr := decodeWireError(t, w.Body.Bytes())
				if wireErr.Status != status.InvalidArgument {
					t.Errorf("wire status = %q, want INVALID_ARGUMENT", wireErr.Status)
				}
			})
		}
	})

	t.Run("init on non-bidi flow returns 400 before SSE", func(t *testing.T) {
		h := NewHandler(echoFlow)
		for _, stream := range []bool{false, true} {
			req := newJSONPost("/echo", `{"data":"hi","init":{"k":"v"}}`)
			if stream {
				req.Header.Set("Accept", "text/event-stream")
			}
			w := httptest.NewRecorder()
			h.ServeHTTP(w, req)

			if w.Code != http.StatusBadRequest {
				t.Errorf("stream=%v: status = %d, want 400; body = %s", stream, w.Code, w.Body.String())
			}
			if ct := w.Header().Get("Content-Type"); strings.Contains(ct, "text/event-stream") {
				t.Errorf("stream=%v: Content-Type = %q; must not commit SSE before rejecting init", stream, ct)
			}
		}
	})
}

func TestHandler_BidiInitEnvelope(t *testing.T) {
	type cfg struct {
		Prefix string `json:"prefix"`
	}
	bidi := core.NewBidiAction(api.ActionTypeCustom, "bidiEcho", nil,
		func(ctx context.Context, c cfg, inCh <-chan string, outCh chan<- string) (string, error) {
			for in := range inCh {
				outCh <- c.Prefix + in
			}
			return "done", nil
		})
	h := NewHandler(bidi)

	t.Run("unary with init", func(t *testing.T) {
		req := newJSONPost("/", `{"data":"hi","init":{"prefix":">> "}}`)
		w := httptest.NewRecorder()
		h.ServeHTTP(w, req)
		if w.Code != http.StatusOK || !strings.Contains(w.Body.String(), `"done"`) {
			t.Fatalf("status=%d body=%s", w.Code, w.Body.String())
		}
	})

	t.Run("streaming with init delivers prefixed chunk", func(t *testing.T) {
		req := newJSONPost("/", `{"data":"hi","init":{"prefix":"PFX:"}}`)
		req.Header.Set("Accept", "text/event-stream")
		w := httptest.NewRecorder()
		h.ServeHTTP(w, req)
		if w.Code != http.StatusOK {
			t.Fatalf("status=%d body=%s", w.Code, w.Body.String())
		}
		if !strings.Contains(w.Body.String(), `"PFX:hi"`) || !strings.Contains(w.Body.String(), `"done"`) {
			t.Errorf("unexpected SSE body: %s", w.Body.String())
		}
	})

	t.Run("malformed init returns 400 even on streaming request", func(t *testing.T) {
		req := newJSONPost("/", `{"data":"hi","init":{"prefix":42}}`)
		req.Header.Set("Accept", "text/event-stream")
		w := httptest.NewRecorder()
		h.ServeHTTP(w, req)
		if w.Code != http.StatusBadRequest {
			t.Fatalf("status = %d, want 400; body = %s", w.Code, w.Body.String())
		}
		if ct := w.Header().Get("Content-Type"); strings.Contains(ct, "text/event-stream") {
			t.Errorf("Content-Type = %q; must not commit SSE on pre-stream init decode error", ct)
		}
	})
}

// wrappedResponseWriter wraps an http.ResponseWriter using Go 1.20+ Unwrap()
// without implementing http.Flusher directly, simulating middleware like
// otelhttp or Chi/Gin/Echo wrappers.
type wrappedResponseWriter struct {
	inner             *trackingResponseWriter
	directFlushCalled bool
}

func (w *wrappedResponseWriter) Header() http.Header         { return w.inner.Header() }
func (w *wrappedResponseWriter) Write(b []byte) (int, error) { return w.inner.Write(b) }
func (w *wrappedResponseWriter) WriteHeader(code int)        { w.inner.WriteHeader(code) }
func (w *wrappedResponseWriter) Unwrap() http.ResponseWriter { return w.inner }

type trackingResponseWriter struct {
	*httptest.ResponseRecorder
	mu                 sync.Mutex
	flushCount         int
	writeDeadlineCalls int
	lastWriteDeadline  time.Time
}

func (t *trackingResponseWriter) Flush() {
	t.mu.Lock()
	t.flushCount++
	t.mu.Unlock()
	t.ResponseRecorder.Flush()
}

func (t *trackingResponseWriter) SetWriteDeadline(d time.Time) error {
	t.mu.Lock()
	t.writeDeadlineCalls++
	t.lastWriteDeadline = d
	t.mu.Unlock()
	return nil
}

func TestHandler_SSEStreaming(t *testing.T) {
	g := genkit.MustInit(context.Background())

	streamFlow := genkit.DefineStreamingFlow(g, "letters",
		func(ctx context.Context, input string, cb func(context.Context, string) error) (string, error) {
			for _, r := range input {
				if err := cb(ctx, string(r)); err != nil {
					return "", err
				}
			}
			return input + "-end", nil
		})

	t.Run("Accept and query negotiation", func(t *testing.T) {
		h := NewHandler(streamFlow)
		triggers := []struct {
			name   string
			url    string
			accept []string
		}{
			{"query param", "/letters?stream=true", nil},
			{"exact Accept", "/letters", []string{"text/event-stream"}},
			{"Accept with quality", "/letters", []string{"text/event-stream, application/json;q=0.9"}},
			{"Accept with charset", "/letters", []string{"text/event-stream; charset=utf-8"}},
			{"multiple Accept headers", "/letters", []string{"application/json", "text/event-stream"}},
		}

		for _, tc := range triggers {
			t.Run(tc.name, func(t *testing.T) {
				req := newJSONPost(tc.url, `{"data":"ab"}`)
				for _, a := range tc.accept {
					req.Header.Add("Accept", a)
				}
				w := httptest.NewRecorder()
				h.ServeHTTP(w, req)

				resp := w.Result()
				body, _ := io.ReadAll(resp.Body)

				if resp.StatusCode != http.StatusOK {
					t.Fatalf("status = %d, want 200", resp.StatusCode)
				}
				if got := resp.Header.Get("Content-Type"); got != "text/event-stream" {
					t.Errorf("Content-Type = %q, want text/event-stream", got)
				}
				if got := resp.Header.Get("Cache-Control"); got != "no-cache, no-transform" {
					t.Errorf("Cache-Control = %q, want no-cache, no-transform", got)
				}
				if got := resp.Header.Get("X-Accel-Buffering"); got != "no" {
					t.Errorf("X-Accel-Buffering = %q, want no", got)
				}
				// HTTP/2 forbidden headers must NOT be set.
				if got := resp.Header.Get("Connection"); got != "" {
					t.Errorf("Connection header set to %q, must be empty", got)
				}
				if got := resp.Header.Get("Transfer-Encoding"); got != "" {
					t.Errorf("Transfer-Encoding header set to %q, must be empty", got)
				}
				// Trace headers must be set on SSE responses too.
				if resp.Header.Get(HeaderTraceID) == "" {
					t.Error("missing X-Genkit-Trace-Id header on SSE response")
				}
				if resp.Header.Get(HeaderSpanID) == "" {
					t.Error("missing X-Genkit-Span-Id header on SSE response")
				}

				want := "data: {\"message\":\"a\"}\n\ndata: {\"message\":\"b\"}\n\ndata: {\"result\":\"ab-end\"}\n\n"
				if string(body) != want {
					t.Errorf("body =\n%q\nwant:\n%q", string(body), want)
				}
			})
		}
	})

	t.Run("invalid stream query param returns 400", func(t *testing.T) {
		h := NewHandler(streamFlow)
		req := newJSONPost("/letters?stream=nope", `{"data":"a"}`)
		w := httptest.NewRecorder()
		h.ServeHTTP(w, req)
		if w.Code != http.StatusBadRequest {
			t.Errorf("status = %d, want 400; body = %s", w.Code, w.Body.String())
		}
	})

	t.Run("flushes and clears write deadline through wrapped ResponseWriter", func(t *testing.T) {
		h := NewHandler(streamFlow, WithHeartbeat(0))
		inner := &trackingResponseWriter{ResponseRecorder: httptest.NewRecorder()}
		wrapped := &wrappedResponseWriter{inner: inner}

		req := newJSONPost("/letters?stream=true", `{"data":"abc"}`)
		h.ServeHTTP(wrapped, req)

		// At least: 1 on Start + 3 chunks + 1 result = 5 flushes.
		if inner.flushCount < 5 {
			t.Errorf("flushCount = %d, want >= 5 (ResponseController must unwrap middleware writer)", inner.flushCount)
		}
		if inner.writeDeadlineCalls != 1 || !inner.lastWriteDeadline.IsZero() {
			t.Errorf("SetWriteDeadline calls = %d (last=%v), want 1 call with zero time", inner.writeDeadlineCalls, inner.lastWriteDeadline)
		}
	})

	t.Run("heartbeats emitted during slow execution without races", func(t *testing.T) {
		slowFlow := genkit.DefineStreamingFlow(g, "slowHeartbeats",
			func(ctx context.Context, _ string, cb func(context.Context, string) error) (string, error) {
				time.Sleep(80 * time.Millisecond)
				if err := cb(ctx, "chunk1"); err != nil {
					return "", err
				}
				time.Sleep(50 * time.Millisecond)
				return "done", nil
			})

		h := NewHandler(slowFlow, WithHeartbeat(15*time.Millisecond))
		req := newJSONPost("/slow?stream=true", `{"data":"go"}`)
		w := httptest.NewRecorder()
		h.ServeHTTP(w, req)

		body := w.Body.String()
		if !strings.Contains(body, ": keepalive\n\n") {
			t.Errorf("expected keepalive comment frame in body, got:\n%s", body)
		}
		if !strings.Contains(body, `data: {"message":"chunk1"}`) || !strings.Contains(body, `data: {"result":"done"}`) {
			t.Errorf("missing chunk or result in body:\n%s", body)
		}
	})

	t.Run("pre-stream validation and auth errors return HTTP 4xx instead of 200 SSE", func(t *testing.T) {
		type strictInput struct {
			Age int `json:"age"`
		}
		strictFlow := genkit.DefineStreamingFlow(g, "strictStream",
			func(ctx context.Context, in strictInput, cb func(context.Context, string) error) (string, error) {
				return "", status.PublicErrorf(status.ErrPermissionDenied, "not allowed")
			})
		h := NewHandler(strictFlow, WithHeartbeat(0))

		// Schema validation error before any chunk -> HTTP 400.
		reqBad := newJSONPost("/strict?stream=true", `{"data":{"age":"not-an-int"}}`)
		wBad := httptest.NewRecorder()
		h.ServeHTTP(wBad, reqBad)
		if wBad.Code != http.StatusBadRequest {
			t.Errorf("schema failure status = %d, want 400; body = %s", wBad.Code, wBad.Body.String())
		}
		if ct := wBad.Header().Get("Content-Type"); strings.Contains(ct, "text/event-stream") {
			t.Errorf("Content-Type = %q, must not commit SSE on pre-stream validation error", ct)
		}

		// Flow rejection before any chunk -> HTTP 403.
		reqDenied := newJSONPost("/strict?stream=true", `{"data":{"age":21}}`)
		wDenied := httptest.NewRecorder()
		h.ServeHTTP(wDenied, reqDenied)
		if wDenied.Code != http.StatusForbidden {
			t.Errorf("auth failure status = %d, want 403; body = %s", wDenied.Code, wDenied.Body.String())
		}
		if wDenied.Header().Get(HeaderTraceID) == "" || wDenied.Header().Get(HeaderSpanID) == "" {
			t.Error("expected trace headers on pre-stream 403 error response")
		}
	})

	t.Run("mid-stream error emits SSE error frame and invokes OnError", func(t *testing.T) {
		t.Setenv("GENKIT_ENV", "prod")
		sentinel := errors.New("secret database credentials failed")
		failFlow := genkit.DefineStreamingFlow(g, "midStreamFail",
			func(ctx context.Context, _ string, cb func(context.Context, string) error) (string, error) {
				_ = cb(ctx, "partial")
				return "", sentinel
			})

		var onErrCalled error
		h := NewHandler(failFlow,
			WithHeartbeat(0),
			WithOnError(func(_ *http.Request, err error) {
				onErrCalled = err
			}),
		)

		req := newJSONPost("/fail?stream=true", `{"data":"x"}`)
		w := httptest.NewRecorder()
		h.ServeHTTP(w, req)

		if w.Code != http.StatusOK {
			t.Errorf("status = %d, want 200 (headers already committed)", w.Code)
		}
		if !errors.Is(onErrCalled, sentinel) {
			t.Errorf("OnError got %v, want original unredacted %v", onErrCalled, sentinel)
		}
		body := w.Body.String()
		if strings.Contains(body, "secret database") {
			t.Errorf("mid-stream SSE frame leaked internal error: %s", body)
		}
		wantErrFrame := `data: {"error":{"status":"INTERNAL","message":"internal"}}`
		if !strings.Contains(body, wantErrFrame) {
			t.Errorf("body =\n%s\nwant error frame %s", body, wantErrFrame)
		}
	})
}

func TestHandler_ErrorRedactionAndCallbacks(t *testing.T) {
	g := genkit.MustInit(context.Background())

	providerFlow := genkit.DefineFlow(g, "leakProvider", func(ctx context.Context, _ string) (string, error) {
		return "", status.Errorf(status.Base(status.FromHTTPCode(429)),
			"googleapi: Error 429: Quota exceeded for project 12345678, model projects/acme-prod/locations/us/models/x")
	})
	outputFlow := genkit.DefineFlow(g, "leakOutput", func(ctx context.Context, _ string) (string, error) {
		return "", status.Errorf(status.ErrInvalidOutput,
			"invalid output: - ssn: Invalid type")
	})
	unclassifiedFlow := genkit.DefineFlow(g, "leakUnclassified", func(ctx context.Context, _ string) (string, error) {
		return "", errors.New("dial tcp 10.0.0.7:5432: connection refused")
	})

	t.Run("redacts internal details outside dev while passing original to OnError", func(t *testing.T) {
		t.Setenv("GENKIT_ENV", "prod")
		cases := []struct {
			name    string
			flow    api.Action
			code    int
			secrets []string
		}{
			{"provider 429", providerFlow, http.StatusTooManyRequests, []string{"acme-prod", "12345678"}},
			{"output schema", outputFlow, http.StatusInternalServerError, []string{"ssn"}},
			{"unclassified", unclassifiedFlow, http.StatusInternalServerError, []string{"10.0.0.7", "connection refused"}},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				var observed error
				h := NewHandler(tc.flow, WithOnError(func(_ *http.Request, err error) {
					observed = err
				}))
				req := newJSONPost("/", `{"data":"x"}`)
				w := httptest.NewRecorder()
				h.ServeHTTP(w, req)

				if w.Code != tc.code {
					t.Errorf("status = %d, want %d", w.Code, tc.code)
				}
				if observed == nil {
					t.Fatal("OnError was not called")
				}
				for _, s := range tc.secrets {
					if strings.Contains(w.Body.String(), s) {
						t.Errorf("response body leaked %q: %s", s, w.Body.String())
					}
					if !strings.Contains(observed.Error(), s) {
						t.Errorf("OnError err = %q, want unredacted substring %q", observed.Error(), s)
					}
				}
			})
		}
	})

	t.Run("public error preserves status, message, and details; non-public details are redacted in prod", func(t *testing.T) {
		t.Setenv("GENKIT_ENV", "prod")
		publicWithDetails := genkit.DefineStreamingFlow(g, "publicDetails",
			func(ctx context.Context, _ string, cb func(context.Context, string) error) (string, error) {
				if cb != nil {
					_ = cb(ctx, "part")
				}
				return "", status.PublicErrorf(status.ErrPermissionDenied, "upgrade to pro plan").
					WithDetails(map[string]any{"plan": "pro"})
			})
		nonPublicWithDetails := genkit.DefineFlow(g, "privateDetails",
			func(ctx context.Context, _ string) (string, error) {
				return "", status.Errorf(status.ErrResourceExhausted, "quota exceeded").
					WithDetails(map[string]any{"internalHost": "10.0.0.9"})
			})

		// Unary public error preserves details.
		h := NewHandler(publicWithDetails)
		w := httptest.NewRecorder()
		h.ServeHTTP(w, newJSONPost("/", `{"data":"x"}`))
		if w.Code != http.StatusForbidden {
			t.Errorf("status = %d, want 403", w.Code)
		}
		got := decodeWireError(t, w.Body.Bytes())
		if got.Status != status.PermissionDenied || got.Message != "upgrade to pro plan" || got.Details["plan"] != "pro" {
			t.Errorf("wire error = %+v, want PERMISSION_DENIED / upgrade to pro plan / plan=pro", got)
		}

		// Mid-stream SSE public error preserves details.
		wSSE := httptest.NewRecorder()
		h.ServeHTTP(wSSE, newJSONPost("/?stream=true", `{"data":"x"}`))
		if !strings.Contains(wSSE.Body.String(), `"details":{"plan":"pro"}`) {
			t.Errorf("SSE error body = %q, want details preserved", wSSE.Body.String())
		}

		// Non-public error redacts details in prod.
		hPriv := NewHandler(nonPublicWithDetails)
		wPriv := httptest.NewRecorder()
		hPriv.ServeHTTP(wPriv, newJSONPost("/", `{"data":"x"}`))
		if strings.Contains(wPriv.Body.String(), "10.0.0.9") || strings.Contains(wPriv.Body.String(), `"details"`) {
			t.Errorf("prod non-public response leaked details: %s", wPriv.Body.String())
		}
	})

	t.Run("dev environment preserves full internal message and details", func(t *testing.T) {
		t.Setenv("GENKIT_ENV", "dev")
		detailFlow := genkit.DefineFlow(g, "devDetails", func(ctx context.Context, _ string) (string, error) {
			return "", status.Errorf(status.ErrInternal, "dial tcp 10.0.0.7:5432").
				WithDetails(map[string]any{"host": "10.0.0.7"})
		})
		h := NewHandler(detailFlow)
		w := httptest.NewRecorder()
		h.ServeHTTP(w, newJSONPost("/", `{"data":"x"}`))

		if !strings.Contains(w.Body.String(), "10.0.0.7:5432") {
			t.Errorf("dev body = %q, want full message", w.Body.String())
		}
		got := decodeWireError(t, w.Body.Bytes())
		if got.Details["host"] != "10.0.0.7" {
			t.Errorf("dev details = %+v, want host=10.0.0.7", got.Details)
		}
	})

	t.Run("WriteError standalone helper handles nil, public, internal, typed nil, and MaxBytesError", func(t *testing.T) {
		t.Setenv("GENKIT_ENV", "prod")

		wNil := httptest.NewRecorder()
		WriteError(wNil, nil)
		if wNil.Code != http.StatusInternalServerError {
			t.Errorf("nil err status = %d, want 500", wNil.Code)
		}
		if got := decodeWireError(t, wNil.Body.Bytes()); got.Status != status.Internal || got.Message != "internal" {
			t.Errorf("nil err wire error = %+v, want INTERNAL / internal", got)
		}

		w := httptest.NewRecorder()
		WriteError(w, status.PublicErrorf(status.ErrUnauthenticated, "sign in required"))
		if w.Code != http.StatusUnauthorized {
			t.Errorf("status = %d, want 401", w.Code)
		}
		if got := decodeWireError(t, w.Body.Bytes()); got.Status != status.Unauthenticated || got.Message != "sign in required" {
			t.Errorf("got %+v", got)
		}

		// Typed nil *status.Error must never report 200 OK.
		var typedNil *status.Error
		w2 := httptest.NewRecorder()
		WriteError(w2, error(typedNil))
		if w2.Code != http.StatusInternalServerError {
			t.Errorf("typed nil status = %d, want 500", w2.Code)
		}
		if got := decodeWireError(t, w2.Body.Bytes()); got.Status != status.Internal || got.Message != "internal" {
			t.Errorf("typed nil wire error = %+v, want INTERNAL / internal", got)
		}

		// MaxBytesError -> 413.
		w3 := httptest.NewRecorder()
		WriteError(w3, &http.MaxBytesError{Limit: 10})
		if w3.Code != http.StatusRequestEntityTooLarge {
			t.Errorf("MaxBytesError status = %d, want 413", w3.Code)
		}
	})
}

type recordingHandler struct {
	mu      sync.Mutex
	records []slog.Record
}

func (h *recordingHandler) Enabled(context.Context, slog.Level) bool { return true }
func (h *recordingHandler) Handle(_ context.Context, r slog.Record) error {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.records = append(h.records, r.Clone())
	return nil
}
func (h *recordingHandler) WithAttrs([]slog.Attr) slog.Handler { return h }
func (h *recordingHandler) WithGroup(string) slog.Handler      { return h }

func (h *recordingHandler) messages(level slog.Level) []string {
	h.mu.Lock()
	defer h.mu.Unlock()
	var msgs []string
	for _, r := range h.records {
		if r.Level == level {
			msgs = append(msgs, r.Message)
		}
	}
	return msgs
}

func TestHandler_ClientDisconnectLogging(t *testing.T) {
	g := genkit.MustInit(context.Background())

	defineFlow := func(name string, selfCancel bool, started chan<- struct{}) api.Action {
		return genkit.DefineStreamingFlow(g, name,
			func(ctx context.Context, _ string, cb func(context.Context, string) error) (string, error) {
				if cb != nil {
					if err := cb(ctx, "chunk"); err != nil {
						return "", err
					}
				}
				close(started)
				if selfCancel {
					return "", context.Canceled
				}
				<-ctx.Done()
				return "", ctx.Err()
			})
	}

	tests := []struct {
		name       string
		stream     bool
		selfCancel bool
		wantError  bool
	}{
		{name: "streaming client disconnects", stream: true},
		{name: "non-streaming client disconnects"},
		{name: "streaming flow cancels itself", stream: true, selfCancel: true, wantError: true},
	}
	for i, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rec := &recordingHandler{}
			prev := slog.Default()
			slog.SetDefault(slog.New(rec))
			t.Cleanup(func() { slog.SetDefault(prev) })

			started := make(chan struct{})
			h := NewHandler(defineFlow(fmt.Sprintf("disconnect%d", i), tt.selfCancel, started), WithHeartbeat(0))

			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			req := newJSONPostWithContext(ctx, "/", `{"data":"x"}`)
			if tt.stream {
				req.Header.Set("Accept", "text/event-stream")
			}

			done := make(chan struct{})
			go func() {
				defer close(done)
				h.ServeHTTP(httptest.NewRecorder(), req)
			}()
			<-started
			if !tt.selfCancel {
				cancel()
			}
			<-done

			errs := rec.messages(slog.LevelError)
			if tt.wantError {
				if len(errs) == 0 {
					t.Fatal("no ERROR record for a cancellation the flow raised itself")
				}
				return
			}
			if len(errs) > 0 {
				t.Errorf("ERROR records for a client disconnect: %q", errs)
			}
			debug := rec.messages(slog.LevelDebug)
			if n := len(slices.DeleteFunc(slices.Clone(debug), func(m string) bool { return m != "client disconnected" })); n != 1 {
				t.Errorf("DEBUG records = %q, want exactly one %q", debug, "client disconnected")
			}
		})
	}
}

func TestHandler_ErrorLogLevel(t *testing.T) {
	g := genkit.MustInit(context.Background())

	tests := []struct {
		name      string
		method    string
		body      string
		stream    bool
		err       error
		wantLevel slog.Level
		wantMsg   string
	}{
		{name: "method not allowed", method: http.MethodGet, wantLevel: slog.LevelDebug, wantMsg: "request failed"},
		{name: "malformed JSON", body: `{`, wantLevel: slog.LevelDebug, wantMsg: "request failed"},
		{
			name:      "public not found",
			err:       status.PublicErrorf(status.ErrNotFound, "no such order"),
			wantLevel: slog.LevelDebug,
			wantMsg:   "request failed",
		},
		{
			name:      "public not found mid-stream",
			stream:    true,
			err:       status.PublicErrorf(status.ErrNotFound, "no such order"),
			wantLevel: slog.LevelDebug,
			wantMsg:   "streaming request failed",
		},
		{
			name:      "provider rejects the server key",
			err:       status.Errorf(status.ErrUnauthenticated, "API key revoked"),
			wantLevel: slog.LevelError,
			wantMsg:   "request failed",
		},
		{
			name:      "public internal",
			err:       status.PublicErrorf(status.ErrInternal, "try again later"),
			wantLevel: slog.LevelError,
			wantMsg:   "request failed",
		},
	}
	for i, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rec := &recordingHandler{}
			prev := slog.Default()
			slog.SetDefault(slog.New(rec))
			t.Cleanup(func() { slog.SetDefault(prev) })

			flow := genkit.DefineStreamingFlow(g, fmt.Sprintf("logLevel%d", i),
				func(ctx context.Context, _ string, cb func(context.Context, string) error) (string, error) {
					if cb != nil {
						if err := cb(ctx, "chunk"); err != nil {
							return "", err
						}
					}
					return "ok", tt.err
				})
			var reported int
			h := NewHandler(flow, WithHeartbeat(0), WithOnError(func(*http.Request, error) { reported++ }))

			method, body := cmp.Or(tt.method, http.MethodPost), cmp.Or(tt.body, `{"data":"x"}`)
			req := httptest.NewRequest(method, "/", strings.NewReader(body))
			if method == http.MethodPost {
				req.Header.Set("Content-Type", "application/json")
			}
			if tt.stream {
				req.Header.Set("Accept", "text/event-stream")
			}
			h.ServeHTTP(httptest.NewRecorder(), req)

			if got := rec.messages(tt.wantLevel); !slices.Contains(got, tt.wantMsg) {
				t.Errorf("%v records = %q, want %q", tt.wantLevel, got, tt.wantMsg)
			}
			if reported != 1 {
				t.Errorf("WithOnError calls = %d, want 1", reported)
			}
		})
	}
}

// tenantCtxKey carries the tenant that test middleware authenticated.
type tenantCtxKey struct{}

type tenantStreamManager struct {
	inner  corex.StreamManager
	mu     sync.Mutex
	owners map[string]string
}

func (m *tenantStreamManager) Open(ctx context.Context, streamID string) (corex.StreamInput, error) {
	tenant, _ := ctx.Value(tenantCtxKey{}).(string)
	m.mu.Lock()
	m.owners[streamID] = tenant
	m.mu.Unlock()
	return m.inner.Open(ctx, streamID)
}

func (m *tenantStreamManager) Subscribe(ctx context.Context, streamID string) (<-chan corex.StreamEvent, func(), error) {
	tenant, _ := ctx.Value(tenantCtxKey{}).(string)
	m.mu.Lock()
	owner, ok := m.owners[streamID]
	m.mu.Unlock()
	if ok && owner != tenant {
		return nil, nil, status.PublicErrorf(status.ErrPermissionDenied, "stream belongs to another tenant")
	}
	return m.inner.Subscribe(ctx, streamID)
}

func TestHandler_DurableStreaming(t *testing.T) {
	g := genkit.MustInit(context.Background())

	streamingFlow := genkit.DefineStreamingFlow(g, "durableFlow",
		func(ctx context.Context, input string, cb func(context.Context, string) error) (string, error) {
			for _, c := range input {
				if err := cb(ctx, string(c)); err != nil {
					return "", err
				}
			}
			return input + "-done", nil
		})

	t.Run("emits stream ID with chunk IDs, replays with Last-Event-ID, enforces tenant and action scope, returns 204 on unknown", func(t *testing.T) {
		inner := corex.NewInMemoryStreamManager()
		defer inner.Close()
		sm := &tenantStreamManager{inner: inner, owners: map[string]string{}}

		h := NewHandler(streamingFlow, withStreamManager(sm), WithHeartbeat(0))

		// First request as tenant-A.
		req1 := newJSONPost("/durable?stream=true", `{"data":"ab"}`)
		req1 = req1.WithContext(context.WithValue(req1.Context(), tenantCtxKey{}, "tenant-A"))
		w1 := httptest.NewRecorder()
		h.ServeHTTP(w1, req1)

		streamID := w1.Header().Get(wire.HeaderStreamID)
		if streamID == "" {
			t.Fatal("missing X-Genkit-Stream-Id header")
		}
		if w1.Header().Get(HeaderTraceID) == "" {
			t.Error("missing X-Genkit-Trace-Id header on durable stream")
		}
		wantBody := "id: 1\ndata: {\"message\":\"a\"}\n\nid: 2\ndata: {\"message\":\"b\"}\n\ndata: {\"result\":\"ab-done\"}\n\n"
		if w1.Body.String() != wantBody {
			t.Errorf("initial body =\n%q\nwant:\n%q", w1.Body.String(), wantBody)
		}

		// Reconnect as tenant-B -> 403 PERMISSION_DENIED.
		reqForbidden := httptest.NewRequest(http.MethodPost, "/durable?stream=true", nil)
		reqForbidden.Header.Set(wire.HeaderStreamID, streamID)
		reqForbidden = reqForbidden.WithContext(context.WithValue(reqForbidden.Context(), tenantCtxKey{}, "tenant-B"))
		wForbidden := httptest.NewRecorder()
		h.ServeHTTP(wForbidden, reqForbidden)
		if wForbidden.Code != http.StatusForbidden {
			t.Errorf("cross-tenant reconnect status = %d, want 403; body = %s", wForbidden.Code, wForbidden.Body.String())
		}

		// Reconnect as tenant-A -> replays all chunks + result with IDs.
		req2 := httptest.NewRequest(http.MethodPost, "/durable?stream=true", nil)
		req2.Header.Set(wire.HeaderStreamID, streamID)
		req2 = req2.WithContext(context.WithValue(req2.Context(), tenantCtxKey{}, "tenant-A"))
		w2 := httptest.NewRecorder()
		h.ServeHTTP(w2, req2)
		if w2.Code != http.StatusOK || w2.Body.String() != wantBody {
			t.Errorf("replay status=%d body=%q, want 200 / %q", w2.Code, w2.Body.String(), wantBody)
		}

		// Reconnect with Last-Event-ID: 1 -> skips chunk 1, replays chunk 2 + result.
		reqResume := httptest.NewRequest(http.MethodPost, "/durable?stream=true", nil)
		reqResume.Header.Set(wire.HeaderStreamID, streamID)
		reqResume.Header.Set(wire.HeaderLastEventID, "1")
		reqResume = reqResume.WithContext(context.WithValue(reqResume.Context(), tenantCtxKey{}, "tenant-A"))
		wResume := httptest.NewRecorder()
		h.ServeHTTP(wResume, reqResume)
		wantResumed := "id: 2\ndata: {\"message\":\"b\"}\n\ndata: {\"result\":\"ab-done\"}\n\n"
		if wResume.Code != http.StatusOK || wResume.Body.String() != wantResumed {
			t.Errorf("resume status=%d body=%q, want 200 / %q", wResume.Code, wResume.Body.String(), wantResumed)
		}

		// Invalid Last-Event-ID -> 400 INVALID_ARGUMENT.
		reqBadResume := httptest.NewRequest(http.MethodPost, "/durable?stream=true", nil)
		reqBadResume.Header.Set(wire.HeaderStreamID, streamID)
		reqBadResume.Header.Set(wire.HeaderLastEventID, "not-a-number")
		wBadResume := httptest.NewRecorder()
		h.ServeHTTP(wBadResume, reqBadResume)
		if wBadResume.Code != http.StatusBadRequest {
			t.Errorf("bad Last-Event-ID status = %d, want 400", wBadResume.Code)
		}

		// Different action sharing the same StreamManager cannot hijack the stream -> 204.
		otherFlow := genkit.DefineStreamingFlow(g, "otherDurableFlow",
			func(ctx context.Context, input string, cb func(context.Context, string) error) (string, error) {
				return input, nil
			})
		hOther := NewHandler(otherFlow, withStreamManager(sm), WithHeartbeat(0))
		reqOther := httptest.NewRequest(http.MethodPost, "/other?stream=true", nil)
		reqOther.Header.Set(wire.HeaderStreamID, streamID)
		reqOther = reqOther.WithContext(context.WithValue(reqOther.Context(), tenantCtxKey{}, "tenant-A"))
		wOther := httptest.NewRecorder()
		hOther.ServeHTTP(wOther, reqOther)
		if wOther.Code != http.StatusNoContent {
			t.Errorf("cross-action reconnect status = %d, want 204; body = %s", wOther.Code, wOther.Body.String())
		}

		// Unknown stream ID -> 204 No Content.
		req3 := httptest.NewRequest(http.MethodPost, "/durable?stream=true", nil)
		req3.Header.Set(wire.HeaderStreamID, "unknown-id")
		w3 := httptest.NewRecorder()
		h.ServeHTTP(w3, req3)
		if w3.Code != http.StatusNoContent {
			t.Errorf("unknown stream status = %d, want 204", w3.Code)
		}

		// Non-streaming request with X-Genkit-Stream-Id -> 400 INVALID_ARGUMENT.
		reqNonStream := httptest.NewRequest(http.MethodPost, "/durable", nil)
		reqNonStream.Header.Set(wire.HeaderStreamID, streamID)
		wNonStream := httptest.NewRecorder()
		h.ServeHTTP(wNonStream, reqNonStream)
		if wNonStream.Code != http.StatusBadRequest {
			t.Errorf("non-streaming reconnect status = %d, want 400", wNonStream.Code)
		}
	})

	t.Run("rejects X-Genkit-Stream-Id with 501 when durable streaming is disabled", func(t *testing.T) {
		var runs atomic.Int32
		f := genkit.DefineStreamingFlow(g, "noDurableFlow",
			func(ctx context.Context, in string, cb func(context.Context, string) error) (string, error) {
				runs.Add(1)
				return in, nil
			})
		h := NewHandler(f, WithHeartbeat(0))
		req := httptest.NewRequest(http.MethodPost, "/noDurable?stream=true", nil)
		req.Header.Set(wire.HeaderStreamID, "some-id")
		w := httptest.NewRecorder()
		h.ServeHTTP(w, req)
		if w.Code != http.StatusNotImplemented {
			t.Errorf("status = %d, want 501; body = %s", w.Code, w.Body.String())
		}
		if runs.Load() != 0 {
			t.Errorf("action executed %d times, want 0", runs.Load())
		}
	})

	t.Run("WithStreamTimeout does not cut off a connected client and starts only on disconnect", func(t *testing.T) {
		slowConnected := genkit.DefineStreamingFlow(g, "slowConnectedDurable",
			func(ctx context.Context, _ string, cb func(context.Context, string) error) (string, error) {
				if err := cb(ctx, "first"); err != nil {
					return "", err
				}
				// Longer than streamTimeout (40ms) while client stays connected.
				select {
				case <-time.After(90 * time.Millisecond):
				case <-ctx.Done():
					return "", ctx.Err()
				}
				return "completed", nil
			})
		sm := corex.NewInMemoryStreamManager()
		defer sm.Close()
		h := NewHandler(slowConnected, withStreamManager(sm), withStreamTimeout(40*time.Millisecond), WithHeartbeat(0))

		w := httptest.NewRecorder()
		h.ServeHTTP(w, newJSONPost("/slow?stream=true", `{"data":"x"}`))
		if w.Code != http.StatusOK || !strings.Contains(w.Body.String(), `"result":"completed"`) {
			t.Fatalf("connected stream failed prematurely: status=%d body=%q", w.Code, w.Body.String())
		}
	})

	t.Run("bounds a detached run by its timeout, drains via Shutdown, and reports its failure once", func(t *testing.T) {
		started := make(chan struct{})
		var timedOut atomic.Bool
		finished := make(chan struct{})

		hangingFlow := genkit.DefineStreamingFlow(g, "hangingDurable",
			func(ctx context.Context, _ string, cb func(context.Context, string) error) (string, error) {
				defer close(finished)
				_ = cb(ctx, "started")
				close(started)
				<-ctx.Done()
				if errors.Is(ctx.Err(), context.DeadlineExceeded) {
					timedOut.Store(true)
				}
				return "", ctx.Err()
			})

		inner := corex.NewInMemoryStreamManager()
		defer inner.Close()
		reported := make(chan error, 2)
		h := NewHandler(hangingFlow,
			withStreamManager(ctxHonoringStreamManager{inner}),
			withStreamTimeout(60*time.Millisecond),
			WithHeartbeat(10*time.Millisecond),
			WithOnError(func(_ *http.Request, err error) { reported <- err }),
		)

		// Idle Shutdown returns nil immediately.
		if err := h.Shutdown(context.Background()); err != nil {
			t.Fatalf("idle Shutdown returned %v, want nil", err)
		}

		reqCtx, cancelReq := context.WithCancel(context.Background())
		req := newJSONPostWithContext(reqCtx, "/hang?stream=true", `{"data":"x"}`)
		w := httptest.NewRecorder()

		handlerDone := make(chan struct{})
		go func() {
			defer close(handlerDone)
			h.ServeHTTP(w, req)
		}()

		<-started
		// Disconnect HTTP client while flow is still running.
		cancelReq()
		select {
		case <-handlerDone:
		case <-time.After(time.Second):
			t.Fatal("ServeHTTP did not return promptly after client disconnect")
		}

		// Shutdown with a short deadline reports context.DeadlineExceeded.
		shortCtx, cancelShort := context.WithTimeout(context.Background(), 5*time.Millisecond)
		defer cancelShort()
		if err := h.Shutdown(shortCtx); !errors.Is(err, context.DeadlineExceeded) {
			t.Errorf("short Shutdown = %v, want context.DeadlineExceeded", err)
		}

		// Shutdown with enough time waits for the detached run and OnError to finish.
		drainCtx, cancelDrain := context.WithTimeout(context.Background(), time.Second)
		defer cancelDrain()
		if err := h.Shutdown(drainCtx); err != nil {
			t.Fatalf("Shutdown failed: %v", err)
		}

		select {
		case <-finished:
		default:
			t.Fatal("Shutdown returned before detached flow finished")
		}
		if !timedOut.Load() {
			t.Error("expected detached flow context to fail with context.DeadlineExceeded")
		}

		// No client is left to receive the failure, so the handler reports it.
		select {
		case err := <-reported:
			if !errors.Is(err, context.DeadlineExceeded) {
				t.Errorf("OnError got %v, want context.DeadlineExceeded", err)
			}
		default:
			t.Fatal("failure of the detached run was not reported to OnError before Shutdown returned")
		}

		// A reconnect replays the stored error to the client without
		// reporting the same failure again. The store rejects writes on a done
		// context, so the error frame proves the end was recorded after the
		// run's deadline passed.
		streamID := w.Header().Get(wire.HeaderStreamID)
		if streamID == "" {
			t.Fatal("missing X-Genkit-Stream-Id header")
		}
		// Without a recorded end the reconnect would wait forever.
		rctx, cancelR := context.WithTimeout(context.Background(), time.Second)
		defer cancelR()
		rreq := httptest.NewRequestWithContext(rctx, http.MethodPost, "/hang?stream=true", nil)
		rreq.Header.Set(wire.HeaderStreamID, streamID)
		rw := httptest.NewRecorder()
		h.ServeHTTP(rw, rreq)
		if !strings.Contains(rw.Body.String(), `data: {"error":`) {
			t.Errorf("reconnect body = %q, want an SSE error frame", rw.Body.String())
		}
		select {
		case err := <-reported:
			t.Errorf("reconnect reported the stored error again: %v", err)
		default:
		}
	})

	t.Run("logs durable write failures at WARN without breaking live SSE chunks", func(t *testing.T) {
		rec := &recordingHandler{}
		prev := slog.Default()
		slog.SetDefault(slog.New(rec))
		t.Cleanup(func() { slog.SetDefault(prev) })

		inner := corex.NewInMemoryStreamManager()
		defer inner.Close()
		h := NewHandler(streamingFlow, withStreamManager(failingWriteStreamManager{inner}), WithHeartbeat(0))

		w := httptest.NewRecorder()
		h.ServeHTTP(w, newJSONPost("/durable?stream=true", `{"data":"ab"}`))
		if w.Code != http.StatusOK || !strings.Contains(w.Body.String(), `"result":"ab-done"`) {
			t.Fatalf("live SSE failed when storage write failed: status=%d body=%q", w.Code, w.Body.String())
		}
		if warns := rec.messages(slog.LevelWarn); !slices.Contains(warns, "failed to persist durable stream chunk") {
			t.Errorf("WARN records = %q, want persistence warning", warns)
		}
	})
}

func TestHandler_DurableStreamingPanic(t *testing.T) {
	g := genkit.MustInit(context.Background())

	t.Run("pre-stream panic returns 500 JSON and reports ErrPanic", func(t *testing.T) {
		panicking := genkit.DefineStreamingFlow(g, "panickingDurablePre",
			func(ctx context.Context, _ string, cb func(context.Context, string) error) (string, error) {
				panic("boom")
			})

		sm := corex.NewInMemoryStreamManager()
		defer sm.Close()
		reported := make(chan error, 1)
		h := NewHandler(panicking,
			withStreamManager(sm),
			WithHeartbeat(0),
			WithOnError(func(_ *http.Request, err error) { reported <- err }),
		)

		w := httptest.NewRecorder()
		h.ServeHTTP(w, newJSONPost("/panic?stream=true", `{"data":"x"}`))

		if w.Code != http.StatusInternalServerError {
			t.Errorf("status = %d, want 500; body = %s", w.Code, w.Body.String())
		}
		select {
		case err := <-reported:
			if !errors.Is(err, status.ErrPanic) {
				t.Errorf("OnError got %v, want status.ErrPanic", err)
			}
		default:
			t.Fatal("the panic was not reported to OnError")
		}
	})

	t.Run("mid-stream panic emits SSE error frame and reports ErrPanic", func(t *testing.T) {
		panicking := genkit.DefineStreamingFlow(g, "panickingDurableMid",
			func(ctx context.Context, _ string, cb func(context.Context, string) error) (string, error) {
				_ = cb(ctx, "before")
				panic("boom")
			})

		sm := corex.NewInMemoryStreamManager()
		defer sm.Close()
		reported := make(chan error, 1)
		h := NewHandler(panicking,
			withStreamManager(sm),
			WithHeartbeat(0),
			WithOnError(func(_ *http.Request, err error) { reported <- err }),
		)

		w := httptest.NewRecorder()
		h.ServeHTTP(w, newJSONPost("/panic?stream=true", `{"data":"x"}`))

		select {
		case err := <-reported:
			if !errors.Is(err, status.ErrPanic) {
				t.Errorf("OnError got %v, want status.ErrPanic", err)
			}
		default:
			t.Fatal("the panic was not reported to OnError")
		}
		if !strings.Contains(w.Body.String(), `"error":`) {
			t.Errorf("body = %q, want an SSE error frame", w.Body.String())
		}
	})
}

type failingWriteStreamManager struct{ corex.StreamManager }

func (m failingWriteStreamManager) Open(ctx context.Context, streamID string) (corex.StreamInput, error) {
	in, err := m.StreamManager.Open(ctx, streamID)
	if err != nil {
		return nil, err
	}
	return failingWriteStreamInput{in}, nil
}

type failingWriteStreamInput struct{ corex.StreamInput }

func (in failingWriteStreamInput) Write(context.Context, json.RawMessage) error {
	return errors.New("document exceeds 1 MiB limit")
}

// ctxHonoringStreamManager rejects writes on a done context, as a
// network-backed store such as Firestore does.
type ctxHonoringStreamManager struct{ corex.StreamManager }

func (m ctxHonoringStreamManager) Open(ctx context.Context, streamID string) (corex.StreamInput, error) {
	in, err := m.StreamManager.Open(ctx, streamID)
	if err != nil {
		return nil, err
	}
	return ctxHonoringStreamInput{in}, nil
}

type ctxHonoringStreamInput struct{ corex.StreamInput }

func (in ctxHonoringStreamInput) Done(ctx context.Context, output json.RawMessage) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	return in.StreamInput.Done(ctx, output)
}

func (in ctxHonoringStreamInput) Error(ctx context.Context, err error) error {
	if cerr := ctx.Err(); cerr != nil {
		return cerr
	}
	return in.StreamInput.Error(ctx, err)
}

func TestHandler_ContextPropagation(t *testing.T) {
	g := genkit.MustInit(context.Background())

	type plainKey struct{}
	type user struct {
		UID string `json:"uid"`
	}

	tool := genkit.DefineTool(g, "readCtxTool", "reads context values",
		func(ctx context.Context, _ struct{}) (string, error) {
			u, ok := core.ActionContextValue[user](ctx, "auth")
			if !ok {
				return "", errors.New("missing auth in the action context")
			}
			plain, _ := ctx.Value(plainKey{}).(string)
			return u.UID + ":" + plain, nil
		})

	flow := genkit.DefineFlow(g, "ctxFlow", func(ctx context.Context, _ string) (string, error) {
		return tool.Run(ctx, struct{}{})
	})

	// Standard HTTP middleware sets a plain context value and an action context value.
	mw := func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			ctx := context.WithValue(r.Context(), plainKey{}, "plain-val")
			ctx = core.WithActionContextValue(ctx, "auth", user{UID: "u-99"})
			next.ServeHTTP(w, r.WithContext(ctx))
		})
	}

	h := mw(NewHandler(flow))
	req := newJSONPost("/ctxFlow", `{"data":"go"}`)
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	if w.Code != http.StatusOK {
		t.Fatalf("status = %d, body = %s", w.Code, w.Body.String())
	}
	if !strings.Contains(w.Body.String(), `"u-99:plain-val"`) {
		t.Errorf("body = %q, want u-99:plain-val", w.Body.String())
	}
}

func TestHandler_TraceContextExtraction(t *testing.T) {
	prev := otel.GetTracerProvider()
	exp := tracetest.NewInMemoryExporter()
	tp := sdktrace.NewTracerProvider(sdktrace.WithSyncer(exp))
	otel.SetTracerProvider(tp)
	t.Cleanup(func() {
		_ = tp.Shutdown(context.Background())
		otel.SetTracerProvider(prev)
	})

	g := genkit.MustInit(context.Background())
	flow := genkit.DefineFlow(g, "traceFlow", func(ctx context.Context, _ string) (string, error) {
		return trace.SpanFromContext(ctx).SpanContext().TraceID().String(), nil
	})
	h := NewHandler(flow)

	const wantTraceID = "4bf92f3577b34da6a3ce929d0e0e4736"
	req := newJSONPost("/traceFlow", `{"data":"go"}`)
	req.Header.Set("traceparent", "00-"+wantTraceID+"-00f067aa0ba902b7-01")
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	if w.Code != http.StatusOK {
		t.Fatalf("status = %d, body = %s", w.Code, w.Body.String())
	}
	if got := w.Header().Get(HeaderTraceID); got != wantTraceID {
		t.Errorf("X-Genkit-Trace-Id = %q, want %q", got, wantTraceID)
	}
	if !strings.Contains(w.Body.String(), wantTraceID) {
		t.Errorf("flow saw trace = %s, want %q", w.Body.String(), wantTraceID)
	}
}

func TestDefaultCORSHeaders(t *testing.T) {
	allowed := DefaultAllowedHeaders()
	for _, want := range []string{"Content-Type", "Accept", "Authorization", "traceparent", "tracestate"} {
		if !slices.Contains(allowed, want) {
			t.Errorf("DefaultAllowedHeaders() = %v, missing %q", allowed, want)
		}
	}
	if slices.Contains(allowed, wire.HeaderStreamID) {
		t.Errorf("DefaultAllowedHeaders() = %v, must not include experimental %q", allowed, wire.HeaderStreamID)
	}
	exposed := DefaultExposedHeaders()
	if !slices.Equal(exposed, []string{HeaderTraceID, HeaderSpanID}) {
		t.Errorf("DefaultExposedHeaders() = %v, want [%s %s]", exposed, HeaderTraceID, HeaderSpanID)
	}
}
