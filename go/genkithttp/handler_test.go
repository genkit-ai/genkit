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

package genkithttp_test

import (
	"bytes"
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

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/core"
	"github.com/genkit-ai/genkit-go/v2/core/api"
	"github.com/genkit-ai/genkit-go/v2/core/status"
	"github.com/genkit-ai/genkit-go/v2/core/x/streaming"
	"github.com/genkit-ai/genkit-go/v2/genkithttp"
	"github.com/genkit-ai/genkit-go/v2/internal/wire"
)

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
		{"nil action", func() { genkithttp.NewHandler(nil) }},
		{"negative heartbeat", func() { genkithttp.NewHandler(flow, genkithttp.WithHeartbeat(-time.Second)) }},
		{"negative stream timeout", func() { genkithttp.NewHandler(flow, genkithttp.WithStreamTimeout(-time.Second)) }},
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
		h := genkithttp.NewHandler(echoFlow)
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
		if resp.Header.Get(genkithttp.HeaderTraceID) == "" {
			t.Error("missing X-Genkit-Trace-Id header on unary response")
		}
		if resp.Header.Get(genkithttp.HeaderSpanID) == "" {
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
		h := genkithttp.NewHandler(echoFlow)
		req := httptest.NewRequest(http.MethodPost, "/echo", io.NopCloser(strings.NewReader(`{"data":"chunked-payload"}`)))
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
		h := genkithttp.NewHandler(emptyFlow)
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
		h := genkithttp.NewHandler(echoFlow, genkithttp.WithMaxBodyBytes(16))
		req := httptest.NewRequest(http.MethodPost, "/echo", strings.NewReader(`{"data":"this payload is way over 16 bytes"}`))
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
		h := genkithttp.NewHandler(echoFlow, genkithttp.WithMaxBodyBytes(0))
		big := strings.Repeat("a", 1024)
		req := httptest.NewRequest(http.MethodPost, "/echo", strings.NewReader(`{"data":"`+big+`"}`))
		w := httptest.NewRecorder()

		h.ServeHTTP(w, req)
		if w.Code != http.StatusOK {
			t.Fatalf("status = %d, want 200; body = %s", w.Code, w.Body.String())
		}
	})

	t.Run("malformed JSON returns 400 INVALID_ARGUMENT", func(t *testing.T) {
		h := genkithttp.NewHandler(echoFlow)
		req := httptest.NewRequest(http.MethodPost, "/echo", strings.NewReader(`{"data":invalid}`))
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
		h := genkithttp.NewHandler(echoFlow)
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
		h := genkithttp.NewHandler(echoFlow)
		for _, stream := range []bool{false, true} {
			req := httptest.NewRequest(http.MethodPost, "/echo", strings.NewReader(`{"data":"hi","init":{"k":"v"}}`))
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
	h := genkithttp.NewHandler(bidi)

	t.Run("unary with init", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodPost, "/", strings.NewReader(`{"data":"hi","init":{"prefix":">> "}}`))
		w := httptest.NewRecorder()
		h.ServeHTTP(w, req)
		if w.Code != http.StatusOK || !strings.Contains(w.Body.String(), `"done"`) {
			t.Fatalf("status=%d body=%s", w.Code, w.Body.String())
		}
	})

	t.Run("streaming with init delivers prefixed chunk", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodPost, "/", strings.NewReader(`{"data":"hi","init":{"prefix":"PFX:"}}`))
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
		req := httptest.NewRequest(http.MethodPost, "/", strings.NewReader(`{"data":"hi","init":{"prefix":42}}`))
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
		h := genkithttp.NewHandler(streamFlow)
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
				req := httptest.NewRequest(http.MethodPost, tc.url, strings.NewReader(`{"data":"ab"}`))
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
				if resp.Header.Get(genkithttp.HeaderTraceID) == "" {
					t.Error("missing X-Genkit-Trace-Id header on SSE response")
				}
				if resp.Header.Get(genkithttp.HeaderSpanID) == "" {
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
		h := genkithttp.NewHandler(streamFlow)
		req := httptest.NewRequest(http.MethodPost, "/letters?stream=nope", strings.NewReader(`{"data":"a"}`))
		w := httptest.NewRecorder()
		h.ServeHTTP(w, req)
		if w.Code != http.StatusBadRequest {
			t.Errorf("status = %d, want 400; body = %s", w.Code, w.Body.String())
		}
	})

	t.Run("flushes and clears write deadline through wrapped ResponseWriter", func(t *testing.T) {
		h := genkithttp.NewHandler(streamFlow, genkithttp.WithHeartbeat(0))
		inner := &trackingResponseWriter{ResponseRecorder: httptest.NewRecorder()}
		wrapped := &wrappedResponseWriter{inner: inner}

		req := httptest.NewRequest(http.MethodPost, "/letters?stream=true", strings.NewReader(`{"data":"abc"}`))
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

		h := genkithttp.NewHandler(slowFlow, genkithttp.WithHeartbeat(15*time.Millisecond))
		req := httptest.NewRequest(http.MethodPost, "/slow?stream=true", strings.NewReader(`{"data":"go"}`))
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

	t.Run("mid-stream error emits SSE error frame and invokes OnError without ErrorEncoder", func(t *testing.T) {
		t.Setenv("GENKIT_ENV", "prod")
		sentinel := errors.New("secret database credentials failed")
		failFlow := genkit.DefineStreamingFlow(g, "midStreamFail",
			func(ctx context.Context, _ string, cb func(context.Context, string) error) (string, error) {
				_ = cb(ctx, "partial")
				return "", sentinel
			})

		var onErrCalled error
		encoderCalled := false
		h := genkithttp.NewHandler(failFlow,
			genkithttp.WithHeartbeat(0),
			genkithttp.WithOnError(func(_ context.Context, _ *http.Request, err error) {
				onErrCalled = err
			}),
			genkithttp.WithErrorEncoder(func(w http.ResponseWriter, r *http.Request, err error) {
				encoderCalled = true
				genkithttp.WriteError(w, err)
			}),
		)

		req := httptest.NewRequest(http.MethodPost, "/fail?stream=true", strings.NewReader(`{"data":"x"}`))
		w := httptest.NewRecorder()
		h.ServeHTTP(w, req)

		if w.Code != http.StatusOK {
			t.Errorf("status = %d, want 200 (headers already committed)", w.Code)
		}
		if encoderCalled {
			t.Error("ErrorEncoder must not be invoked for mid-stream errors")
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
	publicFlow := genkit.DefineFlow(g, "publicErr", func(ctx context.Context, _ string) (string, error) {
		return "", status.PublicErrorf(status.ErrPermissionDenied, "upgrade to pro plan")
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
				h := genkithttp.NewHandler(tc.flow, genkithttp.WithOnError(func(_ context.Context, _ *http.Request, err error) {
					observed = err
				}))
				req := httptest.NewRequest(http.MethodPost, "/", strings.NewReader(`{"data":"x"}`))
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

	t.Run("public error preserves status and message", func(t *testing.T) {
		t.Setenv("GENKIT_ENV", "prod")
		h := genkithttp.NewHandler(publicFlow)
		req := httptest.NewRequest(http.MethodPost, "/", strings.NewReader(`{"data":"x"}`))
		w := httptest.NewRecorder()
		h.ServeHTTP(w, req)

		if w.Code != http.StatusForbidden {
			t.Errorf("status = %d, want 403", w.Code)
		}
		got := decodeWireError(t, w.Body.Bytes())
		if got.Status != status.PermissionDenied || got.Message != "upgrade to pro plan" {
			t.Errorf("wire error = %+v, want PERMISSION_DENIED / upgrade to pro plan", got)
		}
	})

	t.Run("dev environment preserves full internal message", func(t *testing.T) {
		t.Setenv("GENKIT_ENV", "dev")
		h := genkithttp.NewHandler(unclassifiedFlow)
		req := httptest.NewRequest(http.MethodPost, "/", strings.NewReader(`{"data":"x"}`))
		w := httptest.NewRecorder()
		h.ServeHTTP(w, req)

		if !strings.Contains(w.Body.String(), "10.0.0.7:5432") {
			t.Errorf("dev body = %q, want full message", w.Body.String())
		}
	})

	t.Run("WriteError standalone helper handles public, internal, typed nil, and MaxBytesError", func(t *testing.T) {
		t.Setenv("GENKIT_ENV", "prod")

		w := httptest.NewRecorder()
		genkithttp.WriteError(w, status.PublicErrorf(status.ErrUnauthenticated, "sign in required"))
		if w.Code != http.StatusUnauthorized {
			t.Errorf("status = %d, want 401", w.Code)
		}
		if got := decodeWireError(t, w.Body.Bytes()); got.Status != status.Unauthenticated || got.Message != "sign in required" {
			t.Errorf("got %+v", got)
		}

		// Typed nil *status.Error must never report 200 OK.
		var typedNil *status.Error
		w2 := httptest.NewRecorder()
		genkithttp.WriteError(w2, error(typedNil))
		if w2.Code != http.StatusInternalServerError {
			t.Errorf("typed nil status = %d, want 500", w2.Code)
		}
		if got := decodeWireError(t, w2.Body.Bytes()); got.Status != status.Internal {
			t.Errorf("typed nil wire status = %q, want INTERNAL", got.Status)
		}

		// MaxBytesError -> 413.
		w3 := httptest.NewRecorder()
		genkithttp.WriteError(w3, &http.MaxBytesError{Limit: 10})
		if w3.Code != http.StatusRequestEntityTooLarge {
			t.Errorf("MaxBytesError status = %d, want 413", w3.Code)
		}
	})

	t.Run("WithErrorEncoder overrides pre-stream error formatting", func(t *testing.T) {
		h := genkithttp.NewHandler(publicFlow, genkithttp.WithErrorEncoder(func(w http.ResponseWriter, _ *http.Request, err error) {
			w.WriteHeader(http.StatusTeapot)
			_, _ = w.Write([]byte("custom:" + err.Error()))
		}))
		req := httptest.NewRequest(http.MethodPost, "/", strings.NewReader(`{"data":"x"}`))
		w := httptest.NewRecorder()
		h.ServeHTTP(w, req)
		if w.Code != http.StatusTeapot || w.Body.String() != "custom:upgrade to pro plan" {
			t.Errorf("got status=%d body=%q", w.Code, w.Body.String())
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
			h := genkithttp.NewHandler(defineFlow(fmt.Sprintf("disconnect%d", i), tt.selfCancel, started), genkithttp.WithHeartbeat(0))

			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			req := httptest.NewRequestWithContext(ctx, http.MethodPost, "/", strings.NewReader(`{"data":"x"}`))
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

type tenantStreamManager struct {
	inner     streaming.StreamManager
	tenantKey genkit.ContextKey[string]
	mu        sync.Mutex
	owners    map[string]string
}

func (m *tenantStreamManager) Open(ctx context.Context, streamID string) (streaming.StreamInput, error) {
	tenant, _ := m.tenantKey.FromContext(ctx)
	m.mu.Lock()
	m.owners[streamID] = tenant
	m.mu.Unlock()
	return m.inner.Open(ctx, streamID)
}

func (m *tenantStreamManager) Subscribe(ctx context.Context, streamID string) (<-chan streaming.StreamEvent, func(), error) {
	tenant, _ := m.tenantKey.FromContext(ctx)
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

	t.Run("emits stream ID, replays on reconnect, enforces tenant context, returns 204 on unknown", func(t *testing.T) {
		tenantKey := genkit.NewContextKey[string]("tenant")
		inner := streaming.NewInMemoryStreamManager()
		defer inner.Close()
		sm := &tenantStreamManager{inner: inner, tenantKey: tenantKey, owners: map[string]string{}}

		h := genkithttp.NewHandler(streamingFlow, genkithttp.WithStreamManager(sm), genkithttp.WithHeartbeat(0))

		// First request as tenant-A.
		req1 := httptest.NewRequest(http.MethodPost, "/durable?stream=true", strings.NewReader(`{"data":"ab"}`))
		req1 = req1.WithContext(tenantKey.WithValue(req1.Context(), "tenant-A"))
		w1 := httptest.NewRecorder()
		h.ServeHTTP(w1, req1)

		streamID := w1.Header().Get(genkithttp.HeaderStreamID)
		if streamID == "" {
			t.Fatal("missing X-Genkit-Stream-Id header")
		}
		if w1.Header().Get(genkithttp.HeaderTraceID) == "" {
			t.Error("missing X-Genkit-Trace-Id header on durable stream")
		}
		wantBody := "data: {\"message\":\"a\"}\n\ndata: {\"message\":\"b\"}\n\ndata: {\"result\":\"ab-done\"}\n\n"
		if w1.Body.String() != wantBody {
			t.Errorf("initial body =\n%q\nwant:\n%q", w1.Body.String(), wantBody)
		}

		// Reconnect as tenant-B -> 403 PERMISSION_DENIED.
		reqForbidden := httptest.NewRequest(http.MethodPost, "/durable?stream=true", nil)
		reqForbidden.Header.Set(genkithttp.HeaderStreamID, streamID)
		reqForbidden = reqForbidden.WithContext(tenantKey.WithValue(reqForbidden.Context(), "tenant-B"))
		wForbidden := httptest.NewRecorder()
		h.ServeHTTP(wForbidden, reqForbidden)
		if wForbidden.Code != http.StatusForbidden {
			t.Errorf("cross-tenant reconnect status = %d, want 403; body = %s", wForbidden.Code, wForbidden.Body.String())
		}

		// Reconnect as tenant-A -> replays all chunks + result.
		req2 := httptest.NewRequest(http.MethodPost, "/durable?stream=true", nil)
		req2.Header.Set(genkithttp.HeaderStreamID, streamID)
		req2 = req2.WithContext(tenantKey.WithValue(req2.Context(), "tenant-A"))
		w2 := httptest.NewRecorder()
		h.ServeHTTP(w2, req2)
		if w2.Code != http.StatusOK || w2.Body.String() != wantBody {
			t.Errorf("replay status=%d body=%q, want 200 / %q", w2.Code, w2.Body.String(), wantBody)
		}

		// Unknown stream ID -> 204 No Content.
		req3 := httptest.NewRequest(http.MethodPost, "/durable?stream=true", nil)
		req3.Header.Set(genkithttp.HeaderStreamID, "unknown-id")
		w3 := httptest.NewRecorder()
		h.ServeHTTP(w3, req3)
		if w3.Code != http.StatusNoContent {
			t.Errorf("unknown stream status = %d, want 204", w3.Code)
		}
	})

	t.Run("enforces WithStreamTimeout on detached run after client disconnect", func(t *testing.T) {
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

		sm := streaming.NewInMemoryStreamManager()
		defer sm.Close()
		h := genkithttp.NewHandler(hangingFlow,
			genkithttp.WithStreamManager(sm),
			genkithttp.WithStreamTimeout(60*time.Millisecond),
			genkithttp.WithHeartbeat(10*time.Millisecond),
		)

		reqCtx, cancelReq := context.WithCancel(context.Background())
		req := httptest.NewRequestWithContext(reqCtx, http.MethodPost, "/hang?stream=true", strings.NewReader(`{"data":"x"}`))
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

		// Detached execution should be canceled by WithStreamTimeout.
		select {
		case <-finished:
		case <-time.After(time.Second):
			t.Fatal("detached durable flow was not bounded by WithStreamTimeout")
		}
		if !timedOut.Load() {
			t.Error("expected detached flow context to fail with context.DeadlineExceeded")
		}
	})
}

func TestHandler_ContextPropagation(t *testing.T) {
	g := genkit.MustInit(context.Background())

	type plainKey struct{}
	type user struct {
		UID string `json:"uid"`
	}
	userKey := genkit.NewContextKey[user]("auth")

	tool := genkit.DefineTool(g, "readCtxTool", "reads context values",
		func(ctx context.Context, _ struct{}) (string, error) {
			u, ok := userKey.FromContext(ctx)
			if !ok {
				return "", errors.New("missing userKey")
			}
			plain, _ := ctx.Value(plainKey{}).(string)
			return u.UID + ":" + plain, nil
		})

	flow := genkit.DefineFlow(g, "ctxFlow", func(ctx context.Context, _ string) (string, error) {
		return tool.Run(ctx, struct{}{})
	})

	// Standard HTTP middleware populates both plain context.WithValue and genkit.ContextKey.
	mw := func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			ctx := context.WithValue(r.Context(), plainKey{}, "plain-val")
			ctx = userKey.WithValue(ctx, user{UID: "u-99"})
			next.ServeHTTP(w, r.WithContext(ctx))
		})
	}

	h := mw(genkithttp.NewHandler(flow))
	req := httptest.NewRequest(http.MethodPost, "/ctxFlow", strings.NewReader(`{"data":"go"}`))
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	if w.Code != http.StatusOK {
		t.Fatalf("status = %d, body = %s", w.Code, w.Body.String())
	}
	if !strings.Contains(w.Body.String(), `"u-99:plain-val"`) {
		t.Errorf("body = %q, want u-99:plain-val", w.Body.String())
	}

	// Verify Dev UI / reflection fallback through ActionContext when running flow directly.
	devCtx := core.WithActionContext(context.Background(), core.ActionContext{
		"auth": map[string]any{"uid": "dev-ui-user"},
	})
	devCtx = context.WithValue(devCtx, plainKey{}, "dev")
	got, err := flow.Run(devCtx, "go")
	if err != nil {
		t.Fatalf("flow.Run(devCtx): %v", err)
	}
	if got != "dev-ui-user:dev" {
		t.Errorf("got %q, want %q", got, "dev-ui-user:dev")
	}
}

func TestLowLevelWireHelpers(t *testing.T) {
	t.Run("WriteResult encodes JSON result envelope", func(t *testing.T) {
		w := httptest.NewRecorder()
		if err := genkithttp.WriteResult(w, map[string]int{"n": 7}); err != nil {
			t.Fatalf("WriteResult: %v", err)
		}
		if w.Code != http.StatusOK || w.Header().Get("Content-Type") != "application/json" {
			t.Errorf("status=%d ct=%q", w.Code, w.Header().Get("Content-Type"))
		}
		if strings.TrimSpace(w.Body.String()) != `{"result":{"n":7}}` {
			t.Errorf("body = %q", w.Body.String())
		}
	})

	t.Run("SSEWriter frames messages, comments, result, and error", func(t *testing.T) {
		w := httptest.NewRecorder()
		sse := genkithttp.NewSSEWriter(w)
		defer sse.Close()

		if err := sse.WriteComment("hello"); err != nil {
			t.Fatal(err)
		}
		if err := sse.WriteMessage("chunk"); err != nil {
			t.Fatal(err)
		}
		if err := sse.WriteResult(42); err != nil {
			t.Fatal(err)
		}
		want := ": hello\n\ndata: {\"message\":\"chunk\"}\n\ndata: {\"result\":42}\n\n"
		if w.Body.String() != want {
			t.Errorf("got:\n%q\nwant:\n%q", w.Body.String(), want)
		}
	})

	t.Run("DecodeRequest reads bytes without Content-Length", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodPost, "/", io.NopCloser(bytes.NewBufferString(`{"data":[1,2]}`)))
		req.ContentLength = -1
		got, err := genkithttp.DecodeRequest(httptest.NewRecorder(), req, 1024)
		if err != nil {
			t.Fatalf("DecodeRequest: %v", err)
		}
		if string(got.Data) != `[1,2]` {
			t.Errorf("Data = %s, want [1,2]", got.Data)
		}
	})

	t.Run("WantsStream reports false for non-streaming request", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodPost, "/flow", nil)
		req.Header.Set("Accept", "application/json")
		want, err := genkithttp.WantsStream(req)
		if err != nil || want {
			t.Errorf("WantsStream = (%v, %v), want (false, nil)", want, err)
		}
	})
}
