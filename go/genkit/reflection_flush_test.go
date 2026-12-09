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

package genkit

import (
	"bytes"
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
	"time"

	"github.com/firebase/genkit/go/core/tracing"
	"go.opentelemetry.io/otel"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
)

type batchCaptureExporter struct {
	mu    sync.Mutex
	spans []sdktrace.ReadOnlySpan
}

func (e *batchCaptureExporter) ExportSpans(_ context.Context, spans []sdktrace.ReadOnlySpan) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.spans = append(e.spans, spans...)
	return nil
}

func (e *batchCaptureExporter) Shutdown(context.Context) error { return nil }

func (e *batchCaptureExporter) snapshot() []sdktrace.ReadOnlySpan {
	e.mu.Lock()
	defer e.mu.Unlock()
	out := make([]sdktrace.ReadOnlySpan, len(e.spans))
	copy(out, e.spans)
	return out
}

func (e *batchCaptureExporter) reset() {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.spans = nil
}

func setupBatchedOTel(t *testing.T) *batchCaptureExporter {
	t.Helper()
	exp := &batchCaptureExporter{}
	tp := sdktrace.NewTracerProvider(
		sdktrace.WithBatcher(exp, sdktrace.WithBatchTimeout(30*time.Second)),
	)
	prevTP := otel.GetTracerProvider()
	otel.SetTracerProvider(tp)
	tracing.SetInstrumentation(&tracing.OTelInstrumentation{TracerProvider: tp})
	t.Cleanup(func() {
		tracing.SetInstrumentation()
		otel.SetTracerProvider(prevTP)
		_ = tp.Shutdown(context.Background())
	})
	return exp
}

func spanAttrString(s sdktrace.ReadOnlySpan, key string) string {
	for _, kv := range s.Attributes() {
		if string(kv.Key) == key {
			return kv.Value.AsString()
		}
	}
	return ""
}

func TestReflectionRunActionFlushesTelemetry(t *testing.T) {
	isolateReflectionEnv(t)
	exp := setupBatchedOTel(t)

	g := Init(context.Background())
	DefineFlow(g, "okFlow", func(_ context.Context, in string) (string, error) {
		return "hello " + in, nil
	})
	DefineFlow(g, "errFlow", func(_ context.Context, _ string) (string, error) {
		return "", errors.New("boom")
	})

	s := &reflectionServer{activeActions: newActiveActionsMap()}
	srv := httptest.NewServer(serveMux(g, s))
	defer srv.Close()

	tests := []struct {
		name      string
		url       string
		body      string
		wantState string
	}{
		{
			name:      "non-streaming success",
			url:       srv.URL + "/api/runAction",
			body:      `{"key":"/flow/okFlow","input":"world"}`,
			wantState: "success",
		},
		{
			name:      "streaming success",
			url:       srv.URL + "/api/runAction?stream=true",
			body:      `{"key":"/flow/okFlow","input":"stream"}`,
			wantState: "success",
		},
		{
			name:      "non-streaming error",
			url:       srv.URL + "/api/runAction",
			body:      `{"key":"/flow/errFlow","input":"bad"}`,
			wantState: "error",
		},
		{
			name:      "streaming error",
			url:       srv.URL + "/api/runAction?stream=true",
			body:      `{"key":"/flow/errFlow","input":"bad"}`,
			wantState: "error",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			exp.reset()

			resp, err := http.Post(tc.url, "application/json", bytes.NewBufferString(tc.body))
			if err != nil {
				t.Fatalf("POST %s failed: %v", tc.url, err)
			}
			if _, err := io.ReadAll(resp.Body); err != nil {
				t.Fatalf("reading response body failed: %v", err)
			}
			resp.Body.Close()

			// The span must already be exported by the time the HTTP response completes
			// even though the batch processor has a 30s timeout.
			spans := exp.snapshot()
			if len(spans) == 0 {
				t.Fatalf("exported spans = 0, want >= 1")
			}
			root := spans[len(spans)-1]
			if root.EndTime().IsZero() {
				t.Errorf("root span EndTime is zero, want finalized span")
			}
			if got := spanAttrString(root, "genkit:state"); got != tc.wantState {
				t.Errorf("root span genkit:state = %q, want %q", got, tc.wantState)
			}
		})
	}
}

func TestReflectionServerShutdownFlushesTelemetry(t *testing.T) {
	isolateReflectionEnv(t)
	exp := setupBatchedOTel(t)

	g := Init(context.Background())

	ctx, cancel := context.WithCancel(context.Background())
	errCh := make(chan error, 1)
	startCh := make(chan struct{})

	cfg := reflectionConfig{
		host:   "127.0.0.1",
		port:   0,
		pinned: true,
	}
	srv := startReflectionServer(ctx, g, cfg, errCh, startCh)
	if srv == nil {
		t.Fatalf("startReflectionServer returned nil: %v", <-errCh)
	}
	<-startCh

	// Create a span directly so it sits buffered in the 30s BatchSpanProcessor.
	_, err := tracing.RunInNewSpan(context.Background(), &tracing.SpanMetadata{
		Name: "pending-before-shutdown",
		Type: "action",
	}, "in", func(_ context.Context, _ string) (string, error) {
		return "done", nil
	})
	if err != nil {
		t.Fatalf("RunInNewSpan failed: %v", err)
	}
	if got := len(exp.snapshot()); got != 0 {
		t.Fatalf("exported spans before shutdown = %d, want 0", got)
	}

	// Cancel context to trigger reflection server graceful shutdown (SIGINT/SIGTERM path).
	cancel()

	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if len(exp.snapshot()) >= 1 {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("exported spans after shutdown = %d, want >= 1", len(exp.snapshot()))
}
