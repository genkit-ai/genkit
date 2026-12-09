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

package api_test

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"go.opentelemetry.io/otel"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"go.opentelemetry.io/otel/trace"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/genkithttp"
	"github.com/genkit-ai/genkit-go/v2/tracing"
)

// TestOTelInstrumentation_RealIDsWhenConfigured verifies that once a real SDK
// provider is registered globally (a user's setup, or a plugin),
// OTelInstrumentation reads it and reports the ids of the span the SDK
// exports. Comparing against the exported span matters: when no provider
// tracks ids, Genkit mints its own, so non-empty ids alone prove nothing.
func TestOTelInstrumentation_RealIDsWhenConfigured(t *testing.T) {
	exp := tracetest.NewInMemoryExporter()
	tp := sdktrace.NewTracerProvider(sdktrace.WithSyncer(exp))
	prev := otel.GetTracerProvider()
	otel.SetTracerProvider(tp)
	tracing.SetInstrumentation(&tracing.OTelInstrumentation{})
	t.Cleanup(func() {
		tracing.SetInstrumentation()
		_ = tp.Shutdown(context.Background())
		otel.SetTracerProvider(prev)
	})

	var got tracing.TraceInfo
	_, err := tracing.RunInNewSpan(context.Background(), &tracing.SpanMetadata{Name: "n"}, "",
		func(ctx context.Context, _ string) (string, error) {
			got = tracing.SpanTraceInfo(ctx)
			return "", nil
		})
	if err != nil {
		t.Fatalf("RunInNewSpan() error: %v", err)
	}

	spans := exp.GetSpans()
	if len(spans) != 1 {
		t.Fatalf("exported %d spans, want 1", len(spans))
	}
	sc := spans[0].SpanContext
	if got.TraceID != sc.TraceID().String() || got.SpanID != sc.SpanID().String() {
		t.Errorf("TraceInfo = %+v, want the exported span's ids (trace %s, span %s)",
			got, sc.TraceID(), sc.SpanID())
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
	h := genkithttp.NewHandler(flow)

	const wantTraceID = "4bf92f3577b34da6a3ce929d0e0e4736"
	req := httptest.NewRequest(http.MethodPost, "/traceFlow", strings.NewReader(`{"data":"go"}`))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("traceparent", "00-"+wantTraceID+"-00f067aa0ba902b7-01")
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	if w.Code != http.StatusOK {
		t.Fatalf("status = %d, body = %s", w.Code, w.Body.String())
	}
	if got := w.Header().Get(genkithttp.HeaderTraceID); got != wantTraceID {
		t.Errorf("X-Genkit-Trace-Id = %q, want %q", got, wantTraceID)
	}
	if !strings.Contains(w.Body.String(), wantTraceID) {
		t.Errorf("flow saw trace = %s, want %q", w.Body.String(), wantTraceID)
	}
}
