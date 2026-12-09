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
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/codes"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"go.opentelemetry.io/otel/trace"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/genkithttp"
	"github.com/genkit-ai/genkit-go/v2/tracing"
)

// TestOTelInstrumentation_RealIDsWhenConfigured verifies that once a real SDK
// provider is registered (a user's setup, or a plugin), OTelInstrumentation
// reads it and yields real ids.
func TestOTelInstrumentation_RealIDsWhenConfigured(t *testing.T) {
	prev := otel.GetTracerProvider()
	tp := sdktrace.NewTracerProvider()
	t.Cleanup(func() {
		_ = tp.Shutdown(context.Background())
		otel.SetTracerProvider(prev)
	})
	otel.SetTracerProvider(tp)

	var got tracing.TraceInfo
	_, err := tracing.RunInNewSpan(context.Background(), &tracing.SpanMetadata{Name: "n"}, "",
		func(ctx context.Context, _ string) (string, error) {
			got = tracing.SpanTraceInfo(ctx)
			return "", nil
		})
	if err != nil {
		t.Fatalf("RunInNewSpan() error: %v", err)
	}
	if got.TraceID == "" || got.SpanID == "" {
		t.Errorf("TraceInfo = %+v, want real ids (provider configured)", got)
	}
}

// TestOTelInstrumentation_DedicatedTracerProvider checks that a real SDK
// provider set on OTelInstrumentation receives Genkit spans and the global
// provider does not.
func TestOTelInstrumentation_DedicatedTracerProvider(t *testing.T) {
	globalExp := tracetest.NewInMemoryExporter()
	globalTP := sdktrace.NewTracerProvider(sdktrace.WithSyncer(globalExp))
	prev := otel.GetTracerProvider()
	otel.SetTracerProvider(globalTP)

	exp := tracetest.NewInMemoryExporter()
	dedicatedTP := sdktrace.NewTracerProvider(sdktrace.WithSyncer(exp))
	tracing.SetInstrumentation(&tracing.OTelInstrumentation{
		TracerProvider: dedicatedTP,
	})
	t.Cleanup(func() {
		tracing.SetInstrumentation()
		_ = dedicatedTP.Shutdown(context.Background())
		_ = globalTP.Shutdown(context.Background())
		otel.SetTracerProvider(prev)
	})

	wantErr := errors.New("boom")
	_, _ = tracing.RunInNewSpan(context.Background(), &tracing.SpanMetadata{Name: "root", Type: "action"}, "in",
		func(ctx context.Context, _ string) (string, error) { return "", wantErr })

	spans := exp.GetSpans()
	if len(spans) != 1 || spans[0].Name != "root" {
		t.Fatalf("dedicated provider got %v, want one span named root", spans)
	}
	if spans[0].Status.Code != codes.Error || spans[0].Status.Description != "boom" {
		t.Errorf("status = %+v, want error boom", spans[0].Status)
	}
	if n := len(globalExp.GetSpans()); n != 0 {
		t.Errorf("global provider got %d spans, want 0", n)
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
