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

package tracing

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"

	"github.com/firebase/genkit/go/internal/tracingbridge"
	"go.opentelemetry.io/otel"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
)

type recordingSpanExporter struct {
	mu    sync.Mutex
	spans []sdktrace.ReadOnlySpan
}

func (e *recordingSpanExporter) ExportSpans(_ context.Context, spans []sdktrace.ReadOnlySpan) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.spans = append(e.spans, spans...)
	return nil
}

func (e *recordingSpanExporter) Shutdown(context.Context) error { return nil }

func (e *recordingSpanExporter) count() int {
	e.mu.Lock()
	defer e.mu.Unlock()
	return len(e.spans)
}

func TestOTelInstrumentationForceFlush(t *testing.T) {
	t.Run("dedicated TracerProvider", func(t *testing.T) {
		exp := &recordingSpanExporter{}
		tp := sdktrace.NewTracerProvider(
			sdktrace.WithBatcher(exp, sdktrace.WithBatchTimeout(30*time.Second)),
		)
		defer tp.Shutdown(context.Background())

		orig := activeInstrumentations()
		defer func() {
			resetInstrumentation()
			if len(orig) > 0 {
				SetInstrumentation(orig...)
			}
		}()

		SetInstrumentation(&OTelInstrumentation{TracerProvider: tp})

		_, err := RunInNewSpan(context.Background(), &SpanMetadata{Name: "dedicated-flush", Type: "action"}, "in",
			func(_ context.Context, _ string) (string, error) { return "ok", nil },
		)
		if err != nil {
			t.Fatalf("RunInNewSpan failed: %v", err)
		}

		// With a 30s batch timeout, the span should still be buffered before flush.
		if got := exp.count(); got != 0 {
			t.Fatalf("exported spans before flush = %d, want 0", got)
		}

		if err := tracingbridge.FlushTelemetry(context.Background()); err != nil {
			t.Fatalf("FlushTelemetry failed: %v", err)
		}
		if got := exp.count(); got != 1 {
			t.Fatalf("exported spans after flush = %d, want 1", got)
		}
	})

	t.Run("global TracerProvider", func(t *testing.T) {
		exp := &recordingSpanExporter{}
		tp := sdktrace.NewTracerProvider(
			sdktrace.WithBatcher(exp, sdktrace.WithBatchTimeout(30*time.Second)),
		)
		defer tp.Shutdown(context.Background())

		prevTP := otel.GetTracerProvider()
		otel.SetTracerProvider(tp)
		defer otel.SetTracerProvider(prevTP)

		resetInstrumentation()

		_, err := RunInNewSpan(context.Background(), &SpanMetadata{Name: "global-flush", Type: "action"}, "in",
			func(_ context.Context, _ string) (string, error) { return "ok", nil },
		)
		if err != nil {
			t.Fatalf("RunInNewSpan failed: %v", err)
		}

		if got := exp.count(); got != 0 {
			t.Fatalf("exported spans before flush = %d, want 0", got)
		}

		if err := tracingbridge.FlushTelemetry(context.Background()); err != nil {
			t.Fatalf("FlushTelemetry failed: %v", err)
		}
		if got := exp.count(); got != 1 {
			t.Fatalf("exported spans after flush = %d, want 1", got)
		}
	})
}

type flushableTestProvider struct {
	flushed int
	err     error
}

func (p *flushableTestProvider) StartSpan(ctx context.Context, _ *SpanInfo) (context.Context, Span) {
	return ctx, nil
}

func (p *flushableTestProvider) ForceFlush(_ context.Context) error {
	p.flushed++
	return p.err
}

type nonFlushableTestProvider struct{}

func (nonFlushableTestProvider) StartSpan(ctx context.Context, _ *SpanInfo) (context.Context, Span) {
	return ctx, nil
}

func TestFlushTelemetryCustomProvider(t *testing.T) {
	defer resetInstrumentation()

	wantErr := errors.New("flush failed")
	p1 := &flushableTestProvider{}
	p2 := &flushableTestProvider{err: wantErr}
	SetInstrumentation(p1, nonFlushableTestProvider{}, p2)

	err := tracingbridge.FlushTelemetry(context.Background())
	if !errors.Is(err, wantErr) {
		t.Fatalf("FlushTelemetry error = %v, want %v", err, wantErr)
	}
	if p1.flushed != 1 {
		t.Errorf("p1.flushed = %d, want 1", p1.flushed)
	}
	if p2.flushed != 1 {
		t.Errorf("p2.flushed = %d, want 1", p2.flushed)
	}
}
