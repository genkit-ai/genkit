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
	"encoding/binary"
	"errors"
	"sync"
	"sync/atomic"
	"testing"

	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/propagation"
	"go.opentelemetry.io/otel/trace"
	"go.opentelemetry.io/otel/trace/noop"
)

// recordingTracerProvider is a minimal OpenTelemetry API TracerProvider used
// by unit tests in this package without pulling in go.opentelemetry.io/otel/sdk.
// Real SDK integration tests live in the go/tests module.
type recordingTracerProvider struct {
	noop.TracerProvider
	seq   atomic.Uint64
	mu    sync.Mutex
	ended []*recordedOTelSpan
}

func newRecordingTracerProvider() *recordingTracerProvider {
	return &recordingTracerProvider{}
}

func (p *recordingTracerProvider) Tracer(string, ...trace.TracerOption) trace.Tracer {
	return &recordingTracer{provider: p}
}

func (p *recordingTracerProvider) Ended() []*recordedOTelSpan {
	p.mu.Lock()
	defer p.mu.Unlock()
	out := make([]*recordedOTelSpan, len(p.ended))
	copy(out, p.ended)
	return out
}

type recordingTracer struct {
	noop.Tracer
	provider *recordingTracerProvider
}

func (t *recordingTracer) Start(ctx context.Context, spanName string, opts ...trace.SpanStartOption) (context.Context, trace.Span) {
	cfg := trace.NewSpanStartConfig(opts...)
	startAttrs := make(map[string]string, len(cfg.Attributes()))
	for _, kv := range cfg.Attributes() {
		startAttrs[string(kv.Key)] = kv.Value.Emit()
	}

	parent := trace.SpanContextFromContext(ctx)
	var traceID trace.TraceID
	if parent.IsValid() {
		traceID = parent.TraceID()
	} else {
		binary.BigEndian.PutUint64(traceID[8:], t.provider.seq.Add(1))
	}
	var spanID trace.SpanID
	binary.BigEndian.PutUint64(spanID[:], t.provider.seq.Add(1))

	s := &recordedOTelSpan{
		provider:   t.provider,
		name:       spanName,
		sc:         trace.NewSpanContext(trace.SpanContextConfig{TraceID: traceID, SpanID: spanID, TraceFlags: trace.FlagsSampled}),
		startAttrs: startAttrs,
	}
	return trace.ContextWithSpan(ctx, s), s
}

type recordedOTelSpan struct {
	noop.Span
	provider   *recordingTracerProvider
	name       string
	sc         trace.SpanContext
	startAttrs map[string]string

	mu     sync.Mutex
	status codes.Code
	desc   string
	errs   []error
}

func (s *recordedOTelSpan) SpanContext() trace.SpanContext { return s.sc }
func (s *recordedOTelSpan) IsRecording() bool              { return true }

func (s *recordedOTelSpan) RecordError(err error, _ ...trace.EventOption) {
	if err == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.errs = append(s.errs, err)
}

func (s *recordedOTelSpan) SetStatus(code codes.Code, description string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.status = code
	s.desc = description
}

func (s *recordedOTelSpan) End(...trace.SpanEndOption) {
	s.provider.mu.Lock()
	defer s.provider.mu.Unlock()
	s.provider.ended = append(s.provider.ended, s)
}

// TestOTelInstrumentation_EmptyIDsWhenUnconfigured verifies that
// OTelInstrumentation installs no provider of its own. With OTel's no-op
// provider (nothing configured) its span ids are invalid, so TraceInfo reports
// empty rather than an all-zero span.
func TestOTelInstrumentation_EmptyIDsWhenUnconfigured(t *testing.T) {
	prev := otel.GetTracerProvider()
	t.Cleanup(func() { otel.SetTracerProvider(prev) })
	otel.SetTracerProvider(noop.NewTracerProvider())

	o := &OTelInstrumentation{}
	info := &SpanInfo{metadata: &spanMetadata{Name: "n"}}
	_, span := o.StartSpan(context.Background(), info)
	got := span.TraceInfo()
	span.End(&SpanResult{})
	if got.TraceID != "" || got.SpanID != "" {
		t.Errorf("TraceInfo = %+v, want empty (no provider configured)", got)
	}
}

// TestOTelInstrumentation_EmptyIDsUnderRemoteParent covers a request carrying
// a traceparent with nothing configured: the no-op span echoes the remote
// parent's context, which must not be reported as this span's ids.
func TestOTelInstrumentation_EmptyIDsUnderRemoteParent(t *testing.T) {
	prev := otel.GetTracerProvider()
	t.Cleanup(func() { otel.SetTracerProvider(prev) })
	otel.SetTracerProvider(noop.NewTracerProvider())

	ctx := propagation.TraceContext{}.Extract(context.Background(), propagation.MapCarrier{
		"traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
	})
	o := &OTelInstrumentation{}
	_, span := o.StartSpan(ctx, &SpanInfo{metadata: &spanMetadata{Name: "n"}})
	got := span.TraceInfo()
	span.End(&SpanResult{})
	if got.TraceID != "" || got.SpanID != "" {
		t.Errorf("TraceInfo = %+v, want empty (no provider configured)", got)
	}
}

// TestOTelInstrumentation_SkipsEncodingWhenNotRecording checks that a span the
// no-op provider discards is not paid for: the end write, which JSON-encodes
// input and output, is skipped. Realtime is pinned off: with it on, input is
// seeded as a start option, before recording is known (and is then reused by
// the other providers through the cache).
func TestOTelInstrumentation_SkipsEncodingWhenNotRecording(t *testing.T) {
	prevRealtime := realtimeTelemetryActive
	realtimeTelemetryActive = false
	t.Cleanup(func() { realtimeTelemetryActive = prevRealtime })

	prev := otel.GetTracerProvider()
	t.Cleanup(func() { otel.SetTracerProvider(prev) })
	otel.SetTracerProvider(noop.NewTracerProvider())

	sm := &spanMetadata{Name: "n", Input: "in"}
	o := &OTelInstrumentation{}
	_, span := o.StartSpan(context.Background(), &SpanInfo{metadata: sm})
	sm.Output = "out"
	span.End(&SpanResult{output: "out"})
	if sm.inputJSON != nil || sm.outputJSON != nil {
		t.Error("input/output were JSON-encoded for a non-recording span")
	}
}

// TestOTelInstrumentation_DedicatedTracerProvider checks that a provider set
// on the field receives Genkit spans and the global one does not.
func TestOTelInstrumentation_DedicatedTracerProvider(t *testing.T) {
	globalTP := newRecordingTracerProvider()
	prev := otel.GetTracerProvider()
	t.Cleanup(func() { otel.SetTracerProvider(prev) })
	otel.SetTracerProvider(globalTP)

	dedicatedTP := newRecordingTracerProvider()
	useInstrumentation(t, &OTelInstrumentation{
		TracerProvider: dedicatedTP,
	})

	wantErr := errors.New("boom")
	_, _ = RunInNewSpan(context.Background(), &SpanMetadata{Name: "root", Type: "action"}, "in",
		func(ctx context.Context, _ string) (string, error) { return "", wantErr })

	spans := dedicatedTP.Ended()
	if len(spans) != 1 || spans[0].name != "root" {
		t.Fatalf("dedicated provider got %v, want one span named root", spans)
	}
	if spans[0].status != codes.Error || spans[0].desc != "boom" {
		t.Errorf("status = (%v, %q), want error boom", spans[0].status, spans[0].desc)
	}
	if n := len(globalTP.Ended()); n != 0 {
		t.Errorf("global provider got %d spans, want 0", n)
	}
}

// TestOTelInstrumentation_SeedsInputAtStartWhenRealtime checks that, when live
// export is active, a span carries its input and init from the moment it
// starts, so a live exporter shows what an in-flight span was invoked with.
func TestOTelInstrumentation_SeedsInputAtStartWhenRealtime(t *testing.T) {
	prevRealtime := realtimeTelemetryActive
	realtimeTelemetryActive = true
	t.Cleanup(func() { realtimeTelemetryActive = prevRealtime })

	tp := newRecordingTracerProvider()
	useInstrumentation(t, &OTelInstrumentation{
		TracerProvider: tp,
	})

	_, err := RunInNewSpan(context.Background(),
		&SpanMetadata{Name: "act", Type: "action", Init: map[string]string{"k": "v"}},
		"my-input",
		func(ctx context.Context, in string) (any, error) { return "out", nil })
	if err != nil {
		t.Fatalf("RunInNewSpan() error: %v", err)
	}

	spans := tp.Ended()
	if len(spans) != 1 {
		t.Fatalf("started %d spans, want 1", len(spans))
	}
	if got := spans[0].startAttrs["genkit:input"]; got != `"my-input"` {
		t.Errorf("genkit:input at start = %q, want %q", got, `"my-input"`)
	}
	if got := spans[0].startAttrs["genkit:init"]; got != `{"k":"v"}` {
		t.Errorf("genkit:init at start = %q, want %q", got, `{"k":"v"}`)
	}
}
