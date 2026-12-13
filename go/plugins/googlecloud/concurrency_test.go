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

package googlecloud

import (
	"context"
	"fmt"
	"log/slog"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"cloud.google.com/go/logging"
	"go.opentelemetry.io/otel/attribute"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
)

func TestTelemetryAndLogging_Concurrent(t *testing.T) {
	mockExporter := NewTestSpanExporter()
	adjuster := &AdjustingTraceExporter{
		exporter: mockExporter,
		modules: []Telemetry{
			NewActionTelemetry(),
			NewGenerateTelemetry(),
			NewFeatureTelemetry(),
			NewPathTelemetry(),
			NewEngagementTelemetry(),
		},
		logInputAndOutput: true,
		projectId:         "test-project",
	}

	tp := sdktrace.NewTracerProvider(
		sdktrace.WithSpanProcessor(sdktrace.NewSimpleSpanProcessor(adjuster)),
	)
	t.Cleanup(func() { _ = tp.Shutdown(context.Background()) })

	var logCount atomic.Int64
	handler := newHandler(slog.LevelInfo, func(e logging.Entry) {
		logCount.Add(1)
	}, "test-project")
	log := slog.New(handler)

	tracer := tp.Tracer("concurrent-test")
	const workers = 16
	start := make(chan struct{})
	var wg sync.WaitGroup
	wg.Add(workers)
	for i := range workers {
		go func(id int) {
			defer wg.Done()
			<-start
			ctx, span := tracer.Start(context.Background(), fmt.Sprintf("span-%d", id))
			span.SetAttributes(
				attribute.String("genkit:type", "action"),
				attribute.String("genkit:name", fmt.Sprintf("tool-%d", id)),
				attribute.String("genkit:metadata:subtype", "tool"),
				attribute.String("genkit:path", fmt.Sprintf("/{flow-%d,t:flow}/{tool-%d,t:action}", id, id)),
				attribute.String("genkit:input", fmt.Sprintf("in-%d", id)),
				attribute.String("genkit:output", fmt.Sprintf("out-%d", id)),
			)
			log.InfoContext(ctx, "worker log", "worker", id)
			span.End()
		}(i)
	}
	close(start)
	wg.Wait()

	if err := tp.ForceFlush(context.Background()); err != nil {
		t.Fatalf("ForceFlush: %v", err)
	}
	deadline := time.Now().Add(2 * time.Second)
	for len(mockExporter.GetExportedSpans()) < workers && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
	}
	if got := len(mockExporter.GetExportedSpans()); got != workers {
		t.Errorf("exported spans = %d, want %d", got, workers)
	}
	if got := logCount.Load(); got != workers {
		t.Errorf("log entries = %d, want %d", got, workers)
	}
}
