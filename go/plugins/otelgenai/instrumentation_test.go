// Copyright 2025 Google LLC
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

package otelgenai

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"

	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	oteltrace "go.opentelemetry.io/otel/trace"

	"github.com/genkit-ai/genkit-go/plugins/otelgenai/internal/genai"
	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/action"
	"github.com/genkit-ai/genkit-go/v2/status"
	"github.com/genkit-ai/genkit-go/v2/tracing"
)

// setup installs an in-memory OTel span recorder and configures the GenAI
// instrumentation, returning the recorder and restoring global state on cleanup.
func setup(t *testing.T, opts *Options) *tracetest.SpanRecorder {
	t.Helper()
	sr := tracetest.NewSpanRecorder()
	tp := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(sr))
	prev := otel.GetTracerProvider()
	otel.SetTracerProvider(tp)

	tracing.SetInstrumentation(New(opts))
	t.Cleanup(func() {
		tracing.SetInstrumentation()
		otel.SetTracerProvider(prev)
	})
	return sr
}

// attrMap collapses a span's attributes into a map for easy assertions.
func attrMap(span sdktrace.ReadOnlySpan) map[string]attribute.Value {
	m := map[string]attribute.Value{}
	for _, kv := range span.Attributes() {
		m[string(kv.Key)] = kv.Value
	}
	return m
}

func findSpan(t *testing.T, sr *tracetest.SpanRecorder, name string) sdktrace.ReadOnlySpan {
	t.Helper()
	for _, s := range sr.Ended() {
		if s.Name() == name {
			return s
		}
	}
	t.Fatalf("span %q not found; got %v", name, spanNames(sr))
	return nil
}

func spanNames(sr *tracetest.SpanRecorder) []string {
	var names []string
	for _, s := range sr.Ended() {
		names = append(names, s.Name())
	}
	return names
}

func modelRequest() *genkit.ModelRequest {
	return &genkit.ModelRequest{
		Messages: []*genkit.Message{
			genkit.NewSystemTextMessage("be nice"),
			genkit.NewUserTextMessage("hello"),
		},
		Config: map[string]any{"temperature": 0.5, "maxOutputTokens": 100},
	}
}

func modelResponse() *genkit.ModelResponse {
	return &genkit.ModelResponse{
		Message:      genkit.NewModelTextMessage("hi there"),
		FinishReason: genkit.FinishReasonStop,
		Usage:        &genkit.GenerationUsage{InputTokens: 3, OutputTokens: 7},
	}
}

func TestModelSpan(t *testing.T) {
	sr := setup(t, &Options{})

	_, err := tracing.RunInNewSpan(context.Background(),
		&tracing.SpanMetadata{Name: "googleai/gemini-flash-latest", Type: "action", Subtype: "model"},
		modelRequest(),
		func(ctx context.Context, _ *genkit.ModelRequest) (*genkit.ModelResponse, error) {
			return modelResponse(), nil
		})
	if err != nil {
		t.Fatal(err)
	}

	span := findSpan(t, sr, "chat gemini-flash-latest")
	if span.SpanKind() != oteltrace.SpanKindClient {
		t.Errorf("span kind = %v, want client", span.SpanKind())
	}
	a := attrMap(span)
	if a[genai.AttrOperationName].AsString() != genai.OperationChat {
		t.Errorf("operation name = %v", a[genai.AttrOperationName].AsString())
	}
	if a[genai.AttrRequestModel].AsString() != "gemini-flash-latest" {
		t.Errorf("request model = %v", a[genai.AttrRequestModel].AsString())
	}
	if a[genai.AttrProviderName].AsString() != "gcp.gemini" {
		t.Errorf("provider = %v", a[genai.AttrProviderName].AsString())
	}
	if a[genai.AttrRequestTemperature].AsFloat64() != 0.5 {
		t.Errorf("temperature = %v", a[genai.AttrRequestTemperature].AsFloat64())
	}
	if a[genai.AttrRequestMaxTokens].AsInt64() != 100 {
		t.Errorf("max tokens = %v", a[genai.AttrRequestMaxTokens].AsInt64())
	}
	if got := a[genai.AttrResponseFinishReasons].AsStringSlice(); len(got) != 1 || got[0] != "stop" {
		t.Errorf("finish reasons = %v", got)
	}
	if a[genai.AttrUsageInputTokens].AsInt64() != 3 {
		t.Errorf("input tokens = %v", a[genai.AttrUsageInputTokens].AsInt64())
	}
	if a[genai.AttrUsageOutputTokens].AsInt64() != 7 {
		t.Errorf("output tokens = %v", a[genai.AttrUsageOutputTokens].AsInt64())
	}
}

func TestModelSpanToolCallsFinishReason(t *testing.T) {
	sr := setup(t, &Options{})

	resp := &genkit.ModelResponse{
		Message: genkit.NewMessage(genkit.RoleModel, nil,
			genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "getWeather"})),
		FinishReason: genkit.FinishReasonStop,
	}
	_, err := tracing.RunInNewSpan(context.Background(),
		&tracing.SpanMetadata{Name: "googleai/gemini-flash-latest", Type: "action", Subtype: "model"},
		modelRequest(),
		func(ctx context.Context, _ *genkit.ModelRequest) (*genkit.ModelResponse, error) {
			return resp, nil
		})
	if err != nil {
		t.Fatal(err)
	}
	span := findSpan(t, sr, "chat gemini-flash-latest")
	got := attrMap(span)[genai.AttrResponseFinishReasons].AsStringSlice()
	if len(got) != 1 || got[0] != "tool_calls" {
		t.Errorf("finish reasons = %v, want [tool_calls]", got)
	}
}

func TestToolSpanDisabledByDefault(t *testing.T) {
	sr := setup(t, &Options{})

	runTool(t, "getWeather")

	span := findSpan(t, sr, "getWeather")
	if span.SpanKind() != oteltrace.SpanKindInternal {
		t.Errorf("span kind = %v, want internal", span.SpanKind())
	}
	if attrMap(span)[genai.AttrGenkitActionType].AsString() != "tool.v2" {
		t.Errorf("action type attr = %v", attrMap(span)[genai.AttrGenkitActionType].AsString())
	}
}

func TestToolSpanEnabled(t *testing.T) {
	sr := setup(t, &Options{EmitToolSpans: true})

	runTool(t, "getWeather")

	span := findSpan(t, sr, "execute_tool getWeather")
	a := attrMap(span)
	if a[genai.AttrOperationName].AsString() != genai.OperationExecuteTool {
		t.Errorf("operation = %v", a[genai.AttrOperationName].AsString())
	}
	if a[genai.AttrToolName].AsString() != "getWeather" {
		t.Errorf("tool name = %v", a[genai.AttrToolName].AsString())
	}
	if a[genai.AttrToolType].AsString() != "function" {
		t.Errorf("tool type = %v", a[genai.AttrToolType].AsString())
	}
}

func TestGenericSpan(t *testing.T) {
	sr := setup(t, &Options{})

	_, err := tracing.RunInNewSpan(context.Background(),
		&tracing.SpanMetadata{Name: "myFlow", Type: "action", Subtype: "flow"},
		"in",
		func(ctx context.Context, _ string) (string, error) { return "out", nil })
	if err != nil {
		t.Fatal(err)
	}
	span := findSpan(t, sr, "myFlow")
	if span.SpanKind() != oteltrace.SpanKindInternal {
		t.Errorf("span kind = %v, want internal", span.SpanKind())
	}
	if attrMap(span)[genai.AttrGenkitActionType].AsString() != "flow" {
		t.Errorf("action type = %v", attrMap(span)[genai.AttrGenkitActionType].AsString())
	}
}

func TestContentCaptureNoContentByDefault(t *testing.T) {
	sr := setup(t, &Options{})
	runModel(t)
	a := attrMap(findSpan(t, sr, "chat gemini-flash-latest"))
	if _, ok := a[genai.AttrInputMessages]; ok {
		t.Error("input messages should be absent in NO_CONTENT mode")
	}
}

func TestContentCaptureSpanOnly(t *testing.T) {
	sr := setup(t, &Options{ContentCapturingMode: SpanOnly})
	runModel(t)
	a := attrMap(findSpan(t, sr, "chat gemini-flash-latest"))
	if a[genai.AttrInputMessages].AsString() == "" {
		t.Error("expected input messages attribute")
	}
	if a[genai.AttrSystemInstructions].AsString() == "" {
		t.Error("expected system instructions attribute")
	}
	if a[genai.AttrOutputMessages].AsString() == "" {
		t.Error("expected output messages attribute")
	}
}

func TestCaptureActionIO(t *testing.T) {
	sr := setup(t, &Options{CaptureActionIO: true})
	runModel(t)
	a := attrMap(findSpan(t, sr, "chat gemini-flash-latest"))
	if a[genai.AttrGenkitInput].AsString() == "" {
		t.Error("expected genkit.input attribute")
	}
	if a[genai.AttrGenkitOutput].AsString() == "" {
		t.Error("expected genkit.output attribute")
	}
}

// TestCaptureActionIORedactsInlineMedia checks that genkit.input/output carry a
// size marker instead of a base64 payload, without touching the caller's data.
func TestCaptureActionIORedactsInlineMedia(t *testing.T) {
	sr := setup(t, &Options{CaptureActionIO: true})
	payload := strings.Repeat("QUJD", 1000) // 4000 base64 chars, 3000 bytes
	img := "data:image/png;base64," + payload
	req := &genkit.ModelRequest{Messages: []*genkit.Message{
		genkit.NewUserMessage(genkit.NewTextPart("describe"), genkit.NewMediaPart("image/png", img)),
	}}
	resp := &genkit.ModelResponse{Message: genkit.NewModelMessage(genkit.NewMediaPart("image/png", img))}
	_, err := tracing.RunInNewSpan(context.Background(),
		&tracing.SpanMetadata{Name: "googleai/gemini-flash-latest", Type: "action", Subtype: "model"},
		req,
		func(ctx context.Context, _ *genkit.ModelRequest) (*genkit.ModelResponse, error) { return resp, nil })
	if err != nil {
		t.Fatal(err)
	}
	a := attrMap(findSpan(t, sr, "chat gemini-flash-latest"))
	for _, key := range []string{genai.AttrGenkitInput, genai.AttrGenkitOutput} {
		got := a[key].AsString()
		if strings.Contains(got, payload) {
			t.Errorf("%s contains the inline payload", key)
		}
		if !strings.Contains(got, "data:image/png;base64,[3000 bytes omitted]") {
			t.Errorf("%s = %s, want a size marker", key, got)
		}
	}
	if req.Messages[0].Content[1].Media.DataURL() != img || resp.Message.Content[0].Media.DataURL() != img {
		t.Error("redaction modified the caller's request or response")
	}
	if !strings.Contains(a[genai.AttrGenkitInput].AsString(), "describe") {
		t.Error("non-media parts should be kept")
	}
}

func TestModelSpanError(t *testing.T) {
	sr := setup(t, &Options{})

	wantErr := errors.New("boom")
	_, err := tracing.RunInNewSpan(context.Background(),
		&tracing.SpanMetadata{Name: "googleai/gemini-flash-latest", Type: "action", Subtype: "model"},
		modelRequest(),
		func(ctx context.Context, _ *genkit.ModelRequest) (*genkit.ModelResponse, error) {
			return nil, wantErr
		})
	if !errors.Is(err, wantErr) {
		t.Fatalf("err = %v, want %v", err, wantErr)
	}
	span := findSpan(t, sr, "chat gemini-flash-latest")
	if span.Status().Code != codes.Error {
		t.Errorf("status = %v, want error", span.Status().Code)
	}
	a := attrMap(span)
	// An unclassified error reports INTERNAL.
	if got := a[genai.AttrErrorType].AsString(); got != string(status.Internal) {
		t.Errorf("error.type = %q, want %q", got, status.Internal)
	}
	if _, ok := a[genai.AttrResponseFinishReasons]; ok {
		t.Error("finish reasons should be absent without a response")
	}
}

func TestErrorTypeIsStatusName(t *testing.T) {
	tests := []struct {
		name string
		err  error
		want status.Name
	}{
		{"status error", status.Errorf(status.ErrInvalidArgument, "bad"), status.InvalidArgument},
		{"wrapped status error", fmt.Errorf("calling model: %w", status.Errorf(status.ErrResourceExhausted, "quota")), status.ResourceExhausted},
		{"deadline", fmt.Errorf("x: %w", context.DeadlineExceeded), status.DeadlineExceeded},
		{"plain error", errors.New("boom"), status.Internal},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := errorTypeOf(tt.err); got != string(tt.want) {
				t.Errorf("errorTypeOf() = %q, want %q", got, tt.want)
			}
		})
	}
}

// TestModelSpanPartialResponse covers a call that fails after the model ran
// (e.g. output schema validation): the response it returned alongside the
// error is still recorded, with an error finish reason.
func TestModelSpanPartialResponse(t *testing.T) {
	sr := setup(t, &Options{ContentCapturingMode: SpanOnly, CaptureActionIO: true})

	resp := &genkit.ModelResponse{
		Message:      genkit.NewModelTextMessage("not json"),
		FinishReason: genkit.FinishReasonOther,
		Usage:        &genkit.GenerationUsage{InputTokens: 2000, OutputTokens: 100},
	}
	_, err := tracing.RunInNewSpan(context.Background(),
		&tracing.SpanMetadata{Name: "googleai/gemini-flash-latest", Type: "action", Subtype: "model"},
		modelRequest(),
		func(ctx context.Context, _ *genkit.ModelRequest) (*genkit.ModelResponse, error) {
			return resp, status.Errorf(status.ErrInvalidOutput, "invalid output")
		})
	if err == nil {
		t.Fatal("expected error")
	}
	a := attrMap(findSpan(t, sr, "chat gemini-flash-latest"))
	if got := a[genai.AttrUsageInputTokens].AsInt64(); got != 2000 {
		t.Errorf("input tokens = %d, want 2000", got)
	}
	if got := a[genai.AttrResponseFinishReasons].AsStringSlice(); len(got) != 1 || got[0] != "error" {
		t.Errorf("finish reasons = %v, want [error]", got)
	}
	if !strings.Contains(a[genai.AttrOutputMessages].AsString(), `"finish_reason":"error"`) {
		t.Errorf("output messages = %s", a[genai.AttrOutputMessages].AsString())
	}
	if a[genai.AttrGenkitOutput].AsString() == "" {
		t.Error("expected genkit.output for the partial response")
	}
	if got := a[genai.AttrErrorType].AsString(); got != string(status.Internal) {
		t.Errorf("error.type = %q, want %q", got, status.Internal)
	}
}

func TestGenericSpanErrorKeepsOutput(t *testing.T) {
	sr := setup(t, &Options{CaptureActionIO: true})

	_, err := tracing.RunInNewSpan(context.Background(),
		&tracing.SpanMetadata{Name: "myFlow", Type: "action", Subtype: "flow"},
		"in",
		func(ctx context.Context, _ string) (string, error) { return "partial", errors.New("boom") })
	if err == nil {
		t.Fatal("expected error")
	}
	a := attrMap(findSpan(t, sr, "myFlow"))
	if got := a[genai.AttrGenkitOutput].AsString(); got != `"partial"` {
		t.Errorf("genkit.output = %q, want %q", got, `"partial"`)
	}
}

func TestGenericSpanErrorOmitsNilOutput(t *testing.T) {
	sr := setup(t, &Options{CaptureActionIO: true})

	_, _ = tracing.RunInNewSpan(context.Background(),
		&tracing.SpanMetadata{Name: "myFlow", Type: "action", Subtype: "flow"},
		"in",
		func(ctx context.Context, _ string) (*genkit.ModelResponse, error) { return nil, errors.New("boom") })
	if _, ok := attrMap(findSpan(t, sr, "myFlow"))[genai.AttrGenkitOutput]; ok {
		t.Error("genkit.output should be absent for a nil output")
	}
}

func runTool(t *testing.T, name string) {
	t.Helper()
	_, err := tracing.RunInNewSpan(context.Background(),
		&tracing.SpanMetadata{Name: name, Type: "action", Subtype: string(action.TypeToolV2)},
		"in",
		func(ctx context.Context, _ string) (string, error) { return "out", nil })
	if err != nil {
		t.Fatal(err)
	}
}

func runModel(t *testing.T) {
	t.Helper()
	_, err := tracing.RunInNewSpan(context.Background(),
		&tracing.SpanMetadata{Name: "googleai/gemini-flash-latest", Type: "action", Subtype: "model"},
		modelRequest(),
		func(ctx context.Context, _ *genkit.ModelRequest) (*genkit.ModelResponse, error) {
			return modelResponse(), nil
		})
	if err != nil {
		t.Fatal(err)
	}
}

// TestChildSpansNestUnderParent checks that StartSpan hands the dispatcher a
// context carrying the OTel span, so nested Genkit spans become its children.
func TestChildSpansNestUnderParent(t *testing.T) {
	sr := setup(t, &Options{EmitToolSpans: true})

	_, err := tracing.RunInNewSpan(context.Background(),
		&tracing.SpanMetadata{Name: "myFlow", Type: "action", Subtype: "flow"}, "in",
		func(ctx context.Context, _ string) (string, error) {
			return tracing.RunInNewSpan(ctx,
				&tracing.SpanMetadata{Name: "lookup", Type: "action", Subtype: string(action.TypeToolV2)}, "in",
				func(ctx context.Context, _ string) (string, error) { return "out", nil })
		})
	if err != nil {
		t.Fatal(err)
	}
	flow, tool := findSpan(t, sr, "myFlow"), findSpan(t, sr, "execute_tool lookup")
	if tool.Parent().SpanID() != flow.SpanContext().SpanID() {
		t.Errorf("tool parent = %v, want the flow span %v", tool.Parent().SpanID(), flow.SpanContext().SpanID())
	}
	if tool.SpanContext().TraceID() != flow.SpanContext().TraceID() {
		t.Error("tool span is in a different trace than its flow")
	}
}

// TestModelSpanPanicRecordsError checks that a panicking model call still ends
// its span with error status, since Genkit ends spans from a defer.
func TestModelSpanPanicRecordsError(t *testing.T) {
	sr := setup(t, &Options{})

	func() {
		defer func() { _ = recover() }()
		_, _ = tracing.RunInNewSpan(context.Background(),
			&tracing.SpanMetadata{Name: "googleai/gemini-flash-latest", Type: "action", Subtype: "model"},
			modelRequest(),
			func(ctx context.Context, _ *genkit.ModelRequest) (*genkit.ModelResponse, error) { panic("kaboom") })
	}()

	span := findSpan(t, sr, "chat gemini-flash-latest")
	if span.Status().Code != codes.Error || !strings.Contains(span.Status().Description, "kaboom") {
		t.Errorf("status = %+v, want an error mentioning the panic", span.Status())
	}
}

// TestComposesWithOTelInstrumentation runs the GenAI provider next to Genkit's
// default OTel encoding on one tracer provider: both spans are emitted, the
// GenAI span nested under the genkit:* one.
func TestComposesWithOTelInstrumentation(t *testing.T) {
	sr := setup(t, &Options{})
	tracing.SetInstrumentation(&tracing.OTelInstrumentation{}, New(&Options{}))

	runModel(t)

	genkitSpan := findSpan(t, sr, "googleai/gemini-flash-latest")
	chat := findSpan(t, sr, "chat gemini-flash-latest")
	if got := attrMap(genkitSpan)["genkit:state"].AsString(); got != "success" {
		t.Errorf("genkit:state = %q, want success", got)
	}
	if chat.Parent().SpanID() != genkitSpan.SpanContext().SpanID() {
		t.Error("GenAI span is not nested under the genkit span")
	}
}
