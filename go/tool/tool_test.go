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

package tool

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"sync"
	"testing"

	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/internal/base"
	"github.com/google/go-cmp/cmp"
)

func TestInterrupt_CarriesData(t *testing.T) {
	type payload struct {
		Reason string `json:"reason"`
	}
	err := Interrupt(context.Background(), payload{Reason: "large_amount"})

	var ie *base.ToolInterruptError
	if !errors.As(err, &ie) {
		t.Fatalf("Interrupt returned %T, want *base.ToolInterruptError", err)
	}
	// The payload is normalized to the JSON object it serializes to when the
	// interrupt is raised, the shape it has after a wire hop.
	if got, ok := ie.Data.(map[string]any); !ok || got["reason"] != "large_amount" {
		t.Errorf("interrupt data = %#v, want map{reason: large_amount}", ie.Data)
	}
	if !genkit.IsInterruptError(err) {
		t.Errorf("genkit.IsInterruptError = false, want true")
	}
	if got, ok := genkit.InterruptErrorAs[payload](err); !ok || got.Reason != "large_amount" {
		t.Errorf("genkit.InterruptErrorAs = (%+v, %v), want ({Reason: large_amount}, true)", got, ok)
	}
}

// TestInterrupt_BareAndNonObject pins the two edges of the payload contract: a
// nil (or nil map) is a bare interrupt with no data, and a value that is not
// a JSON object is refused at the raise site with a hard tool failure (Fail),
// so it stops the loop rather than returning to the model or silently dropping
// its payload.
func TestInterrupt_BareAndNonObject(t *testing.T) {
	for name, data := range map[string]any{"nil": nil, "nil map": map[string]any(nil)} {
		t.Run(name, func(t *testing.T) {
			err := Interrupt(context.Background(), data)
			var ie *base.ToolInterruptError
			if !errors.As(err, &ie) || ie.Data != nil {
				t.Fatalf("Interrupt(%v) = %#v, want a bare interrupt", data, err)
			}
			if !genkit.IsInterruptError(err) {
				t.Errorf("genkit.IsInterruptError = false, want true")
			}
			if got, ok := genkit.InterruptErrorAs[map[string]any](err); ok || got != nil {
				t.Errorf("genkit.InterruptErrorAs = (%v, %v), want (nil, false)", got, ok)
			}
		})
	}
	for name, data := range map[string]any{"string": "approve?", "slice": []string{"a"}, "number": 3} {
		t.Run(name, func(t *testing.T) {
			err := Interrupt(context.Background(), data)
			if genkit.IsInterruptError(err) {
				t.Fatalf("Interrupt(%v) raised an interrupt, want a hard failure", data)
			}
			var fe *base.ToolFailError
			if !errors.As(err, &fe) {
				t.Errorf("Interrupt(%v) = %T, want *base.ToolFailError", data, err)
			}
			if err == nil || !strings.Contains(err.Error(), "JSON object") {
				t.Errorf("Interrupt(%v) = %v, want an error naming the JSON object constraint", data, err)
			}
		})
	}
}

// partSinkContext mirrors what ai installs around a tool call.
func partSinkContext() (context.Context, func() []*genkit.Part) {
	sink := &base.PartSink{}
	ctx := base.ToolPartSinkKey.NewContext(context.Background(), sink)
	return ctx, func() []*genkit.Part {
		var parts []*genkit.Part
		attached, _ := sink.Close()
		for _, p := range attached {
			parts = append(parts, p.(*genkit.Part))
		}
		return parts
	}
}

func TestFail_MarksError(t *testing.T) {
	scope := &base.ToolFailScope{}
	ctx := base.ToolFailScopeKey.NewContext(context.Background(), scope)
	if err := Fail(ctx, nil); err != nil {
		t.Errorf("Fail(ctx, nil) = %v, want nil", err)
	}

	cause := errors.New("no such city")
	err := Fail(ctx, cause)
	var fe *base.ToolFailError
	if !errors.As(err, &fe) {
		t.Fatalf("Fail(ctx, err) = %T, want *base.ToolFailError", err)
	}
	if fe.Scope != scope {
		t.Errorf("ToolFailError.Scope = %p, want %p", fe.Scope, scope)
	}
	if !errors.Is(err, cause) {
		t.Error("Fail(err) does not unwrap to err")
	}
	if err.Error() != cause.Error() {
		t.Errorf("Error() = %q, want %q", err.Error(), cause.Error())
	}
}

func TestAttachParts_CollectsViaContext(t *testing.T) {
	ctx, collect := partSinkContext()
	AttachParts(ctx, genkit.NewTextPart("a"), genkit.NewTextPart("b"))
	AttachParts(ctx, genkit.NewMediaPart("image/png", "bytes"))
	if got := collect(); len(got) != 3 {
		t.Fatalf("collected %d parts, want 3", len(got))
	}
	// Without a sink in context, AttachParts is a safe no-op.
	AttachParts(context.Background(), genkit.NewTextPart("ignored"))
}

// TestAttachParts_Concurrent exercises the documented promise that a tool
// function may attach parts from goroutines it spawns. Meaningful under -race.
func TestAttachParts_Concurrent(t *testing.T) {
	ctx, collect := partSinkContext()
	var wg sync.WaitGroup
	for i := range 20 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			AttachParts(ctx, genkit.NewTextPart(string(rune('a'+i%26))))
		}()
	}
	wg.Wait()
	if got := collect(); len(got) != 20 {
		t.Errorf("collected %d parts, want 20", len(got))
	}
}

func TestOriginalInputAs_RoundTrip(t *testing.T) {
	type in struct {
		City string `json:"city"`
	}
	ctx := base.ToolOriginalInputKey.NewContext(context.Background(), map[string]any{"city": "Paris"})
	got, ok := OriginalInputAs[in](ctx)
	if !ok || got.City != "Paris" {
		t.Errorf("OriginalInputAs = %+v, %v; want {Paris}, true", got, ok)
	}
	if _, ok := OriginalInputAs[in](context.Background()); ok {
		t.Error("OriginalInputAs without a stored value must report ok=false")
	}
}

func TestResumeDataAs_RoundTrip(t *testing.T) {
	type confirmation struct {
		Approved bool `json:"approved"`
	}
	ctx := base.ToolResumeKey.NewContext(context.Background(), map[string]any{"approved": true})
	got, ok := ResumeDataAs[confirmation](ctx)
	if !ok || !got.Approved {
		t.Errorf("ResumeDataAs = %+v, %v; want {true}, true", got, ok)
	}
	// A bare restart carries an empty payload: the call is still a resumption,
	// and the data decodes to the zero value.
	bare := base.ToolResumeKey.NewContext(context.Background(), map[string]any{})
	if got, ok := ResumeDataAs[confirmation](bare); !ok || got.Approved {
		t.Errorf("ResumeDataAs on a bare restart = %+v, %v; want {false}, true", got, ok)
	}
	if _, ok := ResumeDataAs[confirmation](context.Background()); ok {
		t.Error("ResumeDataAs outside a resumed call must report ok=false")
	}
}

func TestSendChunk_InvokesSenderWhenPresent(t *testing.T) {
	var got *genkit.ModelResponseChunk
	var sendErr error
	ctx := base.ToolChunkSenderKey.NewContext(context.Background(),
		func(_ context.Context, chunk any) error {
			got, _ = chunk.(*genkit.ModelResponseChunk)
			return sendErr
		})
	want := &genkit.ModelResponseChunk{Content: []*genkit.Part{genkit.NewTextPart("hi")}}
	if err := SendChunk(ctx, want); err != nil {
		t.Fatalf("SendChunk returned %v, want nil", err)
	}
	if got != want {
		t.Errorf("sender received %v, want %v", got, want)
	}

	// Sender error is returned to the caller.
	sendErr = errors.New("stream closed")
	if err := SendChunk(ctx, want); !errors.Is(err, sendErr) {
		t.Errorf("SendChunk error = %v, want %v", err, sendErr)
	}

	// Nil chunk is a no-op and does not invoke the sender.
	got = nil
	if err := SendChunk(ctx, nil); err != nil {
		t.Errorf("SendChunk(ctx, nil) = %v, want nil", err)
	}
	if got != nil {
		t.Errorf("sender invoked for nil chunk: %v", got)
	}

	// No sender wired: no-op, no panic.
	if err := SendChunk(context.Background(), want); err != nil {
		t.Errorf("SendChunk without sender = %v, want nil", err)
	}
}

func TestHintsMetadata(t *testing.T) {
	no := false
	want := Hints{Idempotent: true, Destructive: &no}
	tl := genkit.NewTool("put", "d",
		func(ctx context.Context, _ struct{}) (string, error) { return "", nil },
		genkit.WithMetadata(map[string]any{HintsMetadataKey: want}))

	got, ok := tl.Definition().Metadata[HintsMetadataKey].(Hints)
	if !ok {
		t.Fatalf("Metadata[%q] = %T, want Hints", HintsMetadataKey, tl.Definition().Metadata[HintsMetadataKey])
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("Hints mismatch (-want +got):\n%s", diff)
	}
	b, err := json.Marshal(tl.Definition())
	if err != nil {
		t.Fatal(err)
	}
	var def genkit.ToolDefinition
	if err := json.Unmarshal(b, &def); err != nil {
		t.Fatal(err)
	}
	wantMap := map[string]any{"idempotentHint": true, "destructiveHint": false}
	if diff := cmp.Diff(wantMap, def.Metadata[HintsMetadataKey]); diff != "" {
		t.Errorf("Metadata[%q] after JSON mismatch (-want +got):\n%s", HintsMetadataKey, diff)
	}
}
