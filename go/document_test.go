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

package genkit

import (
	"bytes"
	"encoding/json"
	"fmt"
	"reflect"
	"testing"

	"github.com/goccy/go-yaml"
	"github.com/google/go-cmp/cmp"
)

// TODO: verify that this works with the data that genkit passes.
func TestDocumentJSON(t *testing.T) {
	d := Document{
		Content: []*Part{
			&Part{
				Kind: PartText,
				Text: "hi",
			},
			NewMediaBytesPart("text/plain", []byte("bye")),
			&Part{
				Kind: PartData,
				Data: map[string]any{"some": "data", "n": 3.3},
			},
			&Part{
				Kind: PartToolRequest,
				ToolRequest: &ToolRequest{
					Name:  "tool1",
					Input: map[string]any{"arg1": 3.3, "arg2": "foo"},
				},
			},
			&Part{
				Kind: PartToolResponse,
				ToolResponse: &ToolResponse{
					Name:   "tool1",
					Output: map[string]any{"res1": 4.4, "res2": "bar"},
				},
			},
		},
	}

	b, err := json.Marshal(&d)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("marshaled:%s\n", string(b))

	var d2 Document
	if err := json.Unmarshal(b, &d2); err != nil {
		t.Fatal(err)
	}

	cmpPart := func(a, b *Part) bool {
		if a.Kind != b.Kind {
			return false
		}
		switch a.Kind {
		case PartText:
			return a.Text == b.Text
		case PartMedia:
			return reflect.DeepEqual(a.Media, b.Media)
		case PartData:
			return reflect.DeepEqual(a.Data, b.Data)
		case PartToolRequest:
			return reflect.DeepEqual(a.ToolRequest, b.ToolRequest)
		case PartToolResponse:
			return reflect.DeepEqual(a.ToolResponse, b.ToolResponse)
		default:
			t.Fatalf("bad part kind %v", a.Kind)
			return false
		}
	}

	diff := cmp.Diff(d, d2, cmp.Comparer(cmpPart))
	if diff != "" {
		t.Errorf("mismatch (-want, +got)\n%s", diff)
	}
}

func TestReasoningPartJSON(t *testing.T) {
	reasoningText := "This is my reasoning process"
	signature := "sig123"

	originalPart := NewReasoningPart(reasoningText, signature)

	b, err := json.Marshal(originalPart)
	if err != nil {
		t.Fatalf("failed to marshal reasoning part: %v", err)
	}

	t.Logf("marshaled reasoning part: %s\n", string(b))

	var unmarshaledPart Part
	if err := json.Unmarshal(b, &unmarshaledPart); err != nil {
		t.Fatalf("failed to unmarshal reasoning part: %v", err)
	}

	if !unmarshaledPart.IsReasoning() {
		t.Errorf("unmarshaled part is not reasoning, got kind: %v", unmarshaledPart.Kind)
	}

	if unmarshaledPart.Reasoning != reasoningText {
		t.Errorf("unmarshaled reasoning text = %q, want %q", unmarshaledPart.Reasoning, reasoningText)
	}

	if unmarshaledPart.Signature != signature {
		t.Errorf("unmarshaled signature = %q, want %q", unmarshaledPart.Signature, signature)
	}
	if unmarshaledPart.Metadata != nil {
		t.Errorf("unmarshaled metadata = %v, want nil (signature lifted to Part.Signature)", unmarshaledPart.Metadata)
	}
}

func TestReasoningPartWithoutSignature(t *testing.T) {
	p := NewReasoningPart("thinking", "")
	if p.Metadata != nil {
		t.Errorf("Metadata = %v, want nil", p.Metadata)
	}

	b, err := json.Marshal(p)
	if err != nil {
		t.Fatalf("failed to marshal reasoning part: %v", err)
	}
	if got, want := string(b), `{"reasoning":"thinking"}`; got != want {
		t.Errorf("marshaled = %s, want %s", got, want)
	}
}

func TestMediaBytesPartClonesData(t *testing.T) {
	buf := []byte("png-bytes")
	p := NewMediaBytesPart("image/png", buf)
	copy(buf, "XXXXXXXXX")

	if got := string(p.Media.Data); got != "png-bytes" {
		t.Errorf("Media.Data = %q, want %q: caller buffer is aliased", got, "png-bytes")
	}
}

func TestEmptyReasoningPartRoundTrip(t *testing.T) {
	// The reasoning key marks the kind, so it has to survive an empty text:
	// dropping it turns the part into an empty text part on the way back, and
	// the wire schema lists reasoning as required.
	p := NewReasoningPart("", "sig123")

	b, err := json.Marshal(p)
	if err != nil {
		t.Fatalf("failed to marshal reasoning part: %v", err)
	}

	var got Part
	if err := json.Unmarshal(b, &got); err != nil {
		t.Fatalf("failed to unmarshal reasoning part: %v", err)
	}

	if !got.IsReasoning() {
		t.Errorf("empty reasoning part became kind %v, want %v (marshaled as %s)", got.Kind, PartReasoning, b)
	}
	if got.Reasoning != "" {
		t.Errorf("Reasoning = %q, want empty", got.Reasoning)
	}
	if got.Signature != "sig123" {
		t.Errorf("Signature = %q, want %q", got.Signature, "sig123")
	}
}

func TestDataPartRoundTrip(t *testing.T) {
	tests := []struct {
		name string
		data any
		json string
	}{
		{"nil", nil, "null"},
		{"nil map", map[string]any(nil), "null"},
		{"nil slice", []any(nil), "null"},
		{"nil pointer", (*string)(nil), "null"},
		{"false", false, "false"},
		{"zero", 0, "0"},
		{"empty string", "", `""`},
		{"empty map", map[string]any{}, "{}"},
		{"empty slice", []any{}, "[]"},
		{"object", map[string]any{"answer": 42}, `{"answer":42}`},
		{"array", []any{1, "two", nil}, `[1,"two",null]`},
	}
	formats := []struct {
		name      string
		marshal   func(any) ([]byte, error)
		unmarshal func([]byte, any) error
	}{
		{"JSON", json.Marshal, json.Unmarshal},
		{"YAML", func(v any) ([]byte, error) {
			return yaml.MarshalWithOptions(v, yaml.UseJSONMarshaler())
		}, yaml.Unmarshal},
	}
	for _, tt := range tests {
		for _, format := range formats {
			t.Run(tt.name+"/"+format.name, func(t *testing.T) {
				p := NewDataPart(tt.data)
				p.Metadata = map[string]any{"source": "test"}
				b, err := format.marshal(p)
				if err != nil {
					t.Fatal(err)
				}
				var got Part
				if err := format.unmarshal(b, &got); err != nil {
					t.Fatal(err)
				}
				if got.Kind != PartData {
					t.Fatalf("decoded part = %+v, want PartData (wire: %s)", got, b)
				}
				data, err := json.Marshal(got.Data)
				if err != nil {
					t.Fatal(err)
				}
				if string(data) != tt.json {
					t.Errorf("Data = %s, want %s", data, tt.json)
				}
				if diff := cmp.Diff(p.Metadata, got.Metadata); diff != "" {
					t.Errorf("metadata mismatch (-want +got):\n%s", diff)
				}
				// Re-encoding must also retain the data key, including null.
				b2, err := format.marshal(&got)
				if err != nil {
					t.Fatal(err)
				}
				if !bytes.Equal(b, b2) {
					t.Errorf("round trip changed encoding:\n%s\n%s", b, b2)
				}
			})
		}
	}
}

func TestDataPartJSONPresence(t *testing.T) {
	tests := []struct {
		input string
		kind  PartKind
		data  string
	}{
		{`{}`, PartText, "null"},
		{`{"metadata":{"data":null}}`, PartText, "null"},
		{`{"data":null}`, PartData, "null"},
		{`{"text":"hi","data":null}`, PartText, "null"},
		{`{"text":"","data":null}`, PartText, "null"},
		{`{"text":null,"data":null}`, PartData, "null"},
		{`{"text":"hi","data":1}`, PartData, "1"},
		{`{"custom":{},"data":null}`, PartCustom, "null"},
		{`{"reasoning":"","data":null}`, PartReasoning, "null"},
	}
	for _, tt := range tests {
		t.Run(tt.input, func(t *testing.T) {
			var got Part
			if err := json.Unmarshal([]byte(tt.input), &got); err != nil {
				t.Fatal(err)
			}
			if got.Kind != tt.kind {
				t.Errorf("Kind = %v, want %v", got.Kind, tt.kind)
			}
			data, err := json.Marshal(got.Data)
			if err != nil {
				t.Fatal(err)
			}
			if string(data) != tt.data {
				t.Errorf("Data = %s, want %s", data, tt.data)
			}
		})
	}
}

func TestDataPartYAMLPresence(t *testing.T) {
	tests := []struct {
		input string
		kind  PartKind
	}{
		{"{}", PartText},
		{"metadata:\n  data: null\n", PartText},
		{"data: null\n", PartData},
		{"data: ~\n", PartData},
		{"data:\n", PartData},
		{"text: hi\ndata: null\n", PartText},
		{"text: ''\ndata: null\n", PartText},
		{"text: null\ndata: null\n", PartData},
		{"custom: {}\ndata: null\n", PartCustom},
		{"reasoning: ''\ndata: null\n", PartReasoning},
	}
	for _, tt := range tests {
		t.Run(tt.input, func(t *testing.T) {
			var got Part
			if err := yaml.Unmarshal([]byte(tt.input), &got); err != nil {
				t.Fatal(err)
			}
			if got.Kind != tt.kind {
				t.Errorf("Kind = %v, want %v", got.Kind, tt.kind)
			}
		})
	}
}

func ExampleNewDataPart_null() {
	b, err := json.Marshal(NewDataPart(nil))
	if err != nil {
		panic(err)
	}
	fmt.Println(string(b))
	// Output: {"data":null}
}

func TestMediaContentTypePredicates(t *testing.T) {
	for _, tc := range []struct {
		ct                        string
		wantImg, wantVid, wantAud bool
	}{
		{"image/png", true, false, false},
		{"data:image/png;base64,...", true, false, false},
		{"video/mp4", false, true, false},
		{"data:video/mp4;base64,...", false, true, false},
		{"audio/mp3", false, false, true},
		{"data:audio/mp3;base64,...", false, false, true},
		{"text/plain", false, false, false},
		{"", false, false, false},
	} {
		if got := IsImageContentType(tc.ct); got != tc.wantImg {
			t.Errorf("IsImageContentType(%q) = %v, want %v", tc.ct, got, tc.wantImg)
		}
		if got := IsVideoContentType(tc.ct); got != tc.wantVid {
			t.Errorf("IsVideoContentType(%q) = %v, want %v", tc.ct, got, tc.wantVid)
		}
		if got := IsAudioContentType(tc.ct); got != tc.wantAud {
			t.Errorf("IsAudioContentType(%q) = %v, want %v", tc.ct, got, tc.wantAud)
		}
	}
}

func TestNewResponseForToolRequest(t *testing.T) {
	t.Run("creates tool response for tool request part", func(t *testing.T) {
		reqPart := NewToolRequestPart(&ToolRequest{
			Name:  "calculator",
			Input: map[string]any{"a": 1, "b": 2},
		})
		output := map[string]any{"result": 3}

		resp := NewResponseForToolRequest(reqPart, output)

		if resp.Kind != PartToolResponse {
			t.Errorf("Kind = %v, want %v", resp.Kind, PartToolResponse)
		}
		if resp.ToolResponse == nil {
			t.Fatal("ToolResponse is nil")
		}
		if resp.ToolResponse.Name != "calculator" {
			t.Errorf("Name = %q, want %q", resp.ToolResponse.Name, "calculator")
		}
		if resp.ToolResponse.Output.(map[string]any)["result"] != 3 {
			t.Errorf("Output mismatch")
		}
	})

	t.Run("preserves ref from original request", func(t *testing.T) {
		reqPart := NewToolRequestPart(&ToolRequest{
			Name: "tool",
			Ref:  "request-123",
		})

		resp := NewResponseForToolRequest(reqPart, "output")

		if resp.ToolResponse.Ref != "request-123" {
			t.Errorf("Ref = %q, want %q", resp.ToolResponse.Ref, "request-123")
		}
	})

	t.Run("returns nil for non-tool-request part", func(t *testing.T) {
		textPart := NewTextPart("not a tool request")

		resp := NewResponseForToolRequest(textPart, "output")

		if resp != nil {
			t.Error("expected nil for non-tool-request part")
		}
	})
}

// TestPartClone verifies that Part.Clone produces an independent copy.
// Every Part field is populated so that adding a new field without updating
// this test (and Clone) causes a failure.
func TestPartClone(t *testing.T) {
	orig := &Part{
		Kind:      PartToolRequest,
		Text:      "body",
		Media:     &Media{ContentType: "image/png", Data: []byte{1, 2, 3}},
		Data:      map[string]any{"dk": "dv"},
		Reasoning: "thought",
		Signature: "sig-abc",
		ToolRequest: &ToolRequest{
			Name:      "tool",
			Input:     map[string]any{"a": 1},
			Interrupt: &ToolInterrupt{Data: map[string]any{"reason": "confirm"}},
			Restart:   &ToolRestart{Resume: map[string]any{"approved": true}, OriginalInput: map[string]any{"a": 0}},
		},
		// Normally a Part wouldn't have both ToolRequest and ToolResponse,
		// but we populate everything to catch missing fields.
		ToolResponse: &ToolResponse{Name: "tool", Output: "ok"},
		Resource:     &ResourcePart{URI: "res://x"},
		Custom:       map[string]any{"ck": "cv"},
		Metadata:     map[string]any{"sig": []byte{1, 2, 3}, "key": "val"},
	}

	// Guard: every field in the fixture must be non-zero.
	// If someone adds a new field to Part this will fail, forcing them to
	// add it here and verify Clone handles it.
	rv := reflect.ValueOf(orig).Elem()
	for i := range rv.NumField() {
		if rv.Field(i).IsZero() {
			t.Fatalf("Part field %q is zero in test fixture — populate it and verify Clone handles it", rv.Type().Field(i).Name)
		}
	}

	cp := orig.Clone()

	// Values must match.
	if !reflect.DeepEqual(orig, cp) {
		t.Fatal("Clone() values differ from original")
	}

	// Mutating clone's maps must not affect the original.
	cp.Metadata["extra"] = true
	if _, ok := orig.Metadata["extra"]; ok {
		t.Error("mutating clone Metadata affected original")
	}

	cp.Custom["extra"] = true
	if _, ok := orig.Custom["extra"]; ok {
		t.Error("mutating clone Custom affected original")
	}

	cp.Media.Data[0] = 99
	if orig.Media.Data[0] != 1 {
		t.Error("mutating clone Media.Data affected original")
	}

	// A map-shaped Data value is cloned too, so mutating the clone's top-level
	// keys must not affect the original (data parts, e.g. A2UI envelopes, are
	// commonly map[string]any and shared by reference before this).
	cpData, _ := cp.Data.(map[string]any)
	if cpData == nil {
		t.Fatalf("clone Data type = %T, want map[string]any", cp.Data)
	}
	cpData["extra"] = true
	if _, ok := orig.Data.(map[string]any)["extra"]; ok {
		t.Error("mutating clone Data affected original")
	}

	// Interrupt and Restart are pointers on ToolRequest; the clone must own its own.
	cp.ToolRequest.Interrupt.Resolved = true
	if orig.ToolRequest.Interrupt.Resolved {
		t.Error("mutating clone Interrupt affected original")
	}
	cp.ToolRequest.Restart.Resume = "other"
	if orig.ToolRequest.Restart.Resume == "other" {
		t.Error("mutating clone Restart affected original")
	}

	// Go types in metadata (e.g. []byte) must be preserved, not string-ified.
	sig, ok := cp.Metadata["sig"].([]byte)
	if !ok {
		t.Fatalf("Metadata[sig] type = %T, want []byte", cp.Metadata["sig"])
	}
	if !bytes.Equal(sig, []byte{1, 2, 3}) {
		t.Errorf("Metadata[sig] = %v, want [1 2 3]", sig)
	}

	// nil Part.Clone() should return nil.
	var nilPart *Part
	if nilPart.Clone() != nil {
		t.Error("nil Part.Clone() should return nil")
	}
}

// TestMessageClone verifies that Message.Clone produces an independent copy.
// Every Message field is populated so that adding a new field without updating
// this test (and Clone) causes a failure.
func TestMessageClone(t *testing.T) {
	orig := &Message{
		Role:     RoleModel,
		Model:    "googleai/gemini-4-neon",
		Content:  []*Part{NewTextPart("hello"), NewTextPart("world")},
		Metadata: map[string]any{"k": "v"},
	}

	// Guard: every field must be non-zero.
	rv := reflect.ValueOf(orig).Elem()
	for i := range rv.NumField() {
		if rv.Field(i).IsZero() {
			t.Fatalf("Message field %q is zero in test fixture — populate it and verify Clone handles it", rv.Type().Field(i).Name)
		}
	}

	cp := orig.Clone()

	// Values must match.
	if !reflect.DeepEqual(orig, cp) {
		t.Fatal("Clone() values differ from original")
	}

	// Mutating clone's Content slice must not affect the original.
	cp.Content[0] = NewTextPart("replaced")
	if orig.Content[0].Text != "hello" {
		t.Error("mutating clone Content affected original")
	}

	// Mutating clone's Metadata must not affect the original.
	cp.Metadata["extra"] = true
	if _, ok := orig.Metadata["extra"]; ok {
		t.Error("mutating clone Metadata affected original")
	}

	// nil Message.Clone() should return nil.
	var nilMsg *Message
	if nilMsg.Clone() != nil {
		t.Error("nil Message.Clone() should return nil")
	}
}

// A []any Data value gets the same top-level isolation as a map, so switching a
// payload from an object to an array doesn't silently lose Clone's guarantee.
func TestPartCloneSliceData(t *testing.T) {
	orig := NewDataPart([]any{"a", "b"})
	cp := orig.Clone()
	cpData, ok := cp.Data.([]any)
	if !ok {
		t.Fatalf("clone Data type = %T, want []any", cp.Data)
	}
	cpData[0] = "mutated"
	if orig.Data.([]any)[0] != "a" {
		t.Error("mutating clone's slice Data affected the original")
	}
}

func TestPartDataString(t *testing.T) {
	tests := []struct {
		name string
		part *Part
		want string
	}{
		{"string payload as-is", NewDataPart("data:image/png;base64,aGVsbG8="), "data:image/png;base64,aGVsbG8="},
		{"map payload as JSON", NewDataPart(map[string]any{"k": "v"}), `{"k":"v"}`},
		{"slice payload as JSON", NewDataPart([]any{1.0, 2.0}), `[1,2]`},
		{"nil data", NewDataPart(nil), ""},
		{"nil part", (*Part)(nil), ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := tt.part.DataString(); got != tt.want {
				t.Errorf("DataString() = %q, want %q", got, tt.want)
			}
		})
	}
}

// TestPartInterruptWireRoundTrip pins the wire contract for the typed interrupt
// and restart state: it must fold into the metadata keys the JS runtime reads,
// and lift back out on the way in, so a message can cross runtimes unchanged.
func TestPartInterruptWireRoundTrip(t *testing.T) {
	tests := []struct {
		name      string
		part      func() *Part
		wantWire  map[string]any
		wantLifts func(t *testing.T, p *Part)
	}{
		{
			name: "interrupt with data",
			part: func() *Part {
				p := NewToolRequestPart(&ToolRequest{
					Name:      "transfer",
					Ref:       "r1",
					Interrupt: &ToolInterrupt{Data: map[string]any{"reason": "large"}},
				})
				p.Metadata = map[string]any{"keep": "me"}
				return p
			},
			wantWire: map[string]any{
				"interrupt": map[string]any{"reason": "large"},
				"keep":      "me",
			},
			wantLifts: func(t *testing.T, p *Part) {
				if !p.ToolRequest.IsInterrupt() {
					t.Error("lifted part is not an interrupt")
				}
				data, _ := p.ToolRequest.Interrupt.Data.(map[string]any)
				if data["reason"] != "large" {
					t.Errorf("lifted interrupt data = %v, want reason=large", p.ToolRequest.Interrupt.Data)
				}
				if p.Metadata["keep"] != "me" {
					t.Errorf("unrelated metadata lost: %v", p.Metadata)
				}
			},
		},
		{
			name: "bare interrupt",
			part: func() *Part {
				return NewToolRequestPart(&ToolRequest{Name: "transfer", Interrupt: &ToolInterrupt{}})
			},
			wantWire: map[string]any{"interrupt": true},
			wantLifts: func(t *testing.T, p *Part) {
				if p.ToolRequest.Interrupt == nil || p.ToolRequest.Interrupt.Data != nil {
					t.Errorf("lifted interrupt = %+v, want no data", p.ToolRequest.Interrupt)
				}
			},
		},
		{
			name: "interrupt a hook raised",
			part: func() *Part {
				return NewToolRequestPart(&ToolRequest{
					Name:      "transfer",
					Ref:       "r1",
					Interrupt: &ToolInterrupt{RaisedBy: "genkit-middleware/toolApproval"},
				})
			},
			wantWire: map[string]any{
				"interrupt":     true,
				"interruptedBy": "genkit-middleware/toolApproval",
			},
			wantLifts: func(t *testing.T, p *Part) {
				if !p.ToolRequest.IsInterrupt() || p.ToolRequest.Interrupt.RaisedBy != "genkit-middleware/toolApproval" {
					t.Errorf("lifted interrupt = %+v, want a bare one raised by the middleware", p.ToolRequest.Interrupt)
				}
			},
		},
		{
			name: "resolved interrupt",
			part: func() *Part {
				return NewToolRequestPart(&ToolRequest{
					Name:      "transfer",
					Interrupt: &ToolInterrupt{Data: map[string]any{"reason": "large"}, Resolved: true},
				})
			},
			wantWire: map[string]any{
				"resolvedInterrupt": map[string]any{"reason": "large"},
			},
			wantLifts: func(t *testing.T, p *Part) {
				if p.ToolRequest.Interrupt == nil || !p.ToolRequest.Interrupt.Resolved {
					t.Errorf("lifted interrupt = %+v, want resolved", p.ToolRequest.Interrupt)
				}
				if p.ToolRequest.IsInterrupt() {
					t.Error("a resolved interrupt must not still await resolution")
				}
			},
		},
		{
			name: "restart with resume and replaced input",
			part: func() *Part {
				return NewToolRequestPart(&ToolRequest{
					Name:  "transfer",
					Input: map[string]any{"amount": 50.0},
					Restart: &ToolRestart{
						Resume:        map[string]any{"approved": true},
						OriginalInput: map[string]any{"amount": 200.0},
					},
				})
			},
			wantWire: map[string]any{
				"resumed":       map[string]any{"approved": true},
				"replacedInput": map[string]any{"amount": 200.0},
			},
			wantLifts: func(t *testing.T, p *Part) {
				if p.ToolRequest.Restart == nil {
					t.Fatal("restart state was not lifted")
				}
				resume, _ := p.ToolRequest.Restart.Resume.(map[string]any)
				if resume["approved"] != true {
					t.Errorf("lifted resume = %v, want approved=true", p.ToolRequest.Restart.Resume)
				}
				orig, _ := p.ToolRequest.Restart.OriginalInput.(map[string]any)
				if orig["amount"] != 200.0 {
					t.Errorf("lifted original input = %v, want amount=200", p.ToolRequest.Restart.OriginalInput)
				}
			},
		},
		{
			name: "bare restart",
			part: func() *Part {
				return NewToolRequestPart(&ToolRequest{Name: "transfer", Restart: &ToolRestart{}})
			},
			wantWire: map[string]any{"resumed": true},
			wantLifts: func(t *testing.T, p *Part) {
				if p.ToolRequest.Restart == nil || p.ToolRequest.Restart.Resume != nil {
					t.Errorf("lifted restart = %+v, want no resume payload", p.ToolRequest.Restart)
				}
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			orig := tt.part()
			b, err := json.Marshal(orig)
			if err != nil {
				t.Fatalf("marshal: %v", err)
			}

			if diff := cmp.Diff(tt.wantWire, wireMetadataOf(t, orig)); diff != "" {
				t.Errorf("wire metadata mismatch (-want +got):\n%s", diff)
			}

			// The source part keeps its own metadata: folding is not mutation.
			if _, ok := orig.Metadata["interrupt"]; ok {
				t.Error("marshaling must not write wire keys back onto the part")
			}

			var lifted Part
			if err := json.Unmarshal(b, &lifted); err != nil {
				t.Fatalf("unmarshal part: %v", err)
			}
			tt.wantLifts(t, &lifted)
			if _, ok := lifted.Metadata["resumed"]; ok {
				t.Error("lifted wire keys must be removed from the metadata map")
			}
		})
	}
}

// TestPartWireMetadata_TypedStateWinsOverStaleKey pins that folding the typed
// interrupt state into the wire keys drops the key of the other resolution
// state: a part assembled with the raw "interrupt" key and then resolved on
// the field marshals as resolved only, so it does not read back as pending
// after a wire hop.
func TestPartWireMetadata_TypedStateWinsOverStaleKey(t *testing.T) {
	p := NewToolRequestPart(&ToolRequest{
		Name:      "transfer",
		Interrupt: &ToolInterrupt{Data: map[string]any{"reason": "old"}, Resolved: true},
	})
	p.Metadata = map[string]any{"interrupt": map[string]any{"reason": "old"}}

	wire := wireMetadataOf(t, p)
	if _, ok := wire["interrupt"]; ok {
		t.Errorf("wire metadata = %v, want the stale interrupt key dropped", wire)
	}
	if _, ok := wire["resolvedInterrupt"]; !ok {
		t.Errorf("wire metadata = %v, want resolvedInterrupt", wire)
	}

	b, err := json.Marshal(p)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	var lifted Part
	if err := json.Unmarshal(b, &lifted); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if lifted.ToolRequest.IsInterrupt() || lifted.ToolRequest.Interrupt == nil || !lifted.ToolRequest.Interrupt.Resolved {
		t.Errorf("after a wire hop the part reads as %+v, want a resolved interrupt", lifted.ToolRequest.Interrupt)
	}
}

// TestPartWireMarkersReadByTruthiness pins how the wire keys are read when a
// part arrives from a peer: the JS runtime tests them by truthiness, so null
// false, "" and 0 mean no state, true means state with no payload, and any
// other value is the payload as sent, even one Go cannot deliver to a tool.
func TestPartWireMarkersReadByTruthiness(t *testing.T) {
	tests := []struct {
		name          string
		wire          string
		wantInterrupt bool
		wantRestart   bool
		wantResume    any
	}{
		{"interrupt null", `{"toolRequest":{"name":"t"},"metadata":{"interrupt":null}}`, false, false, nil},
		{"interrupt false", `{"toolRequest":{"name":"t"},"metadata":{"interrupt":false}}`, false, false, nil},
		{"interrupt true", `{"toolRequest":{"name":"t"},"metadata":{"interrupt":true}}`, true, false, nil},
		{"interrupt empty string", `{"toolRequest":{"name":"t"},"metadata":{"interrupt":""}}`, false, false, nil},
		{"interrupt zero", `{"toolRequest":{"name":"t"},"metadata":{"interrupt":0}}`, false, false, nil},
		{"resumed null", `{"toolRequest":{"name":"t"},"metadata":{"resumed":null}}`, false, false, nil},
		{"resumed false", `{"toolRequest":{"name":"t"},"metadata":{"resumed":false}}`, false, false, nil},
		{"resumed true", `{"toolRequest":{"name":"t"},"metadata":{"resumed":true}}`, false, true, nil},
		{"resumed zero", `{"toolRequest":{"name":"t"},"metadata":{"resumed":0}}`, false, false, nil},
		{"resumed scalar", `{"toolRequest":{"name":"t"},"metadata":{"resumed":"approved"}}`, false, true, "approved"},
		{"interrupt and resumed", `{"toolRequest":{"name":"t"},"metadata":{"interrupt":{"why":"x"},"resumed":{"ok":true}}}`, true, true, map[string]any{"ok": true}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var p Part
			if err := json.Unmarshal([]byte(tt.wire), &p); err != nil {
				t.Fatalf("unmarshal: %v", err)
			}
			if got := p.ToolRequest.IsInterrupt(); got != tt.wantInterrupt {
				t.Errorf("IsInterrupt() = %v, want %v", got, tt.wantInterrupt)
			}
			if got := p.ToolRequest.IsRestart(); got != tt.wantRestart {
				t.Errorf("IsRestart() = %v, want %v", got, tt.wantRestart)
			}
			if tt.wantRestart {
				if diff := cmp.Diff(tt.wantResume, p.ToolRequest.Restart.Resume); diff != "" {
					t.Errorf("Restart.Resume mismatch (-want +got):\n%s", diff)
				}
			}
			if err := p.Validate(); err != nil {
				t.Errorf("Validate() = %v, want nil", err)
			}
		})
	}
}

// TestPartWireMarkersHandBuilt pins that a part assembled in Go with the wire
// keys reads the same as the decoded JSON: a zero of any numeric type is no
// state, as JSON 0 is, and "resumed": false is no restart even with a
// replaced input beside it.
func TestPartWireMarkersHandBuilt(t *testing.T) {
	tests := []struct {
		name          string
		meta          map[string]any
		wantInterrupt bool
		wantRestart   bool
	}{
		{"interrupt int zero", map[string]any{"interrupt": 0}, false, false},
		{"interrupt int64 zero", map[string]any{"interrupt": int64(0)}, false, false},
		{"resumed int zero", map[string]any{"resumed": 0}, false, false},
		{"resumed uint8 zero", map[string]any{"resumed": uint8(0)}, false, false},
		{"resumed float32 zero", map[string]any{"resumed": float32(0)}, false, false},
		{"resumed json.Number zero", map[string]any{"resumed": json.Number("0")}, false, false},
		{"resumed int one", map[string]any{"resumed": 1}, false, true},
		{"resumed false with replaced input", map[string]any{"resumed": false, "replacedInput": map[string]any{"a": 1}}, false, false},
		{"replaced input alone", map[string]any{"replacedInput": map[string]any{"a": 1}}, false, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p := &Part{Kind: PartToolRequest, ToolRequest: &ToolRequest{Name: "t"}, Metadata: tt.meta}
			if got := p.isInterrupt(); got != tt.wantInterrupt {
				t.Errorf("isInterrupt() = %v, want %v", got, tt.wantInterrupt)
			}
			if got := p.isRestart(); got != tt.wantRestart {
				t.Errorf("isRestart() = %v, want %v", got, tt.wantRestart)
			}
		})
	}
}

// TestPartWireState_Hygiene pins the cases where wire state could go stale
// or vanish: decoding into a Part that already holds state replaces it, a
// restart that keeps the input drops a stale "replacedInput" key, and a nil
// map payload on a typed field marshals as the bare marker rather than null.
func TestPartWireState_Hygiene(t *testing.T) {
	t.Run("decoding into a used part replaces its state", func(t *testing.T) {
		var p Part
		if err := json.Unmarshal([]byte(`{"toolRequest":{"name":"t"},"metadata":{"interrupt":true}}`), &p); err != nil {
			t.Fatalf("unmarshal: %v", err)
		}
		if err := json.Unmarshal([]byte(`{"toolRequest":{"name":"t"},"metadata":{"resolvedInterrupt":true}}`), &p); err != nil {
			t.Fatalf("unmarshal: %v", err)
		}
		if p.ToolRequest.IsInterrupt() || p.ToolRequest.Interrupt == nil || !p.ToolRequest.Interrupt.Resolved {
			t.Errorf("interrupt = %+v, want the resolved state of the second decode", p.ToolRequest.Interrupt)
		}
	})
	t.Run("a stale replacedInput key is dropped", func(t *testing.T) {
		p := NewToolRequestPart(&ToolRequest{Name: "t", Input: map[string]any{"a": 1}, Restart: &ToolRestart{}})
		p.Metadata = map[string]any{"replacedInput": map[string]any{"a": 0}}
		if wire := wireMetadataOf(t, p); wire["replacedInput"] != nil {
			t.Errorf("wire metadata = %v, want no replacedInput", wire)
		}
	})
	t.Run("a nil map payload is the bare marker", func(t *testing.T) {
		p := NewToolRequestPart(&ToolRequest{
			Name:      "t",
			Interrupt: &ToolInterrupt{Data: map[string]any(nil)},
			Restart:   &ToolRestart{Resume: map[string]any(nil)},
		})
		wire := wireMetadataOf(t, p)
		if wire["interrupt"] != true || wire["resumed"] != true {
			t.Errorf("wire metadata = %v, want the bare markers", wire)
		}
	})
}

func TestPartValidate(t *testing.T) {
	toolReq := func() *Part { return NewToolRequestPart(&ToolRequest{Name: "t"}) }

	valid := []struct {
		name string
		part *Part
	}{
		{"text", NewTextPart("hi")},
		{"media url", NewMediaPart("image/png", "https://example.com/a.png")},
		{"media bytes", NewMediaBytesPart("image/png", []byte("png"))},
		{"reasoning", NewReasoningPart("thinking", "sig")},
		{"signed text", &Part{Kind: PartText, Text: "", Signature: "sig"}},
		{"signed media", &Part{Kind: PartMedia, Media: &Media{ContentType: "image/png", Data: []byte("png")}, Signature: "sig"}},
		{"tool request", toolReq()},
		{"tool response", NewToolResponsePart(&ToolResponse{Name: "t"})},
		{"interrupted tool request", NewToolRequestPart(&ToolRequest{Name: "t", Interrupt: &ToolInterrupt{}})},
		{"restarted tool request", NewToolRequestPart(&ToolRequest{Name: "t", Restart: &ToolRestart{}})},
		{"resolved interrupt restarted", NewToolRequestPart(&ToolRequest{
			Name:      "t",
			Interrupt: &ToolInterrupt{Resolved: true},
			Restart:   &ToolRestart{},
		})},
		{"restart of an unresolved interrupt", NewToolRequestPart(&ToolRequest{
			Name:      "t",
			Interrupt: &ToolInterrupt{},
			Restart:   &ToolRestart{},
		})},
		{"custom", NewCustomPart(map[string]any{"k": "v"})},
		{"resource", NewResourcePart("res://x")},
	}
	for _, tt := range valid {
		t.Run("valid/"+tt.name, func(t *testing.T) {
			if err := tt.part.Validate(); err != nil {
				t.Errorf("Validate() = %v, want nil", err)
			}
		})
	}

	invalid := []struct {
		name string
		part *Part
	}{
		{"nil part", nil},
		{"unknown kind", &Part{Kind: PartKind(99)}},
		{"media without media", &Part{Kind: PartMedia}},
		{"media with both url and data", &Part{Kind: PartMedia, Media: &Media{URL: "https://example.com/a.png", Data: []byte("x")}}},
		{"tool request without request", &Part{Kind: PartToolRequest}},
		{"tool response without response", &Part{Kind: PartToolResponse}},
		{"custom without custom data", &Part{Kind: PartCustom}},
		{"resource without resource", &Part{Kind: PartResource}},
		{"reasoning on a text part", &Part{Kind: PartText, Reasoning: "oops"}},
		{"signature on a resource part", &Part{Kind: PartResource, Resource: &ResourcePart{URI: "res://a"}, Signature: "sig"}},
		{"tool response on a tool request", func() *Part {
			p := toolReq()
			p.ToolResponse = &ToolResponse{Name: "t"}
			return p
		}()},
	}
	for _, tt := range invalid {
		t.Run("invalid/"+tt.name, func(t *testing.T) {
			if err := tt.part.Validate(); err == nil {
				t.Error("Validate() = nil, want an error")
			}
		})
	}
}

func TestMergeAdjacentText(t *testing.T) {
	signed := func(p *Part) *Part {
		p.Signature = "sig"
		return p
	}
	tool := NewToolRequestPart(&ToolRequest{Name: "lookup"})

	tests := []struct {
		name string
		in   []*Part
		want []*Part
	}{
		{
			name: "streamed text becomes one part",
			in:   []*Part{NewTextPart("In Go"), NewTextPart(", type parameters use []."), NewTextPart("")},
			want: []*Part{NewTextPart("In Go, type parameters use [].")},
		},
		{
			name: "reasoning and text merge separately, in order",
			in: []*Part{
				NewReasoningPart("think", ""), NewReasoningPart("ing", ""),
				NewTextPart("ans"), NewTextPart("wer"),
			},
			want: []*Part{NewReasoningPart("thinking", ""), NewTextPart("answer")},
		},
		{
			name: "a signed part keeps its signature and joins nothing",
			in: []*Part{
				NewTextPart("In Go"), NewTextPart(", type parameters use []."),
				signed(NewTextPart("")),
				NewTextPart("d"), NewTextPart("e"),
				NewReasoningPart("r", "sig"), NewReasoningPart("s", ""),
			},
			want: []*Part{
				NewTextPart("In Go, type parameters use []."),
				signed(NewTextPart("")),
				NewTextPart("de"),
				NewReasoningPart("r", "sig"), NewReasoningPart("s", ""),
			},
		},
		{
			name: "a tool request is a boundary",
			in:   []*Part{NewTextPart("a"), tool, NewTextPart("b"), NewTextPart("c")},
			want: []*Part{NewTextPart("a"), tool, NewTextPart("bc")},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			before := cloneParts(tt.in)
			got := MergeAdjacentText(tt.in)
			if diff := cmp.Diff(tt.want, got); diff != "" {
				t.Errorf("MergeAdjacentText() mismatch (-want +got):\n%s", diff)
			}
			// The stream callback has already handed the input parts out.
			if diff := cmp.Diff(before, tt.in); diff != "" {
				t.Errorf("MergeAdjacentText() modified its input (-before +after):\n%s", diff)
			}
		})
	}
}

func cloneParts(parts []*Part) []*Part {
	out := make([]*Part, len(parts))
	for i, p := range parts {
		c := *p
		out[i] = &c
	}
	return out
}

func TestParseDataURL(t *testing.T) {
	tests := []struct {
		url      string
		wantType string
		wantData string
		wantErr  bool
	}{
		{url: "data:text/plain,a", wantType: "text/plain", wantData: "a"},
		{url: "data:,b", wantType: "", wantData: "b"},
		{url: "data:text/plain;charset=utf-8,a%20b", wantType: "text/plain;charset=utf-8", wantData: "a b"},
		{url: "data:text/plain;base64,ZA==", wantType: "text/plain", wantData: "d"},
		{url: "data:image/png;base64,aGVsbG8=", wantType: "image/png", wantData: "hello"},
		{url: "data:text/plain;base64,bad", wantErr: true},
		{url: "data:text/plain", wantErr: true},
		{url: "data:,%zz", wantErr: true},
		{url: "gs://bucket/object", wantErr: true},
		{url: "https://example.com/cat.png", wantErr: true},
	}
	for _, tt := range tests {
		t.Run(tt.url, func(t *testing.T) {
			gotType, gotData, err := ParseDataURL(tt.url)
			if (err != nil) != tt.wantErr {
				t.Fatalf("ParseDataURL() error = %v, wantErr %v", err, tt.wantErr)
			}
			if tt.wantErr {
				return
			}
			if gotType != tt.wantType {
				t.Errorf("contentType = %q, want %q", gotType, tt.wantType)
			}
			if string(gotData) != tt.wantData {
				t.Errorf("data = %q, want %q", gotData, tt.wantData)
			}
		})
	}
}

func TestPartInlineData(t *testing.T) {
	tests := []struct {
		name     string
		part     *Part
		wantType string
		wantData string
		wantErr  bool
	}{
		{name: "media bytes", part: NewMediaBytesPart("image/png", []byte("hello")), wantType: "image/png", wantData: "hello"},
		{name: "media takes the URL's type", part: NewMediaPart("", "data:image/png;base64,aGVsbG8="), wantType: "image/png", wantData: "hello"},
		{name: "part type wins", part: NewMediaPart("image/jpeg", "data:image/png;base64,aGVsbG8="), wantType: "image/jpeg", wantData: "hello"},
		{name: "data part reads Data", part: NewDataPart("data:text/plain;base64,ZA=="), wantType: "text/plain", wantData: "d"},
		{name: "remote URL", part: NewMediaPart("image/png", "https://example.com/cat.png"), wantErr: true},
		{name: "text part", part: NewTextPart("hi"), wantErr: true},
		{name: "nil part", part: nil, wantErr: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			gotType, gotData, err := tt.part.InlineData()
			if (err != nil) != tt.wantErr {
				t.Fatalf("InlineData() error = %v, wantErr %v", err, tt.wantErr)
			}
			if tt.wantErr {
				return
			}
			if gotType != tt.wantType || string(gotData) != tt.wantData {
				t.Errorf("InlineData() = %q, %q; want %q, %q", gotType, gotData, tt.wantType, tt.wantData)
			}
		})
	}
}

func TestMessageModelWireRoundTrip(t *testing.T) {
	orig := &Message{
		Role:     RoleModel,
		Model:    "googleai/gemini-4-neon",
		Content:  []*Part{NewTextPart("hello")},
		Metadata: map[string]any{"custom": "keep"},
	}
	b, err := json.Marshal(orig)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	if _, ok := orig.Metadata["model"]; ok {
		t.Error("marshal mutated orig.Metadata")
	}
	var raw map[string]any
	if err := json.Unmarshal(b, &raw); err != nil {
		t.Fatalf("unmarshal raw: %v", err)
	}
	meta, _ := raw["metadata"].(map[string]any)
	if meta["model"] != "googleai/gemini-4-neon" || meta["custom"] != "keep" {
		t.Errorf("wire metadata = %v, want model and custom", meta)
	}

	var got Message
	if err := json.Unmarshal(b, &got); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if got.Model != "googleai/gemini-4-neon" {
		t.Errorf("Model = %q, want %q", got.Model, "googleai/gemini-4-neon")
	}
	if diff := cmp.Diff(map[string]any{"custom": "keep"}, got.Metadata); diff != "" {
		t.Errorf("Metadata mismatch (-want +got):\n%s", diff)
	}
}

func TestToolWireFieldsRoundTrip(t *testing.T) {
	reqPart := NewToolRequestPart(&ToolRequest{
		Name:             "google_search",
		Ref:              "call-1",
		Input:            map[string]any{"query": "genkit"},
		ProviderExecuted: true,
	})
	reqPart.Signature = "sig-req"
	b, err := json.Marshal(reqPart)
	if err != nil {
		t.Fatalf("marshal request: %v", err)
	}
	var gotReq Part
	if err := json.Unmarshal(b, &gotReq); err != nil {
		t.Fatalf("unmarshal request: %v", err)
	}
	if !gotReq.ToolRequest.IsProviderExecuted() || !gotReq.ToolRequest.ProviderExecuted {
		t.Errorf("ProviderExecuted lost: %+v", gotReq.ToolRequest)
	}
	if gotReq.Signature != "sig-req" {
		t.Errorf("Signature = %q, want %q", gotReq.Signature, "sig-req")
	}
	if gotReq.Metadata != nil {
		t.Errorf("Metadata = %v, want nil after lift", gotReq.Metadata)
	}

	respPart := NewToolResponsePart(&ToolResponse{
		Name:             "google_search",
		Ref:              "call-1",
		Output:           map[string]any{"error": "timeout"},
		Error:            true,
		Partial:          true,
		ProviderExecuted: true,
	})
	b, err = json.Marshal(respPart)
	if err != nil {
		t.Fatalf("marshal response: %v", err)
	}
	var gotResp Part
	if err := json.Unmarshal(b, &gotResp); err != nil {
		t.Fatalf("unmarshal response: %v", err)
	}
	if !gotResp.ToolResponse.IsError() || !gotResp.ToolResponse.Error {
		t.Errorf("Error lost: %+v", gotResp.ToolResponse)
	}
	if !gotResp.ToolResponse.IsPartial() || !gotResp.ToolResponse.Partial {
		t.Errorf("Partial lost: %+v", gotResp.ToolResponse)
	}
	if !gotResp.ToolResponse.IsProviderExecuted() || !gotResp.ToolResponse.ProviderExecuted {
		t.Errorf("ProviderExecuted lost: %+v", gotResp.ToolResponse)
	}
	if gotResp.Metadata != nil {
		t.Errorf("Metadata = %v, want nil after lift", gotResp.Metadata)
	}
}

func TestSubpartNilSafety(t *testing.T) {
	text := NewTextPart("hello")
	if text.Media.IsInline() || text.Media.IsImage() || text.Media.IsVideo() || text.Media.IsAudio() {
		t.Error("nil Media helpers must return false")
	}
	if text.ToolRequest.IsPartial() || text.ToolRequest.IsProviderExecuted() || text.ToolRequest.IsInterrupt() || text.ToolRequest.IsRestart() {
		t.Error("nil ToolRequest helpers must return false")
	}
	if text.ToolResponse.IsError() || text.ToolResponse.IsPartial() || text.ToolResponse.IsProviderExecuted() {
		t.Error("nil ToolResponse helpers must return false")
	}
}
