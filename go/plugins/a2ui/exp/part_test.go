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

package a2uix

import (
	"encoding/json"
	"testing"

	genkit "github.com/genkit-ai/genkit-go/v2"
)

func TestNewPartAndIsPart(t *testing.T) {
	env := Envelope{"createSurface": map[string]any{"surfaceId": "s1", "catalogId": "c"}}
	p := newPart([]Envelope{env})

	if !IsPart(p) {
		t.Fatal("newPart should produce a part recognized by IsPart")
	}
	if mt, _ := p.Metadata["mimeType"].(string); mt != A2UIMimeType {
		t.Errorf("mimeType = %v, want %v", p.Metadata["mimeType"], A2UIMimeType)
	}
	if !IsPart(p) {
		t.Error("IsPart(newPart(...)) = false")
	}
	if IsPart(genkit.NewTextPart("hello")) {
		t.Error("IsPart(text part) = true, want false")
	}
}

func TestNewPartWireShape(t *testing.T) {
	env := Envelope{"createSurface": map[string]any{"surfaceId": "s1"}}
	p := newPart([]Envelope{env})
	b, err := json.Marshal(p)
	if err != nil {
		t.Fatal(err)
	}
	want := `{"data":{"messages":[{"createSurface":{"surfaceId":"s1"}}]},"metadata":{"mimeType":"application/a2ui+json"}}`
	if string(b) != want {
		t.Errorf("wire shape = %s\nwant       = %s", string(b), want)
	}
}

func TestEnvelopesFromParts(t *testing.T) {
	p := newPart([]Envelope{
		{"createSurface": map[string]any{"surfaceId": "s1"}},
		{"deleteSurface": map[string]any{"surfaceId": "s1"}},
	})
	parts := []*genkit.Part{genkit.NewTextPart("prose"), p}

	envs := EnvelopesFromParts(parts)
	if len(envs) != 2 {
		t.Fatalf("got %d envelopes, want 2", len(envs))
	}
	if _, ok := envs[0]["createSurface"]; !ok {
		t.Errorf("first envelope missing createSurface: %v", envs[0])
	}
	if _, ok := envs[1]["deleteSurface"]; !ok {
		t.Errorf("second envelope missing deleteSurface: %v", envs[1])
	}
}

func TestEnvelopesFromPartsRoundTrip(t *testing.T) {
	// A part that has gone through JSON (as it would arriving from a client)
	// must still be detected and read.
	p := newPart([]Envelope{{"action": map[string]any{"name": "submit", "surfaceId": "s1"}}})
	b, err := json.Marshal(p)
	if err != nil {
		t.Fatal(err)
	}
	var decoded genkit.Part
	if err := json.Unmarshal(b, &decoded); err != nil {
		t.Fatal(err)
	}
	if !IsPart(&decoded) {
		t.Fatal("round-tripped part not recognized by IsPart")
	}
	envs := EnvelopesFromParts([]*genkit.Part{&decoded})
	if len(envs) != 1 {
		t.Fatalf("got %d envelopes, want 1", len(envs))
	}
	action, _ := envs[0]["action"].(map[string]any)
	if action["name"] != "submit" {
		t.Errorf("action name = %v, want submit", action["name"])
	}
}

func TestEnvelopesFromPartsLegacyKey(t *testing.T) {
	// Parts written before the rename to "messages" must keep replaying.
	p := genkit.NewDataPart(map[string]any{
		"envelopes": []any{map[string]any{"deleteSurface": map[string]any{"surfaceId": "s1"}}},
	})
	p.Metadata = map[string]any{"mimeType": A2UIMimeType}
	if !IsPart(p) {
		t.Fatal("legacy part not recognized by IsPart")
	}
	if envs := EnvelopesFromParts([]*genkit.Part{p}); len(envs) != 1 {
		t.Fatalf("got %d envelopes, want 1", len(envs))
	}
}

func TestNewPartNilSliceWireShape(t *testing.T) {
	p := newPart(nil)
	if !IsPart(p) {
		t.Fatal("newPart(nil) must pass IsPart")
	}
	b, err := json.Marshal(p)
	if err != nil {
		t.Fatal(err)
	}
	want := `{"data":{"messages":[]},"metadata":{"mimeType":"application/a2ui+json"}}`
	if string(b) != want {
		t.Errorf("wire shape = %s\nwant       = %s", string(b), want)
	}
}

func TestIsPartAndMessagesPrecedence(t *testing.T) {
	createEnv := Envelope{"createSurface": map[string]any{"surfaceId": "s1"}}
	deleteEnv := Envelope{"deleteSurface": map[string]any{"surfaceId": "s1"}}
	var typedNilAny []any
	var typedNilEnv []Envelope

	makePart := func(data map[string]any) *genkit.Part {
		p := genkit.NewDataPart(data)
		p.Metadata = map[string]any{"mimeType": A2UIMimeType}
		return p
	}

	tests := []struct {
		name      string
		part      *genkit.Part
		wantValid bool
		wantCount int
		wantFirst string
	}{
		{
			name:      "non-list messages rejected",
			part:      makePart(map[string]any{"messages": "oops"}),
			wantValid: false,
		},
		{
			name:      "non-list legacy envelopes rejected",
			part:      makePart(map[string]any{"envelopes": map[string]any{}}),
			wantValid: false,
		},
		{
			name:      "non-nil non-list messages alongside valid envelopes rejected",
			part:      makePart(map[string]any{"messages": "oops", "envelopes": []any{createEnv}}),
			wantValid: false,
		},
		{
			name:      "messages wins over envelopes when both non-empty",
			part:      makePart(map[string]any{"messages": []any{createEnv}, "envelopes": []any{deleteEnv}}),
			wantValid: true,
			wantCount: 1,
			wantFirst: "createSurface",
		},
		{
			name:      "empty non-nil messages wins over envelopes",
			part:      makePart(map[string]any{"messages": []any{}, "envelopes": []any{deleteEnv}}),
			wantValid: true,
			wantCount: 0,
		},
		{
			name:      "untyped nil messages falls back to envelopes",
			part:      makePart(map[string]any{"messages": nil, "envelopes": []any{deleteEnv}}),
			wantValid: true,
			wantCount: 1,
			wantFirst: "deleteSurface",
		},
		{
			name:      "typed nil []any messages falls back to envelopes",
			part:      makePart(map[string]any{"messages": typedNilAny, "envelopes": []any{deleteEnv}}),
			wantValid: true,
			wantCount: 1,
			wantFirst: "deleteSurface",
		},
		{
			name:      "typed nil []Envelope messages alone rejected",
			part:      makePart(map[string]any{"messages": typedNilEnv}),
			wantValid: false,
		},
		{
			name:      "in-process []Envelope accepted under messages",
			part:      makePart(map[string]any{"messages": []Envelope{createEnv}}),
			wantValid: true,
			wantCount: 1,
			wantFirst: "createSurface",
		},
		{
			name:      "in-process []Envelope accepted under envelopes",
			part:      makePart(map[string]any{"envelopes": []Envelope{deleteEnv}}),
			wantValid: true,
			wantCount: 1,
			wantFirst: "deleteSurface",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := IsPart(tc.part); got != tc.wantValid {
				t.Fatalf("IsPart = %v, want %v", got, tc.wantValid)
			}
			envs := EnvelopesFromParts([]*genkit.Part{tc.part})
			if len(envs) != tc.wantCount {
				t.Fatalf("len(EnvelopesFromParts) = %d, want %d", len(envs), tc.wantCount)
			}
			if tc.wantFirst != "" {
				if _, ok := envs[0][tc.wantFirst]; !ok {
					t.Errorf("first envelope = %v, missing %q", envs[0], tc.wantFirst)
				}
			}
		})
	}

	// JSON wire payload with explicit `"messages": null` alongside `"envelopes"`.
	var fromJSON genkit.Part
	rawJSON := `{"data":{"messages":null,"envelopes":[{"deleteSurface":{"surfaceId":"s1"}}]},"metadata":{"mimeType":"application/a2ui+json"}}`
	if err := json.Unmarshal([]byte(rawJSON), &fromJSON); err != nil {
		t.Fatal(err)
	}
	if !IsPart(&fromJSON) {
		t.Fatal("JSON messages:null + envelopes should pass IsPart")
	}
	if envs := EnvelopesFromParts([]*genkit.Part{&fromJSON}); len(envs) != 1 {
		t.Fatalf("got %d envelopes from JSON fallback, want 1", len(envs))
	}
}
