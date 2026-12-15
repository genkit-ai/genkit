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
	"context"
	"errors"
	"strings"
	"testing"

	"genkit.dev/genkit/v2/status"
	"github.com/google/go-cmp/cmp"
)

func TestNewEmbedder(t *testing.T) {
	assertPanic(t, func() {
		NewEmbedder("", nil, func(ctx context.Context, req *EmbedRequest, _ any) (*EmbedResponse, error) {
			return &EmbedResponse{}, nil
		})
	}, "name is required")
}

func TestEmbedderEmbed(t *testing.T) {
	t.Run("embeds documents and passes options", func(t *testing.T) {
		r := newTestRegistry(t)
		var capturedReq *EmbedRequest

		e := defineEmbedder(r, "test/embedDocuments", nil, func(ctx context.Context, req *EmbedRequest) (*EmbedResponse, error) {
			capturedReq = req
			embeddings := make([]*Embedding, len(req.Input))
			for i := range req.Input {
				embeddings[i] = &Embedding{Embedding: []float32{float32(i) * 0.1}}
			}
			return &EmbedResponse{Embeddings: embeddings}, nil
		})

		if found := r.LookupEmbedder("test/embedDocuments"); found == nil {
			t.Fatal("LookupEmbedder returned nil for registered embedder")
		}
		if found := r.LookupEmbedder("nonexistent"); found != nil {
			t.Error("LookupEmbedder returned non-nil for missing embedder")
		}

		opts := map[string]any{"dimension": 768}
		resp, err := e.Embed(context.Background(), &EmbedRequest{
			Input: []*Document{
				DocumentFromText("first document", nil),
				DocumentFromText("second document", nil),
			},
			Options: opts,
		})
		assertNoError(t, err)
		if len(capturedReq.Input) != 2 || len(resp.Embeddings) != 2 {
			t.Errorf("got input=%d embeddings=%d, want 2/2", len(capturedReq.Input), len(resp.Embeddings))
		}
		if diff := cmp.Diff(opts, capturedReq.Options); diff != "" {
			t.Errorf("Options mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("returns error on nil embedder", func(t *testing.T) {
		var e *Embedder
		if _, err := e.Embed(context.Background(), &EmbedRequest{}); err == nil {
			t.Error("expected error for nil embedder")
		}
	})

	t.Run("propagates function errors", func(t *testing.T) {
		r := newTestRegistry(t)
		e := defineEmbedder(r, "test/embedError", nil, func(ctx context.Context, req *EmbedRequest) (*EmbedResponse, error) {
			return nil, errors.New("embedding failed")
		})
		if _, err := e.Embed(context.Background(), &EmbedRequest{
			Input: []*Document{DocumentFromText("test", nil)},
		}); err == nil {
			t.Error("expected error, got nil")
		}
	})
}

func TestEmbedFunction(t *testing.T) {
	newCapturing := func(t *testing.T, r *Genkit, name string) (*Embedder, **EmbedRequest) {
		t.Helper()
		var captured *EmbedRequest
		e := defineEmbedder(r, name, nil, func(ctx context.Context, req *EmbedRequest) (*EmbedResponse, error) {
			captured = req
			embeddings := make([]*Embedding, len(req.Input))
			for i := range req.Input {
				embeddings[i] = &Embedding{Embedding: []float32{0.1, 0.2, 0.3}}
			}
			return &EmbedResponse{Embeddings: embeddings}, nil
		})
		return e, &captured
	}

	t.Run("resolves direct embedder, ref, and name", func(t *testing.T) {
		r := newTestRegistry(t)
		e, _ := newCapturing(t, r, "test/embedFunc")

		for _, opt := range []EmbedderOption{
			WithEmbedder(e),
			WithEmbedder(NewEmbedderRef("test/embedFunc", nil)),
			WithEmbedderName("test/embedFunc"),
		} {
			resp, err := r.Embed(context.Background(), opt, WithTextDocs("test document"))
			assertNoError(t, err)
			if len(resp.Embeddings) != 1 {
				t.Errorf("len(Embeddings) = %d, want 1", len(resp.Embeddings))
			}
		}
	})

	t.Run("uses config from EmbedderRef and lets explicit config override it", func(t *testing.T) {
		r := newTestRegistry(t)
		_, captured := newCapturing(t, r, "test/embedRefConfig")

		refConfig := map[string]any{"dimension": 768}
		ref := NewEmbedderRef("test/embedRefConfig", refConfig)

		_, err := r.Embed(context.Background(), WithEmbedder(ref), WithTextDocs("test"))
		assertNoError(t, err)
		if diff := cmp.Diff(refConfig, (*captured).Options); diff != "" {
			t.Errorf("ref config mismatch (-want +got):\n%s", diff)
		}

		explicitConfig := map[string]any{"dimension": 512}
		_, err = r.Embed(context.Background(), WithEmbedder(ref), WithConfig(explicitConfig), WithTextDocs("test"))
		assertNoError(t, err)
		if diff := cmp.Diff(explicitConfig, (*captured).Options); diff != "" {
			t.Errorf("explicit config mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("passes document metadata", func(t *testing.T) {
		r := newTestRegistry(t)
		_, captured := newCapturing(t, r, "test/embedDocs")

		doc := DocumentFromText("custom document", map[string]any{"custom": "metadata"})
		_, err := r.Embed(context.Background(), WithEmbedderName("test/embedDocs"), WithDocs(doc))
		assertNoError(t, err)
		if len((*captured).Input) != 1 || (*captured).Input[0].Metadata["custom"] != "metadata" {
			t.Errorf("unexpected captured docs: %+v", (*captured).Input)
		}
	})

	// A lookup that finds nothing returns a nil *Embedder, which WithEmbedder
	// holds as a non-nil EmbedderArg.
	t.Run("errors on missing or unset embedder", func(t *testing.T) {
		r := newTestRegistry(t)
		if _, err := r.Embed(context.Background(), WithTextDocs("test")); !errors.Is(err, status.ErrInvalidArgument) || !strings.Contains(err.Error(), "embedder must be set") {
			t.Errorf("unset embedder err = %v, want status.ErrInvalidArgument with embedder must be set", err)
		}
		if _, err := r.Embed(context.Background(), WithEmbedder(r.LookupEmbedder("test/missing")), WithTextDocs("test")); !errors.Is(err, status.ErrInvalidArgument) || !strings.Contains(err.Error(), "embedder must be set") {
			t.Errorf("nil lookup embedder err = %v, want status.ErrInvalidArgument with embedder must be set", err)
		}
		if _, err := r.Embed(context.Background(), WithEmbedderName("nonexistent"), WithTextDocs("test")); !errors.Is(err, status.ErrNotFound) || !strings.Contains(err.Error(), "embedder not found") {
			t.Errorf("unknown embedder err = %v, want status.ErrNotFound with embedder not found", err)
		}
	})
}
