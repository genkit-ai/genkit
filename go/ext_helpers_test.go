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

package genkit_test

import (
	"context"
	"strings"
	"testing"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/internal/genkittest"
	"github.com/google/go-cmp/cmp"
)

var testCtx = context.Background()

type testGenConfig struct {
	Temperature float64 `json:"temperature,omitempty"`
}

func newTestRegistry(t *testing.T) *genkit.Genkit {
	t.Helper()
	return genkittest.MustInit(t)
}

type fakeModelConfig struct {
	name     string
	supports *genkit.ModelSupports
	handler  func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error)
}

func defineFakeModel(t *testing.T, r *genkit.Genkit, cfg fakeModelConfig) *genkit.Model {
	t.Helper()
	if cfg.name == "" {
		cfg.name = "test/fakeModel"
	}
	if cfg.supports == nil {
		cfg.supports = genkittest.DefaultSupports()
	}
	if cfg.handler == nil {
		cfg.handler = func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			return &genkit.ModelResponse{
				Request: req,
				Message: genkit.NewModelTextMessage("fake response"),
			}, nil
		}
	}
	return genkittest.DefineModelWithOptions(r, cfg.name, &genkit.ModelOptions{Supports: cfg.supports}, cfg.handler)
}

func loopingToolModel(toolName string, turns int) func(context.Context, *genkit.ModelRequest, genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
	call := 0
	return func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		call++
		if call > turns {
			return &genkit.ModelResponse{Request: req, Message: genkit.NewModelTextMessage("done")}, nil
		}
		return &genkit.ModelResponse{Request: req, Message: &genkit.Message{
			Role:    genkit.RoleModel,
			Content: []*genkit.Part{genkit.NewToolRequestPart(&genkit.ToolRequest{Name: toolName, Input: map[string]any{"n": call}})},
		}}, nil
	}
}

func assertNoError(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
}

func assertEqual[T any](t *testing.T, got, want T, opts ...cmp.Option) {
	t.Helper()
	if diff := cmp.Diff(want, got, opts...); diff != "" {
		t.Errorf("mismatch (-want +got):\n%s", diff)
	}
}

func errorContains(t *testing.T, err error, want string) {
	t.Helper()
	if err == nil {
		t.Fatalf("got nil error, want one containing %q", want)
	}
	if !strings.Contains(err.Error(), want) {
		t.Errorf("error %q does not contain %q", err.Error(), want)
	}
}

func mustRestartPart(t *testing.T, p *genkit.Part, resume any) *genkit.Part {
	t.Helper()
	out, err := p.ToToolRestart(resume)
	if err != nil {
		t.Fatalf("ToToolRestart: %v", err)
	}
	return out
}

func mustRespondPart(t *testing.T, p *genkit.Part, output any) *genkit.Part {
	t.Helper()
	out, err := p.ToToolResponse(output)
	if err != nil {
		t.Fatalf("ToToolResponse: %v", err)
	}
	return out
}
