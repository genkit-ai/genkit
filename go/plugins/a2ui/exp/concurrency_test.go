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

package a2uix_test

import (
	"context"
	"fmt"
	"sync"
	"testing"

	a2uix "github.com/genkit-ai/genkit-go/plugins/a2ui/exp"
	genkit "github.com/genkit-ai/genkit-go/v2"
)

func TestSurfaces_ConcurrentGenerate(t *testing.T) {
	t.Parallel()
	ctx := t.Context()

	g := genkit.MustInit(ctx)
	t.Cleanup(func() { _ = g.Close() })

	catalog := a2uix.BasicCatalog()
	model := genkit.DefineModel(g, "test/a2ui-concurrent",
		&genkit.ModelOptions{Supports: &genkit.ModelSupports{Multiturn: true, SystemRole: true}},
		func(ctx context.Context, req *genkit.ModelRequest, _ any, _ genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			var prompt string
			for _, msg := range req.Messages {
				if msg.Role == genkit.RoleUser {
					prompt = msg.Text()
				}
			}
			reply := fmt.Sprintf("Intro %s:\n```a2ui\n"+
				`[{"createSurface":{"surfaceId":"SURFACE_ID","catalogId":%q}},`+
				`{"updateComponents":{"surfaceId":"SURFACE_ID","components":[{"id":"root","component":"Text","text":%q}]}}]`+
				"\n```", prompt, catalog.ID, "card:"+prompt)
			return &genkit.ModelResponse{
				Request: req,
				Message: genkit.NewModelTextMessage(reply),
			}, nil
		})

	surfaces := &a2uix.Surfaces{Validate: a2uix.ValidateStrict}

	const workers = 16
	start := make(chan struct{})
	errCh := make(chan error, workers)
	var wg sync.WaitGroup
	wg.Add(workers)
	for i := range workers {
		go func(id int) {
			defer wg.Done()
			<-start
			tag := fmt.Sprintf("w-%d", id)
			resp, err := genkit.Generate(ctx, g,
				genkit.WithModel(model),
				genkit.WithPrompt(tag),
				genkit.WithUse(surfaces),
			)
			if err != nil {
				errCh <- fmt.Errorf("worker %d: %w", id, err)
				return
			}
			envs := a2uix.EnvelopesFromParts(resp.Message.Content)
			if len(envs) != 2 {
				errCh <- fmt.Errorf("worker %d: len(envs) = %d, want 2", id, len(envs))
				return
			}
			uc, _ := envs[1]["updateComponents"].(map[string]any)
			comps, _ := uc["components"].([]any)
			if len(comps) != 1 {
				errCh <- fmt.Errorf("worker %d: len(components) = %d, want 1", id, len(comps))
				return
			}
			comp, _ := comps[0].(map[string]any)
			if got, want := comp["text"], "card:"+tag; got != want {
				errCh <- fmt.Errorf("worker %d: text = %v, want %q", id, got, want)
			}
		}(i)
	}
	close(start)
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Error(err)
	}
}
