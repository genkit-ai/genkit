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

package systemonex_test

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"

	systemonex "github.com/genkit-ai/genkit-go/plugins/systemone/exp"
	genkit "github.com/genkit-ai/genkit-go/v2"
)

func TestSystemOne_ConcurrentGenerateData(t *testing.T) {
	t.Parallel()

	type decision struct {
		Urgent systemonex.Noul `json:"urgent" jsonschema_description:"Is this request urgent?"`
	}

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, err := io.ReadAll(r.Body)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		var body map[string]any
		if err := json.Unmarshal(raw, &body); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		// Encode the worker index from state into the probability so each caller
		// can verify response isolation.
		var id int
		if state, ok := body["state"].(string); ok {
			_, _ = fmt.Sscanf(state, "ticket-%d", &id)
		}
		prob := float64(id+1) / 100.0
		w.Header().Set("Content-Type", "application/json")
		resp, _ := json.Marshal(map[string]any{
			"model": "jev-1.13.0",
			"answers": map[string]any{
				"urgent": map[string]any{"type": "noul", "noul": prob},
			},
			"usage": map[string]any{"input_tokens": 10, "output_tokens": 2},
		})
		_, _ = w.Write(resp)
	}))
	t.Cleanup(srv.Close)

	p := systemonex.TypeSafe()
	p.APIKey = "test-key"
	p.BaseURL = srv.URL

	g := genkit.MustInit(t.Context(), genkit.WithPlugins(p))
	t.Cleanup(func() { _ = g.Close() })

	const workers = 16
	start := make(chan struct{})
	errCh := make(chan error, workers)
	var wg sync.WaitGroup
	wg.Add(workers)
	for i := range workers {
		go func(id int) {
			defer wg.Done()
			<-start
			out, _, err := genkit.GenerateData[decision](t.Context(), g,
				genkit.WithModelName("typesafe/jev-1.13.0"),
				genkit.WithPrompt(fmt.Sprintf("ticket-%d", id)),
			)
			if err != nil {
				errCh <- fmt.Errorf("worker %d: %w", id, err)
				return
			}
			want := float64(id+1) / 100.0
			if out.Urgent.Probability != want {
				errCh <- fmt.Errorf("worker %d: probability = %v, want %v", id, out.Urgent.Probability, want)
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
