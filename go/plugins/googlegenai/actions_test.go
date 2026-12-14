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

package googlegenai

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"google.golang.org/genai"
)

// TestListActionsByBackend pins that ListActions names every action under
// "googlegenai/" and filters out models and embedders the active backend does
// not serve.
func TestListActionsByBackend(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"models":[
			{"name":"models/veo-3.1-generate-001"},
			{"name":"models/imagen-4.0-generate-001"},
			{"name":"models/gemma-3-27b-it"},
			{"name":"models/gemini-flash-latest"},
			{"name":"models/gemini-embedding-001","supportedGenerationMethods":["embedContent"]},
			{"name":"models/text-embedding-005","supportedGenerationMethods":["embedContent"]}
		]}`)
	}))
	t.Cleanup(srv.Close)

	for _, tc := range []struct {
		name    string
		backend genai.Backend
		want    []string
		absent  []string
	}{
		{
			name:    "developer",
			backend: genai.BackendGeminiAPI,
			want:    []string{"googlegenai/gemini-flash-latest", "googlegenai/gemma-3-27b-it", "googlegenai/gemini-embedding-001"},
			absent:  []string{"veo-3.1-generate-001", "imagen-4.0-generate-001", "text-embedding-005"},
		},
		{
			name:    "enterprise",
			backend: genai.BackendVertexAI,
			want:    []string{"googlegenai/gemini-flash-latest", "googlegenai/veo-3.1-generate-001", "googlegenai/imagen-4.0-generate-001", "googlegenai/gemini-embedding-001", "googlegenai/text-embedding-005"},
			absent:  []string{"gemma-3-27b-it"},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			client, err := genai.NewClient(t.Context(), &genai.ClientConfig{
				Backend:     tc.backend,
				APIKey:      "test-key",
				HTTPOptions: genai.HTTPOptions{BaseURL: srv.URL},
			})
			if err != nil {
				t.Fatalf("genai.NewClient: %v", err)
			}

			descs, err := listActions(t.Context(), client, catalog{backend: tc.backend})
			if err != nil {
				t.Fatalf("listActions: %v", err)
			}
			var names []string
			for _, d := range descs {
				names = append(names, d.Name)
			}
			for _, w := range tc.want {
				if !slices.Contains(names, w) {
					t.Errorf("listActions() = %v, missing %q", names, w)
				}
			}
			for _, a := range tc.absent {
				if slices.ContainsFunc(names, func(n string) bool { return strings.Contains(n, a) }) {
					t.Errorf("listActions() = %v, unexpectedly includes %q", names, a)
				}
			}
		})
	}
}
