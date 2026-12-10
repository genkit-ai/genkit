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

// TestListActionsVeoByBackend pins that the Gemini API listing offers no Veo
// action, since that backend no longer serves Veo, while Vertex AI keeps its
// Veo models.
func TestListActionsVeoByBackend(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"models":[{"name":"models/veo-3.1-generate-001"},{"name":"models/gemini-flash-latest"}]}`)
	}))
	t.Cleanup(srv.Close)

	for _, tc := range []struct {
		backend  genai.Backend
		provider string
		wantVeo  bool
	}{
		{genai.BackendGeminiAPI, googleAIProvider, false},
		{genai.BackendVertexAI, vertexAIProvider, true},
	} {
		t.Run(tc.provider, func(t *testing.T) {
			client, err := genai.NewClient(t.Context(), &genai.ClientConfig{
				Backend:     tc.backend,
				APIKey:      "test-key",
				HTTPOptions: genai.HTTPOptions{BaseURL: srv.URL},
			})
			if err != nil {
				t.Fatalf("genai.NewClient: %v", err)
			}

			descs, err := listActions(t.Context(), client, catalog{provider: tc.provider})
			if err != nil {
				t.Fatalf("listActions: %v", err)
			}
			var names []string
			for _, d := range descs {
				names = append(names, d.Name)
			}
			if !slices.ContainsFunc(names, func(n string) bool { return strings.Contains(n, "gemini-flash-latest") }) {
				t.Fatalf("listActions() = %v, want the Gemini model listed", names)
			}
			if gotVeo := slices.ContainsFunc(names, func(n string) bool { return strings.Contains(n, "veo") }); gotVeo != tc.wantVeo {
				t.Errorf("listActions() = %v, Veo listed = %t, want %t", names, gotVeo, tc.wantVeo)
			}
		})
	}
}
