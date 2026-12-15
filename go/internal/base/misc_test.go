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

package base

import "testing"

func TestNormalizeLookupName(t *testing.T) {
	tests := []struct {
		name     string
		input    string
		expected string
		wantBare string
		wantOK   bool
	}{
		{"plain with provider", "googleai/gemini", "model", "googleai/gemini", true},
		{"plain without provider", "myTool", "tool.v2", "myTool", true},
		{"matching prefix with provider", "/model/googleai/gemini", "model", "googleai/gemini", true},
		{"matching prefix without provider", "/agent/chef", "agent", "chef", true},
		{"matching prefix with nested slashes", "/model/provider/a/b", "model", "provider/a/b", true},
		{"matching tool.v2 prefix", "/tool.v2/mcp/read", "tool.v2", "mcp/read", true},
		{"mismatched type", "/embedder/googleai/gemini", "model", "", false},
		{"empty input", "", "model", "", false},
		{"bare slash", "/", "model", "", false},
		{"type only", "/model", "model", "", false},
		{"empty name after prefix", "/model/", "model", "", false},
		{"double leading slash", "//model/foo", "model", "", false},
		{"double slash after type", "/model//foo", "model", "", false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			bare, ok := NormalizeLookupName(tt.input, tt.expected)
			if bare != tt.wantBare || ok != tt.wantOK {
				t.Errorf("NormalizeLookupName(%q, %q) = (%q, %v), want (%q, %v)",
					tt.input, tt.expected, bare, ok, tt.wantBare, tt.wantOK)
			}
		})
	}
}
