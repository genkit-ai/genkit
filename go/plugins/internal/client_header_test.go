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

package internal

import (
	"runtime"
	"strings"
	"testing"

	genkitinternal "github.com/firebase/genkit/go/internal"
)

func TestGoogleAPIClientHeader(t *testing.T) {
	got := GoogleAPIClientHeader()
	wantGenkit := "genkit-go/" + genkitinternal.Version
	wantGo := "gl-go/" + strings.TrimPrefix(runtime.Version(), "go")
	if !strings.Contains(got, wantGenkit) {
		t.Errorf("GoogleAPIClientHeader() = %q, want token %q", got, wantGenkit)
	}
	if !strings.Contains(got, wantGo) {
		t.Errorf("GoogleAPIClientHeader() = %q, want token %q", got, wantGo)
	}
}

func TestIsGoogleAPIHost(t *testing.T) {
	tests := []struct {
		host string
		want bool
	}{
		{"aiplatform.googleapis.com", true},
		{"us-east5-aiplatform.googleapis.com", true},
		{"AIPLATFORM.GOOGLEAPIS.COM.", true},
		{"googleapis.com", true},
		{"api.anthropic.com", false},
		{"notgoogleapis.com", false},
		{"googleapis.com.evil.example", false},
		{"", false},
	}
	for _, tc := range tests {
		if got := IsGoogleAPIHost(tc.host); got != tc.want {
			t.Errorf("IsGoogleAPIHost(%q) = %v, want %v", tc.host, got, tc.want)
		}
	}
}
