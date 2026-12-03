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

package genkitx

import (
	"context"
	"net/http/httptest"
	"strings"
	"testing"

	genkit "github.com/genkit-ai/genkit-go/v2"
	corex "github.com/genkit-ai/genkit-go/v2/core/exp"
)

// The option reaches the handler only through genkitbridge, so this catches a
// hook that the genkit package no longer installs or that returns the wrong type.
func TestWithStreamManager(t *testing.T) {
	g := genkit.MustInit(context.Background())
	flow := genkit.DefineStreamingFlow(g, "echo",
		func(ctx context.Context, in string, cb func(context.Context, string) error) (string, error) {
			return in, cb(ctx, in)
		})
	sm := corex.NewInMemoryStreamManager()
	defer sm.Close()

	req := httptest.NewRequest("POST", "/", strings.NewReader(`{"data":"hi"}`))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "text/event-stream")
	w := httptest.NewRecorder()
	genkit.Handler(flow, WithStreamManager(sm))(w, req)

	if w.Result().Header.Get("X-Genkit-Stream-Id") == "" {
		t.Error("want X-Genkit-Stream-Id header to be set")
	}
}
