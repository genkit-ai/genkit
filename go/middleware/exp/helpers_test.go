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

package middlewarex

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/ai"
	genkitx "github.com/genkit-ai/genkit-go/v2/exp"
	genkithttpx "github.com/genkit-ai/genkit-go/v2/genkithttp/exp"
)

var ctx = context.Background()

// newTestGenkit returns a fresh Genkit instance for a test.
func newTestGenkit(t *testing.T) *genkit.Genkit {
	t.Helper()
	return genkit.MustInit(context.Background(), genkit.WithExperimental())
}

// findSystem returns the first system message, or nil.
func findSystem(msgs []*ai.Message) *ai.Message {
	for _, m := range msgs {
		if m.Role == ai.RoleSystem {
			return m
		}
	}
	return nil
}

// serveAgents mounts agents under /agents and returns the server's base URL,
// so a test can reach those agents from another Genkit instance as remote
// agents.
func serveAgents[S any](t *testing.T, agents ...*genkitx.Agent[S]) string {
	t.Helper()
	mux := http.NewServeMux()
	for _, a := range agents {
		for _, rt := range genkithttpx.AgentRoutes("/agents/"+a.Name(), a) {
			mux.Handle(rt.Pattern(), rt.Handler)
		}
	}
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	return srv.URL
}
