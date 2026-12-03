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

package genkithttp_test

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/core/status"
	"github.com/genkit-ai/genkit-go/v2/genkithttp"
)

func TestMux_RoutingAndBasePath(t *testing.T) {
	g := genkit.MustInit(context.Background())

	slashFlow := genkit.DefineFlow(g, "googleai/gemini-flash-latest", func(ctx context.Context, in string) (string, error) {
		return "model:" + in, nil
	})
	jokeFlow := genkit.DefineFlow(g, "jokeFlow", func(ctx context.Context, in string) (string, error) {
		return "joke:" + in, nil
	})

	t.Run("exact match including action names with slashes", func(t *testing.T) {
		m := genkithttp.NewMux()
		genkithttp.HandleAction(m, slashFlow)
		genkithttp.HandleAction(m, jokeFlow)

		req := httptest.NewRequest(http.MethodPost, "/googleai/gemini-flash-latest", strings.NewReader(`{"data":"hi"}`))
		w := httptest.NewRecorder()
		m.ServeHTTP(w, req)
		if w.Code != http.StatusOK || !strings.Contains(w.Body.String(), `"model:hi"`) {
			t.Fatalf("status=%d body=%s", w.Code, w.Body.String())
		}

		// Trailing slash is NOT a match (strict exact matching).
		req2 := httptest.NewRequest(http.MethodPost, "/googleai/gemini-flash-latest/", strings.NewReader(`{"data":"hi"}`))
		w2 := httptest.NewRecorder()
		m.ServeHTTP(w2, req2)
		if w2.Code != http.StatusNotFound {
			t.Errorf("trailing slash status = %d, want 404", w2.Code)
		}

		// Unknown path returns 404 JSON wire error.
		req3 := httptest.NewRequest(http.MethodPost, "/doesNotExist", strings.NewReader(`{"data":"hi"}`))
		w3 := httptest.NewRecorder()
		m.ServeHTTP(w3, req3)
		if w3.Code != http.StatusNotFound {
			t.Errorf("unknown path status = %d, want 404", w3.Code)
		}
		if wireErr := decodeWireError(t, w3.Body.Bytes()); wireErr.Status != status.NotFound {
			t.Errorf("404 wire status = %q, want NOT_FOUND", wireErr.Status)
		}

		// Matched path with non-POST returns 405 with Allow: POST.
		req4 := httptest.NewRequest(http.MethodGet, "/jokeFlow", nil)
		w4 := httptest.NewRecorder()
		m.ServeHTTP(w4, req4)
		if w4.Code != http.StatusMethodNotAllowed {
			t.Errorf("GET matched path status = %d, want 405", w4.Code)
		}
		if got := w4.Header().Get("Allow"); got != http.MethodPost {
			t.Errorf("Allow = %q, want POST", got)
		}
	})

	t.Run("WithBasePath strips prefix and reflects in Routes", func(t *testing.T) {
		m := genkithttp.NewMux(genkithttp.WithBasePath("/api"))
		genkithttp.HandleAction(m, jokeFlow)
		genkithttp.HandleAction(m, slashFlow, genkithttp.WithPath("/custom"))

		// Matched under /api.
		req := httptest.NewRequest(http.MethodPost, "/api/jokeFlow", strings.NewReader(`{"data":"cats"}`))
		w := httptest.NewRecorder()
		m.ServeHTTP(w, req)
		if w.Code != http.StatusOK || !strings.Contains(w.Body.String(), `"joke:cats"`) {
			t.Fatalf("status=%d body=%s", w.Code, w.Body.String())
		}

		// Prefix collision (/apifoo/jokeFlow) must 404.
		reqBad := httptest.NewRequest(http.MethodPost, "/apifoo/jokeFlow", strings.NewReader(`{"data":"cats"}`))
		wBad := httptest.NewRecorder()
		m.ServeHTTP(wBad, reqBad)
		if wBad.Code != http.StatusNotFound {
			t.Errorf("/apifoo status = %d, want 404", wBad.Code)
		}

		// Unprefixed path must 404.
		reqNoPrefix := httptest.NewRequest(http.MethodPost, "/jokeFlow", strings.NewReader(`{"data":"cats"}`))
		wNoPrefix := httptest.NewRecorder()
		m.ServeHTTP(wNoPrefix, reqNoPrefix)
		if wNoPrefix.Code != http.StatusNotFound {
			t.Errorf("unprefixed status = %d, want 404", wNoPrefix.Code)
		}

		routes := m.Routes()
		if len(routes) != 2 {
			t.Fatalf("len(Routes) = %d, want 2", len(routes))
		}
		if routes[0].Method != http.MethodPost || routes[0].Path != "/api/jokeFlow" || routes[0].Action != jokeFlow.Desc().Key || routes[0].Pattern() != "POST /api/jokeFlow" {
			t.Errorf("route[0] = %+v", routes[0])
		}
		if routes[1].Method != http.MethodPost || routes[1].Path != "/api/custom" || routes[1].Action != slashFlow.Desc().Key || routes[1].Pattern() != "POST /api/custom" {
			t.Errorf("route[1] = %+v", routes[1])
		}

		// Mutating returned slice must not affect Mux.
		routes[0].Path = "/mutated"
		if got := m.Routes()[0].Path; got != "/api/jokeFlow" {
			t.Errorf("Routes snapshot was mutated: got %q", got)
		}

		// Per-route Handler works directly when mounted on stdlib ServeMux.
		stdMux := http.NewServeMux()
		for _, rt := range m.Routes() {
			stdMux.Handle(rt.Pattern(), rt.Handler)
		}
		reqStd := httptest.NewRequest(http.MethodPost, "/api/custom", strings.NewReader(`{"data":"direct"}`))
		wStd := httptest.NewRecorder()
		stdMux.ServeHTTP(wStd, reqStd)
		if wStd.Code != http.StatusOK || !strings.Contains(wStd.Body.String(), `"model:direct"`) {
			t.Errorf("stdMux status=%d body=%s", wStd.Code, wStd.Body.String())
		}
	})

	t.Run("root route under WithBasePath", func(t *testing.T) {
		m := genkithttp.NewMux(genkithttp.WithBasePath("/api"))
		genkithttp.HandleAction(m, jokeFlow, genkithttp.WithPath("/"))

		if got := m.Routes()[0].Path; got != "/api" {
			t.Errorf("Path = %q, want /api", got)
		}
		req := httptest.NewRequest(http.MethodPost, "/api", strings.NewReader(`{"data":"root"}`))
		w := httptest.NewRecorder()
		m.ServeHTTP(w, req)
		if w.Code != http.StatusOK || !strings.Contains(w.Body.String(), `"joke:root"`) {
			t.Errorf("status=%d body=%s", w.Code, w.Body.String())
		}
	})

	t.Run("Mux options serve as defaults and route options override", func(t *testing.T) {
		m := genkithttp.NewMux(genkithttp.WithMaxBodyBytes(12))
		genkithttp.HandleAction(m, jokeFlow, genkithttp.WithPath("/small"))
		genkithttp.HandleAction(m, jokeFlow, genkithttp.WithPath("/large"), genkithttp.WithMaxBodyBytes(1024))

		payload := `{"data":"longer than 12 bytes"}`
		wSmall := httptest.NewRecorder()
		m.ServeHTTP(wSmall, httptest.NewRequest(http.MethodPost, "/small", strings.NewReader(payload)))
		if wSmall.Code != http.StatusRequestEntityTooLarge {
			t.Errorf("/small status = %d, want 413", wSmall.Code)
		}

		wLarge := httptest.NewRecorder()
		m.ServeHTTP(wLarge, httptest.NewRequest(http.MethodPost, "/large", strings.NewReader(payload)))
		if wLarge.Code != http.StatusOK {
			t.Errorf("/large status = %d, want 200", wLarge.Code)
		}
	})
}

func TestMux_Panics(t *testing.T) {
	g := genkit.MustInit(context.Background())
	flow := genkit.DefineFlow(g, "panicFlow", func(ctx context.Context, in string) (string, error) {
		return in, nil
	})

	cases := []struct {
		name string
		fn   func()
	}{
		{"empty basePath", func() { genkithttp.NewMux(genkithttp.WithBasePath("")) }},
		{"root basePath", func() { genkithttp.NewMux(genkithttp.WithBasePath("/")) }},
		{"basePath without leading slash", func() { genkithttp.NewMux(genkithttp.WithBasePath("api")) }},
		{"basePath with trailing slash", func() { genkithttp.NewMux(genkithttp.WithBasePath("/api/")) }},
		{"nil mux", func() { genkithttp.HandleAction(nil, flow) }},
		{"nil action", func() { genkithttp.HandleAction(genkithttp.NewMux(), nil) }},
		{"empty route path", func() { genkithttp.HandleAction(genkithttp.NewMux(), flow, genkithttp.WithPath("")) }},
		{"route path without leading slash", func() { genkithttp.HandleAction(genkithttp.NewMux(), flow, genkithttp.WithPath("no-leading-slash")) }},
		{"route path with trailing slash", func() { genkithttp.HandleAction(genkithttp.NewMux(), flow, genkithttp.WithPath("/trailing/")) }},
		{"duplicate route path", func() {
			m := genkithttp.NewMux()
			genkithttp.HandleAction(m, flow)
			genkithttp.HandleAction(m, flow)
		}},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			defer func() {
				if r := recover(); r == nil {
					t.Fatalf("expected panic for %s", tc.name)
				}
			}()
			tc.fn()
		})
	}
}
