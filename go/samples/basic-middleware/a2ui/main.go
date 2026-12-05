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

// This sample serves an A2UI-enabled agent over HTTP, compatible with the
// browser frontend in js/testapps/a2ui/web. The whole A2UI integration is the
// a2ui middleware in the agent's inline prompt (`ai.WithUse(&a2uix.Surfaces{})`):
// it injects the catalog's capabilities into the system prompt and rewrites the
// model's a2ui fenced blocks into a2ui data parts that the client renderer
// consumes.
//
// The agent is served at POST /api/uiAgent (plus the /getSnapshot and /abort
// companions the `remoteAgent` client expects), the exact endpoint the web UI
// talks to via `remoteAgent({ url: '/api/uiAgent' })`.
//
// To run the whole thing:
//
//  1. Start this backend (needs a Gemini API key in the environment):
//
//     go run .
//
//  2. Build and preview the web UI (in js/testapps/a2ui/web):
//
//     pnpm install
//     pnpm build
//     pnpm preview
//
//     Then open the printed URL (http://localhost:4173). The Vite preview
//     server proxies /api to this backend on :8080.
//
// You can also drive the agent directly with curl:
//
//	curl -N -X POST 'http://localhost:8080/api/uiAgent?stream=true' \
//	  -H "Content-Type: application/json" \
//	  -d '{"data": {"message": {"role": "user", "content": [{"text": "What is the weather in Tokyo?"}]}}}'
package main

import (
	"context"
	"log"
	"net/http"
	"strings"

	a2uix "github.com/genkit-ai/genkit-go/plugins/a2ui/exp"
	"github.com/genkit-ai/genkit-go/plugins/googlegenai"
	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/ai"
	aix "github.com/genkit-ai/genkit-go/v2/ai/exp"
	"github.com/genkit-ai/genkit-go/v2/ai/exp/localstore"
	genkitx "github.com/genkit-ai/genkit-go/v2/exp"
	"github.com/genkit-ai/genkit-go/v2/genkithttp"
	genkithttpx "github.com/genkit-ai/genkit-go/v2/genkithttp/exp"
	"github.com/genkit-ai/genkit-go/v2/middleware"
)

// weatherInput is the getWeather tool's input.
type weatherInput struct {
	City string `json:"city" jsonschema:"description=The city to get the weather for."`
}

// weatherOutput is the getWeather tool's (fake) result.
type weatherOutput struct {
	City      string  `json:"city"`
	TempC     float64 `json:"tempC"`
	Condition string  `json:"condition"`
	Humidity  int     `json:"humidity"`
}

func main() {
	ctx := context.Background()

	// Experimental mode is required for agents. Registering the A2UI plugin is
	// optional (it surfaces the middleware in the Dev UI); the middleware works
	// via ai.WithUse regardless.
	g, err := genkit.Init(ctx,
		genkit.WithPlugins(&googlegenai.GoogleAI{}, &a2uix.A2UI{}),
		genkit.WithExperimental(),
	)
	if err != nil {
		log.Fatal(err)
	}

	// Register the bundled basic catalog in the registry so it shows up in the
	// Dev UI (GET /api/values?type=a2ui-catalog) alongside any custom catalogs.
	// The middleware falls back to the basic catalog even without this, so it is
	// optional; it is here to demonstrate registry-backed catalogs.
	if err := a2uix.RegisterBasicCatalog(g); err != nil {
		log.Fatalf("registering basic catalog: %v", err)
	}

	// A demo tool the model can call to fetch (fake) weather data.
	getWeather := genkit.DefineTool(g, "getWeather", "Gets the current weather for a given city.",
		func(_ context.Context, in weatherInput) (weatherOutput, error) {
			// Deterministic pseudo-random values so the demo is stable per-city.
			var seed int
			for _, c := range in.City {
				seed += int(c)
			}
			conditions := []string{"Sunny", "Partly cloudy", "Rainy", "Windy", "Foggy"}
			return weatherOutput{
				City:      in.City,
				TempC:     float64(10 + seed%20),
				Condition: conditions[seed%len(conditions)],
				Humidity:  40 + seed%50,
			}, nil
		},
	)

	// The A2UI-enabled agent. The whole integration is a2uix.Surfaces in WithUse.
	// An in-memory session store makes state server-managed, so the browser
	// only needs to pass a session id (remoteAgent handles that for it).
	uiAgent := genkitx.DefineAgent(g, "uiAgent",
		aix.InlinePrompt{
			ai.WithModelName("googleai/gemini-flash-latest"),
			ai.WithSystem(`You are a helpful assistant that can render rich UI.
Prefer rendering an A2UI surface whenever a result is clearer shown than told —
for example weather, comparisons, lists, forms, or anything interactive. Keep any
prose brief; put the substance in the UI. When asked about weather, call the
getWeather tool, then render a nice Card/Column summarizing it (temperature,
condition, humidity). Feel free to add a Button (e.g. "Refresh") when useful.`),
			ai.WithTools(getWeather),
			// Retry transient model failures (UNAVAILABLE, RESOURCE_EXHAUSTED,
			// etc.) with exponential backoff before giving up.
			ai.WithUse(&middleware.Retry{MaxRetries: 5}),
			ai.WithUse(&a2uix.Surfaces{}), // defaults to the bundled basic catalog
		},
		aix.WithSessionStore(localstore.NewInMemorySessionStore[any]()),
	)

	// Serve the agent at /api/uiAgent, the endpoint the web UI's
	// remoteAgent({ url: '/api/uiAgent' }) talks to, plus its companion
	// endpoints (/getSnapshot, /waitForSnapshot, and /abort), wrapped with
	// permissive CORS so the browser can reach it during `pnpm dev`.
	mux := http.NewServeMux()
	for _, rt := range genkithttpx.AgentRoutes("/api/uiAgent", uiAgent) {
		mux.Handle(rt.Pattern(), rt.Handler)
	}

	log.Print("A2UI agent server listening on http://localhost:8080 (POST /api/uiAgent)")
	if err := http.ListenAndServe("127.0.0.1:8080", allowAnyOrigin(mux)); err != nil {
		log.Fatal(err)
	}
}

// allowAnyOrigin lets the web UI, which `pnpm dev` serves from another port,
// call the agent from the browser. It allows every origin, so it suits local
// development only; in production use your router's CORS middleware or a
// library such as github.com/rs/cors with your own origins.
func allowAnyOrigin(next http.Handler) http.Handler {
	allowed := strings.Join(genkithttp.DefaultAllowedHeaders(), ", ")
	exposed := strings.Join(genkithttp.DefaultExposedHeaders(), ", ")
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		h := w.Header()
		h.Set("Access-Control-Allow-Origin", "*")
		h.Set("Access-Control-Expose-Headers", exposed)
		if r.Method == http.MethodOptions && r.Header.Get("Access-Control-Request-Method") != "" {
			h.Set("Access-Control-Allow-Methods", "POST, OPTIONS")
			h.Set("Access-Control-Allow-Headers", allowed)
			w.WriteHeader(http.StatusNoContent)
			return
		}
		next.ServeHTTP(w, r)
	})
}
