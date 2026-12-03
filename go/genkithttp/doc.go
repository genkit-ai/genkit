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

/*
Package genkithttp serves Genkit actions over HTTP using standard [net/http]
handlers, speaking the Genkit HTTP wire protocol (unary JSON and Server-Sent
Events streaming).

Because every surface builds directly on [http.Handler], it works out of the
box with the standard library [http.ServeMux] as well as third-party routers
such as Chi, Gin, and Echo — with no framework-specific plugins required.

# Serving Actions

Mount a single action with [NewHandler]:

	mux := http.NewServeMux()
	mux.Handle("POST /hello", genkithttp.NewHandler(helloFlow))

Mount multiple actions (and experimental agents via
[github.com/genkit-ai/genkit-go/v2/genkithttp/exp.HandleAgent]) on a [Mux]:

	api := genkithttp.NewMux()
	genkithttp.HandleAction(api, storyFlow)
	genkithttp.HandleAction(api, jokeFlow)

	mux := http.NewServeMux()
	mux.Handle("/api/", http.StripPrefix("/api", requireAuth(api)))

	handler := genkithttp.CORS(genkithttp.CORSOptions{
		AllowedOrigins: []string{"https://myapp.dev"},
	})(mux)
	log.Fatal(genkithttp.ListenAndServe(ctx, "", handler))

Use [Mux.Routes] when you prefer native per-route registration in a router
like Gin or Echo.

# Authentication and Request Context

Authentication and request-scoped values flow through standard HTTP middleware
into [http.Request.Context]. Use [WriteError] inside auth middleware to emit
wire-compatible Genkit JSON error responses, and [genkit.NewContextKey] when
you also want typed context values to read from Dev UI / CLI --context JSON.

# Wire Protocol

Every action endpoint accepts HTTP POST requests with a JSON body of the form
{"data": <input>} (and optional "init" for bidirectional actions):

  - Unary requests return 200 OK with {"result": <output>}.
  - Streaming requests (triggered by ?stream=true or an Accept header
    containing text/event-stream) return SSE frames:
    data: {"message": <chunk>}, followed by data: {"result": <output>} or
    data: {"error": {"status": "<STATUS>", "message": "<MSG>"}}.
  - Responses include X-Genkit-Trace-Id and X-Genkit-Span-Id headers on both
    unary and streaming calls.
  - Outside GENKIT_ENV=dev, internal error messages not constructed with
    [status.PublicErrorf] are redacted to generic status labels.
*/
package genkithttp
