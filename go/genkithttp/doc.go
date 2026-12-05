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
Package genkithttp serves Genkit actions over HTTP with standard [net/http]
handlers that speak the Genkit HTTP wire protocol (unary JSON and Server-Sent
Events streaming).

The package is not a web framework. [NewHandler] returns a [*Handler]
(which implements [http.Handler]), and you keep your own router, middleware,
and server: the standard library [http.ServeMux], Chi, Gin, Echo, or any
other.

# Serving Actions

Mount one handler per action, at the path of your choice:

	mux := http.NewServeMux()
	mux.Handle("POST /story", genkithttp.NewHandler(storyFlow))
	for _, flow := range genkit.ListFlows(g) {
		mux.Handle("POST /api/"+flow.Name(), genkithttp.NewHandler(flow))
	}
	log.Fatal(http.ListenAndServe(":8080", mux))

Other routers take the same handler:

	r.Method("POST", "/story", genkithttp.NewHandler(storyFlow))          // Chi
	r.POST("/story", gin.WrapH(genkithttp.NewHandler(storyFlow)))         // Gin
	e.POST("/story", echo.WrapHandler(genkithttp.NewHandler(storyFlow)))  // Echo

To serve an agent together with its snapshot routes, and for durable
streaming, see package [github.com/genkit-ai/genkit-go/v2/genkithttp/exp].

# Authentication and Request Context

Authentication and other request-scoped values reach actions through standard
HTTP middleware that sets values on [http.Request.Context]. Reject a request
with [WriteError] so clients get the same error shape as from the handler.
Add a value with [github.com/genkit-ai/genkit-go/v2/core.WithActionContextValue]
to also make it available to Dotprompt templates, which read it as {{@name}},
the same place the Dev UI and CLI --context put values. Flows and tools read
it with [github.com/genkit-ai/genkit-go/v2/core.ActionContextValue].

# CORS

Use the CORS middleware of your router or a library such as
github.com/rs/cors. Add [DefaultAllowedHeaders] to its allowed request headers
and [DefaultExposedHeaders] to its exposed response headers.

# Wire Protocol

Every action endpoint accepts HTTP POST requests with Content-Type
application/json and a JSON body of the form {"data": <input>} (and optional
"init" for bidirectional actions):

  - Unary requests return 200 OK with {"result": <output>}.
  - Streaming requests (?stream=true, or an Accept header that lists
    text/event-stream, when ?stream is absent) return SSE frames:
    data: {"message": <chunk>}, followed by data: {"result": <output>} or
    data: {"error": {"status": "<STATUS>", "message": "<MSG>"}}.
  - Responses include [HeaderTraceID] and [HeaderSpanID] on both unary and
    streaming calls. Incoming W3C traceparent/tracestate headers are extracted
    automatically when no outer tracing middleware has already done so.
  - Outside GENKIT_ENV=dev, internal error messages and details not constructed
    with [status.PublicErrorf] are redacted to generic status labels.
*/
package genkithttp
