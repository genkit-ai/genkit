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
Package genkithttpx holds the experimental parts of
[github.com/genkit-ai/genkit-go/v2/genkithttp]: serving agents with their
snapshot routes ([AgentRoutes]) and durable streaming ([WithStreamManager],
[HeaderStreamID], [HeaderLastEventID]). Its API can change in a minor release.

	import (
		corex "github.com/genkit-ai/genkit-go/v2/core/exp"
		"github.com/genkit-ai/genkit-go/v2/genkithttp"
		genkithttpx "github.com/genkit-ai/genkit-go/v2/genkithttp/exp"
	)

	mux := http.NewServeMux()
	for _, rt := range genkithttpx.AgentRoutes("/agents/weather", weatherAgent) {
		mux.Handle(rt.Pattern(), rt.Handler)
	}
	mux.Handle("POST /countdown", genkithttp.NewHandler(countdownFlow,
		genkithttpx.WithStreamManager(corex.NewInMemoryStreamManager()),
	))

Routers other than [http.ServeMux] take [Route.Method], [Route.Path], and
[Route.Handler] directly.
*/
package genkithttpx
