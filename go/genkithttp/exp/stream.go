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

package genkithttpx

import (
	"time"

	corex "github.com/genkit-ai/genkit-go/v2/core/exp"
	"github.com/genkit-ai/genkit-go/v2/genkithttp"
	"github.com/genkit-ai/genkit-go/v2/internal/httpbridge"
	"github.com/genkit-ai/genkit-go/v2/internal/wire"
)

// Headers of the experimental durable streaming protocol. Include
// [HeaderStreamID] and [HeaderLastEventID] in your CORS allowed headers, and
// [HeaderStreamID] in your CORS exposed headers, when browser clients use
// durable streaming.
const (
	// HeaderStreamID names a durable stream: the handler sets it on the
	// response, and a client sends it back to reconnect.
	HeaderStreamID = wire.HeaderStreamID
	// HeaderLastEventID is the standard SSE resume header a reconnecting
	// client may send with the last chunk ID it received so replay skips
	// earlier chunks.
	HeaderLastEventID = wire.HeaderLastEventID
)

// WithStreamManager makes a [genkithttp.NewHandler] handler's SSE streams
// durable. The handler stores each stream in sm (scoped per action) and
// returns its ID in the [HeaderStreamID] response header, numbering each
// streamed chunk with an SSE id. A client that loses the connection sends a
// streaming request with [HeaderStreamID] (and optionally [HeaderLastEventID])
// to replay missed chunks and follow the stream to the end. The run itself
// continues after the client disconnects, bounded by [WithStreamTimeout]; call
// [genkithttp.Handler.Shutdown] during process shutdown to wait for detached
// runs to finish. nil turns durable streaming off.
func WithStreamManager(sm corex.StreamManager) genkithttp.HandlerOption {
	return httpbridge.StreamManagerOption(sm).(genkithttp.HandlerOption)
}

// WithStreamTimeout bounds how long a durable run (see [WithStreamManager])
// continues after its client disconnects. The timer starts when the client
// disconnects, so connected clients are not cut off. The default is 10
// minutes; 0 means no bound. It panics in [genkithttp.NewHandler] if d is
// negative.
func WithStreamTimeout(d time.Duration) genkithttp.HandlerOption {
	return httpbridge.StreamTimeoutOption(d).(genkithttp.HandlerOption)
}
