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
)

// WithStreamManager makes a [genkithttp.NewHandler] handler's SSE streams
// durable. The handler stores each stream in sm and returns its ID in the
// [genkithttp.HeaderStreamID] response header. A client that loses the
// connection sends the same request again with that header to replay the
// stream and follow it to the end. The run itself goes on after the client
// disconnects, bounded by [WithStreamTimeout]. nil turns durable streaming off.
func WithStreamManager(sm corex.StreamManager) genkithttp.HandlerOption {
	return httpbridge.StreamManagerOption(sm).(genkithttp.HandlerOption)
}

// WithStreamTimeout bounds how long a durable run (see [WithStreamManager])
// goes on after its client disconnects. The default is 10 minutes; 0 means no
// bound. It panics in [genkithttp.NewHandler] if d is negative.
func WithStreamTimeout(d time.Duration) genkithttp.HandlerOption {
	return httpbridge.StreamTimeoutOption(d).(genkithttp.HandlerOption)
}
