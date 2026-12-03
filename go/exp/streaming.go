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
	genkit "github.com/genkit-ai/genkit-go/v2"
	corex "github.com/genkit-ai/genkit-go/v2/core/exp"
	"github.com/genkit-ai/genkit-go/v2/internal/genkitbridge"
)

// WithStreamManager enables durable streaming for a [genkit.Handler] with m.
// A streaming response then includes an x-genkit-stream-id header, and a client
// that sends that ID back reconnects to the stream, in progress or completed:
//
//	mux.HandleFunc("POST /countdown", genkit.Handler(countdown,
//		genkitx.WithStreamManager(corex.NewInMemoryStreamManager(
//			corex.WithStreamTTL(10*time.Minute),
//		)),
//	))
//
// Give it at most once per handler. Unlike the constructors in this package,
// it does not require [genkit.WithExperimental].
func WithStreamManager(m corex.StreamManager) genkit.HandlerOption {
	return genkitbridge.WithStreamManager(m).(genkit.HandlerOption)
}
