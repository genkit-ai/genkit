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

// Package firestorex provides experimental Google Cloud Firestore integrations
// for Genkit (see [genkit.dev/genkit/v2/exp]): a [SessionStore] for persisting
// agent session snapshots and a [StreamManager] for durable streaming.
//
// Both constructors accept a standard [cloud.google.com/go/firestore.Client],
// so callers own the client lifecycle and can configure any project, named
// database, or emulator directly with the Firestore SDK:
//
//	client, err := firestore.NewClient(ctx, firestore.DetectProjectID)
//	if err != nil {
//		log.Fatal(err)
//	}
//	defer client.Close()
//
//	store, err := firestorex.NewSessionStore[MyState](client)
//	if err != nil {
//		log.Fatal(err)
//	}
//
//	agent := genkitx.DefineAgent[MyState](g, "assistant",
//		genkitx.InlinePrompt{
//			genkit.WithModelName("googlegenai/gemini-flash-latest"),
//			genkit.WithSystem("You are a helpful assistant."),
//		},
//		genkitx.WithSessionStore(store),
//	)
//
// APIs in this package are under active development and may change in any minor
// version release. Use with caution in production environments.
package firestorex

import (
	"context"
	"fmt"

	"genkit.dev/genkit/v2"
	"github.com/googleapis/gax-go/v2/callctx"
)

var genkitClientHeader = fmt.Sprintf("genkit-go/%s", genkit.Version())

// withAttribution appends Genkit's client token to the outgoing
// x-goog-api-client header so Firestore requests made by this package are
// attributed to Genkit alongside the Firestore SDK's own tokens.
func withAttribution(ctx context.Context) context.Context {
	return callctx.SetHeaders(ctx, "x-goog-api-client", genkitClientHeader)
}
