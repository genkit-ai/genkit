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

// Command researcher serves the researcher agent of the basic-agents-remote
// sample on 127.0.0.1:8081. It is an ordinary Genkit app serving an agent over
// HTTP, which is all a remote agent needs; nothing here knows about the
// orchestrator.
//
// The sample starts it. To run it on its own, from the sample's directory:
//
//	go run ./researcher
package main

import (
	"context"
	"io"
	"log"
	"os"

	"github.com/genkit-ai/genkit-go/plugins/googlegenai"
	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/ai"
	aix "github.com/genkit-ai/genkit-go/v2/ai/exp"
	"github.com/genkit-ai/genkit-go/v2/ai/exp/localstore"
	genkitx "github.com/genkit-ai/genkit-go/v2/exp"
	"github.com/genkit-ai/genkit-go/v2/genkithttp"
	genkithttpx "github.com/genkit-ai/genkit-go/v2/genkithttp/exp"
)

func main() {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	// The sample holds this process's stdin open, so end of input means the
	// sample is gone. Run from a terminal, stdin stays open.
	go func() {
		io.Copy(io.Discard, os.Stdin)
		cancel()
	}()

	g, err := genkit.Init(ctx, genkit.WithPlugins(&googlegenai.GoogleAI{}), genkit.WithExperimental())
	if err != nil {
		log.Fatal(err)
	}

	// The session store is what lets a caller run this agent in the
	// background: a background task is a pending snapshot in this store, which
	// the caller follows through the getSnapshot, waitForSnapshot, and abort
	// routes. A deployed service would use a store all its replicas share.
	researcher := genkitx.DefineAgent(g, "researcher",
		aix.InlinePrompt{
			ai.WithModelName("googleai/gemini-flash-latest"),
			ai.WithSystem("You are a research assistant. You get one question at a time. " +
				"Answer it from what you know in at most five sentences, and say when you are unsure."),
		},
		aix.WithSessionStore(localstore.NewInMemorySessionStore[any]()),
	)

	mux := genkithttp.NewMux(genkithttp.WithBasePath("/agents"))
	genkithttpx.HandleAgent(mux, researcher)
	if err := genkithttp.ListenAndServe(ctx, "127.0.0.1:8081", mux); err != nil {
		log.Fatal(err)
	}
}
