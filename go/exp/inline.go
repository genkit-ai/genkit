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

import genkit "github.com/genkit-ai/genkit-go/v2"

// InlinePrompt is an inline prompt definition for an agent: the list of
// [genkit.PromptOption] values that configure the agent's prompt. Pass one to
// [DefineAgent], which registers the prompt under the agent's name:
//
//	agent := genkitx.DefineAgent(g, "pirate",
//		genkitx.InlinePrompt{
//			genkit.WithModelName("googleai/gemini-flash-latest"),
//			genkit.WithSystem("You are a sarcastic pirate."),
//		},
//		genkitx.WithSessionStore(store),
//	)
//
// Any option [genkit.DefinePrompt] accepts is valid here; see its documentation
// for the full list. To give the template a default render input, include
// [genkit.WithInputType] among the options. For an agent backed by a prompt already
// in the registry (e.g. one defined via [genkit.DefinePrompt] or loaded from a
// .prompt file), use [DefinePromptAgent] instead, which takes no InlinePrompt.
//
// The options are registered as a prompt whose definition is visible as JSON
// (to the Dev UI and other runtimes). [genkit.WithUse] accepts any middleware,
// including an [genkit.MiddlewareFunc] closure, which runs on this process's
// turns but cannot be replayed from that JSON; see [genkit.MiddlewareFunc].
//
// The session's conversation is handed to the prompt on every turn, under the
// usual placement rules: a prompt that sets [genkit.WithMessages],
// [genkit.WithMessagesTemplate], or [genkit.WithMessagesFn] must place it with
// {{history}} or [genkit.HistoryFromContext], which is what lets an agent trim or
// summarize its own history. One that sets none of them, the common case, has
// it placed between the system message and the user prompt.
type InlinePrompt []genkit.PromptOption
