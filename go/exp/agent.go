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
	"sort"

	genkit "github.com/genkit-ai/genkit-go/v2"
	aix "github.com/genkit-ai/genkit-go/v2/ai/exp"
	"github.com/genkit-ai/genkit-go/v2/core/api"
	"github.com/genkit-ai/genkit-go/v2/internal/genkitbridge"
)

// DefineAgent defines an agent backed by an inline prompt and registers it as
// an action on the registry. Returns an [aix.Agent].
//
// An Agent is a stateful, multi-turn conversational action. It builds on
// bidirectional streaming to enable ongoing conversations where each turn's
// input and output are streamed between client and server. The framework
// handles session state, conversation history, and optional snapshot
// persistence automatically.
//
// The prompt is defined inline via [aix.InlinePrompt] and registered under the
// agent's name; it accepts every option [genkit.DefinePrompt] does. To back the
// agent with a prompt already in the registry (e.g. one from a .prompt file),
// use [DefinePromptAgent] instead.
//
// Each turn hands the session's conversation to the prompt, so a prompt that
// declares messages of its own places it (see [aix.InlinePrompt]); one that
// declares none has it placed between the system message and the user prompt.
//
// The State type parameter is inferred from the typed agent options
// (e.g. [aix.WithSessionStore], [aix.WithStateTransform]); pass an explicit
// [State] only when no typed option is provided.
//
// The returned agent is an [api.BidiAction]; mount the routes that
// [github.com/genkit-ai/genkit-go/v2/genkithttp/exp.AgentRoutes] returns to
// serve it (and its snapshot companion actions) over HTTP, one turn per
// request.
//
// For full control over the per-turn loop, use [DefineCustomAgent].
//
// # Options
//
//   - [aix.WithSessionStore]: Enable snapshot persistence
//   - [aix.WithStateTransform]: Rewrite session state on its way out to the client
//   - [aix.WithStreamTransform]: Rewrite stream chunks on their way out to the client
//
// Example:
//
//	chatAgent := genkitx.DefineAgent(g, "chat",
//		aix.InlinePrompt{
//			ai.WithModelName("googleai/gemini-flash-latest"),
//			ai.WithSystem("You are a helpful assistant."),
//		},
//		aix.WithSessionStore(localstore.NewInMemorySessionStore[any]()),
//	)
func DefineAgent[State any](
	g *genkit.Genkit,
	name string,
	prompt aix.InlinePrompt,
	opts ...aix.AgentOption[State],
) *aix.Agent[State] {
	requireExperimental(g, "DefineAgent")
	return aix.DefineAgent(genkitbridge.RegistryOf(g), name, prompt, opts...)
}

// DefinePromptAgent defines a prompt-backed agent sourced from the registry by
// name and registers it as an action. Returns an [aix.Agent].
//
// By default the agent uses the prompt registered under its own name (e.g. one
// defined via [genkit.DefinePrompt] or loaded from a .prompt file), so no source
// option is required. Pass [aix.WithNamedPrompt] to reference a differently
// named prompt and supply its render input from code, so a single prompt can
// back many agents.
//
// It is the registry-backed counterpart of [DefineAgent]: where [DefineAgent]
// defines the prompt inline, DefinePromptAgent points at a prompt already in
// the registry. The prompt source is a typed option ([aix.WithNamedPrompt])
// rather than a positional argument, so it composes with the other agent
// options in one variadic. For full control over the per-turn loop, use
// [DefineCustomAgent].
//
// Each turn hands the session's conversation to the prompt, so a prompt that
// declares messages of its own places it with {{history}} or
// [ai.HistoryFromContext] (see [aix.InlinePrompt] for the rule); one that
// declares none has it placed between the system message and the user prompt.
// A .prompt file's body is a multi-turn template, so {{history}} works in it
// directly.
//
// The State type parameter is inferred from the typed agent options; pass an
// explicit [State] only when no typed option provides it.
//
// # Options
//
//   - [aix.WithNamedPrompt]: Source from a differently named prompt with a code-supplied input
//   - [aix.WithSessionStore]: Enable snapshot persistence
//   - [aix.WithStateTransform]: Rewrite session state on its way out to the client
//   - [aix.WithStreamTransform]: Rewrite stream chunks on their way out to the client
//
// Example (same-named prompt loaded from ./prompts/chef.prompt):
//
//	chef := genkitx.DefinePromptAgent(g, "chef",
//		aix.WithSessionStore(localstore.NewInMemorySessionStore[any]()),
//	)
//
// Example (a shared prompt, parameterized per agent):
//
//	pirate := genkitx.DefinePromptAgent(g, "pirate",
//		aix.WithNamedPrompt[any]("chat", ChatInput{Personality: "a sarcastic pirate"}),
//	)
func DefinePromptAgent[State any](
	g *genkit.Genkit,
	name string,
	opts ...aix.PromptAgentOption[State],
) *aix.Agent[State] {
	requireExperimental(g, "DefinePromptAgent")
	return aix.DefinePromptAgent(genkitbridge.RegistryOf(g), name, opts...)
}

// DefineCustomAgent defines an agent with full control over the conversation
// loop, registers it as an action of type agent, and returns an
// [aix.Agent].
//
// The provided function fn receives a [aix.Responder] for streaming output
// to the client and an [aix.SessionRunner] for accessing conversation state.
// Call [aix.SessionRunner.Run] to enter the turn loop, which blocks until the
// client sends the next message.
//
// Like [DefineAgent], the returned agent is an [api.BidiAction] servable
// via [github.com/genkit-ai/genkit-go/v2/genkithttp/exp.AgentRoutes] (or
// [github.com/genkit-ai/genkit-go/v2/genkithttp.NewHandler]), with companion
// actions on [aix.Agent.GetSnapshotAction], [aix.Agent.WaitForSnapshotAction],
// and [aix.Agent.AbortAction].
//
// For agents backed by a prompt, use [DefineAgent] (inline prompt) or
// [DefinePromptAgent] (a prompt already in the registry) instead.
//
// # Options
//
//   - [aix.WithSessionStore]: Enable snapshot persistence
//   - [aix.WithStateTransform]: Rewrite session state on its way out to the client
//   - [aix.WithStreamTransform]: Rewrite stream chunks on their way out to the client
//
// The State type parameter is the shape of the conversation's custom state
// ([aix.SessionState.Custom]); mutating it via [aix.Session.UpdateCustom]
// streams an [aix.AgentStreamChunk.CustomPatch] delta to the client.
//
// Example:
//
//	chatAgent := genkitx.DefineCustomAgent(g, "chat",
//		func(ctx context.Context, resp aix.Responder, sess *aix.SessionRunner[any]) (*aix.AgentResult, error) {
//			var lastMessage *ai.Message
//			err := sess.Run(ctx, func(ctx context.Context, input *aix.AgentInput) (*aix.TurnResult, error) {
//				var reason aix.AgentFinishReason
//				for result, err := range genkit.GenerateStream(ctx, g,
//					ai.WithModelName("googleai/gemini-3-flash-preview"),
//					ai.WithMessages(sess.Messages()...),
//				) {
//					if err != nil {
//						return nil, err
//					}
//					if result.Done {
//						lastMessage = result.Response.Message
//						reason = aix.AgentFinishReason(result.Response.FinishReason)
//						sess.AddMessages(lastMessage)
//					} else {
//						resp.SendModelChunk(result.Chunk)
//					}
//				}
//				// Report how the turn ended; the framework forwards it on
//				// the TurnEnd chunk and persists it on the snapshot.
//				return &aix.TurnResult{FinishReason: reason}, nil
//			})
//			if err != nil {
//				return nil, err
//			}
//			return &aix.AgentResult{Message: lastMessage}, nil
//		},
//	)
func DefineCustomAgent[State any](
	g *genkit.Genkit,
	name string,
	fn aix.AgentFunc[State],
	opts ...aix.AgentOption[State],
) *aix.Agent[State] {
	requireExperimental(g, "DefineCustomAgent")
	return aix.DefineCustomAgent(genkitbridge.RegistryOf(g), name, fn, opts...)
}

// DefineRemoteAgent registers an agent that a Genkit app in Go, JS, or Dart
// serves over HTTP and returns its [aix.AgentHandle]. It is
// [aix.NewRemoteAgent] followed by [aix.AgentHandle.Register]: url is the
// agent's turn route (e.g. "https://billing.internal/agents/billing"), and opts
// configure the HTTP client, headers, and route URLs and declare what the agent
// supports.
//
// Once registered, the agent resolves by name like one defined in this
// process: the agents middleware delegates to it with an [aix.AgentRef], and
// the Dev UI can call it.
//
// Declare the agent's capabilities with [aix.WithAgentMetadata] and its
// description with [aix.WithDescription]. Without metadata, callers treat its
// capabilities as unknown: the agents middleware forwards it no history and
// learns from the agent's refusal whether it can run in the background.
//
// Example:
//
//	billing := genkitx.DefineRemoteAgent(g, "billing", "https://billing.internal/agents/billing",
//		aix.WithHTTPClient(idTokenClient),
//		aix.WithDescription[any]("Answers billing questions."),
//		aix.WithAgentMetadata(&aix.AgentMetadata{
//			StateManagement: aix.AgentStateManagementServer,
//			Abortable:       true,
//		}),
//	)
func DefineRemoteAgent(g *genkit.Genkit, name, url string, opts ...aix.RemoteAgentOption) *aix.AgentHandle {
	requireExperimental(g, "DefineRemoteAgent")
	h := aix.NewRemoteAgent(name, url, opts...)
	h.Register(genkitbridge.RegistryOf(g))
	return h
}

// LookupAgent resolves an agent registered on g by name and returns its
// [aix.AgentHandle]: the untyped caller-side view for code that does not hold
// the typed [aix.Agent] value (orchestrators, middleware, tools). The handle
// runs the agent ([aix.AgentHandle.Run], [aix.AgentHandle.RunText]), launches
// and tracks background work ([aix.AgentHandle.RunDetached],
// [aix.AgentHandle.Task]), and reads or aborts snapshots, with custom
// state as raw JSON.
//
// It returns nil when name resolves to no agent, matching every other Lookup
// in the framework. Like [ListAgents] it does not require
// [genkit.WithExperimental]: it only reads the registry, and an agent can only
// have been registered through the gated constructors.
func LookupAgent(g *genkit.Genkit, name string) *aix.AgentHandle {
	return aix.LookupAgent(genkitbridge.RegistryOf(g), name)
}

// ListAgents returns the actions of all agents registered with g, sorted by
// name, for introspection. The list includes proxies for agents in other
// services (see [aix.AgentHandle.Register]), which call those services with
// this app's credentials. To serve agents over HTTP, pass each agent you
// define to [github.com/genkit-ai/genkit-go/v2/genkithttp/exp.AgentRoutes]
// rather than serving this list.
func ListAgents(g *genkit.Genkit) []api.Action {
	reg := genkitbridge.RegistryOf(g)
	agents := []api.Action{}
	for _, act := range reg.ListActions() {
		if act.Desc().Type == api.ActionTypeAgent {
			agents = append(agents, act)
		}
	}
	sort.Slice(agents, func(i, j int) bool {
		return agents[i].Name() < agents[j].Name()
	})
	return agents
}
