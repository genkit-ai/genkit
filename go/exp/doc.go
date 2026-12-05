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
Package genkitx holds experimental Genkit concepts that are still taking shape.
Each constructor takes a *[genkit.Genkit] and registers on its registry, just
like the stable genkit constructors; the experimental surface lives here so it
can churn without touching genkit's stable namespace. It currently provides:

  - Agent constructors: [DefineAgent] (inline prompt), [DefinePromptAgent] (a
    prompt sourced from the registry), and [DefineCustomAgent] (full control
    over the per-turn loop), plus [ListAgents] for introspection. An agent is a
    stateful, multi-turn conversational action built on bidirectional streaming;
    serve one over HTTP with the routes that
    [github.com/genkit-ai/genkit-go/v2/genkithttp/exp.AgentRoutes] returns.
    [DefineRemoteAgent] registers an agent that another Genkit app serves this
    way, so it resolves by name like one defined here.
  - Agent types and options: [Agent], [AgentOption], [SessionRunner],
    [SessionStore], and [AgentHandle], which [LookupAgent] and [NewRemoteAgent]
    return for callers that know an agent only by name. Session store
    implementations live in
    [github.com/genkit-ai/genkit-go/v2/exp/localstore].
  - [Observer], which watches every model call under a context, nested
    generates and subagents included.

Every constructor here requires opting in: initialize Genkit with
[genkit.WithExperimental], or the constructors panic with a message explaining
how to enable them. The opt-in is the acknowledgement that these features are in
preview and/or under active development, with APIs that may have breaking or
backward-incompatible changes in any minor version release.
*/
package genkitx
