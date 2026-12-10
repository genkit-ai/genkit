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

package mcp

import (
	"context"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/logger"
)

// ElicitationHandler answers an MCP server's request for input from the
// user, while the request that needs it waits.
type ElicitationHandler func(ctx context.Context, req *ElicitParams) (*ElicitResult, error)

// WithElicitation lets the server ask the user for input, answered by handler
// while the call that asks waits. handler typically prompts a user who is at
// hand, as in a command line tool. To ask a user who answers later, use
// [WithElicitationInterrupts].
func WithElicitation(handler ElicitationHandler) ClientOption {
	return clientOptionFunc(func(o *clientOptions) { o.elicit = handler })
}

// WithElicitationInterrupts lets the server ask the user for input by
// interrupting the generation: a tool call whose server asks for input stops
// with an interrupt, as a Genkit tool that calls [tool.Interrupt] does.
// Claim it with [ElicitationFrom], show the request to the user, and resume
// the generation with the restart that the user's answer builds:
//
//	for _, p := range resp.Interrupts() {
//		if el, ok := mcp.ElicitationFrom(p); ok {
//			answer := askUser(el.Requests)
//			restarts = append(restarts, el.Accept(answer))
//		}
//	}
//	resp, err = genkit.Generate(ctx, g, genkit.WithMessages(resp.History()...), genkit.WithTools(srv), genkit.WithResume(restarts...))
//
// Nothing waits meanwhile, so the answer can come from another process,
// hours later: the interrupt carries all the server needs to continue.
//
// This needs a server on MCP spec 2026-07-28 or later, which asks for input
// in the reply to the call, or a URL elicitation error when
// [WithURLElicitation] is set. An earlier server asks with a request of its
// own, which the handler of [WithElicitation] answers if there is one;
// otherwise the client declines it. Elicitations while fetching prompts or
// reading resources are handled the same way, since they cannot be interrupted.
func WithElicitationInterrupts() ClientOption {
	return clientOptionFunc(func(o *clientOptions) { o.elicitInterrupts = true })
}

// WithURLElicitation advertises URL-mode elicitation support to the server in
// addition to form mode, and turns a server's URL elicitation required error
// into an elicitation interrupt (with [WithElicitationInterrupts]) or calls
// the handler of [WithElicitation]. Use it only when your app can display the
// full URL and get user consent before opening it, as required by the MCP spec.
func WithURLElicitation() ClientOption {
	return clientOptionFunc(func(o *clientOptions) { o.urlElicitation = true })
}

// elicit answers an elicitation the server sent as a request of its own.
func (c *Client) elicit(ctx context.Context, p *ElicitParams) (*ElicitResult, error) {
	if c.opts.elicit != nil {
		return c.opts.elicit(ctx, p)
	}
	logger.Warn(ctx, "declining MCP elicitation that cannot interrupt the generation; the server predates MCP spec 2026-07-28, or the elicitation is not part of a tool call; set WithElicitation to answer it", "server", c.name)
	return &ElicitResult{Action: "decline"}, nil
}

// elicitationInterrupt is the data of the interrupt of an elicitation.
type elicitationInterrupt struct {
	MCPElicitation *elicitationData `json:"mcpElicitation"`
}

type elicitationData struct {
	Server       string                   `json:"server"`
	Tool         string                   `json:"tool"`
	Requests     map[string]*ElicitParams `json:"requests"`
	RequestState string                   `json:"requestState,omitempty"`
	URLRequired  bool                     `json:"urlRequired,omitempty"`
}

// elicitationResume is the resume data of a restart that answers an
// elicitation.
type elicitationResume struct {
	RequestState string                   `json:"requestState,omitempty"`
	URLRequired  bool                     `json:"urlRequired,omitempty"`
	Responses    map[string]*ElicitResult `json:"responses"`
}

// Elicitation is an MCP server's request for input from the user that
// interrupted a tool call (see [WithElicitationInterrupts]). Answer it with
// one of its methods, each of which returns the restart to resume the
// generation with through [genkit.WithResume].
type Elicitation struct {
	// Server is the name of the server that asks.
	Server string
	// Tool is the name of the tool, on the server, whose call asks.
	Tool string
	// Requests are the requests for input, by a key the server chose.
	// There is usually one; use [Elicitation.Request] to read it directly.
	Requests map[string]*ElicitParams

	part        *genkit.Part
	state       string
	urlRequired bool
}

// ElicitationFrom returns the elicitation that interrupted the tool call of
// part, a part of [genkit.ModelResponse.Interrupts], or false if the call was
// interrupted by something else.
func ElicitationFrom(part *genkit.Part) (*Elicitation, bool) {
	if part == nil || !part.ToolRequest.IsInterrupt() {
		return nil, false
	}
	data, ok := genkit.InterruptAs[elicitationInterrupt](part)
	if !ok || data.MCPElicitation == nil || len(data.MCPElicitation.Requests) == 0 {
		return nil, false
	}
	d := data.MCPElicitation
	return &Elicitation{
		Server:      d.Server,
		Tool:        d.Tool,
		Requests:    d.Requests,
		part:        part,
		state:       d.RequestState,
		urlRequired: d.URLRequired,
	}, true
}

// Request returns the sole input request when the server sent only one, or
// false when there are multiple requests to answer individually with
// [Elicitation.Respond].
func (e *Elicitation) Request() (key string, req *ElicitParams, ok bool) {
	if len(e.Requests) != 1 {
		return "", nil, false
	}
	for k, r := range e.Requests {
		return k, r, true
	}
	return "", nil, false
}

// Respond answers each request by its key and returns the restart.
func (e *Elicitation) Respond(results map[string]*ElicitResult) *genkit.Part {
	p, err := e.part.ToToolRestart(elicitationResume{
		RequestState: e.state,
		URLRequired:  e.urlRequired,
		Responses:    results,
	})
	if err != nil {
		// ElicitationFrom checked that the part is an interrupted tool
		// request, the only thing ToToolRestart rejects.
		panic(err)
	}
	return p
}

// Accept answers every request with content, the user's input, and returns
// the restart. When there is more than one request in [Elicitation.Requests],
// use [Elicitation.Respond] to supply a separate result per key.
func (e *Elicitation) Accept(content map[string]any) *genkit.Part {
	return e.answerAll(&ElicitResult{Action: "accept", Content: content})
}

// Decline answers every request with the user's refusal and returns the
// restart.
func (e *Elicitation) Decline() *genkit.Part {
	return e.answerAll(&ElicitResult{Action: "decline"})
}

// Cancel answers every request with the user's dismissal, without a choice,
// and returns the restart.
func (e *Elicitation) Cancel() *genkit.Part {
	return e.answerAll(&ElicitResult{Action: "cancel"})
}

func (e *Elicitation) answerAll(res *ElicitResult) *genkit.Part {
	results := make(map[string]*ElicitResult, len(e.Requests))
	for k := range e.Requests {
		results[k] = res
	}
	return e.Respond(results)
}
