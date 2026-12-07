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
	"encoding/json"
	"errors"
	"fmt"
	"hash/fnv"
	"maps"
	"reflect"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/genkit-ai/genkit-go/v2/ai"
	"github.com/genkit-ai/genkit-go/v2/ai/tool"
	sdk "github.com/modelcontextprotocol/go-sdk/mcp"
)

// maxInputRounds bounds the rounds of input a server may ask for in one call.
const maxInputRounds = 10

// Tools returns the server's tools as Genkit tools, for one generation: those
// the filters of [WithToolFilter] accept, named as [WithToolPrefix] says. The
// tool list is cached while the server notifies changes to it, and fetched
// again otherwise.
//
// The tools are not registered: pass them, or the client itself, to
// [ai.WithTools]. To refer to them by name, as in a .prompt file, use the
// [MCP] plugin instead.
func (c *Client) Tools(ctx context.Context) ([]ai.AnyTool, error) {
	defs, err := c.listTools(ctx)
	if err != nil {
		return nil, err
	}
	var tools []ai.AnyTool
	seen := map[string]string{}
	for _, t := range defs {
		if c.opts.filter != nil && !c.opts.filter(ctx, t) {
			continue
		}
		name := c.toolName(t.Name)
		if other, ok := seen[name]; ok {
			return nil, fmt.Errorf("mcp: server %q: tools %q and %q both have the Genkit name %q; filter one out or set a prefix", c.name, other, t.Name, name)
		}
		seen[name] = t.Name
		tools = append(tools, c.newTool(name, t))
	}
	return tools, nil
}

// Select returns a toolset of the server's tools named, by their names on the
// server, for a generation that needs only some of them. The filters of
// [WithToolFilter] still apply.
//
//	ai.WithTools(github.Select("get_issue", "list_issues"))
func (c *Client) Select(names ...string) ai.Toolset {
	allow := AllowTools(names...)
	return ai.NewToolset(c.name, func(ctx context.Context) ([]ai.AnyTool, error) {
		defs, err := c.listTools(ctx)
		if err != nil {
			return nil, err
		}
		var tools []ai.AnyTool
		for _, t := range defs {
			if allow(ctx, t) && (c.opts.filter == nil || c.opts.filter(ctx, t)) {
				tools = append(tools, c.newTool(c.toolName(t.Name), t))
			}
		}
		return tools, nil
	})
}

// listTools returns the server's tools, from the cache when there is one.
func (c *Client) listTools(ctx context.Context) ([]*sdk.Tool, error) {
	s, err := c.connectedSession(ctx)
	if err != nil {
		return nil, err
	}
	c.mu.Lock()
	cached, ok := c.tools, c.tools != nil && c.session == s
	c.mu.Unlock()
	if ok {
		return cached, nil
	}

	caps := serverCaps(s)
	if caps.Tools == nil {
		return nil, nil
	}
	defs := []*sdk.Tool{}
	for t, err := range s.Tools(ctx, nil) {
		if err != nil {
			c.dropSession(s, err)
			return nil, fmt.Errorf("mcp: list tools of server %q: %w", c.name, err)
		}
		defs = append(defs, t)
	}
	if caps.Tools.ListChanged {
		c.mu.Lock()
		if c.session == s {
			c.tools = defs
		}
		c.mu.Unlock()
	}
	return defs, nil
}

// toolName returns the Genkit name of the server's tool named name.
func (c *Client) toolName(name string) string {
	prefix := c.name + "_"
	if c.opts.prefix != nil {
		prefix = *c.opts.prefix
	}
	return safeToolName(prefix + name)
}

// safeToolName makes name a tool name every model provider accepts: letters,
// digits, "_", and "-", starting with a letter or "_", at most 64 characters.
func safeToolName(name string) string {
	b := []byte(name)
	for i, ch := range b {
		if !(ch >= 'a' && ch <= 'z' || ch >= 'A' && ch <= 'Z' || ch >= '0' && ch <= '9' || ch == '_' || ch == '-') {
			b[i] = '_'
		}
	}
	safe := string(b)
	if safe == "" || !(safe[0] >= 'a' && safe[0] <= 'z' || safe[0] >= 'A' && safe[0] <= 'Z' || safe[0] == '_') {
		safe = "_" + safe
	}
	if len(safe) > 64 {
		h := fnv.New32a()
		h.Write([]byte(name))
		safe = safe[:55] + "_" + fmt.Sprintf("%08x", h.Sum32())
	}
	return safe
}

// inputSchema returns the input schema of an MCP tool as Genkit takes it.
func inputSchema(t *sdk.Tool) map[string]any {
	var schema map[string]any
	switch s := t.InputSchema.(type) {
	case map[string]any:
		schema = maps.Clone(s)
	case nil:
	default:
		if b, err := json.Marshal(s); err == nil {
			_ = json.Unmarshal(b, &schema)
		}
	}
	if schema == nil {
		schema = map[string]any{}
	}
	// The dialect does not matter to models, and Genkit validates input
	// with a draft 7 validator, which rejects the newer dialects that MCP
	// servers declare.
	delete(schema, "$schema")
	if _, ok := schema["type"]; !ok {
		schema["type"] = "object"
	}
	return schema
}

// newTool returns the Genkit tool named name that calls the server's tool t.
func (c *Client) newTool(name string, t *sdk.Tool) ai.AnyTool {
	desc := t.Description
	if desc == "" {
		desc = t.Title
	}
	return ai.NewResumableTool(name, desc,
		func(ctx context.Context, in any, resume *elicitationResume) (any, error) {
			return c.callTool(ctx, t, in, resume)
		},
		ai.WithInputSchema(inputSchema(t)),
	)
}

// callTool calls the server's tool t with in, answering the input the server
// asks for on the way, and returns the output of the Genkit tool. resume
// answers an elicitation that interrupted an earlier attempt.
func (c *Client) callTool(ctx context.Context, t *sdk.Tool, in any, resume *elicitationResume) (any, error) {
	s, err := c.connectedSession(ctx)
	if err != nil {
		return nil, err
	}
	if in == nil {
		in = map[string]any{}
	}
	params := &sdk.CallToolParams{Name: t.Name, Arguments: in, Meta: c.meta(ctx)}
	if resume != nil {
		params.InputResponses = sdk.InputResponseMap{}
		for k, v := range resume.Responses {
			params.InputResponses[k] = v
		}
		params.RequestState = resume.RequestState
	}
	token, done := c.progress.route(ctx)
	defer done()
	params.SetProgressToken(token)

	var res *sdk.CallToolResult
	for round := 0; ; round++ {
		res, err = s.CallTool(ctx, params)
		if err != nil {
			c.dropSession(s, err)
			return nil, fmt.Errorf("mcp: call tool %q of server %q: %w", t.Name, c.name, err)
		}
		if !res.NeedsInput() {
			break
		}
		if round == maxInputRounds {
			return nil, fmt.Errorf("mcp: tool %q of server %q asked for input more than %d times", t.Name, c.name, maxInputRounds)
		}
		responses, elicitations, err := c.fulfillInput(ctx, res.InputRequests)
		if err != nil {
			return nil, fmt.Errorf("mcp: tool %q of server %q: %w", t.Name, c.name, err)
		}
		if len(elicitations) > 0 {
			return nil, tool.Interrupt(ctx, elicitationInterrupt{MCPElicitation: &elicitationData{
				Server:       c.name,
				Tool:         t.Name,
				Requests:     elicitations,
				RequestState: res.RequestState,
			}})
		}
		params = &sdk.CallToolParams{
			Name:           t.Name,
			Arguments:      in,
			Meta:           params.Meta,
			InputResponses: responses,
			RequestState:   res.RequestState,
		}
		params.SetProgressToken(token)
	}

	result := c.opts.result
	if result == nil {
		result = ContentResult
	}
	resp, err := result(ctx, res)
	if err != nil {
		return nil, err
	}
	if resp == nil {
		return nil, nil
	}
	tool.AttachParts(ctx, resp.Content...)
	tool.AttachMetadata(ctx, resp.Metadata)
	return resp.Output, nil
}

// fulfillInput answers the input requests of a server that the client
// handles itself (see [WithElicitationInterrupts]): it answers requests for
// roots and samples, and returns elicitations to interrupt the call with.
func (c *Client) fulfillInput(ctx context.Context, reqs sdk.InputRequestMap) (sdk.InputResponseMap, map[string]*ElicitParams, error) {
	responses := sdk.InputResponseMap{}
	var elicitations map[string]*ElicitParams
	for key, req := range reqs {
		switch req := req.(type) {
		case *sdk.ElicitParams:
			if elicitations == nil {
				elicitations = map[string]*ElicitParams{}
			}
			elicitations[key] = req
		case *sdk.ListRootsParams:
			responses[key] = &sdk.ListRootsResult{Roots: c.opts.roots}
		case *sdk.CreateMessageParams:
			if c.opts.sampling == nil {
				return nil, nil, errors.New("the server asked to sample a model, which the client does not allow (see WithSampling)")
			}
			res, err := c.opts.sampling(ctx, req)
			if err != nil {
				return nil, nil, err
			}
			responses[key] = res
		default:
			return nil, nil, fmt.Errorf("unsupported input request %T", req)
		}
	}
	return responses, elicitations, nil
}

// answerInput answers the input requests of a server that the client handles
// itself, outside a tool call, where an elicitation cannot interrupt anything:
// the handler of [WithElicitation] answers it, or the client declines it.
func (c *Client) answerInput(ctx context.Context, reqs sdk.InputRequestMap) (sdk.InputResponseMap, error) {
	responses, elicitations, err := c.fulfillInput(ctx, reqs)
	if err != nil {
		return nil, err
	}
	for key, p := range elicitations {
		res, err := c.elicit(ctx, p)
		if err != nil {
			return nil, err
		}
		responses[key] = res
	}
	return responses, nil
}

// ToolResultFunc turns the result of an MCP tool call into the response of
// the Genkit tool. ctx is that of the call. Return an error made with
// [tool.Fail] to report a failure to the model, or any other error to fail
// the generation.
type ToolResultFunc func(ctx context.Context, res *CallToolResult) (*ai.MultipartToolResponse, error)

// ContentResult is the [ToolResultFunc] that clients use by default. It
// gives the model the content of the result, the representation MCP servers
// write for models: the text of text blocks, embedded text resources, and
// resource links becomes the output, and images, audio, and other embedded
// resources become content parts. A result with no text gives its structured
// content as the output instead. The structured content and _meta of the
// result are kept in the response's metadata, under "mcp".
//
// A result that is an error is reported to the model with [tool.Fail], so it
// can correct the call.
func ContentResult(ctx context.Context, res *CallToolResult) (*ai.MultipartToolResponse, error) {
	resp, text, err := contentResponse(res)
	if err != nil {
		return nil, err
	}
	if res.IsError {
		return nil, toolError(ctx, text)
	}
	switch {
	case text != "":
		resp.Output = text
	case res.StructuredContent != nil:
		resp.Output = res.StructuredContent
	}
	return resp, nil
}

// StructuredResult is a [ToolResultFunc] that gives the model the structured
// content of the result as the output, for servers whose tools declare an
// output schema. Text blocks that only repeat the structured content as JSON
// are dropped; other content is kept as with [ContentResult]. A result with
// no structured content is handled as by [ContentResult].
func StructuredResult(ctx context.Context, res *CallToolResult) (*ai.MultipartToolResponse, error) {
	if res.StructuredContent == nil || res.IsError {
		return ContentResult(ctx, res)
	}
	trimmed := *res
	trimmed.Content = nil
	for _, c := range res.Content {
		if tc, ok := c.(*sdk.TextContent); ok && sameJSON(tc.Text, res.StructuredContent) {
			continue
		}
		trimmed.Content = append(trimmed.Content, c)
	}
	resp, text, err := contentResponse(&trimmed)
	if err != nil {
		return nil, err
	}
	resp.Output = res.StructuredContent
	if text != "" {
		resp.Content = append([]*ai.Part{ai.NewTextPart(text)}, resp.Content...)
	}
	return resp, nil
}

// RawResult is a [ToolResultFunc] that gives the model the whole result,
// errors included, as the output.
func RawResult(ctx context.Context, res *CallToolResult) (*ai.MultipartToolResponse, error) {
	return &ai.MultipartToolResponse{Output: res}, nil
}

// contentResponse converts the content of res: it returns the joined text of
// its textual blocks and a response with its other blocks as parts and its
// details as metadata.
func contentResponse(res *CallToolResult) (*ai.MultipartToolResponse, string, error) {
	resp := &ai.MultipartToolResponse{}
	var texts []string
	for _, c := range res.Content {
		p, err := partFromContent(c)
		if err != nil {
			return nil, "", fmt.Errorf("mcp: tool result: %w", err)
		}
		if p.IsText() {
			texts = append(texts, p.Text)
			continue
		}
		resp.Content = append(resp.Content, p)
	}
	details := map[string]any{}
	if res.StructuredContent != nil {
		details["structuredContent"] = res.StructuredContent
	}
	if len(res.Meta) > 0 {
		details["_meta"] = res.Meta
	}
	if res.IsError {
		details["isError"] = true
	}
	if len(details) > 0 {
		resp.Metadata = map[string]any{metadataKey: details}
	}
	return resp, strings.Join(texts, "\n"), nil
}

// toolError reports a tool's error result to the model.
func toolError(ctx context.Context, text string) error {
	if text == "" {
		text = "the tool reported an error without a message"
	}
	return tool.Fail(ctx, errors.New(text))
}

// sameJSON reports whether text is v encoded as JSON, ignoring formatting
// and key order.
func sameJSON(text string, v any) bool {
	var got any
	if err := json.Unmarshal([]byte(text), &got); err != nil {
		return false
	}
	b, err := json.Marshal(v)
	if err != nil {
		return false
	}
	var want any
	if err := json.Unmarshal(b, &want); err != nil {
		return false
	}
	return reflect.DeepEqual(got, want)
}

// progressRoutes routes the progress notifications of tool calls to the
// streams of the generations that made them.
type progressRoutes struct {
	next   atomic.Uint64
	routes sync.Map // token string -> context.Context
}

// route returns the progress token for a call made with ctx and a function
// that stops routing it.
func (r *progressRoutes) route(ctx context.Context) (string, func()) {
	token := "genkit-" + strconv.FormatUint(r.next.Add(1), 10)
	r.routes.Store(token, ctx)
	return token, func() { r.routes.Delete(token) }
}

// notify streams the progress p reports as a chunk of the tool's response,
// when the generation that made the call streams.
func (r *progressRoutes) notify(p *sdk.ProgressNotificationParams) {
	token, _ := p.ProgressToken.(string)
	v, ok := r.routes.Load(token)
	if !ok {
		return
	}
	ctx := v.(context.Context)
	text := p.Message
	if text == "" {
		if p.Total > 0 {
			text = fmt.Sprintf("%g/%g", p.Progress, p.Total)
		} else {
			text = fmt.Sprintf("%g", p.Progress)
		}
	}
	part := withMCPMetadata(ai.NewTextPart(text), map[string]any{
		"progress": map[string]any{"progress": p.Progress, "total": p.Total, "message": p.Message},
	})
	tool.SendChunk(ctx, &ai.ModelResponseChunk{Role: ai.RoleTool, Content: []*ai.Part{part}})
}
