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
	named, err := c.namedTools(ctx, nil)
	if err != nil {
		return nil, err
	}
	tools := make([]ai.AnyTool, len(named))
	for i, t := range named {
		tools[i] = c.newTool(t.name, t.tool)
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
		named, err := c.namedTools(ctx, allow)
		if err != nil {
			return nil, err
		}
		tools := make([]ai.AnyTool, len(named))
		for i, t := range named {
			tools[i] = c.newTool(t.name, t.tool)
		}
		return tools, nil
	})
}

// namedTool is a tool of the server and its Genkit name.
type namedTool struct {
	name string
	tool *sdk.Tool
}

// namedTools returns the server's tools that keep, when set, and the filters
// of [WithToolFilter] accept, with their Genkit names. It fails if two of
// them have the same Genkit name.
func (c *Client) namedTools(ctx context.Context, keep ToolFilter) ([]namedTool, error) {
	defs, err := c.listTools(ctx)
	if err != nil {
		return nil, err
	}
	var out []namedTool
	seen := map[string]string{}
	for _, t := range defs {
		if keep != nil && !keep(ctx, t) || c.opts.filter != nil && !c.opts.filter(ctx, t) {
			continue
		}
		name := c.toolName(t.Name)
		if other, ok := seen[name]; ok {
			return nil, fmt.Errorf("mcp: server %q: tools %q and %q both have the Genkit name %q; filter one out or set a prefix", c.name, other, t.Name, name)
		}
		seen[name] = t.Name
		out = append(out, namedTool{name: name, tool: t})
	}
	return out, nil
}

// listTools returns the server's tools, from the cache when there is one.
func (c *Client) listTools(ctx context.Context) ([]*sdk.Tool, error) {
	s, err := c.connectedSession(ctx)
	if err != nil {
		return nil, err
	}
	c.mu.Lock()
	cached, ok := c.tools, c.tools != nil && c.session == s
	changes := c.toolsChanges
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
		if c.session == s && c.toolsChanges == changes {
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
	opts := []ai.ToolOption{
		ai.WithInputSchema(inputSchema(t)),
		ai.WithMetadata(map[string]any{metadataKey: toolMetadata(c.name, t)}),
	}
	if c.opts.trustHints && t.Annotations != nil {
		opts = append(opts, ai.WithHints(hintsFromAnnotations(t.Annotations)))
	}
	return ai.NewResumableTool(name, desc,
		func(ctx context.Context, in any, resume *elicitationResume) (any, error) {
			return c.callTool(ctx, t, in, resume)
		},
		opts...,
	)
}

// hintsFromAnnotations returns the Genkit hints of MCP tool annotations.
func hintsFromAnnotations(a *sdk.ToolAnnotations) ai.ToolHints {
	return ai.ToolHints{
		ReadOnly:    a.ReadOnlyHint,
		Idempotent:  a.IdempotentHint,
		Destructive: a.DestructiveHint,
		OpenWorld:   a.OpenWorldHint,
	}
}

// annotationsFromHints returns the MCP tool annotations of Genkit hints, nil
// for none.
func annotationsFromHints(h ai.ToolHints) *sdk.ToolAnnotations {
	if h == (ai.ToolHints{}) {
		return nil
	}
	return &sdk.ToolAnnotations{
		ReadOnlyHint:    h.ReadOnly,
		IdempotentHint:  h.Idempotent,
		DestructiveHint: h.Destructive,
		OpenWorldHint:   h.OpenWorld,
	}
}

// toolMetadata returns what the Genkit tool's metadata records about the
// server's tool t, under "mcp": the server, the tool's name there, and its
// annotations, such as readOnlyHint, with their MCP names. Middleware can
// read them from the tool's definition. Annotations are hints that the
// server gives: trust them only as much as the server.
func toolMetadata(server string, t *sdk.Tool) map[string]any {
	md := map[string]any{"server": server, "name": t.Name}
	if t.Annotations != nil {
		var annotations map[string]any
		if b, err := json.Marshal(t.Annotations); err == nil && json.Unmarshal(b, &annotations) == nil && len(annotations) > 0 {
			md["annotations"] = annotations
		}
	}
	return md
}

// callTool calls the server's tool t with in and returns the output of the
// Genkit tool. An elicitation in the reply interrupts the call; resume
// answers one that interrupted an earlier attempt.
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

	res, err := s.CallTool(ctx, params)
	if err != nil {
		c.dropSession(s, err)
		return nil, fmt.Errorf("mcp: call tool %q of server %q: %w", t.Name, c.name, err)
	}
	// The server asks for input in the reply only when the client handles
	// it itself (see [WithElicitationInterrupts]); otherwise the SDK answers
	// it through [WithElicitation].
	if res.NeedsInput() {
		reqs, err := elicitations(res.InputRequests)
		if err != nil {
			return nil, fmt.Errorf("mcp: tool %q of server %q: %w", t.Name, c.name, err)
		}
		return nil, tool.Interrupt(ctx, elicitationInterrupt{MCPElicitation: &elicitationData{
			Server:       c.name,
			Tool:         t.Name,
			Requests:     reqs,
			RequestState: res.RequestState,
		}})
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

// elicitations returns the input requests of a server, by key. They can
// only be elicitations: the client does not advertise roots or sampling.
func elicitations(reqs sdk.InputRequestMap) (map[string]*ElicitParams, error) {
	out := make(map[string]*ElicitParams, len(reqs))
	for key, req := range reqs {
		p, ok := req.(*sdk.ElicitParams)
		if !ok {
			return nil, fmt.Errorf("unsupported input request %T", req)
		}
		out[key] = p
	}
	return out, nil
}

// answerInput answers the input requests of a server that the client handles
// itself, outside a tool call, where an elicitation cannot interrupt anything:
// the handler of [WithElicitation] answers it, or the client declines it.
func (c *Client) answerInput(ctx context.Context, reqs sdk.InputRequestMap) (sdk.InputResponseMap, error) {
	elicits, err := elicitations(reqs)
	if err != nil {
		return nil, err
	}
	responses := make(sdk.InputResponseMap, len(elicits))
	for key, p := range elicits {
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
// gives the model the content of the result, the representation that MCP
// servers write for models, as the content parts of the tool response: one
// part for each block. The response has no output. A result with no content
// gives its structured content as JSON text, which the server should have
// sent itself. The structured content, _meta, and error flag of the result
// are kept in the response's metadata, under "mcp". The same mapping is the
// default of the JS runtime.
//
// Each model plugin delivers content parts in its own way; for a model that
// does not, use the FoldToolResponseContent middleware.
//
// A result that is an error is reported to the model with [tool.Fail], with
// the text of its content, so the model can correct the call.
func ContentResult(ctx context.Context, res *CallToolResult) (*ai.MultipartToolResponse, error) {
	resp, err := contentResponse(res, res.Content)
	if err != nil {
		return nil, err
	}
	if res.IsError {
		return nil, toolError(ctx, resp.Content)
	}
	if len(resp.Content) == 0 && res.StructuredContent != nil {
		if b, err := json.Marshal(res.StructuredContent); err == nil {
			resp.Content = []*ai.Part{ai.NewTextPart(string(b))}
		}
	}
	return resp, nil
}

// StructuredResult is a [ToolResultFunc] that gives the model the structured
// content of the result as the output, for servers whose tools declare an
// output schema. The content is kept as with [ContentResult], except text
// blocks that only repeat the structured content as JSON. A result with no
// structured content is handled as by [ContentResult].
func StructuredResult(ctx context.Context, res *CallToolResult) (*ai.MultipartToolResponse, error) {
	if res.StructuredContent == nil || res.IsError {
		return ContentResult(ctx, res)
	}
	var blocks []sdk.Content
	for _, c := range res.Content {
		if tc, ok := c.(*sdk.TextContent); ok && sameJSON(tc.Text, res.StructuredContent) {
			continue
		}
		blocks = append(blocks, c)
	}
	resp, err := contentResponse(res, blocks)
	if err != nil {
		return nil, err
	}
	resp.Output = res.StructuredContent
	return resp, nil
}

// RawResult is a [ToolResultFunc] that gives the model the whole result,
// errors included, as the output.
func RawResult(ctx context.Context, res *CallToolResult) (*ai.MultipartToolResponse, error) {
	return &ai.MultipartToolResponse{Output: res}, nil
}

// contentResponse returns a response with blocks, content of res, as parts
// and the details of res as metadata.
func contentResponse(res *CallToolResult, blocks []sdk.Content) (*ai.MultipartToolResponse, error) {
	resp := &ai.MultipartToolResponse{}
	for _, c := range blocks {
		p, err := toolPartFromContent(c)
		if err != nil {
			return nil, fmt.Errorf("mcp: tool result: %w", err)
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
	return resp, nil
}

// toolError reports a tool's error result, with content parts, to the
// model.
func toolError(ctx context.Context, parts []*ai.Part) error {
	var texts []string
	for _, p := range parts {
		if p.IsText() {
			texts = append(texts, p.Text)
		}
	}
	text := strings.Join(texts, "\n")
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
	routes sync.Map // token string -> *progressRoute
}

// progressRoute is the call that progress with one token goes to.
type progressRoute struct {
	mu   sync.Mutex
	ctx  context.Context
	done bool // the call has returned; drop its progress
}

// route returns the progress token for a call made with ctx and a function
// that stops routing it. The SDK reports progress on its own goroutine, so
// progress the server sends just before its result can arrive after the
// call returns: the function waits for a chunk being sent and drops the
// progress that comes later, since the tool's response may already be sent.
func (r *progressRoutes) route(ctx context.Context) (string, func()) {
	token := "genkit-" + strconv.FormatUint(r.next.Add(1), 10)
	rt := &progressRoute{ctx: ctx}
	r.routes.Store(token, rt)
	return token, func() {
		r.routes.Delete(token)
		rt.mu.Lock()
		rt.done = true
		rt.mu.Unlock()
	}
}

// notify streams the progress p reports as a chunk of the tool's response,
// when the generation that made the call streams.
func (r *progressRoutes) notify(p *sdk.ProgressNotificationParams) {
	token, _ := p.ProgressToken.(string)
	v, ok := r.routes.Load(token)
	if !ok {
		return
	}
	rt := v.(*progressRoute)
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
	rt.mu.Lock()
	defer rt.mu.Unlock()
	if !rt.done {
		tool.SendChunk(rt.ctx, &ai.ModelResponseChunk{Role: ai.RoleTool, Content: []*ai.Part{part}})
	}
}
