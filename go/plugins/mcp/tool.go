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
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/tool"
	sdk "github.com/modelcontextprotocol/go-sdk/mcp"
)

// maxInputRounds bounds the rounds of input a server may ask for in one call.
const maxInputRounds = 10

// Tools returns the server's tools as Genkit tools, for one generation: those
// the filters of [WithToolFilter] accept, named as [WithToolPrefix] says. The
// tool list is cached while the server notifies changes to it, while its
// Cacheable TTL or [WithToolCache] has not expired, and fetched again
// otherwise.
//
// For a standalone client, the tools are not registered: pass them, or the
// client itself, to [genkit.WithTools]. For a client managed by the [MCP] plugin,
// the tools share the plugin's "mcp/" registry names.
func (c *Client) Tools(ctx context.Context) ([]genkit.AnyTool, error) {
	if c.plugin != nil {
		return c.plugin.clientTools(ctx, c, nil)
	}
	named, err := c.namedTools(ctx, nil)
	if err != nil {
		return nil, err
	}
	tools := make([]genkit.AnyTool, len(named))
	for i, t := range named {
		tools[i] = c.newTool(t.name, t.tool)
	}
	return tools, nil
}

// Tool returns a single tool of the server as a Genkit tool, looked up by its
// name on the server, for direct invocation in Go code or passing to
// [genkit.WithTools]. It fails if the tool does not exist on the server or is
// excluded by [WithToolFilter].
func (c *Client) Tool(ctx context.Context, name string) (genkit.AnyTool, error) {
	tools, err := c.selectTools(ctx, []string{name})
	if err != nil {
		return nil, err
	}
	return tools[0], nil
}

// Select returns a toolset of the server's tools named, by their names on the
// server, for a generation that needs only some of them. The filters of
// [WithToolFilter] still apply. Resolving the toolset fails if any named tool
// does not exist on the server or is filtered out.
//
//	genkit.WithTools(github.Select("get_issue", "list_issues"))
func (c *Client) Select(names ...string) genkit.Toolset {
	wanted := slices.Clone(names)
	return genkit.NewToolset(c.name, func(ctx context.Context) ([]genkit.AnyTool, error) {
		return c.selectTools(ctx, wanted)
	})
}

func (c *Client) selectTools(ctx context.Context, names []string) ([]genkit.AnyTool, error) {
	allow := AllowTools(names...)
	var (
		tools []genkit.AnyTool
		found map[string]bool
		err   error
	)
	if c.plugin != nil {
		tools, found, err = c.plugin.selectClientTools(ctx, c, allow)
	} else {
		var named []namedTool
		named, err = c.namedTools(ctx, allow)
		if err == nil {
			tools = make([]genkit.AnyTool, len(named))
			found = make(map[string]bool, len(named))
			for i, t := range named {
				tools[i] = c.newTool(t.name, t.tool)
				found[t.tool.Name] = true
			}
		}
	}
	if err != nil {
		return nil, err
	}
	var missing []string
	seenMissing := map[string]bool{}
	for _, n := range names {
		if !found[n] && !seenMissing[n] {
			seenMissing[n] = true
			missing = append(missing, strconv.Quote(n))
		}
	}
	if len(missing) > 0 {
		return nil, fmt.Errorf("mcp: server %q: tool not found: %s", c.name, strings.Join(missing, ", "))
	}
	return tools, nil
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

// listTools returns the server's tools, from the cache when valid.
func (c *Client) listTools(ctx context.Context) ([]*sdk.Tool, error) {
	s, err := c.connectedSession(ctx)
	if err != nil {
		return nil, err
	}
	c.mu.Lock()
	cached := c.tools
	ok := cached != nil && c.session == s && (c.toolsExpiry.IsZero() || time.Now().Before(c.toolsExpiry))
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
	var (
		cursor    string
		serverTTL time.Duration
	)
	for {
		var params *sdk.ListToolsParams
		if cursor != "" {
			params = &sdk.ListToolsParams{Cursor: cursor}
		}
		res, err := s.ListTools(ctx, params)
		if err != nil {
			c.dropSession(s, err)
			return nil, fmt.Errorf("mcp: list tools of server %q: %w", c.name, err)
		}
		defs = append(defs, res.Tools...)
		if ttlMs := res.GetTTLMs(); ttlMs > 0 {
			d := time.Duration(ttlMs) * time.Millisecond
			if serverTTL == 0 || d < serverTTL {
				serverTTL = d
			}
		}
		if res.NextCursor == "" {
			break
		}
		cursor = res.NextCursor
	}

	cache, expiry := c.toolCacheExpiry(caps.Tools.ListChanged, serverTTL)
	if cache {
		c.mu.Lock()
		if c.session == s && c.toolsChanges == changes {
			c.tools = defs
			c.toolsExpiry = expiry
		}
		c.mu.Unlock()
	}
	return defs, nil
}

// toolCacheExpiry decides whether to cache a tool listing and when it expires.
func (c *Client) toolCacheExpiry(listChanged bool, serverTTL time.Duration) (cache bool, expiry time.Time) {
	if c.opts.hasToolCache && c.opts.toolCache < 0 {
		return false, time.Time{}
	}
	if listChanged {
		if c.opts.hasToolCache && c.opts.toolCache > 0 {
			return true, time.Now().Add(c.opts.toolCache)
		}
		return true, time.Time{}
	}
	if c.opts.hasToolCache && c.opts.toolCache > 0 {
		return true, time.Now().Add(c.opts.toolCache)
	}
	if serverTTL > 0 {
		return true, time.Now().Add(serverTTL)
	}
	return false, time.Time{}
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

// schemaMap normalizes an MCP JSON Schema (input or output) into a map and
// strips the $schema dialect, which Genkit's draft-7 validator rejects.
func schemaMap(raw any) map[string]any {
	var schema map[string]any
	switch s := raw.(type) {
	case map[string]any:
		schema = maps.Clone(s)
	case nil:
		return nil
	default:
		if b, err := json.Marshal(s); err == nil {
			_ = json.Unmarshal(b, &schema)
		}
	}
	if schema == nil {
		return nil
	}
	delete(schema, "$schema")
	return schema
}

// inputSchema returns the input schema of an MCP tool as Genkit takes it.
func inputSchema(t *sdk.Tool) map[string]any {
	schema := schemaMap(t.InputSchema)
	if schema == nil {
		schema = map[string]any{}
	}
	if _, ok := schema["type"]; !ok {
		schema["type"] = "object"
	}
	return schema
}

// outputSchema returns the output schema of an MCP tool as Genkit takes it,
// or nil when the tool declares none.
func outputSchema(t *sdk.Tool) map[string]any {
	return schemaMap(t.OutputSchema)
}

// toolOptions builds the Genkit tool options for an MCP tool t.
func (c *Client) toolOptions(t *sdk.Tool) []genkit.ToolOption {
	md := map[string]any{metadataKey: toolMetadata(c.name, t)}
	if c.opts.trustHints && t.Annotations != nil {
		md[genkit.ToolHintsMetadataKey] = hintsFromAnnotations(t.Annotations)
	}
	opts := []genkit.ToolOption{
		genkit.WithInputSchema(inputSchema(t)),
		genkit.WithMetadata(md),
	}
	if out := outputSchema(t); out != nil {
		opts = append(opts, genkit.WithOutputSchema(out))
	}
	return opts
}

// newTool returns the Genkit tool named name that calls the server's tool t.
func (c *Client) newTool(name string, t *sdk.Tool) genkit.AnyTool {
	desc := t.Description
	if desc == "" {
		desc = t.Title
	}
	return genkit.NewResumableTool(name, desc,
		func(ctx context.Context, in any, resume *elicitationResume) (any, error) {
			return c.callTool(ctx, t, in, resume)
		},
		c.toolOptions(t)...,
	)
}

// hintsFromAnnotations returns the Genkit hints of MCP tool annotations.
func hintsFromAnnotations(a *sdk.ToolAnnotations) genkit.ToolHints {
	return genkit.ToolHints{
		ReadOnly:    a.ReadOnlyHint,
		Idempotent:  a.IdempotentHint,
		Destructive: a.DestructiveHint,
		OpenWorld:   a.OpenWorldHint,
	}
}

// hintsFromDefinition reads [genkit.ToolHints] from def.Metadata[genkit.ToolHintsMetadataKey],
// handling both in-process Go values and JSON-decoded maps.
func hintsFromDefinition(def *genkit.ToolDefinition) genkit.ToolHints {
	if def == nil {
		return genkit.ToolHints{}
	}
	raw, ok := def.Metadata[genkit.ToolHintsMetadataKey]
	if !ok || raw == nil {
		return genkit.ToolHints{}
	}
	switch h := raw.(type) {
	case genkit.ToolHints:
		return h
	case *genkit.ToolHints:
		if h != nil {
			return *h
		}
		return genkit.ToolHints{}
	}
	b, err := json.Marshal(raw)
	if err != nil {
		return genkit.ToolHints{}
	}
	var h genkit.ToolHints
	if err := json.Unmarshal(b, &h); err != nil {
		return genkit.ToolHints{}
	}
	return h
}

// annotationsFromHints returns the MCP tool annotations of Genkit hints, nil
// for none.
func annotationsFromHints(h genkit.ToolHints) *sdk.ToolAnnotations {
	if h == (genkit.ToolHints{}) {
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
// server's tool t, under "mcp": the server, the tool's name there, optional
// title and _meta, and its annotations, such as readOnlyHint, with their MCP
// names. Middleware can read them from the tool's definition. Annotations are
// hints that the server gives: trust them only as much as the server.
func toolMetadata(server string, t *sdk.Tool) map[string]any {
	md := map[string]any{"server": server, "name": t.Name}
	if t.Title != "" {
		md["title"] = t.Title
	}
	if len(t.Meta) > 0 {
		md["_meta"] = map[string]any(t.Meta)
	}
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
	if c.opts.toolTimeout > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, c.opts.toolTimeout)
		defer cancel()
	}
	if resume != nil && resume.URLRequired {
		for _, r := range resume.Responses {
			if r == nil || r.Action != "accept" {
				return nil, tool.Fail(ctx, errors.New("the user declined the required authorization"))
			}
		}
		// Out-of-band URL elicitation completed: retry the call fresh.
		resume = nil
	}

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
		if err == nil {
			break
		}
		if c.opts.urlElicitation {
			if elicits, ok, parseErr := sdk.ParseURLElicitationRequiredError(err); ok && parseErr == nil && len(elicits) > 0 {
				if c.opts.elicitInterrupts {
					reqs := make(map[string]*ElicitParams, len(elicits))
					for i, e := range elicits {
						key := e.ElicitationID
						if key == "" {
							key = "url-" + strconv.Itoa(i)
						}
						reqs[key] = e
					}
					return nil, tool.Interrupt(ctx, elicitationInterrupt{MCPElicitation: &elicitationData{
						Server:      c.name,
						Tool:        t.Name,
						Requests:    reqs,
						URLRequired: true,
					}})
				}
				if c.opts.elicit != nil {
					if round == maxInputRounds {
						return nil, fmt.Errorf("mcp: tool %q of server %q asked for URL authorization more than %d times", t.Name, c.name, maxInputRounds)
					}
					for _, e := range elicits {
						ans, eerr := c.opts.elicit(ctx, e)
						if eerr != nil {
							return nil, fmt.Errorf("mcp: tool %q of server %q: %w", t.Name, c.name, eerr)
						}
						if ans == nil || ans.Action != "accept" {
							return nil, tool.Fail(ctx, errors.New("the user declined the required authorization"))
						}
					}
					continue
				}
			}
		}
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
type ToolResultFunc func(ctx context.Context, res *CallToolResult) (*genkit.MultipartToolResponse, error)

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
func ContentResult(ctx context.Context, res *CallToolResult) (*genkit.MultipartToolResponse, error) {
	resp, err := contentResponse(res, res.Content)
	if err != nil {
		return nil, err
	}
	if res.IsError {
		return nil, toolError(ctx, resp.Content)
	}
	if len(resp.Content) == 0 && res.StructuredContent != nil {
		if b, err := json.Marshal(res.StructuredContent); err == nil {
			resp.Content = []*genkit.Part{genkit.NewTextPart(string(b))}
		}
	}
	return resp, nil
}

// StructuredResult is a [ToolResultFunc] that gives the model the structured
// content of the result as the output, for servers whose tools declare an
// output schema. The content is kept as with [ContentResult], except text
// blocks that only repeat the structured content as JSON. A result with no
// structured content is handled as by [ContentResult].
func StructuredResult(ctx context.Context, res *CallToolResult) (*genkit.MultipartToolResponse, error) {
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
func RawResult(ctx context.Context, res *CallToolResult) (*genkit.MultipartToolResponse, error) {
	return &genkit.MultipartToolResponse{Output: res}, nil
}

// contentResponse returns a response with blocks, content of res, as parts
// and the details of res as metadata.
func contentResponse(res *CallToolResult, blocks []sdk.Content) (*genkit.MultipartToolResponse, error) {
	resp := &genkit.MultipartToolResponse{}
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
func toolError(ctx context.Context, parts []*genkit.Part) error {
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
	part := withMCPMetadata(genkit.NewTextPart(text), map[string]any{
		"progress": map[string]any{"progress": p.Progress, "total": p.Total, "message": p.Message},
	})
	rt.mu.Lock()
	defer rt.mu.Unlock()
	if !rt.done {
		tool.SendChunk(rt.ctx, &genkit.ModelResponseChunk{Role: genkit.RoleTool, Content: []*genkit.Part{part}})
	}
}
