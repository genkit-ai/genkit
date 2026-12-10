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
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"maps"
	"net/http"
	"reflect"
	"slices"
	"strconv"
	"strings"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/logger"
	"github.com/genkit-ai/genkit-go/v2/status"
	"github.com/genkit-ai/genkit-go/v2/tracing"
	sdk "github.com/modelcontextprotocol/go-sdk/mcp"
)

// Server serves Genkit tools, flows, prompts, and resources to MCP clients,
// such as IDEs and agents. It exposes only what its options name:
//
//	srv, err := mcp.NewServer(g, "notes",
//		mcp.ExposeTools(addNote, searchNotes),
//		mcp.ExposeFlows(summarizeFlow),
//		mcp.ExposePrompts(reviewPrompt),
//	)
//	if err != nil {
//		return err
//	}
//	return srv.ServeStdio(ctx)
//
// Tools and flows become MCP tools, prompts MCP prompts, and resources MCP
// resources. Each request runs in a Genkit trace span, and the Genkit action
// it runs in a span under it. In what serves a request, [SessionFromContext]
// gives the client's session, and the SDK's auth.TokenInfoFromContext the
// token of an authorized HTTP request.
type Server struct {
	g   *genkit.Genkit
	srv *sdk.Server

	// toolsets are the exposed toolsets. Their tools are listed with the
	// context of each request that lists or calls tools, so that they can
	// depend on the caller, and are never added to srv.
	toolsets []genkit.Toolset
	// static are the MCP names of the tools added to srv, which win over a
	// toolset's tool of the same name.
	static map[string]bool
}

// ServerOption configures a [Server].
type ServerOption interface {
	applyServer(*serverOptions)
}

type serverOptions struct {
	impl         *Implementation
	instructions string
	all          bool
	tools        []genkit.ToolArg
	flows        []genkit.AnyFlow
	prompts      []genkit.AnyPrompt
	resources    []*genkit.Resource
	sdkOpts      []func(*sdk.ServerOptions)
}

type serverOptionFunc func(*serverOptions)

func (f serverOptionFunc) applyServer(o *serverOptions) { f(o) }

// ExposeTools serves tools as MCP tools: tools, names of registered tools,
// and toolsets, whose tools are listed again each time a client lists tools,
// so that a Genkit app can serve the tools of another MCP server.
func ExposeTools(tools ...genkit.ToolArg) ServerOption {
	return serverOptionFunc(func(o *serverOptions) { o.tools = append(o.tools, tools...) })
}

// ExposeFlows serves flows as MCP tools, named and described as the flows
// are. A flow without a description is described by its name.
func ExposeFlows(flows ...genkit.AnyFlow) ServerOption {
	return serverOptionFunc(func(o *serverOptions) { o.flows = append(o.flows, flows...) })
}

// ExposePrompts serves prompts, as [genkit.DefinePrompt],
// [genkit.DefineDataPrompt], or [genkit.LookupPrompt] return them, as MCP
// prompts. Their input fields become the prompt's arguments, which MCP
// clients send as strings: they are converted to the field's type.
func ExposePrompts(prompts ...genkit.AnyPrompt) ServerOption {
	return serverOptionFunc(func(o *serverOptions) { o.prompts = append(o.prompts, prompts...) })
}

// ExposeResources serves resources as MCP resources, and resources with URI
// templates as MCP resource templates.
func ExposeResources(resources ...*genkit.Resource) ServerOption {
	return serverOptionFunc(func(o *serverOptions) { o.resources = append(o.resources, resources...) })
}

// ExposeAll serves everything registered with g when [NewServer] is called:
// tools (excluding upstream "mcp/" client tools), flows, prompts, and
// resources. Prefer naming what to serve, so that what clients can run does
// not grow with the app unnoticed.
func ExposeAll() ServerOption {
	return serverOptionFunc(func(o *serverOptions) { o.all = true })
}

// WithServerInfo sets the name, version, and other details the server gives
// clients. The name defaults to the one [NewServer] gets, and the version to
// "v1".
func WithServerInfo(impl *Implementation) ServerOption {
	return serverOptionFunc(func(o *serverOptions) { o.impl = impl })
}

// WithInstructions sets instructions for using the server, which clients may
// add to a model's system prompt.
func WithInstructions(text string) ServerOption {
	return serverOptionFunc(func(o *serverOptions) { o.instructions = text })
}

// WithSDKServerOptions customizes the underlying official SDK's
// [sdk.ServerOptions] before the server is created, for capabilities or
// features not covered directly by this package (such as MCP extensions,
// SetCacheable, CompletionHandler, SubscribeHandler, or future protocol
// options). Repeating the option applies each function in order.
func WithSDKServerOptions(fn func(*sdk.ServerOptions)) ServerOption {
	return serverOptionFunc(func(o *serverOptions) {
		if fn != nil {
			o.sdkOpts = append(o.sdkOpts, fn)
		}
	})
}

// isNil reports whether v is nil or a typed nil pointer/interface/func/map/slice.
func isNil(v any) bool {
	if v == nil {
		return true
	}
	rv := reflect.ValueOf(v)
	switch rv.Kind() {
	case reflect.Pointer, reflect.Interface, reflect.Func, reflect.Map, reflect.Slice, reflect.Chan:
		return rv.IsNil()
	}
	return false
}

// NewServer returns a server named name that serves what opts expose from g.
// It fails if an option is nil, names a tool that is not registered, or
// exposes two tools with the same MCP name.
func NewServer(g *genkit.Genkit, name string, opts ...ServerOption) (*Server, error) {
	o := &serverOptions{}
	for _, opt := range opts {
		if opt != nil {
			opt.applyServer(o)
		}
	}
	impl := o.impl
	if impl == nil {
		impl = &Implementation{Name: name, Version: "v1"}
	}
	if impl.Name == "" {
		return nil, errors.New("mcp: a server name is required")
	}
	if o.all {
		if g == nil {
			return nil, errors.New("mcp: ExposeAll requires a non-nil Genkit instance")
		}
		for _, t := range genkit.ListTools(g) {
			if strings.HasPrefix(t.Name(), provider+"/") {
				continue
			}
			o.tools = append(o.tools, t)
		}
		o.flows = append(o.flows, genkit.ListFlows(g)...)
		for _, p := range genkit.ListPrompts(g) {
			o.prompts = append(o.prompts, p)
		}
		o.resources = append(o.resources, genkit.ListResources(g)...)
	}

	// The SDK logs each session's lifecycle at info level; only its problems
	// are of interest to the app.
	sdkLogger := slog.New(minLevelHandler{min: slog.LevelWarn, Handler: slog.Default().Handler()})
	sopts := &sdk.ServerOptions{Instructions: o.instructions, Logger: sdkLogger}
	if slices.ContainsFunc(o.tools, func(t genkit.ToolArg) bool { _, ok := t.(genkit.Toolset); return ok && !isNil(t) }) {
		// The SDK declares tools only once one is added, and the tools of
		// toolsets are never added: they are listed for each request. The
		// server learns of a change to a toolset only when a client lists
		// tools again, so it does not promise to notify changes: clients
		// must not keep a list of its tools.
		sopts.Capabilities = &sdk.ServerCapabilities{
			Tools: &sdk.ToolCapabilities{ListChanged: false},
		}
	}
	for _, fn := range o.sdkOpts {
		fn(sopts)
	}
	s := &Server{
		g:      g,
		srv:    sdk.NewServer(impl, sopts),
		static: map[string]bool{},
	}
	s.srv.AddReceivingMiddleware(s.traceRequests, s.serveToolsets)

	var errs []error
	names := map[string]string{}
	addTool := func(kind, genkitName string, t *sdk.Tool, h sdk.ToolHandler) {
		if prev, ok := names[t.Name]; ok {
			errs = append(errs, fmt.Errorf("mcp: %s %q and %q are both served as the MCP tool %q", kind, genkitName, prev, t.Name))
			return
		}
		names[t.Name] = genkitName
		s.static[t.Name] = true
		s.srv.AddTool(t, h)
	}
	for _, arg := range o.tools {
		if isNil(arg) {
			errs = append(errs, errors.New("mcp: ExposeTools: nil tool"))
			continue
		}
		switch arg := arg.(type) {
		case genkit.Toolset:
			s.toolsets = append(s.toolsets, arg)
		case genkit.AnyTool:
			mt, h := toolHandler(arg)
			addTool("tool", arg.Name(), mt, h)
		default:
			if g == nil {
				errs = append(errs, fmt.Errorf("mcp: cannot look up tool %q with a nil Genkit instance", arg.Name()))
				continue
			}
			t := genkit.LookupTool(g, arg.Name())
			if t == nil {
				errs = append(errs, fmt.Errorf("mcp: no tool named %q is registered", arg.Name()))
				continue
			}
			mt, h := toolHandler(t)
			addTool("tool", t.Name(), mt, h)
		}
	}
	for _, f := range o.flows {
		if isNil(f) {
			errs = append(errs, errors.New("mcp: ExposeFlows: nil flow"))
			continue
		}
		mt, h := flowHandler(f)
		addTool("flow", f.Name(), mt, h)
	}
	for _, p := range o.prompts {
		if isNil(p) {
			errs = append(errs, errors.New("mcp: ExposePrompts: nil prompt"))
			continue
		}
		s.srv.AddPrompt(promptHandler(p))
	}
	for _, r := range o.resources {
		if err := s.addResource(r); err != nil {
			errs = append(errs, err)
		}
	}
	if err := errors.Join(errs...); err != nil {
		return nil, err
	}
	return s, nil
}

// minLevelHandler drops the records of its handler below a level.
type minLevelHandler struct {
	slog.Handler
	min slog.Level
}

func (h minLevelHandler) Enabled(ctx context.Context, l slog.Level) bool {
	return l >= h.min && h.Handler.Enabled(ctx, l)
}

func (h minLevelHandler) WithAttrs(attrs []slog.Attr) slog.Handler {
	return minLevelHandler{Handler: h.Handler.WithAttrs(attrs), min: h.min}
}

func (h minLevelHandler) WithGroup(name string) slog.Handler {
	return minLevelHandler{Handler: h.Handler.WithGroup(name), min: h.min}
}

// SDK returns the SDK server, for what this package does not cover, such as
// adding a tool written against the SDK.
func (s *Server) SDK() *sdk.Server { return s.srv }

// ServeStdio serves one client over standard input and output, as a server
// process that a client starts does, until ctx is done or the client
// disconnects. Genkit logs to standard error, so standard output carries only
// MCP messages.
func (s *Server) ServeStdio(ctx context.Context) error {
	return s.Run(ctx, &sdk.StdioTransport{})
}

// Run serves one client over transport until ctx is done or the client
// disconnects.
func (s *Server) Run(ctx context.Context, transport Transport) error {
	return s.srv.Run(ctx, transport)
}

// HTTPHandlerOptions configure the handler [Server.Handler] returns.
type HTTPHandlerOptions = sdk.StreamableHTTPOptions

// Handler returns an HTTP handler that serves clients over the Streamable
// HTTP transport of the MCP spec. When opts is nil, it defaults to stateless
// mode (Stateless: true), which works behind load balancers, scales to zero
// on platforms such as Cloud Run, and lets MCP spec 2026-07-28 clients handle
// input requests (elicitations) in tool call replies. Pass an explicit
// [&HTTPHandlerOptions{Stateless: false}] for stateful sessions.
//
//	http.Handle("/mcp", srv.Handler(nil))
//
// To require authorization, wrap the handler in the SDK's
// auth.RequireBearerToken.
func (s *Server) Handler(opts *HTTPHandlerOptions) http.Handler {
	if opts == nil {
		opts = &HTTPHandlerOptions{Stateless: true}
	}
	return sdk.NewStreamableHTTPHandler(func(*http.Request) *sdk.Server { return s.srv }, opts)
}

// traceRequests runs each request that runs Genkit code in a trace span.
func (s *Server) traceRequests(next sdk.MethodHandler) sdk.MethodHandler {
	return func(ctx context.Context, method string, req sdk.Request) (sdk.Result, error) {
		var target string
		switch p := req.GetParams().(type) {
		case *sdk.CallToolParamsRaw:
			target = p.Name
		case *sdk.GetPromptParams:
			target = p.Name
		case *sdk.ReadResourceParams:
			target = p.URI
		default:
			return next(ctx, method, req)
		}
		labels := map[string]string{"mcp:method": method, "mcp:target": target}
		if ss, ok := req.GetSession().(*sdk.ServerSession); ok {
			labels["mcp:sessionId"] = ss.ID()
			if p := ss.InitializeParams(); p != nil && p.ClientInfo != nil {
				labels["mcp:client"] = p.ClientInfo.Name
			}
		}
		return tracing.RunInNewSpan(ctx, &tracing.SpanMetadata{
			Name:            "mcp/" + method,
			Type:            "mcp",
			Subtype:         method,
			TelemetryLabels: labels,
		}, req.GetParams(), func(ctx context.Context, _ sdk.Params) (sdk.Result, error) {
			return next(ctx, method, req)
		})
	}
}

// serveToolsets serves the tools of the exposed toolsets, listed with the
// context of each request: it adds them to the last page of a tools/list
// result and runs a tools/call that names one of them. Nothing is shared
// between requests, so the tools of a toolset can depend on the caller.
func (s *Server) serveToolsets(next sdk.MethodHandler) sdk.MethodHandler {
	return func(ctx context.Context, method string, req sdk.Request) (sdk.Result, error) {
		if len(s.toolsets) == 0 {
			return next(ctx, method, req)
		}
		switch method {
		case "tools/list":
			res, err := next(ctx, method, req)
			lr, ok := res.(*sdk.ListToolsResult)
			if err != nil || !ok || lr.NextCursor != "" {
				return res, err
			}
			tools, err := s.toolsetTools(ctx)
			if err != nil {
				return nil, err
			}
			for _, t := range tools {
				lr.Tools = append(lr.Tools, t.tool)
			}
			return lr, nil
		case "tools/call":
			cr, ok := req.(*sdk.CallToolRequest)
			if !ok || cr.Params == nil || s.static[cr.Params.Name] {
				return next(ctx, method, req)
			}
			// Check each toolset in order and stop as soon as one provides
			// the requested tool, so one slow or failing upstream does not
			// block calls to another.
			var firstErr error
			for _, ts := range s.toolsets {
				tools, err := ts.Tools(ctx)
				if err != nil {
					logger.Warn(ctx, "toolset failed while resolving tool call", "toolset", ts.Name(), "tool", cr.Params.Name, "error", err)
					if firstErr == nil {
						firstErr = fmt.Errorf("mcp: toolset %q: %w", ts.Name(), err)
					}
					continue
				}
				for _, t := range tools {
					if isNil(t) {
						continue
					}
					if mcpToolName(t.Name()) == cr.Params.Name {
						_, h := toolHandler(t)
						return h(ctx, cr)
					}
				}
			}
			if firstErr != nil {
				return nil, firstErr
			}
		}
		return next(ctx, method, req)
	}
}

// servedTool is an MCP tool and the handler that serves it.
type servedTool struct {
	tool    *sdk.Tool
	handler sdk.ToolHandler
}

// toolsetTools returns the tools of the exposed toolsets for the request
// whose context is ctx. A tool whose MCP name is taken, by an exposed tool or
// by a tool of an earlier toolset, is left out.
func (s *Server) toolsetTools(ctx context.Context) ([]servedTool, error) {
	var out []servedTool
	seen := map[string]bool{}
	for _, ts := range s.toolsets {
		tools, err := ts.Tools(ctx)
		if err != nil {
			return nil, fmt.Errorf("mcp: toolset %q: %w", ts.Name(), err)
		}
		for _, t := range tools {
			if isNil(t) {
				continue
			}
			mt, h := toolHandler(t)
			if s.static[mt.Name] || seen[mt.Name] {
				logger.Warn(ctx, "leaving out toolset tool whose MCP name is taken", "toolset", ts.Name(), "tool", t.Name(), "mcpName", mt.Name)
				continue
			}
			seen[mt.Name] = true
			out = append(out, servedTool{tool: mt, handler: h})
		}
	}
	return out, nil
}

// mcpToolName returns the MCP name of a Genkit tool or flow: MCP tool names
// allow letters, digits, "_", "-", and "." only.
func mcpToolName(name string) string {
	b := []byte(name)
	for i, ch := range b {
		if !(ch >= 'a' && ch <= 'z' || ch >= 'A' && ch <= 'Z' || ch >= '0' && ch <= '9' || ch == '_' || ch == '-' || ch == '.') {
			b[i] = '_'
		}
	}
	return string(b)
}

// inputField is the field that holds the input of a tool or flow whose input
// is not an object, which MCP requires.
const inputField = "input"

// objectSchema returns schema as an MCP input schema, which must describe an
// object, and whether the input is wrapped in the inputField of one.
func objectSchema(schema map[string]any) (map[string]any, bool) {
	if len(schema) == 0 {
		return map[string]any{"type": "object"}, false
	}
	if t, _ := schema["type"].(string); t == "object" {
		return schema, false
	}
	wrapped := map[string]any{
		"type":       "object",
		"properties": map[string]any{inputField: schema},
		"required":   []any{inputField},
	}
	var inner map[string]any
	for _, key := range []string{"$defs", "definitions"} {
		if defs, ok := schema[key]; ok {
			if inner == nil {
				inner = maps.Clone(schema)
			}
			delete(inner, key)
			wrapped[key] = defs
		}
	}
	if inner != nil {
		wrapped["properties"] = map[string]any{inputField: inner}
	}
	return wrapped, true
}

// isObjectSchema reports whether schema describes a JSON object.
func isObjectSchema(schema map[string]any) bool {
	t, _ := schema["type"].(string)
	return t == "object"
}

// decodeArguments returns the input of a tool or flow from the arguments of
// an MCP tool call.
func decodeArguments(raw json.RawMessage, wrapped bool) (any, error) {
	if len(bytes.TrimSpace(raw)) == 0 {
		raw = json.RawMessage("{}")
	}
	if !wrapped {
		var in any
		err := json.Unmarshal(raw, &in)
		return in, err
	}
	var args map[string]any
	if err := json.Unmarshal(raw, &args); err != nil {
		return nil, err
	}
	return args[inputField], nil
}

// toolHandler returns the MCP tool and handler that serve t.
func toolHandler(t genkit.AnyTool) (*sdk.Tool, sdk.ToolHandler) {
	def := t.Definition()
	in, wrapped := objectSchema(def.InputSchema)
	mt := &sdk.Tool{
		Name:        mcpToolName(def.Name),
		Description: def.Description,
		InputSchema: in,
		Annotations: annotationsFromHints(hintsFromDefinition(def)),
	}
	if md, ok := def.Metadata[metadataKey].(map[string]any); ok {
		if title, ok := md["title"].(string); ok {
			mt.Title = title
		}
		if rawMeta, ok := md["_meta"].(map[string]any); ok && len(rawMeta) > 0 {
			mt.Meta = sdk.Meta(maps.Clone(rawMeta))
		}
	}
	if isObjectSchema(def.OutputSchema) {
		mt.OutputSchema = def.OutputSchema
	}
	return mt, func(ctx context.Context, req *sdk.CallToolRequest) (*sdk.CallToolResult, error) {
		input, err := decodeArguments(req.Params.Arguments, wrapped)
		if err != nil {
			return errorResult(fmt.Errorf("invalid arguments: %w", err)), nil
		}
		resp, err := t.RunRawMultipart(withRequest(ctx, req.Session, req.Params.GetProgressToken()), input)
		if err != nil {
			if genkit.IsInterruptError(err) {
				err = errors.New("the tool needs input that MCP clients cannot give it yet")
			} else if _, isStatus := err.(*status.Error); !isStatus {
				// Strip RunRawMultipart's tool-name wrapper so the client's
				// model reads the tool's own message.
				if inner := errors.Unwrap(err); inner != nil {
					err = inner
				}
			}
			return errorResult(err), nil
		}
		var passthroughStruct any
		if resp.Output == nil {
			if md, ok := resp.Metadata[metadataKey].(map[string]any); ok {
				passthroughStruct = md["structuredContent"]
			}
		}
		return toolResult(ctx, mt, resp.Output, passthroughStruct, resp.Content), nil
	}
}

// flowHandler returns the MCP tool and handler that serve the flow f.
func flowHandler(f genkit.AnyFlow) (*sdk.Tool, sdk.ToolHandler) {
	desc := f.Desc()
	in, wrapped := objectSchema(desc.InputSchema)
	description := desc.Description
	if description == "" {
		description = "Runs the " + f.Name() + " flow."
	}
	mt := &sdk.Tool{Name: mcpToolName(f.Name()), Description: description, InputSchema: in}
	if isObjectSchema(desc.OutputSchema) {
		mt.OutputSchema = desc.OutputSchema
	}
	return mt, func(ctx context.Context, req *sdk.CallToolRequest) (*sdk.CallToolResult, error) {
		input, err := decodeArguments(req.Params.Arguments, wrapped)
		if err != nil {
			return errorResult(fmt.Errorf("invalid arguments: %w", err)), nil
		}
		b, err := json.Marshal(input)
		if err != nil {
			return errorResult(err), nil
		}
		res, err := f.RunJSON(withRequest(ctx, req.Session, req.Params.GetProgressToken()), b, nil)
		if err != nil {
			return errorResult(err), nil
		}
		var out any
		if len(res.Output) > 0 {
			if err := json.Unmarshal(res.Output, &out); err != nil {
				return errorResult(err), nil
			}
		}
		return toolResult(ctx, mt, out, nil, nil), nil
	}
}

// errorResult reports err to the client's model as the result of the call.
func errorResult(err error) *sdk.CallToolResult {
	return &sdk.CallToolResult{IsError: true, Content: []sdk.Content{&sdk.TextContent{Text: err.Error()}}}
}

// toolResult converts the output and content of a Genkit tool or flow, served
// as the MCP tool mt, to an MCP tool result: the output as text, and as
// structured content when it is an object, followed by the content. When
// output is nil and passthroughStruct is set (as when proxying an upstream MCP
// tool in ContentResult mode), passthroughStruct becomes StructuredContent. A
// tool that declares an output schema must return structured content, so an
// output that is not an object is reported as an error.
func toolResult(ctx context.Context, mt *sdk.Tool, output, passthroughStruct any, content []*genkit.Part) *sdk.CallToolResult {
	res := &sdk.CallToolResult{Content: []sdk.Content{}}
	switch v := output.(type) {
	case nil:
		if passthroughStruct != nil {
			if b, err := json.Marshal(passthroughStruct); err == nil && bytes.HasPrefix(bytes.TrimSpace(b), []byte("{")) {
				res.StructuredContent = json.RawMessage(b)
			}
		}
	case string:
		res.Content = append(res.Content, &sdk.TextContent{Text: v})
	default:
		b, err := json.Marshal(v)
		if err != nil {
			return errorResult(fmt.Errorf("encoding the output: %w", err))
		}
		res.Content = append(res.Content, &sdk.TextContent{Text: string(b)})
		if bytes.HasPrefix(bytes.TrimSpace(b), []byte("{")) {
			res.StructuredContent = json.RawMessage(b)
		}
	}
	if mt.OutputSchema != nil && res.StructuredContent == nil {
		return errorResult(errors.New("the tool returned no object, but its output schema declares one"))
	}
	for i, p := range content {
		if p == nil {
			continue
		}
		c, err := contentFromPart(p, "genkit://tool/"+mt.Name+"/content/"+strconv.Itoa(i))
		if err != nil {
			logger.Warn(ctx, "dropping tool response part that MCP cannot carry", "tool", mt.Name, "error", err)
			continue
		}
		res.Content = append(res.Content, c)
	}
	return res
}

// promptHandler returns the MCP prompt and handler that serve the Genkit
// prompt p.
func promptHandler(p genkit.AnyPrompt) (*sdk.Prompt, sdk.PromptHandler) {
	desc := p.Desc()
	props, _ := desc.InputSchema["properties"].(map[string]any)
	required := map[string]bool{}
	switch req := desc.InputSchema["required"].(type) {
	case []any:
		for _, r := range req {
			if s, ok := r.(string); ok {
				required[s] = true
			}
		}
	case []string:
		for _, r := range req {
			required[r] = true
		}
	}
	mp := &sdk.Prompt{Name: p.Name(), Description: desc.Description}
	for _, name := range slices.Sorted(maps.Keys(props)) {
		arg := &sdk.PromptArgument{Name: name, Required: required[name]}
		if field, ok := props[name].(map[string]any); ok {
			arg.Description, _ = field["description"].(string)
		}
		mp.Arguments = append(mp.Arguments, arg)
	}
	return mp, func(ctx context.Context, req *sdk.GetPromptRequest) (*sdk.GetPromptResult, error) {
		input := map[string]any{}
		for k, v := range req.Params.Arguments {
			field, _ := props[k].(map[string]any)
			input[k] = argumentValue(v, field)
		}
		b, err := json.Marshal(input)
		if err != nil {
			return nil, err
		}
		res, err := p.RunJSON(withRequest(ctx, req.Session, nil), b, nil)
		if err != nil {
			return nil, fmt.Errorf("rendering prompt %q: %w", p.Name(), err)
		}
		var rendered genkit.GenerateActionOptions
		if err := json.Unmarshal(res.Output, &rendered); err != nil {
			return nil, fmt.Errorf("rendering prompt %q: %w", p.Name(), err)
		}
		out := &sdk.GetPromptResult{Description: desc.Description}
		for _, m := range rendered.Messages {
			// MCP prompts have user and assistant messages only; a system
			// message is given as the user's.
			role := sdk.Role("user")
			if m.Role == genkit.RoleModel {
				role = "assistant"
			}
			for i, part := range m.Content {
				c, err := contentFromPart(part, fmt.Sprintf("genkit://prompt/%s/content/%d", p.Name(), i))
				if err != nil {
					logger.Warn(ctx, "dropping prompt part that MCP cannot carry", "prompt", p.Name(), "error", err)
					continue
				}
				out.Messages = append(out.Messages, &sdk.PromptMessage{Role: role, Content: c})
			}
		}
		return out, nil
	}
}

// schemaFieldType returns the primary JSON Schema type of field, handling both
// string types ("integer") and nullable arrays (["integer", "null"]).
func schemaFieldType(field map[string]any) string {
	switch t := field["type"].(type) {
	case string:
		return t
	case []any:
		for _, item := range t {
			if s, ok := item.(string); ok && s != "null" {
				return s
			}
		}
	case []string:
		for _, s := range t {
			if s != "null" {
				return s
			}
		}
	}
	return ""
}

// argumentValue converts the string value of a prompt argument to the type
// of its input field, keeping it a string when it does not parse as one.
func argumentValue(v string, field map[string]any) any {
	switch schemaFieldType(field) {
	case "integer":
		if n, err := strconv.ParseInt(v, 10, 64); err == nil {
			return n
		}
	case "number":
		if n, err := strconv.ParseFloat(v, 64); err == nil {
			return n
		}
	case "boolean":
		if b, err := strconv.ParseBool(v); err == nil {
			return b
		}
	case "object", "array":
		var x any
		if err := json.Unmarshal([]byte(v), &x); err == nil {
			return x
		}
	}
	return v
}

// addResource serves the Genkit resource r.
func (s *Server) addResource(r *genkit.Resource) error {
	if r == nil {
		return errors.New("mcp: ExposeResources: nil resource")
	}
	uri := r.URI()
	template := r.Template()
	desc := r.Desc()
	mcpMeta, _ := desc.Metadata[metadataKey].(map[string]any)
	mimeType, _ := mcpMeta["mimeType"].(string)
	title, _ := mcpMeta["title"].(string)
	var meta sdk.Meta
	if raw, ok := mcpMeta["_meta"].(sdk.Meta); ok {
		meta = raw
	} else if raw, ok := mcpMeta["_meta"].(map[string]any); ok {
		meta = sdk.Meta(raw)
	}

	handler := func(ctx context.Context, req *sdk.ReadResourceRequest) (*sdk.ReadResourceResult, error) {
		reqURI := req.Params.URI
		if !r.Matches(reqURI) {
			return nil, sdk.ResourceNotFoundError(reqURI)
		}
		out, err := r.Execute(withRequest(ctx, req.Session, nil), &genkit.ResourceInput{URI: reqURI})
		if err != nil {
			return nil, err
		}
		res := &sdk.ReadResourceResult{}
		if out == nil {
			return res, nil
		}
		for _, p := range out.Content {
			rc, err := resourceContents(reqURI, p)
			if err != nil {
				logger.Warn(ctx, "dropping resource part that MCP cannot carry", "resource", r.Name(), "error", err)
				continue
			}
			res.Contents = append(res.Contents, rc)
		}
		return res, nil
	}
	switch {
	case uri != "":
		s.srv.AddResource(&sdk.Resource{
			URI:         uri,
			Name:        r.Name(),
			Title:       title,
			Description: r.Description(),
			MIMEType:    mimeType,
			Meta:        meta,
		}, handler)
	case template != "":
		s.srv.AddResourceTemplate(&sdk.ResourceTemplate{
			URITemplate: template,
			Name:        r.Name(),
			Title:       title,
			Description: r.Description(),
			MIMEType:    mimeType,
			Meta:        meta,
		}, handler)
	default:
		return fmt.Errorf("mcp: resource %q has no URI or template", r.Name())
	}
	return nil
}

// resourceContents converts a part of a Genkit resource's content to MCP
// resource contents.
func resourceContents(uri string, p *genkit.Part) (*sdk.ResourceContents, error) {
	switch {
	case p.IsText():
		mimeType := p.ContentType
		if mimeType == "" || mimeType == "plain/text" {
			mimeType = "text/plain"
		}
		return &sdk.ResourceContents{URI: uri, MIMEType: mimeType, Text: p.Text}, nil
	case p.IsData():
		b, err := json.Marshal(p.Data)
		if err != nil {
			return nil, err
		}
		return &sdk.ResourceContents{URI: uri, MIMEType: "application/json", Text: string(b)}, nil
	case p.IsMedia():
		mimeType, data, err := p.InlineData()
		if err != nil {
			return nil, err
		}
		return &sdk.ResourceContents{URI: uri, MIMEType: mimeType, Blob: data}, nil
	}
	return nil, fmt.Errorf("MCP resources have no contents for a %s part", partKindName(p))
}

// ServerSession is the session of an MCP client with a [Server].
type ServerSession = sdk.ServerSession

// requestKey is the context key of the MCP request that Genkit code serves.
type requestKey struct{}

type requestInfo struct {
	session *sdk.ServerSession
	token   any
}

func withRequest(ctx context.Context, session *sdk.ServerSession, progressToken any) context.Context {
	return context.WithValue(ctx, requestKey{}, &requestInfo{session: session, token: progressToken})
}

// SessionFromContext returns the session of the MCP client whose request
// the Genkit tool, flow, prompt, or resource that gets ctx serves, or nil
// when it does not serve one. Use it to send the client notifications, such
// as progress (see [NotifyProgress]).
func SessionFromContext(ctx context.Context) *ServerSession {
	if info, ok := ctx.Value(requestKey{}).(*requestInfo); ok {
		return info.session
	}
	return nil
}

// NotifyProgress reports the progress of the tool or flow that gets ctx to
// the MCP client that called it, if the client asked for progress: progress
// out of total, which is 0 when unknown, and a message for the user. It does
// nothing otherwise.
func NotifyProgress(ctx context.Context, progress, total float64, message string) error {
	info, ok := ctx.Value(requestKey{}).(*requestInfo)
	if !ok || info.session == nil || info.token == nil {
		return nil
	}
	return info.session.NotifyProgress(ctx, &sdk.ProgressNotificationParams{
		ProgressToken: info.token,
		Progress:      progress,
		Total:         total,
		Message:       message,
	})
}
