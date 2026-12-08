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
	"slices"
	"strconv"
	"strings"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/ai"
	"github.com/genkit-ai/genkit-go/v2/core"
	"github.com/genkit-ai/genkit-go/v2/core/logger"
	"github.com/genkit-ai/genkit-go/v2/core/tracing"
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
	toolsets []ai.Toolset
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
	tools        []ai.ToolArg
	flows        []core.AnyAction
	prompts      []core.AnyAction
	resources    []*ai.Resource
}

type serverOptionFunc func(*serverOptions)

func (f serverOptionFunc) applyServer(o *serverOptions) { f(o) }

// ExposeTools serves tools as MCP tools: tools, names of registered tools,
// and toolsets, whose tools are listed again each time a client lists tools,
// so that a Genkit app can serve the tools of another MCP server.
func ExposeTools(tools ...ai.ToolArg) ServerOption {
	return serverOptionFunc(func(o *serverOptions) { o.tools = append(o.tools, tools...) })
}

// ExposeFlows serves flows as MCP tools, named and described as the flows
// are. A flow without a description is described by its name.
func ExposeFlows(flows ...core.AnyAction) ServerOption {
	return serverOptionFunc(func(o *serverOptions) { o.flows = append(o.flows, flows...) })
}

// ExposePrompts serves prompts, as [genkit.DefinePrompt] returns them, as MCP
// prompts. Their input fields become the prompt's arguments, which MCP
// clients send as strings: they are converted to the field's type.
func ExposePrompts(prompts ...core.AnyAction) ServerOption {
	return serverOptionFunc(func(o *serverOptions) { o.prompts = append(o.prompts, prompts...) })
}

// ExposeResources serves resources as MCP resources, and resources with URI
// templates as MCP resource templates.
func ExposeResources(resources ...*ai.Resource) ServerOption {
	return serverOptionFunc(func(o *serverOptions) { o.resources = append(o.resources, resources...) })
}

// ExposeAll serves everything registered with g when [NewServer] is called:
// tools, flows, prompts, and resources. Prefer naming what to serve, so that
// what clients can run does not grow with the app unnoticed.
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

// NewServer returns a server named name that serves what opts expose from g.
// It fails if an option names something that is not registered, or that is
// not what the option takes, such as a tool passed as a flow.
func NewServer(g *genkit.Genkit, name string, opts ...ServerOption) (*Server, error) {
	o := &serverOptions{}
	for _, opt := range opts {
		opt.applyServer(o)
	}
	impl := o.impl
	if impl == nil {
		impl = &Implementation{Name: name, Version: "v1"}
	}
	if impl.Name == "" {
		return nil, errors.New("mcp: a server name is required")
	}
	if o.all {
		for _, t := range genkit.ListTools(g) {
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
	if slices.ContainsFunc(o.tools, func(t ai.ToolArg) bool { _, ok := t.(ai.Toolset); return ok }) {
		// The SDK declares tools only once one is added, and the tools of
		// toolsets are never added: they are listed for each request. The
		// server learns of a change to a toolset only when a client lists
		// tools again, so it does not promise to notify changes: clients
		// must not keep a list of its tools.
		sopts.Capabilities = &sdk.ServerCapabilities{
			Logging: &sdk.LoggingCapabilities{},
			Tools:   &sdk.ToolCapabilities{ListChanged: false},
		}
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
		switch arg := arg.(type) {
		case ai.Toolset:
			s.toolsets = append(s.toolsets, arg)
		case ai.AnyTool:
			mt, h := toolHandler(arg)
			addTool("tool", arg.Name(), mt, h)
		default:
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
		if f == nil || f.Desc().Type != core.ActionTypeFlow {
			errs = append(errs, fmt.Errorf("mcp: ExposeFlows: %s is not a flow", describeAction(f)))
			continue
		}
		mt, h := flowHandler(f)
		addTool("flow", f.Name(), mt, h)
	}
	for _, p := range o.prompts {
		if p == nil || p.Desc().Type != core.ActionTypeExecutablePrompt {
			errs = append(errs, fmt.Errorf("mcp: ExposePrompts: %s is not a prompt", describeAction(p)))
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

func describeAction(a core.AnyAction) string {
	if a == nil {
		return "nil"
	}
	return fmt.Sprintf("%s %q", a.Desc().Type, a.Name())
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
// HTTP transport of the MCP spec. opts may be nil. Set Stateless for a
// server behind a load balancer or on a platform that scales to zero, such
// as Cloud Run: each request then stands alone. A tool added through
// [Server.SDK] that asks the client for input reaches clients on MCP spec
// 2026-07-28 in the reply to the call, which [WithElicitationInterrupts]
// turns into an interrupt, only from a stateless handler; a stateful one asks
// with a request of its own.
//
//	http.Handle("/mcp", srv.Handler(&mcp.HTTPHandlerOptions{Stateless: true}))
//
// To require authorization, wrap the handler in the SDK's
// auth.RequireBearerToken.
func (s *Server) Handler(opts *HTTPHandlerOptions) http.Handler {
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
			tools, err := s.toolsetTools(ctx)
			if err != nil {
				return nil, err
			}
			for _, t := range tools {
				if t.tool.Name == cr.Params.Name {
					return t.handler(ctx, cr)
				}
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
// may not contain "/".
func mcpToolName(name string) string {
	return strings.ReplaceAll(name, "/", "_")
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
	if defs, ok := schema["$defs"]; ok {
		inner := maps.Clone(schema)
		delete(inner, "$defs")
		wrapped["properties"] = map[string]any{inputField: inner}
		wrapped["$defs"] = defs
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
func toolHandler(t ai.AnyTool) (*sdk.Tool, sdk.ToolHandler) {
	def := t.Definition()
	in, wrapped := objectSchema(def.InputSchema)
	mt := &sdk.Tool{Name: mcpToolName(def.Name), Description: def.Description, InputSchema: in, Annotations: annotationsFromHints(def.Hints())}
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
			switch ok, _ := ai.IsToolInterruptError(err); {
			case ok:
				err = errors.New("the tool needs input that MCP clients cannot give it yet")
			case ai.IsToolFailError(err):
				// The message the tool wrote for the model, without the
				// wrapping that names the tool.
				if inner := errors.Unwrap(err); inner != nil {
					err = inner
				}
			}
			return errorResult(err), nil
		}
		return toolResult(ctx, mt, resp.Output, resp.Content), nil
	}
}

// flowHandler returns the MCP tool and handler that serve the flow f.
func flowHandler(f core.AnyAction) (*sdk.Tool, sdk.ToolHandler) {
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
		return toolResult(ctx, mt, out, nil), nil
	}
}

// errorResult reports err to the client's model as the result of the call.
func errorResult(err error) *sdk.CallToolResult {
	return &sdk.CallToolResult{IsError: true, Content: []sdk.Content{&sdk.TextContent{Text: err.Error()}}}
}

// toolResult converts the output and content of a Genkit tool or flow, served
// as the MCP tool mt, to an MCP tool result: the output as text, and as
// structured content when it is an object, followed by the content. A tool
// that declares an output schema must return structured content, so an
// output that is not an object is reported as an error.
func toolResult(ctx context.Context, mt *sdk.Tool, output any, content []*ai.Part) *sdk.CallToolResult {
	res := &sdk.CallToolResult{Content: []sdk.Content{}}
	switch v := output.(type) {
	case nil:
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
func promptHandler(p core.AnyAction) (*sdk.Prompt, sdk.PromptHandler) {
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
		var rendered ai.GenerateActionOptions
		if err := json.Unmarshal(res.Output, &rendered); err != nil {
			return nil, fmt.Errorf("rendering prompt %q: %w", p.Name(), err)
		}
		out := &sdk.GetPromptResult{Description: desc.Description}
		for _, m := range rendered.Messages {
			// MCP prompts have user and assistant messages only; a system
			// message is given as the user's.
			role := sdk.Role("user")
			if m.Role == ai.RoleModel {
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

// argumentValue converts the string value of a prompt argument to the type
// of its input field, keeping it a string when it does not parse as one.
func argumentValue(v string, field map[string]any) any {
	switch t, _ := field["type"].(string); t {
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
func (s *Server) addResource(r *ai.Resource) error {
	if r == nil {
		return errors.New("mcp: ExposeResources: nil resource")
	}
	desc := r.Desc()
	meta, _ := desc.Metadata["resource"].(map[string]any)
	uri, _ := meta["uri"].(string)
	template, _ := meta["template"].(string)
	handler := func(ctx context.Context, req *sdk.ReadResourceRequest) (*sdk.ReadResourceResult, error) {
		uri := req.Params.URI
		vars, err := r.ExtractVariables(uri)
		if err != nil {
			return nil, sdk.ResourceNotFoundError(uri)
		}
		out, err := r.Execute(withRequest(ctx, req.Session, nil), &ai.ResourceInput{URI: uri, Variables: vars})
		if err != nil {
			return nil, err
		}
		res := &sdk.ReadResourceResult{}
		for _, p := range out.Content {
			rc, err := resourceContents(uri, p)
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
		s.srv.AddResource(&sdk.Resource{URI: uri, Name: r.Name(), Description: desc.Description}, handler)
	case template != "":
		s.srv.AddResourceTemplate(&sdk.ResourceTemplate{URITemplate: template, Name: r.Name(), Description: desc.Description}, handler)
	default:
		return fmt.Errorf("mcp: resource %q has no URI or template", r.Name())
	}
	return nil
}

// resourceContents converts a part of a Genkit resource's content to MCP
// resource contents.
func resourceContents(uri string, p *ai.Part) (*sdk.ResourceContents, error) {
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
