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
	"errors"
	"fmt"
	"log/slog"
	"slices"
	"sync"
	"time"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/logger"
	sdk "github.com/modelcontextprotocol/go-sdk/mcp"
)

// The MCP types that appear in this package's API, so that most programs need
// not import the SDK, whose package is also named mcp.
type (
	// Tool is a tool an MCP server offers.
	Tool = sdk.Tool
	// CallToolResult is the result of an MCP tool call.
	CallToolResult = sdk.CallToolResult
	// ElicitParams is an MCP server's request for input from the user.
	ElicitParams = sdk.ElicitParams
	// ElicitResult is the user's answer to an [ElicitParams].
	ElicitResult = sdk.ElicitResult
	// Implementation names an MCP client or server and its version.
	Implementation = sdk.Implementation
	// ClientSession is an active SDK client session with an MCP server.
	ClientSession = sdk.ClientSession
)

// ErrClosed is returned by the methods of a [Client] after [Client.Close].
var ErrClosed = errors.New("mcp: client is closed")

// Client is a connection to one MCP server. It turns the server's tools,
// prompts, and resources into Genkit ones. It is both an [genkit.Toolset] and an
// [genkit.ResourceSet], so it can be passed directly to [genkit.WithTools] and
// [genkit.WithResources]:
//
//	fs, err := mcp.Connect(ctx, "fs", mcp.Stdio("npx", "-y", "@modelcontextprotocol/server-filesystem", dir))
//	if err != nil {
//		return err
//	}
//	defer fs.Close()
//
//	resp, err := genkit.Generate(ctx, g, genkit.WithPrompt("What is in notes.txt?"), genkit.WithTools(fs))
//
// A Client is safe for concurrent use. When its connection is lost, for
// example because a server process exited, the next call connects again; the
// call that found the connection lost fails.
type Client struct {
	// toolset and resourceSet make Client an [genkit.ToolArg] and [genkit.ResourceArg].
	// Their exported methods are shadowed by Client's own.
	toolset
	resourceSet

	name      string
	transport Transport
	opts      *clientOptions
	sdkClient *sdk.Client

	// plugin is non-nil when this client is managed by an [MCP] plugin.
	plugin *MCP

	mu      sync.Mutex
	session *sdk.ClientSession
	// connecting is the connection attempt in progress, if any. It runs
	// without mu, so that a slow server holds up only the calls that need
	// the connection, and never Close.
	connecting *connectAttempt
	closed     bool
	// tools caches the server's tools while the server notifies changes to
	// them or while toolsExpiry has not passed; nil when nothing is cached.
	tools       []*sdk.Tool
	toolsExpiry time.Time
	// toolsChanges counts the server's notices that its tools changed, so
	// that a list fetched before a notice is not kept.
	toolsChanges uint64

	progress progressRoutes
	subs     subscriptions
}

type (
	toolset     = genkit.Toolset
	resourceSet = genkit.ResourceSet
)

var (
	_ genkit.Toolset     = (*Client)(nil)
	_ genkit.ResourceSet = (*Client)(nil)
)

// NewClient constructs a [Client] for the MCP server that transport reaches
// without connecting yet. The client connects lazily on first use (such as
// [Client.Tools], [Client.Tool], or [Client.GetPrompt]). Use [Connect] to
// connect eagerly and fail fast when the server is unreachable.
//
// The client owns its connection once established: call [Client.Close] when
// done with it.
func NewClient(name string, transport Transport, opts ...ClientOption) (*Client, error) {
	return newClient(name, transport, opts, nil)
}

// Connect connects to the MCP server that transport reaches and returns a
// client for it. name identifies the server: it prefixes the names of the
// server's tools (see [WithToolPrefix]) and appears in errors and logs.
// Connect fails when the server cannot be started or reached, or rejects the
// connection.
//
// The client owns the connection: call [Client.Close] when done with it.
func Connect(ctx context.Context, name string, transport Transport, opts ...ClientOption) (*Client, error) {
	c, err := newClient(name, transport, opts, nil)
	if err != nil {
		return nil, err
	}
	if _, err := c.connectedSession(ctx); err != nil {
		return nil, err
	}
	return c, nil
}

func newClient(name string, transport Transport, opts []ClientOption, plugin *MCP) (*Client, error) {
	if name == "" {
		return nil, errors.New("mcp: a server name is required")
	}
	if transport == nil {
		return nil, fmt.Errorf("mcp: server %q: a transport is required", name)
	}
	o := &clientOptions{}
	for _, opt := range opts {
		if opt != nil {
			opt.applyClient(o)
		}
	}
	c := &Client{name: name, transport: transport, opts: o, plugin: plugin}
	c.sdkClient = sdk.NewClient(o.implementation(), c.sdkOptions())
	return c, nil
}

// sdkOptions returns the options of the SDK client: the handlers of what the
// server sends.
func (c *Client) sdkOptions() *sdk.ClientOptions {
	o := c.opts
	so := &sdk.ClientOptions{
		// Explicitly empty so the SDK does not advertise the deprecated
		// "roots" capability by default.
		Capabilities: &sdk.ClientCapabilities{},
		ToolListChangedHandler: func(ctx context.Context, _ *sdk.ToolListChangedRequest) {
			c.mu.Lock()
			c.tools = nil
			c.toolsExpiry = time.Time{}
			c.toolsChanges++
			c.mu.Unlock()
			if c.plugin != nil {
				go c.plugin.refreshClient(context.WithoutCancel(ctx), c)
			}
		},
		ResourceUpdatedHandler: func(ctx context.Context, req *sdk.ResourceUpdatedNotificationRequest) {
			c.subs.notify(ctx, req.Params.URI)
		},
		ProgressNotificationHandler: func(ctx context.Context, req *sdk.ProgressNotificationClientRequest) {
			c.progress.notify(req.Params)
		},
		LoggingMessageHandler: func(ctx context.Context, req *sdk.LoggingMessageRequest) {
			c.logServerMessage(ctx, req.Params)
		},
	}
	if o.elicit != nil || o.elicitInterrupts {
		so.ElicitationHandler = func(ctx context.Context, req *sdk.ElicitRequest) (*sdk.ElicitResult, error) {
			return c.elicit(ctx, req.Params)
		}
		if o.urlElicitation {
			so.Capabilities.Elicitation = &sdk.ElicitationCapabilities{
				Form: &sdk.FormElicitationCapabilities{},
				URL:  &sdk.URLElicitationCapabilities{},
			}
		}
	}
	if o.elicitInterrupts {
		// Input requests are handled by the client itself, so that an
		// elicitation can interrupt the tool call (see callTool).
		so.MultiRoundTrip = &sdk.MultiRoundTripOptions{Disabled: true}
	}
	for _, fn := range o.sdkOpts {
		fn(so)
	}
	return so
}

// Name returns the name of the server.
func (c *Client) Name() string { return c.name }

// Session returns the SDK session of the client, connecting if the
// connection was lost or not yet established, for what this package does not
// cover. Do not close it: close the client.
func (c *Client) Session(ctx context.Context) (*ClientSession, error) {
	return c.connectedSession(ctx)
}

// Instructions returns the instructions the server gave for using it, if any,
// for example to add to a system prompt.
func (c *Client) Instructions(ctx context.Context) (string, error) {
	s, err := c.connectedSession(ctx)
	if err != nil {
		return "", err
	}
	if res := s.InitializeResult(); res != nil {
		return res.Instructions, nil
	}
	return "", nil
}

// InvalidateTools clears the client's cached tool list so the next call
// fetches tools from the server again.
func (c *Client) InvalidateTools() {
	c.mu.Lock()
	c.tools = nil
	c.toolsExpiry = time.Time{}
	c.toolsChanges++
	c.mu.Unlock()
}

// Close closes the connection to the server; for a server process, it stops
// the process. It cancels any connection attempt in progress without waiting
// for it, and closes that connection if it finishes anyway. Close is
// idempotent.
func (c *Client) Close() error {
	c.mu.Lock()
	s := c.session
	var cancelDial context.CancelFunc
	if c.connecting != nil {
		cancelDial = c.connecting.cancel
	}
	c.session = nil
	c.closed = true
	c.tools = nil
	c.toolsExpiry = time.Time{}
	c.mu.Unlock()
	if cancelDial != nil {
		cancelDial()
	}
	if s == nil {
		return nil
	}
	if err := s.Close(); err != nil && !errors.Is(err, sdk.ErrConnectionClosed) {
		return fmt.Errorf("mcp: server %q: %w", c.name, err)
	}
	return nil
}

// connectAttempt is a connection attempt that calls wait for.
type connectAttempt struct {
	done   chan struct{}
	cancel context.CancelFunc
	// err is the attempt's error, set before done is closed.
	err error
	// abandoned reports that the attempt failed because the context of the
	// call that made it ended, so a call that still waits tries again.
	abandoned bool
}

// connectedSession returns the session with the server, connecting when there
// is none. Calls that need a connection while one is being made wait for it.
func (c *Client) connectedSession(ctx context.Context) (*sdk.ClientSession, error) {
	for {
		c.mu.Lock()
		switch {
		case c.closed:
			c.mu.Unlock()
			return nil, ErrClosed
		case c.session != nil:
			s := c.session
			c.mu.Unlock()
			return s, nil
		case c.connecting != nil:
			a := c.connecting
			c.mu.Unlock()
			select {
			case <-a.done:
			case <-ctx.Done():
				return nil, fmt.Errorf("mcp: connect to server %q: %w", c.name, ctx.Err())
			}
			if a.err != nil && !a.abandoned {
				return nil, a.err
			}
			continue
		}
		dialCtx, cancel := context.WithCancel(ctx)
		a := &connectAttempt{done: make(chan struct{}), cancel: cancel}
		c.connecting = a
		c.mu.Unlock()
		return c.connect(ctx, dialCtx, a)
	}
}

// connect makes the connection attempt a, which connectedSession started.
func (c *Client) connect(callerCtx, dialCtx context.Context, a *connectAttempt) (*sdk.ClientSession, error) {
	defer a.cancel()
	defer close(a.done)
	s, err := c.sdkClient.Connect(dialCtx, c.transport, nil)
	c.mu.Lock()
	c.connecting = nil
	closed := c.closed
	if err == nil && !closed {
		c.session = s
		c.tools = nil
		c.toolsExpiry = time.Time{}
	}
	c.mu.Unlock()
	switch {
	case closed:
		if s != nil {
			_ = s.Close()
		}
		a.err = ErrClosed
		return nil, ErrClosed
	case err != nil:
		a.err = fmt.Errorf("mcp: connect to server %q: %w", c.name, err)
		a.abandoned = callerCtx.Err() != nil
		return nil, a.err
	}
	c.resubscribe(dialCtx, s)
	bgCtx := context.WithoutCancel(callerCtx)
	go func() {
		// Forget the session when its connection ends, so that the next
		// call connects again.
		err := s.Wait()
		c.mu.Lock()
		lost := c.session == s
		if lost {
			c.session = nil
			c.tools = nil
			c.toolsExpiry = time.Time{}
		}
		c.mu.Unlock()
		if lost {
			logger.Warn(bgCtx, "MCP server connection lost; reconnecting on next use", "server", c.name, "error", err)
		}
	}()
	return s, nil
}

// dropSession forgets s after a call on it found its connection closed.
func (c *Client) dropSession(s *sdk.ClientSession, err error) {
	if !errors.Is(err, sdk.ErrConnectionClosed) {
		return
	}
	c.mu.Lock()
	if c.session == s {
		c.session = nil
		c.tools = nil
		c.toolsExpiry = time.Time{}
	}
	c.mu.Unlock()
}

// serverCaps returns the capabilities the server declared.
func serverCaps(s *sdk.ClientSession) *sdk.ServerCapabilities {
	if res := s.InitializeResult(); res != nil && res.Capabilities != nil {
		return res.Capabilities
	}
	return &sdk.ServerCapabilities{}
}

// logServerMessage logs a message the server sent at the level it gave.
func (c *Client) logServerMessage(ctx context.Context, p *sdk.LoggingMessageParams) {
	level := slog.LevelInfo
	switch p.Level {
	case "debug":
		level = slog.LevelDebug
	case "notice", "info":
		level = slog.LevelInfo
	case "warning":
		level = slog.LevelWarn
	case "error", "critical", "alert", "emergency":
		level = slog.LevelError
	}
	attrs := []any{"server", c.name, "data", p.Data}
	if p.Logger != "" {
		attrs = append(attrs, "logger", p.Logger)
	}
	logger.FromContext(ctx).Log(ctx, level, "MCP server log message", attrs...)
}

// ToolFilter reports whether a tool of an MCP server is offered to models.
// ctx is that of the generation, so the filter can depend on its caller.
type ToolFilter func(ctx context.Context, tool *Tool) bool

// AllowTools returns a [ToolFilter] that offers only the tools named, by
// their names on the server.
func AllowTools(names ...string) ToolFilter {
	return func(_ context.Context, t *Tool) bool { return slices.Contains(names, t.Name) }
}

// DenyTools returns a [ToolFilter] that offers every tool but those named, by
// their names on the server.
func DenyTools(names ...string) ToolFilter {
	return func(_ context.Context, t *Tool) bool { return !slices.Contains(names, t.Name) }
}

// ClientOption configures a [Client].
type ClientOption interface {
	applyClient(*clientOptions)
}

type clientOptions struct {
	prefix           *string
	filter           ToolFilter
	result           ToolResultFunc
	elicit           ElicitationHandler
	elicitInterrupts bool
	urlElicitation   bool
	meta             func(context.Context) map[string]any
	impl             *Implementation
	trustHints       bool
	toolCache        time.Duration
	hasToolCache     bool
	toolTimeout      time.Duration
	sdkOpts          []func(*sdk.ClientOptions)
}

func (o *clientOptions) implementation() *Implementation {
	if o.impl != nil {
		return o.impl
	}
	return &Implementation{Name: "genkit", Version: "v2"}
}

type clientOptionFunc func(*clientOptions)

func (f clientOptionFunc) applyClient(o *clientOptions) { f(o) }

// WithToolFilter offers models only the tools of the server that filter
// accepts. Repeating the option offers the tools every filter accepts.
//
//	mcp.WithToolFilter(mcp.AllowTools("read_text_file", "list_directory"))
func WithToolFilter(filter ToolFilter) ClientOption {
	return clientOptionFunc(func(o *clientOptions) {
		if filter == nil {
			return
		}
		if prev := o.filter; prev != nil {
			o.filter = func(ctx context.Context, t *Tool) bool { return prev(ctx, t) && filter(ctx, t) }
			return
		}
		o.filter = filter
	})
}

// WithToolPrefix sets the prefix of the Genkit names of the server's tools.
// It defaults to the server name and an underscore, as in "fs_read_file", so
// that the tools of different servers do not collide; pass "" to use the
// tools' own names. Names are then made safe for every model provider: other
// characters than letters, digits, "_", and "-" become "_", and names longer
// than 64 characters are shortened.
func WithToolPrefix(prefix string) ClientOption {
	return clientOptionFunc(func(o *clientOptions) { o.prefix = &prefix })
}

// WithTrustedHints records [genkit.ToolHints] under [genkit.ToolHintsMetadataKey] on
// each server tool's metadata from its MCP annotations, such as readOnlyHint,
// so that middleware that reads hints, like ToolApproval with AllowReadOnly,
// acts on them. Use it only for a server you trust: annotations are what the
// server says about its tools, and a server could mark a tool that deletes
// data as read-only. Without it, the annotations are only in the tool's
// metadata, under "mcp".
func WithTrustedHints() ClientOption {
	return clientOptionFunc(func(o *clientOptions) { o.trustHints = true })
}

// WithToolResult sets how the results of the server's tools become Genkit
// tool responses: [ContentResult], the default, [StructuredResult],
// [RawResult], or a function of your own.
func WithToolResult(fn ToolResultFunc) ClientOption {
	return clientOptionFunc(func(o *clientOptions) { o.result = fn })
}

// WithToolCache configures how long the client caches the server's tool list.
// By default, the client caches indefinitely when the server advertises
// list_changed notifications, and otherwise honors any Cacheable TTL returned
// by the server. A positive ttl caches the tool list for up to ttl (even on
// stateless servers that do not send list_changed or a TTL); a negative ttl
// disables caching altogether.
func WithToolCache(ttl time.Duration) ClientOption {
	return clientOptionFunc(func(o *clientOptions) {
		o.toolCache = ttl
		o.hasToolCache = true
	})
}

// WithToolTimeout sets a per-call timeout for each MCP tool invocation. A
// non-positive duration leaves calls bounded only by the caller's context.
func WithToolTimeout(d time.Duration) ClientOption {
	return clientOptionFunc(func(o *clientOptions) { o.toolTimeout = d })
}

// WithRequestMeta adds the metadata fn returns to the _meta of each request
// to the server: tool calls, prompt fetches, and resource reads. ctx is the
// request's, so fn can pass on, for example, a trace or tenant ID.
func WithRequestMeta(fn func(ctx context.Context) map[string]any) ClientOption {
	return clientOptionFunc(func(o *clientOptions) { o.meta = fn })
}

// WithClientInfo sets the name and version the client gives the server. It
// defaults to "genkit".
func WithClientInfo(impl *Implementation) ClientOption {
	return clientOptionFunc(func(o *clientOptions) { o.impl = impl })
}

// WithSDKClientOptions customizes the underlying official SDK's
// [sdk.ClientOptions] before the client is created, for capabilities or
// features not covered directly by this package (such as MCP extensions,
// keepalive, or future protocol options). Repeating the option applies each
// function in order.
func WithSDKClientOptions(fn func(*sdk.ClientOptions)) ClientOption {
	return clientOptionFunc(func(o *clientOptions) {
		if fn != nil {
			o.sdkOpts = append(o.sdkOpts, fn)
		}
	})
}

// meta returns the _meta to send with a request.
func (c *Client) meta(ctx context.Context) sdk.Meta {
	if c.opts.meta == nil {
		return nil
	}
	return c.opts.meta(ctx)
}
