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
	"io"
	"maps"
	"net/http"
	"os"
	"os/exec"
	"slices"

	"github.com/modelcontextprotocol/go-sdk/auth"
	sdk "github.com/modelcontextprotocol/go-sdk/mcp"
)

// Transport connects a client to an MCP server. [Stdio], [Command], [HTTP],
// and [SSE] build the common ones; any transport of the official SDK works
// too, such as an in-memory transport in tests or a custom one over a
// websocket.
//
// A client connects again after its connection is lost, so a transport must
// support more than one Connect call. The transports of this package do: a
// stdio transport starts a new server process each time.
type Transport = sdk.Transport

// OAuthHandler authorizes HTTP requests according to the MCP authorization
// specification (see the official SDK's auth package).
type OAuthHandler = auth.OAuthHandler

// StdioTransport starts a local MCP server process and talks to it over its
// standard input and output. Build one with [Stdio] and refine it with
// [StdioTransport.WithEnv], [StdioTransport.WithDir], or
// [StdioTransport.WithStderr]. Each method returns a copy, so a base transport
// can be shared safely.
type StdioTransport struct {
	command string
	args    []string
	env     []string
	dir     string
	stderr  io.Writer
}

// Stdio returns a transport that starts command with args as a local server
// process and talks to it over its standard input and output. The process
// inherits the environment and working directory of this one, and its
// standard error goes to this process's standard error, where servers log.
//
//	mcp.Stdio("npx", "-y", "@modelcontextprotocol/server-filesystem", dir)
//	mcp.Stdio("uvx", "mcp-server-git").WithDir(repo).WithEnv("GIT_PAGER", "cat")
//
// For full control over [exec.Cmd] (such as clearing the parent environment
// or setting process attributes), use [Command].
func Stdio(command string, args ...string) *StdioTransport {
	return &StdioTransport{
		command: command,
		args:    slices.Clone(args),
		stderr:  os.Stderr,
	}
}

// WithEnv returns a copy of t that sets key=value in the child process
// environment on top of [os.Environ]. Repeating the call adds more variables.
func (t *StdioTransport) WithEnv(key, value string) *StdioTransport {
	cp := *t
	cp.env = append(slices.Clone(t.env), key+"="+value)
	return &cp
}

// WithDir returns a copy of t that runs the server process in dir.
func (t *StdioTransport) WithDir(dir string) *StdioTransport {
	cp := *t
	cp.dir = dir
	return &cp
}

// WithStderr returns a copy of t that writes the server process's standard
// error to w. Pass nil to discard it (as [exec.Cmd] does).
func (t *StdioTransport) WithStderr(w io.Writer) *StdioTransport {
	cp := *t
	cp.stderr = w
	return &cp
}

// Connect implements [Transport]. It starts a fresh process on each call so
// that the client can restart a server that exited.
func (t *StdioTransport) Connect(ctx context.Context) (sdk.Connection, error) {
	cmd := exec.Command(t.command, t.args...)
	cmd.Dir = t.dir
	cmd.Stderr = t.stderr
	if len(t.env) > 0 {
		cmd.Env = append(os.Environ(), t.env...)
	}
	return (&sdk.CommandTransport{Command: cmd}).Connect(ctx)
}

// Command returns a transport that runs the command newCmd builds as a local
// server process, like [Stdio]. newCmd is called for each connection, so that
// the client can restart a server that exited; it must return a command that
// has not been started.
//
//	mcp.Command(func() *exec.Cmd {
//		cmd := exec.Command("uvx", "mcp-server-git")
//		cmd.Dir = repo
//		cmd.Env = append(os.Environ(), "GIT_PAGER=cat")
//		cmd.Stderr = os.Stderr
//		return cmd
//	})
func Command(newCmd func() *exec.Cmd) Transport {
	return &commandTransport{newCmd: newCmd}
}

type commandTransport struct {
	newCmd func() *exec.Cmd
}

func (t *commandTransport) Connect(ctx context.Context) (sdk.Connection, error) {
	return (&sdk.CommandTransport{Command: t.newCmd()}).Connect(ctx)
}

// HTTPOption configures an [HTTP] transport.
type HTTPOption interface {
	applyHTTP(*httpOptions)
}

// SSEOption configures an [SSE] transport.
type SSEOption interface {
	applySSE(*httpOptions)
}

// HTTPClientOption configures the HTTP client shared by [HTTP] and [SSE]
// transports: headers, bearer tokens, and custom [http.Client] instances.
type HTTPClientOption interface {
	HTTPOption
	SSEOption
}

type httpOptions struct {
	client               *http.Client
	headers              http.Header
	bearerToken          string
	hasBearerToken       bool
	headerFuncs          []func(context.Context) (http.Header, error)
	tokenFunc            func(context.Context) (string, error)
	oauth                OAuthHandler
	disableStandaloneSSE bool
	maxRetries           int
	hasMaxRetries        bool
}

type httpOptionFunc func(*httpOptions)

func (f httpOptionFunc) applyHTTP(o *httpOptions) { f(o) }

type httpClientOptionFunc func(*httpOptions)

func (f httpClientOptionFunc) applyHTTP(o *httpOptions) { f(o) }
func (f httpClientOptionFunc) applySSE(o *httpOptions)  { f(o) }

// WithHeader adds a header to every request the transport sends. Repeating
// the option adds values.
func WithHeader(key, value string) HTTPClientOption {
	return httpClientOptionFunc(func(o *httpOptions) {
		if o.headers == nil {
			o.headers = http.Header{}
		}
		o.headers.Add(key, value)
	})
}

// WithHeaderFunc calls fn on every HTTP request to supply dynamic headers
// derived from the request context, such as per-user credentials or trace
// headers. Headers returned by fn are set on the request, replacing any static
// value for the same key. Repeating the option calls each function in order.
func WithHeaderFunc(fn func(ctx context.Context) (http.Header, error)) HTTPClientOption {
	return httpClientOptionFunc(func(o *httpOptions) {
		if fn != nil {
			o.headerFuncs = append(o.headerFuncs, fn)
		}
	})
}

// WithBearerToken sends token in the Authorization header of every request.
// For tokens that expire or vary per user, use [WithBearerTokenFunc],
// [WithOAuth], or a client from [WithHTTPClient] that refreshes them.
func WithBearerToken(token string) HTTPClientOption {
	return httpClientOptionFunc(func(o *httpOptions) {
		o.bearerToken = token
		o.hasBearerToken = true
	})
}

// WithBearerTokenFunc calls fn on every HTTP request to supply a bearer token
// from the request context, for multi-tenant apps or expiring tokens. An empty
// token leaves the Authorization header untouched.
func WithBearerTokenFunc(fn func(ctx context.Context) (string, error)) HTTPClientOption {
	return httpClientOptionFunc(func(o *httpOptions) { o.tokenFunc = fn })
}

// WithHTTPClient sends requests with client rather than [http.DefaultClient].
// Leave its Timeout unset: it bounds the whole response, which for a
// streaming tool call is the whole call. Bound calls with their context or
// [WithToolTimeout] instead.
func WithHTTPClient(client *http.Client) HTTPClientOption {
	return httpClientOptionFunc(func(o *httpOptions) { o.client = client })
}

// WithOAuth authorizes requests with handler, which gets and refreshes
// tokens, as the MCP authorization spec describes. The SDK's
// auth.NewAuthorizationCodeHandler implements the authorization code flow.
func WithOAuth(handler OAuthHandler) HTTPOption {
	return httpOptionFunc(func(o *httpOptions) { o.oauth = handler })
}

// WithDisableStandaloneSSE disables the persistent GET SSE stream that
// Streamable HTTP opens for server-initiated notifications. Use it for
// stateless servers or proxies that reject GET requests or drop idle streams.
func WithDisableStandaloneSSE() HTTPOption {
	return httpOptionFunc(func(o *httpOptions) { o.disableStandaloneSSE = true })
}

// WithMaxRetries sets the maximum number of reconnect attempts for Streamable
// HTTP. A negative value disables retries; zero uses the SDK default (5).
func WithMaxRetries(n int) HTTPOption {
	return httpOptionFunc(func(o *httpOptions) {
		o.maxRetries = n
		o.hasMaxRetries = true
	})
}

func newHTTPOptions(opts []HTTPOption) *httpOptions {
	o := &httpOptions{}
	for _, opt := range opts {
		if opt != nil {
			opt.applyHTTP(o)
		}
	}
	return o
}

func newSSEOptions(opts []SSEOption) *httpOptions {
	o := &httpOptions{}
	for _, opt := range opts {
		if opt != nil {
			opt.applySSE(o)
		}
	}
	return o
}

// httpClient returns the client to send requests with: the configured one,
// wrapped to add static and dynamic headers.
func (o *httpOptions) httpClient() *http.Client {
	if len(o.headers) == 0 && !o.hasBearerToken && len(o.headerFuncs) == 0 && o.tokenFunc == nil {
		return o.client
	}
	base := o.client
	if base == nil {
		base = http.DefaultClient
	}
	c := *base
	next := c.Transport
	if next == nil {
		next = http.DefaultTransport
	}
	c.Transport = &headerTransport{
		headers:        o.headers,
		bearerToken:    o.bearerToken,
		hasBearerToken: o.hasBearerToken,
		headerFuncs:    o.headerFuncs,
		tokenFunc:      o.tokenFunc,
		next:           next,
	}
	return &c
}

// headerTransport adds static and per-request headers to each request it sends.
type headerTransport struct {
	headers        http.Header
	bearerToken    string
	hasBearerToken bool
	headerFuncs    []func(context.Context) (http.Header, error)
	tokenFunc      func(context.Context) (string, error)
	next           http.RoundTripper
}

func (t *headerTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	req = req.Clone(req.Context())
	for k, vals := range maps.All(t.headers) {
		for _, v := range vals {
			req.Header.Add(k, v)
		}
	}
	if t.hasBearerToken {
		req.Header.Set("Authorization", "Bearer "+t.bearerToken)
	}
	for _, fn := range t.headerFuncs {
		h, err := fn(req.Context())
		if err != nil {
			return nil, err
		}
		for k, vals := range maps.All(h) {
			req.Header[k] = slices.Clone(vals)
		}
	}
	if t.tokenFunc != nil {
		token, err := t.tokenFunc(req.Context())
		if err != nil {
			return nil, err
		}
		if token != "" {
			req.Header.Set("Authorization", "Bearer "+token)
		}
	}
	return t.next.RoundTrip(req)
}

// HTTP returns a transport that talks to the MCP server at url over the
// Streamable HTTP transport of the MCP spec.
//
//	mcp.HTTP("https://api.githubcopilot.com/mcp/", mcp.WithBearerToken(token))
func HTTP(url string, opts ...HTTPOption) Transport {
	o := newHTTPOptions(opts)
	tr := &sdk.StreamableClientTransport{
		Endpoint:             url,
		HTTPClient:           o.httpClient(),
		OAuthHandler:         o.oauth,
		DisableStandaloneSSE: o.disableStandaloneSSE,
	}
	if o.hasMaxRetries {
		tr.MaxRetries = o.maxRetries
	}
	return tr
}

// SSE returns a transport that talks to the MCP server at url over the
// HTTP+SSE transport of MCP spec 2024-11-05, for servers that do not support
// Streamable HTTP yet. Prefer [HTTP].
func SSE(url string, opts ...SSEOption) Transport {
	o := newSSEOptions(opts)
	return &sdk.SSEClientTransport{
		Endpoint:   url,
		HTTPClient: o.httpClient(),
	}
}
