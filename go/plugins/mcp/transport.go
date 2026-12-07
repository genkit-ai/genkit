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
	"maps"
	"net/http"
	"os"
	"os/exec"

	"github.com/modelcontextprotocol/go-sdk/auth"
	sdk "github.com/modelcontextprotocol/go-sdk/mcp"
)

// Transport connects a client to an MCP server. [Stdio], [HTTP], and [SSE]
// build the common ones; any transport of the official SDK works too, such as
// an in-memory transport in tests or a custom one over a websocket.
//
// A client connects again after its connection is lost, so a transport must
// support more than one Connect call. The transports of this package do: a
// stdio transport starts a new server process each time.
type Transport = sdk.Transport

// Stdio returns a transport that starts command with args as a local server
// process and talks to it over its standard input and output. The process
// inherits the environment and working directory of this one, and its
// standard error goes to this process's standard error, where servers log.
//
//	mcp.Stdio("npx", "-y", "@modelcontextprotocol/server-filesystem", dir)
//
// To set the environment or working directory, use [Command].
func Stdio(command string, args ...string) Transport {
	return Command(func() *exec.Cmd {
		cmd := exec.Command(command, args...)
		cmd.Stderr = os.Stderr
		return cmd
	})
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

// HTTPOption configures an [HTTP] or [SSE] transport.
type HTTPOption interface {
	applyHTTP(*httpOptions)
}

type httpOptions struct {
	client  *http.Client
	headers http.Header
	oauth   auth.OAuthHandler
}

type httpOptionFunc func(*httpOptions)

func (f httpOptionFunc) applyHTTP(o *httpOptions) { f(o) }

// WithHeader adds a header to every request the transport sends. Repeating
// the option adds values.
func WithHeader(key, value string) HTTPOption {
	return httpOptionFunc(func(o *httpOptions) {
		if o.headers == nil {
			o.headers = http.Header{}
		}
		o.headers.Add(key, value)
	})
}

// WithBearerToken sends token in the Authorization header of every request.
// For tokens that expire, use [WithOAuth] or a client from [WithHTTPClient]
// that refreshes them.
func WithBearerToken(token string) HTTPOption {
	return httpOptionFunc(func(o *httpOptions) {
		if o.headers == nil {
			o.headers = http.Header{}
		}
		o.headers.Set("Authorization", "Bearer "+token)
	})
}

// WithHTTPClient sends requests with client rather than [http.DefaultClient].
// Leave its Timeout unset: it bounds the whole response, which for a
// streaming tool call is the whole call. Bound calls with their context
// instead.
func WithHTTPClient(client *http.Client) HTTPOption {
	return httpOptionFunc(func(o *httpOptions) { o.client = client })
}

// WithOAuth authorizes requests with handler, which gets and refreshes
// tokens, as the MCP authorization spec describes. The SDK's
// auth.NewAuthorizationCodeHandler implements the authorization code flow. It
// applies to [HTTP] only: the SSE transport does not support it.
func WithOAuth(handler auth.OAuthHandler) HTTPOption {
	return httpOptionFunc(func(o *httpOptions) { o.oauth = handler })
}

func newHTTPOptions(opts []HTTPOption) *httpOptions {
	o := &httpOptions{}
	for _, opt := range opts {
		opt.applyHTTP(o)
	}
	return o
}

// httpClient returns the client to send requests with: the configured one,
// wrapped to add the configured headers.
func (o *httpOptions) httpClient() *http.Client {
	if len(o.headers) == 0 {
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
	c.Transport = &headerTransport{headers: o.headers, next: next}
	return &c
}

// headerTransport adds headers to each request it sends.
type headerTransport struct {
	headers http.Header
	next    http.RoundTripper
}

func (t *headerTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	req = req.Clone(req.Context())
	for k, v := range maps.All(t.headers) {
		req.Header[k] = append(req.Header[k], v...)
	}
	return t.next.RoundTrip(req)
}

// HTTP returns a transport that talks to the MCP server at url over the
// Streamable HTTP transport of the MCP spec.
//
//	mcp.HTTP("https://api.githubcopilot.com/mcp/", mcp.WithBearerToken(token))
func HTTP(url string, opts ...HTTPOption) Transport {
	o := newHTTPOptions(opts)
	return &sdk.StreamableClientTransport{
		Endpoint:     url,
		HTTPClient:   o.httpClient(),
		OAuthHandler: o.oauth,
	}
}

// SSE returns a transport that talks to the MCP server at url over the
// HTTP+SSE transport of MCP spec 2024-11-05, for servers that do not support
// Streamable HTTP yet. Prefer [HTTP].
func SSE(url string, opts ...HTTPOption) Transport {
	o := newHTTPOptions(opts)
	return &sdk.SSEClientTransport{
		Endpoint:   url,
		HTTPClient: o.httpClient(),
	}
}
