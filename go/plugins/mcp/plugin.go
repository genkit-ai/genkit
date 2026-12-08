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
	"maps"
	"slices"
	"sync"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/core"
	sdk "github.com/modelcontextprotocol/go-sdk/mcp"
)

// provider is the name of the [MCP] plugin, which prefixes the registry names
// of the tools it resolves.
const provider = "mcp"

// MCP is a Genkit plugin that connects to MCP servers when Genkit starts and
// makes their tools Genkit tools that can be named anywhere a registered tool
// can: in a .prompt file, with [ai.ToolName], and in the Developer UI, which
// lists them. A tool's name is "mcp/" followed by its name for the model:
//
//	g := genkit.MustInit(ctx, genkit.WithPlugins(&mcp.MCP{
//		Servers: map[string]mcp.ServerConfig{
//			"fs": {Transport: mcp.Stdio("npx", "-y", "@modelcontextprotocol/server-filesystem", dir)},
//		},
//	}))
//	defer g.Close() // stops the servers
//
//	resp, err := genkit.Generate(ctx, g, ai.WithPrompt("..."), ai.WithTools(ai.ToolName("mcp/fs_read_text_file")))
//
// The model sees the tool as "fs_read_text_file". To give a generation all
// the tools of a server, pass its client, from [LookupClient], to
// [ai.WithTools].
//
// Init fails if a server cannot be reached. Genkit's Shutdown and Close
// close the connections.
type MCP struct {
	// Servers are the servers to connect to, by name. The name prefixes the
	// names of the server's tools (see [WithToolPrefix]).
	Servers map[string]ServerConfig

	mu      sync.Mutex
	clients map[string]*Client
	// tools holds each server's tools from the last listing, by their
	// registry names without the provider prefix, so that ResolveAction,
	// which cannot call the network, can build them.
	tools map[string]pluginTool
}

// ServerConfig configures the connection of the [MCP] plugin to a server.
type ServerConfig struct {
	// Transport reaches the server. Required.
	Transport Transport
	// Options configure the client.
	Options []ClientOption
}

type pluginTool struct {
	client *Client
	tool   *sdk.Tool
}

// Name returns "mcp".
func (m *MCP) Name() string { return provider }

// Init connects to the servers and lists their tools.
func (m *MCP) Init(ctx context.Context) ([]core.AnyAction, error) {
	m.mu.Lock()
	m.clients = map[string]*Client{}
	m.tools = map[string]pluginTool{}
	m.mu.Unlock()

	var (
		wg   sync.WaitGroup
		mu   sync.Mutex
		errs []error
	)
	for name, cfg := range m.Servers {
		wg.Go(func() {
			c, err := Connect(ctx, name, cfg.Transport, cfg.Options...)
			if err == nil {
				err = m.addClient(ctx, c)
			}
			if err != nil {
				mu.Lock()
				errs = append(errs, err)
				mu.Unlock()
			}
		})
	}
	wg.Wait()
	if err := errors.Join(errs...); err != nil {
		_ = m.Close()
		return nil, err
	}
	return nil, nil
}

// addClient adds c and lists its tools. If it cannot, it closes c.
func (m *MCP) addClient(ctx context.Context, c *Client) error {
	m.mu.Lock()
	if _, ok := m.clients[c.name]; ok {
		m.mu.Unlock()
		c.Close()
		return fmt.Errorf("mcp: a server named %q is already connected", c.name)
	}
	m.clients[c.name] = c
	m.mu.Unlock()
	if _, err := m.listClientTools(ctx, c); err != nil {
		m.mu.Lock()
		if m.clients[c.name] == c {
			delete(m.clients, c.name)
		}
		m.mu.Unlock()
		c.Close()
		return err
	}
	return nil
}

// Connect connects to another server while the program runs and returns its
// client, as a server of [MCP.Servers] is at Init.
func (m *MCP) Connect(ctx context.Context, name string, transport Transport, opts ...ClientOption) (*Client, error) {
	c, err := Connect(ctx, name, transport, opts...)
	if err != nil {
		return nil, err
	}
	if err := m.addClient(ctx, c); err != nil {
		return nil, err
	}
	return c, nil
}

// Disconnect closes the connection to the server named name. Its tools are
// no longer resolved by name; one that was already resolved stays registered
// and fails with [ErrClosed] when called.
func (m *MCP) Disconnect(name string) error {
	m.mu.Lock()
	c, ok := m.clients[name]
	delete(m.clients, name)
	maps.DeleteFunc(m.tools, func(_ string, t pluginTool) bool { return t.client == c })
	m.mu.Unlock()
	if !ok {
		return fmt.Errorf("mcp: no server named %q", name)
	}
	return c.Close()
}

// Client returns the client of the server named name, or nil if there is
// none.
func (m *MCP) Client(name string) *Client {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.clients[name]
}

// Clients returns the clients of the connected servers, ordered by name.
func (m *MCP) Clients() []*Client {
	m.mu.Lock()
	defer m.mu.Unlock()
	names := slices.Sorted(maps.Keys(m.clients))
	out := make([]*Client, len(names))
	for i, n := range names {
		out[i] = m.clients[n]
	}
	return out
}

// Close closes the connections to all servers.
func (m *MCP) Close() error {
	m.mu.Lock()
	clients := m.clients
	m.clients = map[string]*Client{}
	m.tools = map[string]pluginTool{}
	m.mu.Unlock()
	var errs []error
	for _, c := range clients {
		errs = append(errs, c.Close())
	}
	return errors.Join(errs...)
}

// ListActions lists the tools of the connected servers.
func (m *MCP) ListActions(ctx context.Context) ([]core.ActionDesc, error) {
	var (
		descs []core.ActionDesc
		errs  []error
	)
	for _, c := range m.Clients() {
		tools, err := m.listClientTools(ctx, c)
		if err != nil {
			errs = append(errs, err)
			continue
		}
		for name, t := range tools {
			descs = append(descs, c.newTool(core.NewName(provider, name), t).(core.AnyAction).Desc())
		}
	}
	return descs, errors.Join(errs...)
}

// listClientTools lists the tools of c that its filters accept, by their
// registry names without the provider prefix, and remembers them for
// ResolveAction. It fails, and remembers nothing new, if a tool's name is
// that of another server's tool.
func (m *MCP) listClientTools(ctx context.Context, c *Client) (map[string]*sdk.Tool, error) {
	named, err := c.namedTools(ctx, nil)
	if err != nil {
		return nil, err
	}
	tools := make(map[string]*sdk.Tool, len(named))
	for _, t := range named {
		tools[t.name] = t.tool
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.clients[c.name] != c {
		return tools, nil
	}
	for name, t := range tools {
		if other, ok := m.tools[name]; ok && other.client != c {
			return nil, fmt.Errorf("mcp: tool %q of server %q and tool %q of server %q have the same name %q; set a tool prefix", t.Name, c.name, other.tool.Name, other.client.name, name)
		}
	}
	maps.DeleteFunc(m.tools, func(_ string, t pluginTool) bool { return t.client == c })
	for name, t := range tools {
		m.tools[name] = pluginTool{client: c, tool: t}
	}
	return tools, nil
}

// ResolveAction builds the tool named id from the last listing.
func (m *MCP) ResolveAction(atype core.ActionType, id string) core.AnyAction {
	if atype != core.ActionTypeToolV2 && atype != core.ActionTypeTool {
		return nil
	}
	m.mu.Lock()
	t, ok := m.tools[id]
	m.mu.Unlock()
	if !ok {
		return nil
	}
	return t.client.newTool(core.NewName(provider, id), t.tool).(core.AnyAction)
}

// LookupClient returns the client of the server named name that the [MCP]
// plugin of g connected to, or nil if there is none.
func LookupClient(g *genkit.Genkit, name string) *Client {
	m, ok := genkit.LookupPlugin(g, provider).(*MCP)
	if !ok {
		return nil
	}
	return m.Client(name)
}
