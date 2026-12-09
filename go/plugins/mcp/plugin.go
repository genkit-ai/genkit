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
	"github.com/genkit-ai/genkit-go/v2/logger"
	sdk "github.com/modelcontextprotocol/go-sdk/mcp"
)

// provider is the name of the [MCP] plugin, which prefixes the registry names
// of the tools it resolves.
const provider = "mcp"

// MCP is a Genkit plugin that connects to MCP servers when Genkit starts and
// makes their tools Genkit tools that can be named anywhere a registered tool
// can: in a .prompt file, with [genkit.ToolName], and in the Developer UI, which
// lists them. A tool's name is "mcp/" followed by its name for the model:
//
//	mcpPlugin := &mcp.MCP{
//		Servers: map[string]mcp.ServerConfig{
//			"fs": {Transport: mcp.Stdio("npx", "-y", "@modelcontextprotocol/server-filesystem", dir)},
//		},
//	}
//	g := genkit.MustInit(ctx, genkit.WithPlugins(mcpPlugin))
//	defer g.Close() // stops the servers
//
//	resp, err := genkit.Generate(ctx, g, genkit.WithPrompt("..."), genkit.WithTools(genkit.ToolName("mcp/fs_read_text_file")))
//
// MCP is also an [genkit.Toolset] and an [genkit.ResourceSet]: pass the plugin itself
// to [genkit.WithTools] or [genkit.WithResources] to offer models all tools or
// resources of all connected servers, or pass one server's client from
// [LookupClient]. The model sees each tool without the "mcp/" prefix
// ("fs_read_text_file").
//
// The plugin registers tools only; use [LookupClient] to access a server's
// prompts ([Client.GetPrompt], [Client.PromptMessages]) and resources
// ([Client.Resources], [Client.ReadResource]).
//
// By default, Init fails if any server cannot be reached. Set [ServerConfig.Optional]
// to warn and keep starting when a server is unreachable, or [ServerConfig.Lazy]
// to defer connecting until first use. Genkit's Shutdown and Close stop all
// servers.
type MCP struct {
	// toolset and resourceSet make MCP an [genkit.ToolArg] and [genkit.ResourceArg].
	// Their exported methods are shadowed by MCP's own.
	toolset
	resourceSet

	// Servers are the servers to connect to, by name. The name prefixes the
	// names of the server's tools (see [WithToolPrefix]).
	Servers map[string]ServerConfig

	mu      sync.Mutex
	clients map[string]*Client
	// tools holds each server's tools from the last listing, by their
	// registry names without the provider prefix, so that ResolveAction,
	// which cannot call the network, can build them.
	tools map[string]pluginTool
	// resolved caches the action handle returned to Genkit's registry for a
	// given tool ID, so that Disconnect + Connect keeps the same action
	// identity and routes calls to the active client.
	resolved map[string]genkit.AnyTool
}

var (
	_ genkit.Toolset     = (*MCP)(nil)
	_ genkit.ResourceSet = (*MCP)(nil)
)

// ServerConfig configures the connection of the [MCP] plugin to a server.
type ServerConfig struct {
	// Transport reaches the server. Required.
	Transport Transport
	// Options configure the client.
	Options []ClientOption
	// Lazy defers connecting to the server until first use (such as
	// ListActions, MCP.Tools, or LookupClient(g, name).Tools). Tools of a
	// lazy server cannot be resolved by genkit.ToolName before the server's tools
	// have been listed.
	Lazy bool
	// Optional allows Init to succeed if connecting to or listing this server
	// fails: the error is logged as a warning and the client stays registered
	// to connect on next use.
	Optional bool
}

type pluginTool struct {
	client *Client
	tool   *sdk.Tool
	action genkit.AnyTool
}

// Name returns "mcp".
func (m *MCP) Name() string { return provider }

// Init connects to the configured servers and lists their tools (except those
// marked [ServerConfig.Lazy]).
func (m *MCP) Init(ctx context.Context) ([]genkit.AnyAction, error) {
	m.mu.Lock()
	m.clients = map[string]*Client{}
	m.tools = map[string]pluginTool{}
	m.resolved = map[string]genkit.AnyTool{}
	m.mu.Unlock()

	var (
		wg   sync.WaitGroup
		mu   sync.Mutex
		errs []error
	)
	for name, cfg := range m.Servers {
		wg.Go(func() {
			c, err := newClient(name, cfg.Transport, cfg.Options, m)
			if err != nil {
				mu.Lock()
				errs = append(errs, err)
				mu.Unlock()
				return
			}
			if cfg.Lazy {
				if err := m.registerClient(c); err != nil {
					mu.Lock()
					errs = append(errs, err)
					mu.Unlock()
				}
				return
			}
			if _, err := c.connectedSession(ctx); err != nil {
				if cfg.Optional {
					logger.Warn(ctx, "optional MCP server unavailable at Init; will retry on next use", "server", name, "error", err)
					if rerr := m.registerClient(c); rerr != nil {
						mu.Lock()
						errs = append(errs, rerr)
						mu.Unlock()
					}
					return
				}
				mu.Lock()
				errs = append(errs, err)
				mu.Unlock()
				return
			}
			if err := m.addClient(ctx, c, cfg.Optional); err != nil {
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

// registerClient records c in m.clients without connecting or listing tools.
func (m *MCP) registerClient(c *Client) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.clients == nil {
		m.clients = map[string]*Client{}
	}
	if _, ok := m.clients[c.name]; ok {
		return fmt.Errorf("mcp: a server named %q is already connected", c.name)
	}
	m.clients[c.name] = c
	return nil
}

// addClient adds c and lists its tools. If it cannot and optional is false, it
// removes and closes c.
func (m *MCP) addClient(ctx context.Context, c *Client, optional bool) error {
	if err := m.registerClient(c); err != nil {
		_ = c.Close()
		return err
	}
	if _, err := m.listClientTools(ctx, c); err != nil {
		if optional {
			logger.Warn(ctx, "optional MCP server tool listing failed at Init; will retry on next use", "server", c.name, "error", err)
			return nil
		}
		m.mu.Lock()
		if m.clients[c.name] == c {
			delete(m.clients, c.name)
		}
		m.mu.Unlock()
		_ = c.Close()
		return err
	}
	return nil
}

// Connect connects to another server while the program runs and returns its
// client, as a server of [MCP.Servers] is at Init.
func (m *MCP) Connect(ctx context.Context, name string, transport Transport, opts ...ClientOption) (*Client, error) {
	c, err := newClient(name, transport, opts, m)
	if err != nil {
		return nil, err
	}
	if _, err := c.connectedSession(ctx); err != nil {
		return nil, err
	}
	if err := m.addClient(ctx, c, false); err != nil {
		return nil, err
	}
	return c, nil
}

// Disconnect closes the connection to the server named name. Its tools are
// no longer resolved by name; one that was already resolved fails with
// [ErrClosed] when called until a server with the same tool name connects
// again.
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

// Clients returns the clients of the configured servers, ordered by name.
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

// Tools implements [genkit.Toolset], returning the tools of all servers in the
// plugin, ordered by server name.
func (m *MCP) Tools(ctx context.Context) ([]genkit.AnyTool, error) {
	var out []genkit.AnyTool
	for _, c := range m.Clients() {
		tools, err := m.clientTools(ctx, c, nil)
		if err != nil {
			if errors.Is(err, ErrClosed) && m.Client(c.name) != c {
				continue
			}
			return nil, err
		}
		out = append(out, tools...)
	}
	return out, nil
}

// Resources implements [genkit.ResourceSet], returning the resources of all
// servers in the plugin, ordered by server name.
func (m *MCP) Resources(ctx context.Context) ([]*genkit.Resource, error) {
	var out []*genkit.Resource
	for _, c := range m.Clients() {
		resources, err := c.Resources(ctx)
		if err != nil {
			if errors.Is(err, ErrClosed) && m.Client(c.name) != c {
				continue
			}
			return nil, err
		}
		out = append(out, resources...)
	}
	return out, nil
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
func (m *MCP) ListActions(ctx context.Context) ([]genkit.ActionDesc, error) {
	var (
		descs []genkit.ActionDesc
		errs  []error
	)
	for _, c := range m.Clients() {
		tools, err := m.listClientTools(ctx, c)
		if err != nil {
			if errors.Is(err, ErrClosed) && m.Client(c.name) != c {
				continue
			}
			errs = append(errs, err)
			continue
		}
		for _, pt := range tools {
			descs = append(descs, pt.action.(genkit.AnyAction).Desc())
		}
	}
	return descs, errors.Join(errs...)
}

// refreshClient updates m.tools in response to a server's tools/list_changed
// notification so ResolveAction stays current without waiting for ListActions.
func (m *MCP) refreshClient(ctx context.Context, c *Client) {
	if _, err := m.listClientTools(ctx, c); err != nil && !errors.Is(err, ErrClosed) {
		logger.Warn(ctx, "failed to refresh MCP tools after list_changed", "server", c.name, "error", err)
	}
}

// clientTools returns the plugin-managed tools of c accepting keep.
func (m *MCP) clientTools(ctx context.Context, c *Client, keep ToolFilter) ([]genkit.AnyTool, error) {
	tools, _, err := m.selectClientTools(ctx, c, keep)
	return tools, err
}

func (m *MCP) selectClientTools(ctx context.Context, c *Client, keep ToolFilter) ([]genkit.AnyTool, map[string]bool, error) {
	listed, err := m.listClientTools(ctx, c)
	if err != nil {
		return nil, nil, err
	}
	out := make([]genkit.AnyTool, 0, len(listed))
	found := make(map[string]bool, len(listed))
	for _, pt := range listed {
		if keep != nil && !keep(ctx, pt.tool) {
			continue
		}
		out = append(out, pt.action)
		found[pt.tool.Name] = true
	}
	return out, found, nil
}

// listClientTools lists the tools of c that its filters accept, by their
// registry names without the provider prefix, and remembers them for
// ResolveAction. It fails, and remembers nothing new, if a tool's name is
// that of another server's tool.
func (m *MCP) listClientTools(ctx context.Context, c *Client) ([]pluginTool, error) {
	named, err := c.namedTools(ctx, nil)
	if err != nil {
		return nil, err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.tools == nil {
		m.tools = map[string]pluginTool{}
	}
	if m.resolved == nil {
		m.resolved = map[string]genkit.AnyTool{}
	}
	if m.clients[c.name] != c {
		// Client was disconnected while listing; return detached tools.
		out := make([]pluginTool, len(named))
		for i, nt := range named {
			out[i] = pluginTool{client: c, tool: nt.tool, action: c.newTool(genkit.NewName(provider, nt.name), nt.tool)}
		}
		return out, nil
	}
	for _, nt := range named {
		if other, ok := m.tools[nt.name]; ok && other.client != c {
			return nil, fmt.Errorf("mcp: tool %q of server %q and tool %q of server %q have the same name %q; set a tool prefix", nt.tool.Name, c.name, other.tool.Name, other.client.name, nt.name)
		}
	}
	prev := make(map[string]pluginTool, len(named))
	for id, pt := range m.tools {
		if pt.client == c {
			prev[id] = pt
		}
	}
	maps.DeleteFunc(m.tools, func(_ string, t pluginTool) bool { return t.client == c })
	out := make([]pluginTool, len(named))
	for i, nt := range named {
		var action genkit.AnyTool
		if a, ok := m.resolved[nt.name]; ok {
			action = a
		} else if p, ok := prev[nt.name]; ok && p.action != nil && p.tool == nt.tool {
			action = p.action
		} else {
			action = m.newPluginTool(nt.name, c, nt.tool)
		}
		pt := pluginTool{client: c, tool: nt.tool, action: action}
		m.tools[nt.name] = pt
		out[i] = pt
	}
	return out, nil
}

// newPluginTool builds a Genkit tool registered under "mcp/<id>" whose handler
// dispatches through m.tools[id] so Disconnect and reconnect update live
// registered tools.
func (m *MCP) newPluginTool(id string, c *Client, t *sdk.Tool) genkit.AnyTool {
	desc := t.Description
	if desc == "" {
		desc = t.Title
	}
	return genkit.NewResumableTool(genkit.NewName(provider, id), desc,
		func(ctx context.Context, in any, resume *elicitationResume) (any, error) {
			return m.callPluginTool(ctx, id, in, resume)
		},
		c.toolOptions(t)...,
	)
}

func (m *MCP) callPluginTool(ctx context.Context, id string, in any, resume *elicitationResume) (any, error) {
	m.mu.Lock()
	pt, ok := m.tools[id]
	m.mu.Unlock()
	if !ok || pt.client == nil {
		return nil, ErrClosed
	}
	return pt.client.callTool(ctx, pt.tool, in, resume)
}

// ResolveAction builds the tool named id from the last listing.
func (m *MCP) ResolveAction(atype genkit.ActionType, id string) genkit.AnyAction {
	if atype != genkit.ActionTypeToolV2 && atype != genkit.ActionTypeTool {
		return nil
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	t, ok := m.tools[id]
	if !ok {
		return nil
	}
	if m.resolved == nil {
		m.resolved = map[string]genkit.AnyTool{}
	}
	m.resolved[id] = t.action
	return t.action.(genkit.AnyAction)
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
