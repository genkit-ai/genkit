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
	"strconv"
	"sync"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/logger"
	"github.com/modelcontextprotocol/go-sdk/jsonrpc"
	sdk "github.com/modelcontextprotocol/go-sdk/mcp"
	"github.com/yosida95/uritemplate/v3"
)

type (
	// Resource is a resource an MCP server offers.
	Resource = sdk.Resource
	// ResourceTemplate describes resources an MCP server offers by a URI
	// template.
	ResourceTemplate = sdk.ResourceTemplate
)

// ListResources returns the resources the server offers.
func (c *Client) ListResources(ctx context.Context) ([]*Resource, error) {
	s, err := c.connectedSession(ctx)
	if err != nil {
		return nil, err
	}
	if serverCaps(s).Resources == nil {
		return nil, nil
	}
	var out []*Resource
	for r, err := range s.Resources(ctx, nil) {
		if err != nil {
			c.dropSession(s, err)
			return nil, fmt.Errorf("mcp: list resources of server %q: %w", c.name, err)
		}
		out = append(out, r)
	}
	return out, nil
}

// ListResourceTemplates returns the resource templates the server offers.
func (c *Client) ListResourceTemplates(ctx context.Context) ([]*ResourceTemplate, error) {
	s, err := c.connectedSession(ctx)
	if err != nil {
		return nil, err
	}
	if serverCaps(s).Resources == nil {
		return nil, nil
	}
	var out []*ResourceTemplate
	for r, err := range s.ResourceTemplates(ctx, nil) {
		if err != nil {
			c.dropSession(s, err)
			return nil, fmt.Errorf("mcp: list resource templates of server %q: %w", c.name, err)
		}
		out = append(out, r)
	}
	return out, nil
}

// ReadResource reads the server's resource at uri and returns its contents as
// parts: text as text parts and binary data as media parts.
func (c *Client) ReadResource(ctx context.Context, uri string) ([]*genkit.Part, error) {
	s, err := c.connectedSession(ctx)
	if err != nil {
		return nil, err
	}
	params := &sdk.ReadResourceParams{URI: uri, Meta: c.meta(ctx)}
	var res *sdk.ReadResourceResult
	for round := 0; ; round++ {
		res, err = s.ReadResource(ctx, params)
		if err != nil {
			c.dropSession(s, err)
			return nil, fmt.Errorf("mcp: read resource %q of server %q: %w", uri, c.name, err)
		}
		if !res.NeedsInput() {
			break
		}
		if round == maxInputRounds {
			return nil, fmt.Errorf("mcp: resource %q of server %q asked for input more than %d times", uri, c.name, maxInputRounds)
		}
		responses, err := c.answerInput(ctx, res.InputRequests)
		if err != nil {
			return nil, fmt.Errorf("mcp: resource %q of server %q: %w", uri, c.name, err)
		}
		params = &sdk.ReadResourceParams{URI: uri, Meta: params.Meta, InputResponses: responses, RequestState: res.RequestState}
	}
	parts := make([]*genkit.Part, 0, len(res.Contents))
	for _, rc := range res.Contents {
		parts = append(parts, partFromResourceContents(rc))
	}
	return parts, nil
}

// isMethodNotFound reports whether err wraps a JSON-RPC method-not-found error.
func isMethodNotFound(err error) bool {
	var rpcErr *jsonrpc.Error
	return errors.As(err, &rpcErr) && rpcErr.Code == jsonrpc.CodeMethodNotFound
}

// Resources implements [genkit.ResourceSet], returning the server's resources and
// resource templates as Genkit resources, named "<server>/<resource name>",
// which read through the client. Pass the client itself to [genkit.WithResources]
// so that resource parts in a prompt are filled in with their contents:
//
//	genkit.Generate(ctx, g,
//		genkit.WithPromptParts(genkit.NewTextPart("Summarize:"), genkit.NewResourcePart("docs://readme")),
//		genkit.WithResources(docs),
//	)
func (c *Client) Resources(ctx context.Context) ([]*genkit.Resource, error) {
	static, err := c.ListResources(ctx)
	if err != nil {
		return nil, err
	}
	templates, err := c.ListResourceTemplates(ctx)
	if err != nil && !isMethodNotFound(err) {
		return nil, err
	}
	read := func(ctx context.Context, in *genkit.ResourceInput) (*genkit.ResourceOutput, error) {
		parts, err := c.ReadResource(ctx, in.URI)
		if err != nil {
			return nil, err
		}
		return &genkit.ResourceOutput{Content: parts}, nil
	}
	seen := map[string]int{}
	uniqueName := func(raw, fallback string) string {
		if raw == "" {
			raw = fallback
		}
		base := c.name + "/" + raw
		n := seen[base]
		seen[base] = n + 1
		if n == 0 {
			return base
		}
		return base + "#" + strconv.Itoa(n+1)
	}
	var out []*genkit.Resource
	for _, r := range static {
		if r == nil || r.URI == "" {
			logger.Warn(ctx, "skipping MCP resource with empty URI", "server", c.name)
			continue
		}
		out = append(out, genkit.NewResource(uniqueName(r.Name, r.URI), r.URI, read,
			genkit.WithDescription(r.Description),
			genkit.WithMetadata(map[string]any{metadataKey: resourceMetadata(c.name, r.Name, r.Title, r.MIMEType, r.Size, r.Annotations, r.Meta)}),
		))
	}
	for _, t := range templates {
		if t == nil || t.URITemplate == "" {
			logger.Warn(ctx, "skipping MCP resource template with empty URI template", "server", c.name)
			continue
		}
		if _, err := uritemplate.New(t.URITemplate); err != nil {
			logger.Warn(ctx, "skipping MCP resource template with invalid URI template", "server", c.name, "template", t.URITemplate, "error", err)
			continue
		}
		out = append(out, genkit.NewResourceTemplate(uniqueName(t.Name, t.URITemplate), t.URITemplate, read,
			genkit.WithDescription(t.Description),
			genkit.WithMetadata(map[string]any{metadataKey: resourceMetadata(c.name, t.Name, t.Title, t.MIMEType, 0, t.Annotations, t.Meta)}),
		))
	}
	return out, nil
}

func resourceMetadata(server, name, title, mimeType string, size int64, ann *sdk.Annotations, meta sdk.Meta) map[string]any {
	m := map[string]any{"server": server, "name": name}
	if title != "" {
		m["title"] = title
	}
	if mimeType != "" {
		m["mimeType"] = mimeType
	}
	if size > 0 {
		m["size"] = size
	}
	if ann != nil {
		m["annotations"] = ann
	}
	if len(meta) > 0 {
		m["_meta"] = meta
	}
	return m
}

// Subscribe asks the server to notify changes to the resource at uri and
// calls fn with its URI on each change, until the returned function is
// called. fn runs on the client's connection, so it should return quickly:
// read the resource again elsewhere.
//
// Active subscriptions are re-subscribed automatically when the client
// reconnects after a lost connection.
func (c *Client) Subscribe(ctx context.Context, uri string, fn func(ctx context.Context, uri string)) (unsubscribe func(context.Context) error, err error) {
	s, err := c.connectedSession(ctx)
	if err != nil {
		return nil, err
	}
	if caps := serverCaps(s); caps.Resources == nil || !caps.Resources.Subscribe {
		return nil, fmt.Errorf("mcp: server %q does not support resource subscriptions", c.name)
	}
	id, first := c.subs.add(uri, fn)
	if first {
		if err := s.Subscribe(ctx, &sdk.SubscribeParams{URI: uri}); err != nil {
			c.subs.remove(uri, id)
			c.dropSession(s, err)
			return nil, fmt.Errorf("mcp: subscribe to resource %q of server %q: %w", uri, c.name, err)
		}
	}
	return func(ctx context.Context) error {
		if !c.subs.remove(uri, id) {
			return nil
		}
		// Unsubscribe only if a session is currently connected; do not dial a
		// new connection just to drop a subscription.
		c.mu.Lock()
		s := c.session
		c.mu.Unlock()
		if s == nil {
			return nil
		}
		if err := s.Unsubscribe(ctx, &sdk.UnsubscribeParams{URI: uri}); err != nil && !errors.Is(err, sdk.ErrConnectionClosed) {
			return fmt.Errorf("mcp: unsubscribe from resource %q of server %q: %w", uri, c.name, err)
		}
		return nil
	}, nil
}

// resubscribe restores active resource subscriptions on a newly connected session.
func (c *Client) resubscribe(ctx context.Context, s *sdk.ClientSession) {
	uris := c.subs.uris()
	if len(uris) == 0 {
		return
	}
	caps := serverCaps(s)
	if caps.Resources == nil || !caps.Resources.Subscribe {
		return
	}
	for _, uri := range uris {
		if err := s.Subscribe(ctx, &sdk.SubscribeParams{URI: uri}); err != nil {
			logger.Warn(ctx, "failed to restore MCP resource subscription after reconnect", "server", c.name, "uri", uri, "error", err)
		}
	}
}

// subscriptions holds the subscribers to resource changes by URI.
type subscriptions struct {
	mu     sync.Mutex
	nextID int
	byURI  map[string][]subscriber
}

type subscriber struct {
	id int
	fn func(context.Context, string)
}

// add adds a subscriber of uri and reports whether it is the first.
func (s *subscriptions) add(uri string, fn func(context.Context, string)) (id int, first bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.byURI == nil {
		s.byURI = map[string][]subscriber{}
	}
	s.nextID++
	first = len(s.byURI[uri]) == 0
	s.byURI[uri] = append(s.byURI[uri], subscriber{id: s.nextID, fn: fn})
	return s.nextID, first
}

// remove removes a subscriber of uri and reports whether it was the last.
func (s *subscriptions) remove(uri string, id int) (last bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	subs := s.byURI[uri]
	i := slices.IndexFunc(subs, func(sub subscriber) bool { return sub.id == id })
	if i < 0 {
		return false
	}
	subs = slices.Delete(subs, i, i+1)
	if len(subs) == 0 {
		delete(s.byURI, uri)
		return true
	}
	s.byURI[uri] = subs
	return false
}

// uris returns the currently subscribed URIs.
func (s *subscriptions) uris() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return slices.Collect(maps.Keys(s.byURI))
}

// notify calls the subscribers of uri.
func (s *subscriptions) notify(ctx context.Context, uri string) {
	s.mu.Lock()
	subs := slices.Clone(s.byURI[uri])
	s.mu.Unlock()
	if len(subs) == 0 {
		logger.Debug(ctx, "MCP resource update with no subscriber", "uri", uri)
	}
	for _, sub := range subs {
		sub.fn(ctx, uri)
	}
}
