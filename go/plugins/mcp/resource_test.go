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
	"sync"
	"testing"

	"github.com/modelcontextprotocol/go-sdk/jsonrpc"
	sdk "github.com/modelcontextprotocol/go-sdk/mcp"
)

func TestClientResources(t *testing.T) {
	ctx := context.Background()
	c := connect(t)
	resources, err := c.Resources(ctx)
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, r := range resources {
		names = append(names, r.Name())
	}
	if len(names) != 2 || names[0] != "fx/readme" || names[1] != "fx/page" {
		t.Errorf("resources = %v, want fx/readme and fx/page", names)
	}
	parts, err := c.ReadResource(ctx, "docs://pages/3")
	if err != nil || len(parts) != 1 || parts[0].ContentType != "image/png" {
		t.Errorf("ReadResource(page 3) = %v, %v; want an image", parts, err)
	}
}

func TestSubscribe(t *testing.T) {
	ctx := context.Background()
	srv := newFixtureServer()
	tr, _ := serving(t, srv)
	c, err := Connect(ctx, "fx", tr)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	var (
		mu      sync.Mutex
		updates []string
	)
	unsubscribe, err := c.Subscribe(ctx, "docs://readme", func(ctx context.Context, uri string) {
		mu.Lock()
		updates = append(updates, uri)
		mu.Unlock()
	})
	if err != nil {
		t.Fatal(err)
	}
	// The client starts listening in the background, so the server notifies
	// until the client has heard.
	waitFor(t, func() bool {
		if err := srv.ResourceUpdated(ctx, &sdk.ResourceUpdatedNotificationParams{URI: "docs://readme"}); err != nil {
			t.Fatal(err)
		}
		mu.Lock()
		defer mu.Unlock()
		return len(updates) > 0 && updates[0] == "docs://readme"
	})
	if err := unsubscribe(ctx); err != nil {
		t.Errorf("unsubscribe: %v", err)
	}
	if err := unsubscribe(ctx); err != nil {
		t.Errorf("second unsubscribe: %v", err)
	}
}

func TestResourcesIgnoresTemplatesMethodNotFound(t *testing.T) {
	ctx := context.Background()
	srv := sdk.NewServer(&sdk.Implementation{Name: "static-only", Version: "v1"}, nil)
	srv.AddResource(&sdk.Resource{URI: "docs://a", Name: "a"}, func(ctx context.Context, req *sdk.ReadResourceRequest) (*sdk.ReadResourceResult, error) {
		return &sdk.ReadResourceResult{Contents: []*sdk.ResourceContents{{URI: req.Params.URI, Text: "hi"}}}, nil
	})
	srv.AddReceivingMiddleware(func(next sdk.MethodHandler) sdk.MethodHandler {
		return func(ctx context.Context, method string, req sdk.Request) (sdk.Result, error) {
			if method == "resources/templates/list" {
				return nil, &jsonrpc.Error{Code: jsonrpc.CodeMethodNotFound, Message: "not supported"}
			}
			return next(ctx, method, req)
		}
	})
	tr, _ := serving(t, srv)
	c, err := Connect(ctx, "docs", tr)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	res, err := c.Resources(ctx)
	if err != nil {
		t.Fatalf("Resources() = %v, want static resources even when templates are unsupported", err)
	}
	if len(res) != 1 || res[0].Name() != "docs/a" {
		t.Errorf("Resources() = %v, want docs/a", res)
	}
}

func TestSubscribeResubscribesAndUnsubscribeDoesNotDial(t *testing.T) {
	ctx := context.Background()
	srv := newFixtureServer()
	tr, sessions := serving(t, srv)
	c, err := Connect(ctx, "fx", tr)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	var (
		mu      sync.Mutex
		updates []string
	)
	unsub, err := c.Subscribe(ctx, "docs://readme", func(ctx context.Context, uri string) {
		mu.Lock()
		updates = append(updates, uri)
		mu.Unlock()
	})
	if err != nil {
		t.Fatal(err)
	}

	// Simulate connection loss; wait for client to drop session.
	sessions()[0].Close()
	waitFor(t, func() bool {
		c.mu.Lock()
		defer c.mu.Unlock()
		return c.session == nil
	})

	// Reconnect on next use: subscription is restored automatically.
	if _, err := c.ReadResource(ctx, "docs://readme"); err != nil {
		t.Fatal(err)
	}
	waitFor(t, func() bool {
		_ = srv.ResourceUpdated(ctx, &sdk.ResourceUpdatedNotificationParams{URI: "docs://readme"})
		mu.Lock()
		defer mu.Unlock()
		return len(updates) > 0
	})

	// Drop again, then unsubscribe: must NOT dial a 3rd session.
	sessions()[1].Close()
	waitFor(t, func() bool {
		c.mu.Lock()
		defer c.mu.Unlock()
		return c.session == nil
	})
	if err := unsub(ctx); err != nil {
		t.Errorf("unsubscribe after disconnect: %v", err)
	}
	if n := len(sessions()); n != 2 {
		t.Errorf("unsubscribe dialed a new session: got %d sessions, want 2", n)
	}
}
