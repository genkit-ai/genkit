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

package exp

import (
	"errors"
	"fmt"
	"strings"

	aix "github.com/genkit-ai/genkit-go/v2/ai/exp"
	"github.com/genkit-ai/genkit-go/v2/core/api"
	"github.com/genkit-ai/genkit-go/v2/genkithttp"
)

// AgentOption configures [HandleAgent].
type AgentOption interface {
	applyAgent(*agentConfig) error
}

type agentConfig struct {
	path                string
	pathSet             bool
	hideGetSnapshot     bool
	hideWaitForSnapshot bool
	hideAbort           bool
	routeOpts           []genkithttp.RouteOption
}

type agentOptionFunc func(*agentConfig) error

func (f agentOptionFunc) applyAgent(c *agentConfig) error { return f(c) }

// WithPath overrides the base path where [HandleAgent] mounts the agent
// (default: "/" + agent.Name()). Must start with "/" and not end with "/"
// unless "/". Companion routes are mounted at <path>/getSnapshot,
// <path>/waitForSnapshot, and <path>/abort.
func WithPath(path string) AgentOption {
	return agentOptionFunc(func(c *agentConfig) error {
		if path == "" {
			return errors.New("route path must not be empty")
		}
		if !strings.HasPrefix(path, "/") {
			return fmt.Errorf("route path %q must start with \"/\"", path)
		}
		if len(path) > 1 && strings.HasSuffix(path, "/") {
			return fmt.Errorf("route path %q must not end with \"/\"", path)
		}
		c.path = path
		c.pathSet = true
		return nil
	})
}

// HideGetSnapshot prevents [HandleAgent] from mounting the <base>/getSnapshot
// companion route even when the agent has a session store.
func HideGetSnapshot() AgentOption {
	return agentOptionFunc(func(c *agentConfig) error {
		c.hideGetSnapshot = true
		return nil
	})
}

// HideWaitForSnapshot prevents [HandleAgent] from mounting the
// <base>/waitForSnapshot companion route even when the agent has a session
// store.
func HideWaitForSnapshot() AgentOption {
	return agentOptionFunc(func(c *agentConfig) error {
		c.hideWaitForSnapshot = true
		return nil
	})
}

// HideAbort prevents [HandleAgent] from mounting the <base>/abort companion
// route even when the agent's session store supports abort.
func HideAbort() AgentOption {
	return agentOptionFunc(func(c *agentConfig) error {
		c.hideAbort = true
		return nil
	})
}

// WithRouteOptions forwards [genkithttp.RouteOption] values (such as
// [genkithttp.WithStreamManager], [genkithttp.WithMaxBodyBytes],
// [genkithttp.WithHeartbeat], and [genkithttp.WithOnError]) to the mounted
// agent routes. [genkithttp.WithStreamManager] applies only to the primary turn
// route; companion routes are always served without a stream manager.
func WithRouteOptions(opts ...genkithttp.RouteOption) AgentOption {
	return agentOptionFunc(func(c *agentConfig) error {
		c.routeOpts = append(c.routeOpts, opts...)
		return nil
	})
}

// HandleAgent mounts an agent's turn route and applicable companion routes on m:
//   - POST <base>                 (always — runs one turn, unary or SSE)
//   - POST <base>/getSnapshot     (if agent.GetSnapshotAction() != nil, unless [HideGetSnapshot])
//   - POST <base>/waitForSnapshot (if agent.WaitForSnapshotAction() != nil, unless [HideWaitForSnapshot])
//   - POST <base>/abort           (if agent.AbortAction() != nil, unless [HideAbort])
//
// Default <base> is "/" + agent.Name() (overridable via [WithPath]).
// Panics if m is nil, agent is nil, any option is invalid, or any route path
// conflicts with an existing route on m.
func HandleAgent[S any](m *genkithttp.Mux, agent *aix.Agent[S], opts ...AgentOption) {
	if m == nil {
		panic("genkithttp/exp.HandleAgent: mux is nil")
	}
	if agent == nil {
		panic("genkithttp/exp.HandleAgent: agent is nil")
	}

	var cfg agentConfig
	for _, opt := range opts {
		if opt == nil {
			continue
		}
		if err := opt.applyAgent(&cfg); err != nil {
			panic(fmt.Errorf("genkithttp/exp.HandleAgent: %w", err))
		}
	}

	basePath := cfg.path
	if !cfg.pathSet {
		basePath = "/" + agent.Name()
	}

	turnOpts := make([]genkithttp.RouteOption, 0, len(cfg.routeOpts)+1)
	turnOpts = append(turnOpts, cfg.routeOpts...)
	turnOpts = append(turnOpts, genkithttp.WithPath(basePath))
	genkithttp.HandleAction(m, agent, turnOpts...)

	mountCompanion := func(suffix string, action api.Action) {
		if action == nil {
			return
		}
		path := basePath + suffix
		if basePath == "/" {
			path = suffix
		}
		compOpts := make([]genkithttp.RouteOption, 0, len(cfg.routeOpts)+2)
		compOpts = append(compOpts, cfg.routeOpts...)
		// Durable stream managers apply only to the primary turn route.
		compOpts = append(compOpts, genkithttp.WithStreamManager(nil), genkithttp.WithPath(path))
		genkithttp.HandleAction(m, action, compOpts...)
	}

	if !cfg.hideGetSnapshot {
		mountCompanion("/getSnapshot", agent.GetSnapshotAction())
	}
	if !cfg.hideWaitForSnapshot {
		mountCompanion("/waitForSnapshot", agent.WaitForSnapshotAction())
	}
	if !cfg.hideAbort {
		mountCompanion("/abort", agent.AbortAction())
	}
}
