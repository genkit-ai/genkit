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

package genkithttp

import (
	"fmt"
	"net/http"
	"slices"
	"strings"
	"sync"

	"github.com/genkit-ai/genkit-go/v2/core/api"
	"github.com/genkit-ai/genkit-go/v2/core/status"
)

// Route describes a single mounted endpoint on a [Mux].
type Route struct {
	// Method is always "POST".
	Method string
	// Path is the full route path, including the Mux basePath if configured.
	Path string
	// Action is the action's descriptor key (e.g. a.Desc().Key).
	Action string
	// Handler serves the action and is ready to wrap with middleware or mount
	// directly in any router.
	Handler http.Handler
}

// Pattern returns "METHOD PATH" (e.g. "POST /api/jokeFlow") for Go 1.22+
// [http.ServeMux.Handle] / [http.ServeMux.HandleFunc].
func (r Route) Pattern() string {
	return r.Method + " " + r.Path
}

// Mux is an exact-match HTTP router for Genkit actions and agents.
// It implements [http.Handler].
type Mux struct {
	mu           sync.RWMutex
	cfg          muxConfig
	routesByPath map[string]http.Handler // keyed by local path (without basePath)
	routes       []Route
}

// NewMux creates an exact-match HTTP router for Genkit actions and agents.
// Panics if any option is invalid (e.g. malformed basePath).
func NewMux(opts ...MuxOption) *Mux {
	cfg := defaultMuxConfig()
	for _, opt := range opts {
		if opt == nil {
			continue
		}
		if err := opt.applyMux(&cfg); err != nil {
			panic(fmt.Errorf("genkithttp.NewMux: %w", err))
		}
	}
	return &Mux{
		cfg:          cfg,
		routesByPath: make(map[string]http.Handler),
	}
}

// HandleAction mounts a on m at "/" + a.Name() (or the path set by [WithPath]).
// Panics on nil m, nil a, invalid path (must start with "/", must not end with
// "/" unless "/"), invalid option, or duplicate path registration.
func HandleAction(m *Mux, a api.Action, opts ...RouteOption) {
	if m == nil {
		panic("genkithttp.HandleAction: mux is nil")
	}
	if a == nil {
		panic("genkithttp.HandleAction: action is nil")
	}

	rcfg := routeConfig{
		handlerConfig: m.cfg.handlerConfig,
	}
	for _, opt := range opts {
		if opt == nil {
			continue
		}
		if err := opt.applyRoute(&rcfg); err != nil {
			panic(fmt.Errorf("genkithttp.HandleAction: %w", err))
		}
	}

	localPath := rcfg.path
	if !rcfg.pathSet {
		localPath = "/" + a.Name()
		if err := validateRoutePath(localPath); err != nil {
			panic(fmt.Errorf("genkithttp.HandleAction: invalid default path for action %q: %w", a.Name(), err))
		}
	}

	fullPath := m.cfg.basePath + localPath
	if localPath == "/" && m.cfg.basePath != "" {
		fullPath = m.cfg.basePath
	}

	h := newActionHandler(a, rcfg.handlerConfig)

	m.mu.Lock()
	defer m.mu.Unlock()
	if _, exists := m.routesByPath[localPath]; exists {
		panic(fmt.Sprintf("genkithttp.HandleAction: duplicate route path %q", fullPath))
	}
	m.routesByPath[localPath] = h
	m.routes = append(m.routes, Route{
		Method:  http.MethodPost,
		Path:    fullPath,
		Action:  a.Desc().Key,
		Handler: h,
	})
}

// ServeHTTP dispatches POST requests by exact path match (stripping basePath if
// configured). Returns 404 JSON on unknown paths and 405 JSON with "Allow: POST"
// on non-POST requests to matched paths.
func (m *Mux) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	reqPath := r.URL.Path
	if m.cfg.basePath != "" {
		switch {
		case reqPath == m.cfg.basePath:
			reqPath = "/"
		case strings.HasPrefix(reqPath, m.cfg.basePath+"/"):
			reqPath = strings.TrimPrefix(reqPath, m.cfg.basePath)
		default:
			m.writeNotFound(w, r)
			return
		}
	}

	m.mu.RLock()
	h, ok := m.routesByPath[reqPath]
	m.mu.RUnlock()

	if !ok {
		m.writeNotFound(w, r)
		return
	}
	h.ServeHTTP(w, r)
}

func (m *Mux) writeNotFound(w http.ResponseWriter, r *http.Request) {
	err := status.PublicErrorf(status.ErrNotFound, "not found")
	if m.cfg.onError != nil {
		m.cfg.onError(r.Context(), r, err)
	}
	m.cfg.encodeError(w, r, err)
}

// Routes returns a deterministic snapshot of all mounted routes in registration
// order, suitable for logging, testing, or native per-route registration in
// frameworks like Gin, Echo, or Chi.
func (m *Mux) Routes() []Route {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return slices.Clone(m.routes)
}
