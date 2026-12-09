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

package genkithttpx

import (
	"errors"
	"fmt"
	"net/http"
	"reflect"
	"strings"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/genkithttp"
)

// Agent is an agent that [AgentRoutes] can serve: the agent action itself and
// its snapshot companion actions. [github.com/genkit-ai/genkit-go/v2/exp.Agent]
// implements it for every state type.
type Agent interface {
	genkit.AnyAction
	// GetSnapshotAction returns the action that reads a snapshot, or nil.
	GetSnapshotAction() genkit.AnyAction
	// WaitForSnapshotAction returns the action that waits for a snapshot to
	// settle, or nil.
	WaitForSnapshotAction() genkit.AnyAction
	// AbortAction returns the action that aborts a detached invocation, or nil.
	AbortAction() genkit.AnyAction
}

// RouteKind identifies which endpoint of an agent a [Route] serves.
type RouteKind string

const (
	// RouteKindTurn runs one turn of the agent.
	RouteKindTurn RouteKind = "turn"
	// RouteKindGetSnapshot reads a snapshot of a server-managed agent.
	RouteKindGetSnapshot RouteKind = "getSnapshot"
	// RouteKindWaitForSnapshot blocks until a snapshot settles.
	RouteKindWaitForSnapshot RouteKind = "waitForSnapshot"
	// RouteKindAbort aborts a detached agent invocation.
	RouteKindAbort RouteKind = "abort"
)

// Route is one HTTP route of an agent's serving layout. Mount it on any
// router: Handler is a [*genkithttp.Handler], which implements [http.Handler].
type Route struct {
	// Kind identifies which endpoint of the agent this route serves.
	Kind RouteKind
	// Method is the HTTP method for the route (such as "POST").
	Method string
	// Path is the route path, such as "/agents/chat/getSnapshot".
	Path string
	// Handler serves the route.
	Handler *genkithttp.Handler
}

// Pattern returns the route as an [http.ServeMux] pattern, such as
// "POST /agents/chat". For the root path it returns "POST /{$}", which
// matches "/" only.
func (r Route) Pattern() string {
	if r.Path == "/" {
		return r.Method + " /{$}"
	}
	return r.Method + " " + r.Path
}

// AgentRoutes returns the HTTP routes that serve agent a at path:
//
//	POST <path>                  runs one turn (JSON or SSE)     [RouteKindTurn]
//	POST <path>/getSnapshot      reads a snapshot                [RouteKindGetSnapshot]
//	POST <path>/waitForSnapshot  waits for a snapshot            [RouteKindWaitForSnapshot]
//	POST <path>/abort            aborts detached work            [RouteKindAbort]
//
// A route is present only when the agent has the matching companion action.
// opts apply to every route, except that [WithStreamManager] applies only to
// the turn route. Mount the routes on any router:
//
//	for _, rt := range genkithttpx.AgentRoutes("/agents/chat", chatAgent) {
//		mux.Handle(rt.Pattern(), rt.Handler)
//	}
//
// path must start with "/", must not end with "/" unless it is "/", and must
// not contain "//", whitespace, or any of "?#{}". AgentRoutes panics if path
// is invalid, a is nil, or an option is invalid.
func AgentRoutes(path string, a Agent, opts ...genkithttp.HandlerOption) []Route {
	if err := validatePath(path); err != nil {
		panic(fmt.Errorf("genkithttp/exp.AgentRoutes: %w", err))
	}
	if isNil(a) {
		panic("genkithttp/exp.AgentRoutes: agent is nil")
	}

	routes := []Route{{
		Kind:    RouteKindTurn,
		Method:  http.MethodPost,
		Path:    path,
		Handler: genkithttp.NewHandler(a, opts...),
	}}

	// Companion routes answer in one response; a durable stream manager
	// belongs to the turn route only.
	compOpts := append(opts[:len(opts):len(opts)], WithStreamManager(nil))
	companions := []struct {
		kind   RouteKind
		suffix string
		action genkit.AnyAction
	}{
		{RouteKindGetSnapshot, "/getSnapshot", a.GetSnapshotAction()},
		{RouteKindWaitForSnapshot, "/waitForSnapshot", a.WaitForSnapshotAction()},
		{RouteKindAbort, "/abort", a.AbortAction()},
	}
	base := strings.TrimSuffix(path, "/")
	for _, c := range companions {
		if isNil(c.action) {
			continue
		}
		routes = append(routes, Route{
			Kind:    c.kind,
			Method:  http.MethodPost,
			Path:    base + c.suffix,
			Handler: genkithttp.NewHandler(c.action, compOpts...),
		})
	}
	return routes
}

func validatePath(path string) error {
	switch {
	case path == "":
		return errors.New("path must not be empty")
	case !strings.HasPrefix(path, "/"):
		return fmt.Errorf("path %q must start with \"/\"", path)
	case len(path) > 1 && strings.HasSuffix(path, "/"):
		return fmt.Errorf("path %q must not end with \"/\"", path)
	case strings.Contains(path, "//"):
		return fmt.Errorf("path %q must not contain \"//\"", path)
	case strings.ContainsAny(path, "?#{} \t\r\n"):
		return fmt.Errorf("path %q must not contain whitespace or any of \"?#{}\"", path)
	}
	return nil
}

// isNil reports whether v is nil, including a typed nil pointer in an
// interface.
func isNil(v any) bool {
	if v == nil {
		return true
	}
	rv := reflect.ValueOf(v)
	return rv.Kind() == reflect.Pointer && rv.IsNil()
}
