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

package core_test

import (
	"github.com/genkit-ai/genkit-go/v2/core"
	"github.com/genkit-ai/genkit-go/v2/internal/registry"
)

// Test-local define helpers: New* + registry.Register in one call, mirroring
// the removed registry-taking Define functions so tests stay concise.

func defineAction[In, Out any](r core.Registry, name string, atype core.ActionType, metadata map[string]any, inputSchema map[string]any, fn core.Func[In, Out]) *core.Action[In, Out, struct{}] {
	a := core.NewAction(atype, name, &core.ActionOptions{Metadata: metadata, InputSchema: inputSchema}, fn)
	registry.Register(r, a)
	return a
}

func defineStreamingAction[In, Out, Stream any](r core.Registry, name string, atype core.ActionType, metadata map[string]any, inputSchema map[string]any, fn core.StreamingFunc[In, Out, Stream]) *core.Action[In, Out, Stream] {
	a := core.NewStreamingAction(atype, name, &core.ActionOptions{Metadata: metadata, InputSchema: inputSchema}, fn)
	registry.Register(r, a)
	return a
}

func defineBackgroundAction[In, Out any](r core.Registry, name string, atype core.ActionType, metadata map[string]any, startFn core.StartOpFunc[In, Out], checkFn core.CheckOpFunc[Out], cancelFn core.CancelOpFunc[Out]) *core.BackgroundAction[In, Out] {
	a := newBackgroundAction(name, atype, metadata, startFn, checkFn, cancelFn)
	registry.Register(r, a)
	return a
}

// newBackgroundAction builds a background action from positional lifecycle
// functions, so tests can leave Check nil to exercise the constructor's
// checks.
func newBackgroundAction[In, Out any](name string, atype core.ActionType, metadata map[string]any, startFn core.StartOpFunc[In, Out], checkFn core.CheckOpFunc[Out], cancelFn core.CancelOpFunc[Out]) *core.BackgroundAction[In, Out] {
	return core.NewBackgroundAction(atype, name, &core.BackgroundActionOptions[In, Out]{Metadata: metadata, Check: checkFn, Cancel: cancelFn}, startFn)
}

func defineFlow[In, Out any](r core.Registry, name string, fn core.Func[In, Out]) *core.Flow[In, Out, struct{}] {
	f := core.NewFlow(name, fn)
	registry.Register(r, f)
	return f
}

func defineStreamingFlow[In, Out, Stream any](r core.Registry, name string, fn core.StreamingFunc[In, Out, Stream]) *core.Flow[In, Out, Stream] {
	f := core.NewStreamingFlow(name, fn)
	registry.Register(r, f)
	return f
}
