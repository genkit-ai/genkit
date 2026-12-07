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

package genkit_test

import (
	genkit "github.com/genkit-ai/genkit-go/v2"
)

// Test-local define helpers: New* + registry.Register in one call, mirroring
// the removed registry-taking Define functions so tests stay concise.

func defineAction[In, Out any](r *genkit.Genkit, name string, atype genkit.ActionType, metadata map[string]any, inputSchema map[string]any, fn genkit.ActionFunc[In, Out]) *genkit.Action[In, Out, struct{}] {
	a := genkit.NewAction(atype, name, &genkit.ActionOptions{Metadata: metadata, InputSchema: inputSchema}, fn)
	genkit.RegisterAction(r, a)
	return a
}

func defineStreamingAction[In, Out, Stream any](r *genkit.Genkit, name string, atype genkit.ActionType, metadata map[string]any, inputSchema map[string]any, fn genkit.StreamingActionFunc[In, Out, Stream]) *genkit.Action[In, Out, Stream] {
	a := genkit.NewStreamingAction(atype, name, &genkit.ActionOptions{Metadata: metadata, InputSchema: inputSchema}, fn)
	genkit.RegisterAction(r, a)
	return a
}

func defineBackgroundAction[In, Out any](r *genkit.Genkit, name string, atype genkit.ActionType, metadata map[string]any, startFn genkit.StartOpFunc[In, Out], checkFn genkit.CheckOpFunc[Out], cancelFn genkit.CancelOpFunc[Out]) *genkit.BackgroundAction[In, Out] {
	a := newBackgroundAction(name, atype, metadata, startFn, checkFn, cancelFn)
	genkit.RegisterAction(r, a)
	return a
}

// newBackgroundAction builds a background action from positional lifecycle
// functions, so tests can leave Check nil to exercise the constructor's
// checks.
func newBackgroundAction[In, Out any](name string, atype genkit.ActionType, metadata map[string]any, startFn genkit.StartOpFunc[In, Out], checkFn genkit.CheckOpFunc[Out], cancelFn genkit.CancelOpFunc[Out]) *genkit.BackgroundAction[In, Out] {
	return genkit.NewBackgroundAction(atype, name, &genkit.BackgroundActionOptions[In, Out]{Metadata: metadata, Check: checkFn, Cancel: cancelFn}, startFn)
}

func defineFlow[In, Out any](r *genkit.Genkit, name string, fn genkit.ActionFunc[In, Out]) *genkit.Flow[In, Out, struct{}] {
	f := genkit.NewFlow(name, fn)
	genkit.RegisterAction(r, f)
	return f
}

func defineStreamingFlow[In, Out, Stream any](r *genkit.Genkit, name string, fn genkit.StreamingActionFunc[In, Out, Stream]) *genkit.Flow[In, Out, Stream] {
	f := genkit.NewStreamingFlow(name, fn)
	genkit.RegisterAction(r, f)
	return f
}
