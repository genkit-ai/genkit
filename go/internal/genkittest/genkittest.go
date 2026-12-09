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

// Package genkittest provides concise, thread-safe helpers for external-package
// tests across the core module.
package genkittest

import (
	"context"
	"fmt"
	"sync"
	"testing"

	genkit "github.com/genkit-ai/genkit-go/v2"
)

// MustInit initializes a Genkit instance bound to t.Context and registers Close
// on t.Cleanup.
func MustInit(t *testing.T, opts ...genkit.InitOption) *genkit.Genkit {
	t.Helper()
	g, err := genkit.Init(t.Context(), opts...)
	if err != nil {
		t.Fatalf("genkit.Init: %v", err)
	}
	t.Cleanup(func() { _ = g.Close() })
	return g
}

// DefaultSupports returns a fresh ModelSupports with common capabilities enabled.
func DefaultSupports() *genkit.ModelSupports {
	return &genkit.ModelSupports{
		Multiturn:   true,
		Tools:       true,
		ToolChoice:  true,
		SystemRole:  true,
		Media:       true,
		Constrained: genkit.ConstrainedSupportAll,
	}
}

// Turn scripts one model response in a [ScriptModel].
type Turn struct {
	Text          string
	Chunks        []string
	Message       *genkit.Message
	FinishReason  genkit.FinishReason
	FinishMessage string
	Usage         *genkit.GenerationUsage
	Err           error
	Fn            func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error)
}

// ScriptModel is a thread-safe fake model driven by a sequence of [Turn] values.
type ScriptModel struct {
	Model *genkit.Model

	mu         sync.Mutex
	turns      []Turn
	repeatLast bool
	next       int
	requests   []*genkit.ModelRequest
}

// DefineScriptModel defines and registers a [ScriptModel] on g.
func DefineScriptModel(t *testing.T, g *genkit.Genkit, name string, turns ...Turn) *ScriptModel {
	t.Helper()
	sm := newScriptModel(name, turns...)
	sm.Model = genkit.DefineModel(g, name, &genkit.ModelOptions{Supports: DefaultSupports()}, sm.handle)
	return sm
}

// NewScriptModel creates an unregistered [ScriptModel].
func NewScriptModel(name string, turns ...Turn) *ScriptModel {
	sm := newScriptModel(name, turns...)
	sm.Model = genkit.NewModel(name, &genkit.ModelOptions{Supports: DefaultSupports()}, sm.handle)
	return sm
}

func newScriptModel(name string, turns ...Turn) *ScriptModel {
	_ = name
	cp := make([]Turn, len(turns))
	copy(cp, turns)
	return &ScriptModel{turns: cp}
}

// RepeatLast makes the model reuse the final turn once the script is exhausted.
func (s *ScriptModel) RepeatLast() *ScriptModel {
	s.mu.Lock()
	s.repeatLast = true
	s.mu.Unlock()
	return s
}

// Requests returns a snapshot of all requests received so far.
func (s *ScriptModel) Requests() []*genkit.ModelRequest {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]*genkit.ModelRequest, len(s.requests))
	copy(out, s.requests)
	return out
}

// Calls returns the number of model invocations handled so far.
func (s *ScriptModel) Calls() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.requests)
}

func (s *ScriptModel) handle(ctx context.Context, req *genkit.ModelRequest, _ any, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
	s.mu.Lock()
	s.requests = append(s.requests, req)
	idx := s.next
	s.next++
	var turn Turn
	var ok bool
	switch {
	case idx < len(s.turns):
		turn = s.turns[idx]
		ok = true
	case s.repeatLast && len(s.turns) > 0:
		turn = s.turns[len(s.turns)-1]
		ok = true
	}
	s.mu.Unlock()

	if !ok {
		return nil, fmt.Errorf("script model exhausted after %d turns", len(s.turns))
	}
	if turn.Fn != nil {
		return turn.Fn(ctx, req, cb)
	}
	if cb != nil {
		for _, c := range turn.Chunks {
			if err := cb(ctx, &genkit.ModelResponseChunk{
				Content: []*genkit.Part{genkit.NewTextPart(c)},
			}); err != nil {
				return nil, err
			}
		}
	}
	if turn.Err != nil {
		return nil, turn.Err
	}
	msg := turn.Message
	if msg == nil {
		msg = genkit.NewModelTextMessage(turn.Text)
	}
	fr := turn.FinishReason
	if fr == "" {
		fr = genkit.FinishReasonStop
	}
	return &genkit.ModelResponse{
		Request:       req,
		Message:       msg,
		FinishReason:  fr,
		FinishMessage: turn.FinishMessage,
		Usage:         turn.Usage,
	}, nil
}

// DefineModelFunc defines and registers a model backed by fn with default supports.
func DefineModelFunc(
	t *testing.T,
	g *genkit.Genkit,
	name string,
	fn func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error),
) *genkit.Model {
	t.Helper()
	return DefineModelWithOptions(g, name, &genkit.ModelOptions{Supports: DefaultSupports()}, fn)
}

// DefineModelWithOptions defines and registers a model backed by fn with explicit options.
func DefineModelWithOptions(
	g *genkit.Genkit,
	name string,
	opts *genkit.ModelOptions,
	fn func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error),
) *genkit.Model {
	return genkit.DefineModel(g, name, opts,
		func(ctx context.Context, req *genkit.ModelRequest, _ any, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			return fn(ctx, req, cb)
		},
	)
}

// Parallel runs n copies of fn concurrently behind a synchronized start barrier
// and reports every returned error on t.
func Parallel(t *testing.T, n int, fn func(id int) error) {
	t.Helper()
	start := make(chan struct{})
	errCh := make(chan error, n)
	var wg sync.WaitGroup
	wg.Add(n)
	for i := range n {
		go func(id int) {
			defer wg.Done()
			<-start
			if err := fn(id); err != nil {
				errCh <- fmt.Errorf("worker %d: %w", id, err)
			}
		}(i)
	}
	close(start)
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Error(err)
	}
}
