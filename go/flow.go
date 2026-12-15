// Copyright 2025 Google LLC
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

package genkit

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"iter"
	"maps"

	"genkit.dev/genkit/v2/action"
	"genkit.dev/genkit/v2/internal/base"
	"genkit.dev/genkit/v2/tracing"
)

// StreamCallback is a function called during streaming to emit the next chunk.
type StreamCallback[Stream any] = action.StreamCallback[Stream]

// AnyFlow is the type-erased view of a [Flow]. Every [Flow] satisfies it,
// regardless of its input, output, and stream types.
type AnyFlow interface {
	action.Any
	flow()
}

// A Flow is a user-defined Action. A Flow[In, Out, Stream] represents a function from In to Out.
// The Stream parameter is for flows that support streaming: providing their results incrementally.
type Flow[In, Out, Stream any] struct {
	regBinder
	// action is a named field rather than an embedded one: callers cannot
	// replace it, nothing is promoted, and the methods declared on Flow, all
	// of which godoc shows, are its whole surface.
	action *action.Action[In, Out, Stream]
}

func (*Flow[In, Out, Stream]) flow() {}

var _ AnyFlow = (*Flow[any, any, any])(nil)

// flowHandle wraps a registered flow action as an [AnyFlow].
type flowHandle struct {
	action.Any
}

func (flowHandle) flow() {}

// AsFlow returns a as an [AnyFlow] if it is a flow action.
func AsFlow(a action.Any) (AnyFlow, bool) {
	if base.IsNil(a) {
		return nil, false
	}
	if f, ok := a.(AnyFlow); ok {
		return f, true
	}
	if a.Desc().Type == action.TypeFlow {
		return flowHandle{a}, true
	}
	return nil, false
}

// FlowStreamValue is either a streamed chunk or the final output of a flow,
// the flow counterpart of [GenerateStreamValue].
type FlowStreamValue[Out, Stream any] struct {
	Done   bool
	Chunk  Stream // valid if Done is false
	Output Out    // valid if Done is true
}

func flowActionOptions(opts []FlowOption) *action.Options {
	if len(opts) == 0 {
		return nil
	}
	fOpts := &flowOptions{}
	for _, opt := range opts {
		if !base.IsNil(opt) {
			opt.applyFlow(fOpts)
		}
	}
	if fOpts.Description == "" && fOpts.Metadata == nil {
		return nil
	}
	meta := maps.Clone(fOpts.Metadata)
	delete(meta, "description")
	return &action.Options{
		Description: fOpts.Description,
		Metadata:    meta,
	}
}

// NewFlow creates a Flow that runs fn without registering it. fn takes an input
// of type In and returns an output of type Out. See [FlowOption] for available
// options.
func NewFlow[In, Out any](name string, fn func(context.Context, In) (Out, error), opts ...FlowOption) *Flow[In, Out, struct{}] {
	act := action.New(action.TypeFlow, name, flowActionOptions(opts), func(ctx context.Context, input In) (Out, error) {
		ctx = base.FlowContextKey.NewContext(ctx, &base.FlowContext{FlowName: name})
		return fn(ctx, input)
	})
	return newFlow(act)
}

// newFlow wraps act in a Flow whose registration registers act.
func newFlow[In, Out, Stream any](act *action.Action[In, Out, Stream]) *Flow[In, Out, Stream] {
	f := &Flow[In, Out, Stream]{action: act}
	f.regBinder = base.NewRegisterBinder(f, func(g any) { registerAction(g.(*Genkit), act) })
	return f
}

// NewStreamingFlow creates a streaming Flow that runs fn without registering it.
// See [FlowOption] for available options.
func NewStreamingFlow[In, Out, Stream any](name string, fn func(context.Context, In, StreamCallback[Stream]) (Out, error), opts ...FlowOption) *Flow[In, Out, Stream] {
	act := action.NewStreaming(action.TypeFlow, name, flowActionOptions(opts), func(ctx context.Context, input In, cb func(context.Context, Stream) error) (Out, error) {
		ctx = base.FlowContextKey.NewContext(ctx, &base.FlowContext{FlowName: name})
		if cb == nil {
			cb = func(context.Context, Stream) error { return nil }
		}
		return fn(ctx, input, cb)
	})
	return newFlow(act)
}

// Run runs fn as a traced step of the current flow and returns what fn returns.
// It returns an error if called outside an active flow (see [Genkit.DefineFlow] and
// [Genkit.DefineStreamingFlow]).
//
// Pass the context supplied to fn into any nested calls so their spans nest
// under this step rather than beside it:
//
//	g.DefineFlow("describe",
//		func(ctx context.Context, path string) (string, error) {
//			data, err := genkit.Run(ctx, "load-file", func(ctx context.Context) (string, error) {
//				return loadFile(ctx, path)
//			})
//			if err != nil {
//				return "", err
//			}
//			return g.GenerateText(ctx, genkit.WithPrompt("Summarize: %s", data))
//		},
//	)
func Run[Out any](ctx context.Context, name string, fn func(context.Context) (Out, error)) (Out, error) {
	if base.FlowContextKey.FromContext(ctx) == nil {
		var z Out
		return z, fmt.Errorf("flow.Run(%q): must be called from a flow", name)
	}
	spanMetadata := &tracing.SpanMetadata{
		Name:    name,
		Type:    "flowStep",
		Subtype: "flowStep",
	}
	return tracing.RunInNewSpan(ctx, spanMetadata, nil, func(ctx context.Context, _ any) (Out, error) {
		return fn(ctx)
	})
}

// Name returns the registry name of the flow, or "" for a nil flow.
func (f *Flow[In, Out, Stream]) Name() string {
	if f == nil {
		return ""
	}
	return f.action.Name()
}

// Desc returns the flow's action descriptor: its name, schemas, and metadata.
func (f *Flow[In, Out, Stream]) Desc() action.Desc { return f.action.Desc() }

// RunJSON runs the flow with JSON-encoded input and returns the JSON-encoded
// output. The framework calls it to serve the flow; application code calls
// [Flow.Run] or [Flow.Stream].
func (f *Flow[In, Out, Stream]) RunJSON(ctx context.Context, input json.RawMessage, cb StreamCallback[json.RawMessage]) (action.RunResult, error) {
	return f.action.RunJSON(ctx, input, cb)
}

// Run executes the flow with input and returns its output.
func (f *Flow[In, Out, Stream]) Run(ctx context.Context, input In) (Out, error) {
	return f.action.Run(ctx, input, nil)
}

// Stream executes the flow with input and returns a range-over-func iterator
// over its streamed chunks and final output.
//
// If the yielded error is non-nil, the flow failed and iteration ends. If
// [FlowStreamValue.Done] is true, [FlowStreamValue.Output] holds the final
// output and iteration ends. Otherwise [FlowStreamValue.Chunk] holds the next
// streamed chunk.
func (f *Flow[In, Out, Stream]) Stream(ctx context.Context, input In) iter.Seq2[FlowStreamValue[Out, Stream], error] {
	return func(yield func(FlowStreamValue[Out, Stream], error) bool) {
		done := false
		cb := func(ctx context.Context, s Stream) error {
			if done {
				return errStop
			}
			if ctx.Err() != nil {
				return ctx.Err()
			}
			if !yield(FlowStreamValue[Out, Stream]{Chunk: s}, nil) {
				done = true
				return errStop
			}
			return nil
		}
		output, err := f.action.Run(ctx, input, cb)
		if done || errors.Is(err, errStop) {
			// Consumer broke out of the loop; don't yield again.
			return
		}
		if err != nil {
			yield(FlowStreamValue[Out, Stream]{}, err)
		} else {
			yield(FlowStreamValue[Out, Stream]{Done: true, Output: output}, nil)
		}
	}
}

var errStop = errors.New("stop")

// FlowNameFromContext returns the flow name from context if we're in a flow, empty string otherwise.
func FlowNameFromContext(ctx context.Context) string {
	if fc := base.FlowContextKey.FromContext(ctx); fc != nil {
		return fc.FlowName
	}
	return ""
}
