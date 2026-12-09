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

	"github.com/genkit-ai/genkit-go/v2/internal/base"
	"github.com/genkit-ai/genkit-go/v2/tracing"
)

// AnyFlow is the type-erased view of a [Flow]. Every [Flow] satisfies it,
// regardless of its input, output, and stream types.
type AnyFlow interface {
	AnyAction
	flow()
}

// A Flow is a user-defined Action. A Flow[In, Out, Stream] represents a function from In to Out.
// The Stream parameter is for flows that support streaming: providing their results incrementally.
type Flow[In, Out, Stream any] struct {
	regBinder
	// action is a named field rather than an embedded one: callers cannot
	// replace it, nothing is promoted, and the methods declared on Flow, all
	// of which godoc shows, are its whole surface.
	action *Action[In, Out, Stream]
}

func (*Flow[In, Out, Stream]) flow() {}

var _ AnyFlow = (*Flow[any, any, any])(nil)

// flowHandle wraps a registered flow action as an [AnyFlow].
type flowHandle struct {
	AnyAction
}

func (flowHandle) flow() {}

// AsFlow returns a as an [AnyFlow] if it is a flow action.
func AsFlow(a AnyAction) (AnyFlow, bool) {
	if base.IsNil(a) {
		return nil, false
	}
	if f, ok := a.(AnyFlow); ok {
		return f, true
	}
	if a.Desc().Type == ActionTypeFlow {
		return flowHandle{a}, true
	}
	return nil, false
}

// FlowStreamValue is either a streamed chunk or the final output of a flow,
// the flow counterpart of [github.com/genkit-ai/genkit-go/v2/GenerateStreamValue].
type FlowStreamValue[Out, Stream any] struct {
	Done   bool
	Chunk  Stream // valid if Done is false
	Output Out    // valid if Done is true
}

// flowContextKey is a context key that indicates whether the current context is a flow context.
var flowContextKey = base.NewContextKey[*flowContext]()

// flowContext is a context that contains flow-specific information.
type flowContext struct {
	flowName string
}

// NewFlow creates a Flow that runs fn without registering it. fn takes an input of type In and returns an output of type Out.
func NewFlow[In, Out any](name string, fn ActionFunc[In, Out]) *Flow[In, Out, struct{}] {
	act := NewAction(ActionTypeFlow, name, nil, func(ctx context.Context, input In) (Out, error) {
		fc := &flowContext{
			flowName: name,
		}
		ctx = flowContextKey.NewContext(ctx, fc)
		return fn(ctx, input)
	})
	return newFlow(act)
}

// newFlow wraps act in a Flow whose registration registers act.
func newFlow[In, Out, Stream any](act *Action[In, Out, Stream]) *Flow[In, Out, Stream] {
	f := &Flow[In, Out, Stream]{action: act}
	f.regBinder = base.NewRegisterBinder(f, func(g any) { act.register(g.(*Genkit).reg) })
	return f
}

// NewStreamingFlow creates a streaming Flow that runs fn without registering it.
func NewStreamingFlow[In, Out, Stream any](name string, fn StreamingActionFunc[In, Out, Stream]) *Flow[In, Out, Stream] {
	act := NewStreamingAction(ActionTypeFlow, name, nil, func(ctx context.Context, input In, cb func(context.Context, Stream) error) (Out, error) {
		fc := &flowContext{
			flowName: name,
		}
		ctx = flowContextKey.NewContext(ctx, fc)
		if cb == nil {
			cb = func(context.Context, Stream) error { return nil }
		}
		return fn(ctx, input, cb)
	})
	return newFlow(act)
}

// Run runs fn as a step of the current flow and returns what fn returns. It
// returns an error if no flow is active.
//
// Each call to Run is a new step in the flow, with its own span in the trace,
// which adds observability to sub-operations within a flow defined by
// [DefineFlow] or [DefineStreamingFlow]. The name labels the span.
//
// fn receives the step's context, so work it starts with that context, such as
// an HTTP or database call that traces itself, nests under the step instead of
// under the flow:
//
//	genkit.DefineFlow(g, "describe",
//		func(ctx context.Context, path string) (string, error) {
//			// The upload's own HTTP spans nest under "upload-image".
//			file, err := genkit.Run(ctx, "upload-image",
//				func(ctx context.Context) (*genai.File, error) {
//					return client.Files.UploadFromPath(ctx, path, nil)
//				})
//			if err != nil {
//				return "", err
//			}
//			// ... use file.URI in a request ...
//		},
//	)
//
// Passing the enclosing context instead of the one supplied to fn is silent: the
// step still records the right duration while the calls it made appear beside
// it rather than beneath it.
func Run[Out any](ctx context.Context, name string, fn func(context.Context) (Out, error)) (Out, error) {
	if flowContextKey.FromContext(ctx) == nil {
		var z Out
		return z, fmt.Errorf("flow.Run(%q): must be called from a flow", name)
	}
	spanMetadata := &tracing.SpanMetadata{
		Name:    name,
		Type:    "flowStep",
		Subtype: "flowStep",
	}
	return tracing.RunInNewSpan(ctx, spanMetadata, nil, func(ctx context.Context, _ any) (Out, error) {
		o, err := fn(ctx)
		if err != nil {
			return base.Zero[Out](), err
		}
		return o, nil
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
func (f *Flow[In, Out, Stream]) Desc() ActionDesc { return f.action.Desc() }

// RunJSON runs the flow with JSON-encoded input and returns the JSON-encoded
// output. The framework calls it to serve the flow; application code calls
// [Flow.Run] or [Flow.Stream].
func (f *Flow[In, Out, Stream]) RunJSON(ctx context.Context, input json.RawMessage, cb StreamCallback[json.RawMessage]) (RunResult, error) {
	return f.action.RunJSON(ctx, input, cb)
}

// Run runs the flow in the context of another flow.
func (f *Flow[In, Out, Stream]) Run(ctx context.Context, input In) (Out, error) {
	return f.action.Run(ctx, input, nil)
}

// Stream runs the flow in the context of another flow and streams the output.
// It returns a function whose argument function (the "yield function") will be repeatedly
// called with the results.
//
// If the yield function is passed a non-nil error, the flow has failed with that
// error; the yield function will not be called again.
//
// If the yield function's [FlowStreamValue] argument has Done == true, the value's
// Output field contains the final output; the yield function will not be called
// again.
//
// Otherwise the Stream field of the passed [FlowStreamValue] holds a streamed result.
func (f *Flow[In, Out, Stream]) Stream(ctx context.Context, input In) func(func(*FlowStreamValue[Out, Stream], error) bool) {
	return func(yield func(*FlowStreamValue[Out, Stream], error) bool) {
		done := false
		cb := func(ctx context.Context, s Stream) error {
			if done {
				return errStop
			}
			if ctx.Err() != nil {
				return ctx.Err()
			}
			if !yield(&FlowStreamValue[Out, Stream]{Chunk: s}, nil) {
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
			yield(nil, err)
		} else {
			yield(&FlowStreamValue[Out, Stream]{Done: true, Output: output}, nil)
		}
	}
}

var errStop = errors.New("stop")

// FlowNameFromContext returns the flow name from context if we're in a flow, empty string otherwise.
func FlowNameFromContext(ctx context.Context) string {
	if fc := flowContextKey.FromContext(ctx); fc != nil {
		return fc.flowName
	}
	return ""
}

// WithFlowContext attaches flow-context metadata to ctx so that [Run] and
// [FlowNameFromContext] work from within. Use it when wiring a custom
// flow-like action (e.g. via [NewBidiAction]) that
// should behave like a flow from the user's perspective — letting them
// call [Run] for sub-step tracking and see the flow name in spans —
// without going through the flow constructors.
//
// The flow constructors attach this context themselves; direct callers
// only need it when bypassing them, e.g. to set custom [BidiActionOptions].
func WithFlowContext(ctx context.Context, flowName string) context.Context {
	return flowContextKey.NewContext(ctx, &flowContext{flowName: flowName})
}
