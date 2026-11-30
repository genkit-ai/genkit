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

package core

import (
	"context"
	"errors"
	"fmt"

	"github.com/firebase/genkit/go/v2/core/api"
	"github.com/firebase/genkit/go/v2/core/tracing"
	"github.com/firebase/genkit/go/v2/internal/base"
)

// A Flow is a user-defined Action. A Flow[In, Out, Stream] represents a function from In to Out.
// The Stream parameter is for flows that support streaming: providing their results incrementally.
type Flow[In, Out, Stream any] struct {
	*Action[In, Out, Stream]
}

// StreamingFlowValue is either a streamed value or a final output of a flow.
type StreamingFlowValue[Out, Stream any] struct {
	Done   bool
	Output Out    // valid if Done is true
	Stream Stream // valid if Done is false
}

// flowContextKey is a context key that indicates whether the current context is a flow context.
var flowContextKey = base.NewContextKey[*flowContext]()

// flowContext is a context that contains flow-specific information.
type flowContext struct {
	flowName string
}

// NewFlow creates a Flow that runs fn without registering it. fn takes an input of type In and returns an output of type Out.
func NewFlow[In, Out any](name string, fn Func[In, Out]) *Flow[In, Out, struct{}] {
	return &Flow[In, Out, struct{}]{NewActionOf(api.ActionTypeFlow, name, nil, func(ctx context.Context, input In) (Out, error) {
		fc := &flowContext{
			flowName: name,
		}
		ctx = flowContextKey.NewContext(ctx, fc)
		return fn(ctx, input)
	})}
}

// NewStreamingFlow creates a streaming Flow that runs fn without registering it.
func NewStreamingFlow[In, Out, Stream any](name string, fn StreamingFunc[In, Out, Stream]) *Flow[In, Out, Stream] {
	return &Flow[In, Out, Stream]{NewStreamingActionOf(api.ActionTypeFlow, name, nil, func(ctx context.Context, input In, cb func(context.Context, Stream) error) (Out, error) {
		fc := &flowContext{
			flowName: name,
		}
		ctx = flowContextKey.NewContext(ctx, fc)
		if cb == nil {
			cb = func(context.Context, Stream) error { return nil }
		}
		return fn(ctx, input, cb)
	})}
}

// Run runs the function f in the context of the current flow
// and returns what f returns.
// It returns an error if no flow is active.
//
// Each call to Run results in a new step in the flow.
// A step has its own span in the trace, and its result is cached so that if the flow
// is restarted, f will not be called a second time.
//
// The step's context is not available to fn, so anything inside it that takes a
// context and traces its own work, such as an HTTP client or a database call,
// reports against the enclosing flow rather than against this step. Use
// [RunWithContext] for those; keep Run for pure work that traces nothing.
func Run[Out any](ctx context.Context, name string, fn func() (Out, error)) (Out, error) {
	return runStep(ctx, "flow.Run", name, func(context.Context) (Out, error) { return fn() })
}

// RunWithContext is [Run] with the step's own context passed to fn.
//
// Work that fn starts with that context nests under the step in the trace
// instead of under the flow, which is what makes a step's span cover the calls
// it is timing:
//
//	file, err := core.RunWithContext(ctx, "upload-image", func(ctx context.Context) (*File, error) {
//		return client.Files.Upload(ctx, path) // its spans nest under "upload-image"
//	})
//
// Passing the enclosing context instead of the one supplied here is the whole
// difference, and it is silent: the step still records the right duration while
// the calls it made appear beside it rather than beneath it.
func RunWithContext[Out any](ctx context.Context, name string, fn func(context.Context) (Out, error)) (Out, error) {
	return runStep(ctx, "flow.RunWithContext", name, fn)
}

// runStep is the body shared by [Run] and [RunWithContext]. The caller name is
// passed in so the "must be called from a flow" error names the function the
// user actually called.
func runStep[Out any](ctx context.Context, caller, name string, fn func(context.Context) (Out, error)) (Out, error) {
	fc := flowContextKey.FromContext(ctx)
	if fc == nil {
		var z Out
		return z, fmt.Errorf("%s(%q): must be called from a flow", caller, name)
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

// Run runs the flow in the context of another flow.
func (f *Flow[In, Out, Stream]) Run(ctx context.Context, input In) (Out, error) {
	return f.Action.Run(ctx, input, nil)
}

// Stream runs the flow in the context of another flow and streams the output.
// It returns a function whose argument function (the "yield function") will be repeatedly
// called with the results.
//
// If the yield function is passed a non-nil error, the flow has failed with that
// error; the yield function will not be called again.
//
// If the yield function's [StreamingFlowValue] argument has Done == true, the value's
// Output field contains the final output; the yield function will not be called
// again.
//
// Otherwise the Stream field of the passed [StreamingFlowValue] holds a streamed result.
func (f *Flow[In, Out, Stream]) Stream(ctx context.Context, input In) func(func(*StreamingFlowValue[Out, Stream], error) bool) {
	return func(yield func(*StreamingFlowValue[Out, Stream], error) bool) {
		done := false
		cb := func(ctx context.Context, s Stream) error {
			if done {
				return errStop
			}
			if ctx.Err() != nil {
				return ctx.Err()
			}
			if !yield(&StreamingFlowValue[Out, Stream]{Stream: s}, nil) {
				done = true
				return errStop
			}
			return nil
		}
		output, err := f.Action.Run(ctx, input, cb)
		if done || errors.Is(err, errStop) {
			// Consumer broke out of the loop; don't yield again.
			return
		}
		if err != nil {
			yield(nil, err)
		} else {
			yield(&StreamingFlowValue[Out, Stream]{Done: true, Output: output}, nil)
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
// flow-like action (e.g. via [NewBidiActionOf]) that
// should behave like a flow from the user's perspective — letting them
// call [Run] for sub-step tracking and see the flow name in spans —
// without going through the flow constructors.
//
// The flow constructors attach this context themselves; direct callers
// only need it when bypassing them, e.g. to set custom [BidiActionOptions].
func WithFlowContext(ctx context.Context, flowName string) context.Context {
	return flowContextKey.NewContext(ctx, &flowContext{flowName: flowName})
}
