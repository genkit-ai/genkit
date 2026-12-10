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

// Package tool provides the runtime verbs called from inside a running tool
// function or WrapTool hook: [Interrupt], [Fail], [AttachParts],
// [AttachMetadata], [SendChunk], [ResumeData], [OriginalInput], and, in a hook,
// [Released]. They take the [context.Context] the tool function receives, so
// they work in every tool.
//
// Everything for building and wiring a tool (constructors and types) lives in
// package [genkit], and everything that acts on a value you already hold lives on
// that value: to resolve an interrupted tool request, claim it with
// [genkit.ResumableTool.Interrupted] and use the verbs of the
// [genkit.InterruptedCall], or, holding only the part, use [genkit.Part.ToToolRestart]
// and [genkit.Part.ToToolResponse]. Read the interrupt data itself with
// [genkit.InterruptAs].
package tool

import (
	"context"
	"errors"
	"fmt"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/internal/base"
)

// Interrupt returns the error a tool function returns to pause generation and
// send data to the caller. The interrupted tool request surfaces in
// [genkit.ModelResponse.Interrupts]; the caller claims it with
// [genkit.ResumableTool.Interrupted], reads the data with
// [genkit.InterruptAs], and restarts the tool with [genkit.InterruptedCall.Restart] or
// answers it with [genkit.InterruptedCall.Respond]. Middleware returns it from a
// WrapTool hook to hold a tool call without executing it.
//
//	func(ctx context.Context, in TransferInput, resume *Confirmation) (*TransferOutput, error) {
//		if resume == nil {
//			return nil, tool.Interrupt(ctx, TransferInterrupt{Reason: "large_amount", Amount: in.Amount})
//		}
//		...
//	}
//
// ctx is the context the tool function or hook received. It names the stage
// raising the interrupt, and the restart that answers it reaches that stage
// alone: for a tool function, its resume parameter; for a WrapTool hook,
// [ResumeData] in that hook, after which the tool runs as a fresh call and may
// interrupt on its own (see [Released]).
//
// data must serialize to a JSON object (a struct or a map): it lands on the
// interrupted tool request as [genkit.ToolInterrupt] data, which the wire protocol
// encodes as a JSON object, and it is converted to that object here, so the
// data has the same shape in process as after a wire hop. For a value that
// serializes to a JSON scalar or array (e.g. a string, number, or slice)
// Interrupt returns a plain error instead of an interrupt, which fails the
// tool call with a message naming the constraint; wrap such values in a
// struct or map field instead.
func Interrupt(ctx context.Context, data any) error {
	m, err := base.ObjectPayload(data, "interrupt data")
	if err != nil {
		return fmt.Errorf("tool.Interrupt: %w", err)
	}
	ie := &base.ToolInterruptError{RaisedBy: base.ToolHookKey.FromContext(ctx)}
	if m != nil {
		ie.Data = m
	}
	return ie
}

// Fail marks err as a result for the model rather than a failure of the tool
// loop. The loop answers the tool call with {"error": err.Error()} (see
// [genkit.ToolResponse.IsError]) and continues, so the model can correct its input
// and try again. Return any other error to stop the loop.
//
// Use it for errors the model can act on, such as invalid input or a missing
// record. A WrapTool hook may also return it. To return every error of a
// tool you do not own to the model, use the SoftToolErrors middleware in
// middleware instead. [IsFailError] reports whether an error
// was made with Fail.
//
// ctx is the context the tool function or hook received, as for [Interrupt].
//
//	rows, err := db.Query(ctx, in.SQL)
//	if errors.Is(err, ErrSyntax) {
//		return nil, tool.Fail(ctx, err) // the model fixes the query
//	}
//	return rows, err // a lost connection stops the loop
func Fail(ctx context.Context, err error) error {
	if err == nil {
		return nil
	}
	return &base.ToolFailError{Err: err}
}

// SendChunk streams an [genkit.ModelResponseChunk] during tool execution, e.g.
// progress for a slow tool. The tool builds the chunk itself and has full
// control over its contents; set its Role to [genkit.RoleTool] so the client can
// tell it from the model's own output.
//
// This is best-effort: if no streaming callback is available (e.g., the
// tool is called via a non-streaming Generate), the call is a no-op.
// The tool's final return value is always the authoritative response.
func SendChunk(ctx context.Context, chunk *genkit.ModelResponseChunk) {
	send := base.ToolChunkSenderKey.FromContext(ctx)
	if send == nil {
		return
	}
	send(ctx, chunk)
}

// AttachParts attaches additional content parts (e.g., media) to the tool's
// response. This can be called from any tool to produce a multipart response
// without changing the function signature, and from a WrapTool hook, before
// or after it runs the tool: the parts collect for the whole call and land
// on the response in call order. A nil part is ignored, so a constructor's
// failed result can be passed without a check.
//
// The parts are folded into the response when the call returns, so they must
// be attached before then: a goroutine the tool spawns may attach as long as
// the tool waits for it, and one that outlives the call attaches to nothing.
// Safe for concurrent use from such goroutines, with no ordering guarantee
// across them.
func AttachParts(ctx context.Context, parts ...*genkit.Part) {
	sink := base.ToolPartSinkKey.FromContext(ctx)
	if sink == nil {
		return
	}
	for _, p := range parts {
		if p != nil {
			sink.Add(p)
		}
	}
}

// AttachMetadata adds metadata to the tool's response, as
// [genkit.MultipartToolResponse.Metadata]. Like [AttachParts], it works from any
// tool and from a WrapTool hook, and what is attached collects for the whole
// call. Repeated calls merge, a later key replacing an earlier one, and the
// result is merged over the metadata of the response the call returns. A nil
// or empty map is ignored.
//
// It must be called before the call returns, under the same rules as
// [AttachParts]. The map is copied, so changing it afterwards has no effect.
func AttachMetadata(ctx context.Context, metadata map[string]any) {
	sink := base.ToolPartSinkKey.FromContext(ctx)
	if sink == nil {
		return
	}
	sink.AddMetadata(metadata)
}

// OriginalInput extracts the typed original input if the caller provided a new
// one when restarting the call (via [genkit.InterruptedCall.RestartWithInput] or
// [genkit.Part.ToToolRestartWithInput]). Returns the zero value
// and false if no new input was provided, the tool is not being resumed, or the
// type doesn't match.
func OriginalInput[In any](ctx context.Context) (In, bool) {
	v := base.ToolOriginalInputKey.FromContext(ctx)
	if v == nil {
		var zero In
		return zero, false
	}
	return base.ConvertTo[In](v)
}

// ResumeData extracts typed resume data (sent via [genkit.InterruptedCall.Restart]
// or [genkit.Part.ToToolRestart]) from the context of a restarted tool call, in
// the stage the restart answers: the tool function when the tool interrupted,
// or the WrapTool hook that raised the interrupt. Returns the zero value and
// false if the call is not a resumption, the restart answers another stage,
// or the data does not decode into T.
//
// Data the caller built as a T is returned as is. Any other data is read by
// its JSON shape, so a struct of another type with the same fields decodes
// the same in process as after a wire hop.
//
// Tool functions created with [genkit.NewResumableTool] receive the resume
// data as a parameter and don't need this; it is for middleware (e.g. a
// WrapTool hook deciding whether the call it held was approved).
func ResumeData[T any](ctx context.Context) (T, bool) {
	var zero T
	v := base.ToolResumeKey.FromContext(ctx)
	if v == nil {
		return zero, false
	}
	if t, ok := v.(T); ok {
		return t, true
	}
	m, err := base.ObjectPayload(v, "resume data")
	if err != nil {
		return zero, false
	}
	return base.ConvertTo[T](m)
}

// Released reports, in a WrapTool hook, whether the call is a restart that
// answers a later stage, a hook after this one or the tool's own interrupt,
// and the interrupted call records that this hook let it through (see
// [genkit.ToolInterrupt.ReleasedBy]). A hook that holds calls for approval passes
// such a restart on rather than holding it again. False in a fresh call, in
// the hook the restart answers (see [ResumeData]), in a hook the interrupted
// call does not record, such as one added to the chain since, in every hook
// when the restart replaced the call's input, and for an interrupt that does
// not record which stage raised it, whose answer every stage reads instead.
func Released(ctx context.Context) bool {
	return base.ToolReleasedKey.FromContext(ctx)
}

// IsInterruptError reports whether err is an interrupt raised by a tool call
// (see [Interrupt]) and returns the interrupt data as a map, nil for a bare
// interrupt. It is for code that runs a tool outside of [genkit.Generate],
// such as middleware; inside the loop, interrupts surface through
// [genkit.ModelResponse.Interrupts].
func IsInterruptError(err error) (bool, map[string]any) {
	var ie *base.ToolInterruptError
	if !errors.As(err, &ie) {
		return false, nil
	}
	// Interrupt normalized the payload when it raised the interrupt;
	// the conversion here covers an error built with a struct directly.
	m, _ := base.ObjectPayload(ie.Data, "interrupt data")
	return true, m
}

// IsFailError reports whether err, or any error it wraps, was made with
// [Fail]: an error the loop returns to the model as the tool's response
// instead of failing the generation. Use it to check in a test that a tool
// returns its error to the model.
func IsFailError(err error) bool {
	var fail *base.ToolFailError
	return errors.As(err, &fail)
}

// HintsMetadataKey is the key in a tool's metadata (set with
// [genkit.WithMetadata] and read from [genkit.ToolDefinition.Metadata]) that
// holds the tool's [Hints].
const HintsMetadataKey = "hints"

// Hints describe how a tool acts on the world, as MCP tool annotations do,
// with the same JSON names. Attach them to a tool with [genkit.WithMetadata]
// under [HintsMetadataKey], and read them from
// [genkit.ToolDefinition.Metadata]. They are hints, not guarantees: the code
// that reads them decides what to trust them for. A tool's own hints are what
// its author declared; the MCP plugin sets the hints of a server's tools only
// when told to trust them.
//
// A false or nil field is the cautious answer: a tool with no hints may change
// things, may not be safe to call twice, and may destroy data.
type Hints struct {
	// ReadOnly reports that the tool does not change its environment.
	ReadOnly bool `json:"readOnlyHint,omitempty"`
	// Idempotent reports that calling the tool again with the same input
	// has no further effect. It matters only when ReadOnly is false.
	Idempotent bool `json:"idempotentHint,omitempty"`
	// Destructive reports whether the tool may delete or overwrite data,
	// rather than only add to it; nil is unknown, which MCP treats as true.
	// It matters only when ReadOnly is false.
	Destructive *bool `json:"destructiveHint,omitempty"`
	// OpenWorld reports whether the tool reaches systems outside the app,
	// such as the web; nil is unknown, which MCP treats as true.
	OpenWorld *bool `json:"openWorldHint,omitempty"`
}
