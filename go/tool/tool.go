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
// [AttachMetadata], [SendChunk], [ResumeDataAs], [OriginalInputAs], and, in a hook,
// [Released]. They take the [context.Context] the tool function receives, so
// they work in every tool.
//
// Everything for building and wiring a tool (constructors and types) lives in
// package [genkit], and everything that acts on a value you already hold lives on
// that value: to resolve an interrupted tool request, claim it with
// [genkit.ResumableTool.Interrupted] and use the verbs of the
// [genkit.InterruptedCall], or, holding only the part, use [genkit.Part.ToToolRestart]
// and [genkit.Part.ToToolResponse]. Read the interrupt data itself with
// [genkit.Part.InterruptAs].
package tool

import (
	"context"
	"fmt"

	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/internal/base"
)

// Interrupt returns the error a tool function returns to pause generation and
// send data to the caller. The interrupted tool request surfaces in
// [genkit.ModelResponse.Interrupts]; the caller claims it with
// [genkit.ResumableTool.Interrupted], reads the data with
// [genkit.Part.InterruptAs], and restarts the tool with [genkit.InterruptedCall.Restart] or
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
// [ResumeDataAs] in that hook, after which the tool runs as a fresh call and may
// interrupt on its own (see [Released]).
//
// data must serialize to a JSON object (a struct or a map): it lands on the
// interrupted tool request as [genkit.ToolInterrupt] data, which the wire protocol
// encodes as a JSON object, and it is converted to that object here, so the
// data has the same shape in process as after a wire hop. For a value that
// serializes to a JSON scalar or array (e.g. a string, number, or slice)
// Interrupt returns a hard tool failure (as with [Fail]) instead of an
// interrupt, stopping the loop with a message naming the constraint; wrap such
// values in a struct or map field instead.
func Interrupt(ctx context.Context, data any) error {
	m, err := base.ObjectPayload(data, "interrupt data")
	if err != nil {
		return Fail(ctx, fmt.Errorf("tool.Interrupt: %w", err))
	}
	ie := &base.ToolInterruptError{RaisedBy: base.ToolHookKey.FromContext(ctx)}
	if m != nil {
		ie.Data = m
	}
	return ie
}

// Fail marks err as a hard failure of the tool loop rather than an error
// returned to the model. By default, errors returned by a tool or WrapTool
// hook answer the tool call with {"error": err.Error()} (see
// [genkit.ToolResponse.IsError]) so the model can recover or retry. Wrap an error
// with Fail to stop the loop immediately and fail the generation with
// [genkit.ErrToolFailed].
//
// Use it for unrecoverable failures such as a lost database connection or a
// misconfigured credential. A WrapTool hook may also return it. To fail the
// loop on every tool error without modifying tools, pass
// [genkit.WithFailOnToolError] to [genkit.Generate].
//
// ctx is the context the tool function or hook received, as for [Interrupt];
// it binds the failure to the current tool invocation so a failure inside a
// nested generation does not escape into an enclosing tool loop.
//
//	rows, err := db.Query(ctx, in.SQL)
//	if errors.Is(err, ErrLostConnection) {
//		return nil, tool.Fail(ctx, err) // stops the generation loop
//	}
//	return rows, err // a syntax error returns to the model so it can retry
func Fail(ctx context.Context, err error) error {
	if err == nil {
		return nil
	}
	var scope *base.ToolFailScope
	if ctx != nil {
		scope = base.ToolFailScopeKey.FromContext(ctx)
	}
	return &base.ToolFailError{Err: err, Scope: scope}
}

// SendChunk streams a [genkit.ModelResponseChunk] during tool execution, e.g.
// progress for a slow tool. The tool builds the chunk itself and has full
// control over its contents; set its Role to [genkit.RoleTool] so the client can
// tell it from the model's own output.
//
// If no streaming callback is available (e.g., a non-streaming Generate) or
// chunk is nil, SendChunk is a no-op and returns nil. Otherwise it returns any
// error from the streaming callback (e.g., when a stream consumer stops early),
// so the tool can decide whether to abort or continue. The tool's final return
// value is always the authoritative response.
func SendChunk(ctx context.Context, chunk *genkit.ModelResponseChunk) error {
	if chunk == nil {
		return nil
	}
	send := base.ToolChunkSenderKey.FromContext(ctx)
	if send == nil {
		return nil
	}
	return send(ctx, chunk)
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

// AttachMetadata adds metadata to the tool's result, as
// [genkit.ToolResult.Metadata]. Like [AttachParts], it works from any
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

// OriginalInputAs extracts the typed original input if the caller provided a new
// one when restarting the call (via [genkit.InterruptedCall.RestartWithInput] or
// [genkit.Part.ToToolRestartWithInput]). Returns the zero value
// and false if no new input was provided, the tool is not being resumed, or the
// type doesn't match.
func OriginalInputAs[In any](ctx context.Context) (In, bool) {
	v := base.ToolOriginalInputKey.FromContext(ctx)
	if v == nil {
		var zero In
		return zero, false
	}
	return base.ConvertTo[In](v)
}

// ResumeDataAs extracts typed resume data (sent via [genkit.InterruptedCall.Restart]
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
func ResumeDataAs[T any](ctx context.Context) (T, bool) {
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
// the hook the restart answers (see [ResumeDataAs]), in a hook the interrupted
// call does not record, such as one added to the chain since, in every hook
// when the restart replaced the call's input, and for an interrupt that does
// not record which stage raised it, whose answer every stage reads instead.
func Released(ctx context.Context) bool {
	return base.ToolReleasedKey.FromContext(ctx)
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
