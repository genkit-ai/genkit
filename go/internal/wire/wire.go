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

// Package wire holds the HTTP wire format that the action handler (package
// genkithttp) serves and the remote agent client (package exp) speaks, so
// the two sides share one definition and cannot drift apart.
//
// A request is a POST whose body is a [Request]. A non-streaming response is a
// [ResultResponse] on success and an [Error] on failure, with the HTTP status
// mapped from the error's status. A streaming response is server-sent events,
// one "data: " line per event: a [MessageResponse] per chunk, then one
// [ResultResponse] or [ErrorResponse].
package wire

import (
	"context"
	"encoding/json"

	"github.com/genkit-ai/genkit-go/v2/action"
	"github.com/genkit-ai/genkit-go/v2/internal/base"
	"github.com/genkit-ai/genkit-go/v2/internal/bidibridge"
	"github.com/genkit-ai/genkit-go/v2/status"
)

// Request is the body of a POST to an action.
type Request struct {
	// Data is the action's input.
	Data json.RawMessage `json:"data"`
	// Init is the session init of a bidi action, and is rejected for any
	// other action.
	Init json.RawMessage `json:"init,omitempty"`
}

// ResultResponse carries an action's final result.
type ResultResponse struct {
	Result json.RawMessage `json:"result"`
}

// MessageResponse carries one streamed chunk.
type MessageResponse struct {
	Message json.RawMessage `json:"message"`
}

// ErrorResponse carries the error that ended a stream.
type ErrorResponse struct {
	Error *Error `json:"error"`
}

// Error is a failure on the wire: the body of a non-streaming error response,
// and the payload of a streaming one. Details are included only when the error
// is public (or in the dev environment), so internal failure text stays off
// the wire.
type Error struct {
	Status  status.Name    `json:"status"`
	Message string         `json:"message"`
	Details map[string]any `json:"details,omitempty"`
}

// ClientMessage returns the message a client may see for err, and whether it
// is err's own text. The text leaves the process only when err was built with
// [status.PublicErrorf], or in the dev environment, where hiding a failure only
// hides it from the developer causing it. Otherwise it is a generic message
// derived from the status, so schema dumps, provider text, and internal
// identifiers stay server-side.
func ClientMessage(err error) (msg string, own bool) {
	msg, public := status.PublicMessage(err)
	switch {
	case public:
		return msg, true
	case base.CurrentEnvironment() == base.EnvironmentDev:
		if err != nil {
			return err.Error(), true
		}
	}
	if msg == "" {
		return "internal", false
	}
	return msg, false
}

// ClientError returns the wire error to send a client for err. Outside
// GENKIT_ENV=dev, non-public errors have both their message and details
// redacted so internal diagnostics never leave the process.
func ClientError(err error) Error {
	code := status.Of(err)
	if code == status.OK {
		code = status.Internal
	}
	msg, own := ClientMessage(err)
	var details map[string]any
	if own {
		if se := status.Convert(err); se != nil && len(se.Details) > 0 {
			details = se.Details
		}
	}
	return Error{
		Status:  code,
		Message: msg,
		Details: details,
	}
}

// Headers used by the durable streaming protocol (exported in genkithttp/exp).
const (
	// HeaderStreamID names a durable stream on responses and reconnect requests.
	HeaderStreamID = "X-Genkit-Stream-Id"
	// HeaderLastEventID is the standard SSE header a client sends on reconnect
	// to resume after the last chunk ID it received.
	HeaderLastEventID = "Last-Event-ID"
)

// SSEDataPrefix starts every server-sent event line the handler writes.
const SSEDataPrefix = "data: "

// RemoteAgentMetadataKey is the action descriptor metadata key that marks an
// agent action as a proxy for an agent in another process (see
// DefineRemoteAgent in exp). Code that serves every registered agent
// skips such actions, so a server does not expose another service's agent
// with its own credentials.
const RemoteAgentMetadataKey = "remoteAgent"

type servedActionKey struct{}

// WithServedAction marks ctx as the context of a request that a transport
// serves for the action with the given key. The action reads it with
// [ServesAction] to shape what it returns for a client, such as redacting
// internal error text. The mark names one action, so actions that the served
// action calls in turn do not read it as their own.
func WithServedAction(ctx context.Context, key string) context.Context {
	return context.WithValue(ctx, servedActionKey{}, key)
}

// ServesAction reports whether ctx is the context of a transport serving the
// action with the given key.
func ServesAction(ctx context.Context, key string) bool {
	k, _ := ctx.Value(servedActionKey{}).(string)
	return k != "" && k == key
}

// CheckInitSupported rejects an init payload aimed at an action that cannot
// accept one: it returns INVALID_ARGUMENT when init carries a value and the
// action is not bidi, and nil otherwise. Transports call it before committing
// to a response shape (e.g. before writing SSE headers) so the rejection
// surfaces as a proper request error on every path.
func CheckInitSupported(a action.Any, init json.RawMessage) error {
	if base.HasJSONValue(init) {
		if _, ok := bidibridge.AsBidi(a); !ok {
			return status.PublicErrorf(status.ErrInvalidArgument, "action %q does not accept init", a.Name())
		}
	}
	return nil
}

// RunActionWithOptionalInit runs an action through its JSON surface,
// dispatching to the bidi one-shot path when init carries a value. Init on a
// non-bidi action is rejected with INVALID_ARGUMENT. Shared by the reflection
// servers and genkithttp so the init-acceptance contract stays in one place.
func RunActionWithOptionalInit(ctx context.Context, a action.Any, input, init json.RawMessage, cb func(context.Context, json.RawMessage) error) (action.RunResult, error) {
	if err := CheckInitSupported(a, init); err != nil {
		return action.RunResult{}, err
	}
	if bidi, ok := bidibridge.AsBidi(a); ok && base.HasJSONValue(init) {
		return bidi.RunBidiJSON(ctx, input, cb, init)
	}
	return a.RunJSON(ctx, input, cb)
}
