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

// Package bidibridge connects reflection servers in the stable root genkit
// package to experimental bidirectional streaming actions in action/exp without
// importing action/exp from genkit.
package bidibridge

import (
	"context"
	"encoding/json"
	"iter"

	"github.com/genkit-ai/genkit-go/v2/action"
)

// Connection is the JSON-encoded view of an active bidirectional streaming
// session, matching actionx.BidiJSONConnection.
type Connection interface {
	Send(chunk json.RawMessage) error
	Close() error
	Receive() iter.Seq2[json.RawMessage, error]
	Output() (json.RawMessage, error)
}

// Target adapts a bidirectional streaming action for reflection servers.
type Target interface {
	RunBidiJSON(ctx context.Context, input json.RawMessage, cb func(context.Context, json.RawMessage) error, init json.RawMessage) (action.RunResult, error)
	ConnectJSON(ctx context.Context, init json.RawMessage) (Connection, error)
}

// Adapt converts an action into a [Target] when it supports bidirectional
// streaming. Set by action/exp in its init function.
var Adapt func(a any) (Target, bool)

// AsBidi returns a as a [Target] if action/exp is linked and a implements
// bidirectional streaming.
func AsBidi(a any) (Target, bool) {
	if Adapt == nil {
		return nil, false
	}
	return Adapt(a)
}
