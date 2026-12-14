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

package action

import (
	"context"

	"genkit.dev/genkit/v2/internal/base"
	"genkit.dev/genkit/v2/status"
)

// StartOpFunc starts a background operation.
type StartOpFunc[In, Out any] = func(ctx context.Context, input In) (*Operation[Out], error)

// CheckOpFunc checks the status of a background operation.
type CheckOpFunc[Out any] = func(ctx context.Context, op *Operation[Out]) (*Operation[Out], error)

// CancelOpFunc cancels a background operation.
type CancelOpFunc[Out any] = func(ctx context.Context, op *Operation[Out]) (*Operation[Out], error)

// Operation represents a long-running operation started by a background action.
type Operation[Out any] struct {
	Action   string         `json:"action"`             // Key of the action that created this operation.
	ID       string         `json:"id"`                 // ID of the operation.
	Done     bool           `json:"done"`               // Whether the operation is complete.
	Output   Out            `json:"output,omitempty"`   // Result when done.
	Error    *status.Error  `json:"error,omitempty"`    // Error if the operation failed.
	Metadata map[string]any `json:"metadata,omitempty"` // Additional metadata.
}

// actionAlias is an unexported alias of [Action] used as the embedded field in
// [Background]. Embedding through the alias promotes Action's methods while
// leaving the field itself unexported, so the start action stays an internal
// detail rather than public surface.
type actionAlias[In, Out, Stream any] = Action[In, Out, Stream]

// Background starts, checks, and optionally cancels long-running background
// operations. It promotes the start action's methods (Name, Desc, Run,
// RunJSON), so it satisfies [Any].
type Background[In, Out any] struct {
	regBinder
	*actionAlias[In, *Operation[Out], struct{}]

	check  *Action[*Operation[Out], *Operation[Out], struct{}] // Sub-action that checks the status of a background operation.
	cancel *Action[*Operation[Out], *Operation[Out], struct{}] // Sub-action that cancels a background operation.
}

func newBackgroundBundle[In, Out any](
	start *Action[In, *Operation[Out], struct{}],
	check *Action[*Operation[Out], *Operation[Out], struct{}],
	cancel *Action[*Operation[Out], *Operation[Out], struct{}],
) *Background[In, Out] {
	b := &Background[In, Out]{
		actionAlias: start,
		check:       check,
		cancel:      cancel,
	}
	b.regBinder = base.NewActionRegisterBinder(b, func(r base.ActionRegistrar) { b.register(r) })
	return b
}

// Start starts a background operation.
func (b *Background[In, Out]) Start(ctx context.Context, input In) (*Operation[Out], error) {
	return b.Run(ctx, input, nil)
}

// Check checks the status of a background operation.
func (b *Background[In, Out]) Check(ctx context.Context, op *Operation[Out]) (*Operation[Out], error) {
	return b.check.Run(ctx, op, nil)
}

// Cancel attempts to cancel a background operation. It returns an error with
// status UNIMPLEMENTED if the background action does not support cancellation.
func (b *Background[In, Out]) Cancel(ctx context.Context, op *Operation[Out]) (*Operation[Out], error) {
	if !b.SupportsCancel() {
		return nil, status.Errorf(status.ErrUnimplemented, "action %q does not support canceling operations", b.Name())
	}

	return b.cancel.Run(ctx, op, nil)
}

// SupportsCancel returns whether the background action supports cancellation.
func (b *Background[In, Out]) SupportsCancel() bool {
	return b.cancel != nil
}

// register registers the background action itself under the start key and its
// check/cancel companions under their lifecycle keys.
func (b *Background[In, Out]) register(r base.ActionRegistrar) {
	b.actionAlias.bind(r)
	r.RegisterAction(b.actionAlias.desc.Key, b)
	b.check.register(r)
	if b.cancel != nil {
		b.cancel.register(r)
	}
}

// BackgroundOptions configures a background action created with [NewBackground].
type BackgroundOptions[In, Out any] struct {
	Description  string         // Human-readable description of the action. Metadata["description"] is used if empty; see [Options].
	Metadata     map[string]any // Arbitrary key-value data attached to the action descriptor.
	InputSchema  map[string]any // JSON schema for the start action's input. Inferred from In if nil.
	OutputSchema map[string]any // JSON schema for the start action's output. Inferred if nil.

	// Check checks the status of a background operation. Required.
	Check CheckOpFunc[Out]
	// Cancel cancels a background operation. Optional: nil means the action
	// does not support cancellation and no cancel action is registered.
	Cancel CancelOpFunc[Out]
}

func checkOpName(name string) string  { return name + "/check" }
func cancelOpName(name string) string { return name + "/cancel" }

// NewBackground creates a new background action without registering it.
// Register it with (*genkit.Genkit).RegisterActions or return it from a plugin's Init.
func NewBackground[In, Out any](
	atype Type,
	name string,
	opts *BackgroundOptions[In, Out],
	startFn StartOpFunc[In, Out],
) *Background[In, Out] {
	if name == "" {
		panic("NewBackground: name is required")
	}
	if startFn == nil {
		panic("NewBackground: startFn is required")
	}
	if opts == nil || opts.Check == nil {
		panic("NewBackground: opts.Check is required")
	}
	// Bind the lifecycle functions now so mutating opts after construction
	// cannot change the action's behavior.
	checkFn, cancelFn := opts.Check, opts.Cancel

	key := KeyFromName(atype, name)

	// One inferred Operation schema serves the whole bundle: the start action
	// outputs an Operation, and the check and cancel actions consume and
	// produce one.
	opSchema := base.SchemaMapFor[*Operation[Out]]()

	startOutputSchema := opts.OutputSchema
	if startOutputSchema == nil {
		startOutputSchema = opSchema
	}
	startAction := New(atype, name, &Options{
		Description:  opts.Description,
		Metadata:     opts.Metadata,
		InputSchema:  opts.InputSchema,
		OutputSchema: startOutputSchema,
	},
		func(ctx context.Context, input In) (*Operation[Out], error) {
			op, err := startFn(ctx, input)
			if err != nil {
				return nil, err
			}
			if op != nil {
				op.Action = key
			}
			return op, nil
		})

	opOpts := &Options{
		Description:  opts.Description,
		Metadata:     opts.Metadata,
		InputSchema:  opSchema,
		OutputSchema: opSchema,
	}

	checkAction := New(TypeCheckOperation, checkOpName(name), opOpts,
		func(ctx context.Context, op *Operation[Out]) (*Operation[Out], error) {
			updatedOp, err := checkFn(ctx, op)
			if err != nil {
				return nil, err
			}
			if updatedOp != nil {
				updatedOp.Action = key
			}
			return updatedOp, nil
		})

	var cancelAction *Action[*Operation[Out], *Operation[Out], struct{}]
	if cancelFn != nil {
		cancelAction = New(TypeCancelOperation, cancelOpName(name), opOpts,
			func(ctx context.Context, op *Operation[Out]) (*Operation[Out], error) {
				cancelledOp, err := cancelFn(ctx, op)
				if err != nil {
					return nil, err
				}
				if cancelledOp != nil {
					cancelledOp.Action = key
				}
				return cancelledOp, nil
			})
	}

	return newBackgroundBundle(startAction, checkAction, cancelAction)
}

var _ Any = (*Background[struct{}, struct{}])(nil)
