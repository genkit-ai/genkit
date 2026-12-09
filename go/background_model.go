// Copyright 2025 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//	http://www.apache.org/licenses/LICENSE-2.0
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

	"github.com/genkit-ai/genkit-go/v2/internal/base"
	"github.com/genkit-ai/genkit-go/v2/status"
)

// BackgroundModel is a model that runs long operations in the background,
// backed by registry actions. Create one with [NewBackgroundModel], or
// [genkit.DefineBackgroundModel] in an application, and find a registered one
// with [LookupBackgroundModel]. Return it from a plugin's Init for the
// framework to register.
//
// It implements [AnyAction], which lets a plugin resolver return the whole
// model as the resolved action (googlegenai's resolveAction does this), and
// the three component actions register together.
type BackgroundModel struct {
	regBinder
	action *BackgroundAction[*ModelRequest, *ModelResponse] // named, not embedded; see Model
}

func newBackgroundModelHandle(action *BackgroundAction[*ModelRequest, *ModelResponse]) *BackgroundModel {
	h := &BackgroundModel{action: action}
	h.regBinder = base.NewRegisterBinder(h, func(g any) { registerAction(g.(*Genkit), action) })
	return h
}

// Pinned here so that breaking the interface fails the build at the type
// rather than during plugin resolution.
var _ AnyAction = (*BackgroundModel)(nil)

// Name returns the registry name of the background model, or "" for a nil
// background model.
func (b *BackgroundModel) Name() string {
	if b == nil {
		return ""
	}
	return b.action.Name()
}

func (*BackgroundModel) modelArg() {}

// Desc returns the start action's descriptor: its name, schemas, and metadata.
func (b *BackgroundModel) Desc() ActionDesc { return b.action.Desc() }

// RunJSON starts an operation from a JSON-encoded [ModelRequest] and returns
// the JSON-encoded [ModelOperation]. The framework calls it to serve the
// model; application code calls [BackgroundModel.Start].
func (b *BackgroundModel) RunJSON(ctx context.Context, input json.RawMessage, cb func(context.Context, json.RawMessage) error) (RunResult, error) {
	return b.action.RunJSON(ctx, input, cb)
}

// Start starts a background operation and returns it without waiting for
// completion. Poll it with [BackgroundModel.Check].
func (b *BackgroundModel) Start(ctx context.Context, req *ModelRequest) (*ModelOperation, error) {
	if b == nil {
		return nil, status.Errorf(status.ErrInvalidArgument, "BackgroundModel.Start: start called on a nil background model; check that all background models are defined")
	}
	return b.action.Start(ctx, req)
}

// Check returns the current state of a background operation.
func (b *BackgroundModel) Check(ctx context.Context, op *ModelOperation) (*ModelOperation, error) {
	if b == nil {
		return nil, status.Errorf(status.ErrInvalidArgument, "BackgroundModel.Check: check called on a nil background model; check that all background models are defined")
	}
	return b.action.Check(ctx, op)
}

// Cancel cancels a running background operation. It fails with UNAVAILABLE if
// the model does not support cancellation; see
// [BackgroundModel.SupportsCancel].
func (b *BackgroundModel) Cancel(ctx context.Context, op *ModelOperation) (*ModelOperation, error) {
	if b == nil {
		return nil, status.Errorf(status.ErrInvalidArgument, "BackgroundModel.Cancel: cancel called on a nil background model; check that all background models are defined")
	}
	return b.action.Cancel(ctx, op)
}

// SupportsCancel reports whether the model was defined with a cancel
// function.
func (b *BackgroundModel) SupportsCancel() bool { return b.action.SupportsCancel() }

// ModelOperation is a background operation for a model.
type ModelOperation = Operation[*ModelResponse]

// BackgroundModelFunc starts a background model operation. It receives the
// request's config as a typed Config: the framework deserializes the
// request's raw config into it before calling the function (see
// [NewBackgroundModel]).
type BackgroundModelFunc[Config any] = func(ctx context.Context, req *ModelRequest, config Config) (*ModelOperation, error)

// CheckModelOpFunc checks the status of a background model operation.
type CheckModelOpFunc = func(ctx context.Context, op *ModelOperation) (*ModelOperation, error)

// CancelModelOpFunc cancels a background model operation.
type CancelModelOpFunc = func(ctx context.Context, op *ModelOperation) (*ModelOperation, error)

// BackgroundModelOptions configures a background model created with
// [NewBackgroundModel]. It extends [ModelOptions] with the operation
// lifecycle hooks a background model needs; the required start and check
// functions are constructor arguments.
type BackgroundModelOptions struct {
	ModelOptions

	// Cancel cancels a running operation. Optional: nil means the model does
	// not support canceling operations.
	Cancel CancelModelOpFunc

	// Metadata is arbitrary key-value data attached to the action descriptor.
	// It is merged over [ModelOptions.Metadata]; this field wins on key
	// conflicts.
	Metadata map[string]any
}

// LookupBackgroundModel looks up a registered [BackgroundModel] by name.
// It returns nil if the background model was not found.
func LookupBackgroundModel(g *Genkit, name string) *BackgroundModel {
	key := KeyFromName(ActionTypeBackgroundModel, name)
	action := LookupBackgroundAction[*ModelRequest, *ModelResponse](g, key)
	if action == nil {
		return nil
	}
	return newBackgroundModelHandle(action)
}

// NewBackgroundModel creates an unregistered [BackgroundModel]:
// return it from a plugin's Init for the framework to register, or register it
// with genkit.RegisterAction. Applications should define background models
// with genkit.DefineBackgroundModel.
//
// Config is the model's typed configuration; it is usually inferred from
// startFn's signature. See [NewModel] for how the request's config
// is deserialized.
func NewBackgroundModel[Config any](
	name string,
	opts *BackgroundModelOptions,
	startFn BackgroundModelFunc[Config],
	checkFn CheckModelOpFunc,
) *BackgroundModel {
	if name == "" {
		panic("NewBackgroundModel: name is required")
	}
	if startFn == nil {
		panic("NewBackgroundModel: startFn is required")
	}
	if checkFn == nil {
		panic("NewBackgroundModel: checkFn is required")
	}

	o := BackgroundModelOptions{}
	if opts != nil {
		o = *opts
	}
	labelExplicit := o.Label != ""
	if !labelExplicit {
		o.Label = name
	}
	o.Supports = cloneModelSupports(o.Supports)

	configSchema, inputSchema := modelConfigSchemas[Config](o.ConfigSchema, o.Versions)

	// The top-level Metadata wins over the embedded ModelOptions.Metadata on
	// key conflicts.
	metadata := modelActionMetadata(ActionTypeBackgroundModel, &o.ModelOptions, configSchema, o.ModelOptions.Metadata, o.Metadata)

	typedStartFn := func(ctx context.Context, req *ModelRequest) (*ModelOperation, error) {
		// req.Config was normalized to the exact Config type by
		// normalizeConfig below, so this hits the fast path.
		cfg, err := resolveConfig[Config](req.Config)
		if err != nil {
			return nil, err
		}
		return startFn(ctx, req, cfg)
	}

	mopts := &o.ModelOptions

	// normalizeConfig runs outermost so that the built-in wrappers and the
	// start function all see the typed, converted config on the request.
	fn := chainModelMiddleware(
		normalizeConfig[Config](name, o.Versions),
		simulateSystemPrompt(mopts, nil),
		augmentWithContext(mopts, nil),
		validateSupport(name, mopts),
	)(backgroundModelToModelFn(typedStartFn))

	wrappedFn := func(ctx context.Context, req *ModelRequest) (*ModelOperation, error) {
		resp, err := fn(ctx, req, nil)
		if err != nil {
			return nil, err
		}

		return modelOpFromResponse(resp)
	}

	// The label doubles as the description on all three component actions,
	// matching the JS background model surface. A label that was only
	// defaulted from the name yields to an explicit caller
	// Metadata["description"]: leaving Description empty lets core's
	// metadata fallback apply it.
	description := o.Label
	if !labelExplicit {
		if _, ok := metadata["description"].(string); ok {
			description = ""
		}
	}
	return newBackgroundModelHandle(NewBackgroundAction(ActionTypeBackgroundModel, name, &BackgroundActionOptions[*ModelRequest, *ModelResponse]{
		Description: description,
		Metadata:    metadata,
		InputSchema: inputSchema,
		Check:       checkFn,
		Cancel:      o.Cancel,
	}, wrappedFn))
}

// GenerateOperation performs a model generation request using a flexible set of options
// provided via [GenerateOption] arguments. It's designed for long-running generation
// tasks that may not complete immediately.
//
// Unlike [Generate], this function returns a [ModelOperation] which can be used to
// check the status of the operation and get the result. Use [CheckModelOperation] to
// poll for completion.
//
// GenerateOperation accepts the same options as [Generate]. See [Generate] for the full
// list of available options.
//
// Example:
//
//	op, err := genkit.GenerateOperation(ctx, g,
//		genkit.WithModelName("googleai/veo-3.1-generate-preview"),
//		genkit.WithPrompt("A banana riding a bicycle."),
//	)
//	if err != nil {
//		log.Fatalf("GenerateOperation failed: %v", err)
//	}
//
//	fmt.Println(op.ID)
//
//	// Check the status of the operation
//	op, err = genkit.CheckModelOperation(ctx, g, op)
//	if err != nil {
//		log.Fatalf("failed to check operation status: %v", err)
//	}
//
//	fmt.Println(op.Done)
//
//	// Get the result of the operation
//	fmt.Println(op.Output.Text())
func GenerateOperation(ctx context.Context, g *Genkit, opts ...GenerateOption) (*ModelOperation, error) {
	resp, err := Generate(ctx, g, opts...)
	if err != nil {
		return nil, err
	}

	return modelOpFromResponse(resp)
}

// CheckModelOperation checks the status of a background model operation by looking up the model and calling its Check method.
func CheckModelOperation(ctx context.Context, g *Genkit, op *ModelOperation) (*ModelOperation, error) {
	return CheckOperation[*ModelRequest](ctx, g, op)
}

// backgroundModelToModelFn wraps a background model start function into a [modelFunc] for middleware compatibility.
func backgroundModelToModelFn(startFn func(context.Context, *ModelRequest) (*ModelOperation, error)) modelFunc {
	return func(ctx context.Context, req *ModelRequest, cb ModelStreamCallback) (*ModelResponse, error) {
		op, err := startFn(ctx, req)
		if err != nil {
			return nil, err
		}

		if op.Metadata == nil {
			opCopy := *op
			opCopy.Metadata = make(map[string]any)
			op = &opCopy
		}

		return &ModelResponse{
			Operation: op,
			Request:   req,
		}, nil
	}
}

// modelOpFromResponse extracts a [ModelOperation] from a [ModelResponse].
func modelOpFromResponse(resp *ModelResponse) (*ModelOperation, error) {
	if resp.Operation == nil {
		return nil, status.Errorf(status.ErrFailedPrecondition, "background model did not return an operation")
	}

	return resp.Operation, nil
}
