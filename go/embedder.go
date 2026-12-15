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
	"slices"

	"genkit.dev/genkit/v2/action"
	"genkit.dev/genkit/v2/internal/base"
	"genkit.dev/genkit/v2/status"
)

// EmbedderFunc embeds the documents of a request. It receives the request's
// options as a typed Config: the framework deserializes the request's raw
// options into it before calling the function (see [NewEmbedder]).
type EmbedderFunc[Config any] = func(context.Context, *EmbedRequest, Config) (*EmbedResponse, error)

// EmbedderArg is the interface for embedder arguments. It is either an
// embedder value ([Embedder]) or a reference such as [EmbedderRef] whose name
// is looked up in the registry.
//
// EmbedderArg is sealed: only the embedders and references of this package
// satisfy it, so passing a model or a tool where an embedder is expected
// fails to compile.
type EmbedderArg interface {
	// Name returns the registry name of the embedder.
	Name() string
	embedderArg()
}

// EmbedderRef is a struct to hold embedder name and configuration.
type EmbedderRef struct {
	name   string
	config any
}

// NewEmbedderRef creates a new EmbedderRef with the given name and configuration.
func NewEmbedderRef(name string, config any) EmbedderRef {
	return EmbedderRef{name: name, config: config}
}

func (EmbedderRef) embedderArg() {}

// Name returns the name of the embedder.
func (e EmbedderRef) Name() string {
	return e.name
}

// Config returns the configuration to use by default for this embedder.
func (e EmbedderRef) Config() any {
	return e.config
}

// EmbedderSupports represents the supported capabilities of the embedder model.
type EmbedderSupports struct {
	// Input lists the types of data the model can process (e.g., "text", "image", "video").
	Input []string `json:"input,omitempty"`
	// Multilingual indicates whether the model supports multiple languages.
	Multilingual bool `json:"multilingual,omitempty"`
}

// EmbedderOptions represents the configuration options for an embedder.
type EmbedderOptions struct {
	// ConfigSchema is the JSON schema for the embedder's config.
	ConfigSchema map[string]any `json:"configSchema,omitempty"`
	// Label is a user-friendly name for the embedder model (e.g., "Google AI - Gemini Pro").
	Label string `json:"label,omitempty"`
	// Supports defines the capabilities of the embedder, such as input types and multilingual support.
	Supports *EmbedderSupports `json:"supports,omitempty"`
	// Dimensions specifies the number of dimensions in the embedding vector.
	Dimensions int `json:"dimensions,omitempty"`
	// Metadata is arbitrary key-value data attached to the action descriptor.
	Metadata map[string]any `json:"-"`
}

// Embedder is an embedder backed by a registry action. Create one with
// [NewEmbedder], or [Genkit.DefineEmbedder] in an application, and find a
// registered one with [Genkit.LookupEmbedder]. Pass it to [WithEmbedder] to use it
// for embedding, or return it from a plugin's Init for the framework to
// register.
//
// It implements [action.Any].
type Embedder struct {
	regBinder
	action *action.Action[*EmbedRequest, *EmbedResponse, struct{}] // named, not embedded; see Model
}

func newEmbedderHandle(act *action.Action[*EmbedRequest, *EmbedResponse, struct{}]) *Embedder {
	h := &Embedder{action: act}
	h.regBinder = base.NewRegisterBinder(h, func(g any) { registerAction(g.(*Genkit), act) })
	return h
}

// Pinned here so that breaking the interface fails the build at the type
// rather than at a call site.
var _ action.Any = (*Embedder)(nil)

// Name returns the registry name of the embedder, or "" for a nil embedder.
func (e *Embedder) Name() string {
	if e == nil {
		return ""
	}
	return e.action.Name()
}

func (*Embedder) embedderArg() {}

// Desc returns the embedder's action descriptor: its name, schemas, and
// metadata.
func (e *Embedder) Desc() action.Desc { return e.action.Desc() }

// RunJSON runs the embedder with a JSON-encoded [EmbedRequest] and returns the
// JSON-encoded [EmbedResponse]. The framework calls it to serve the embedder;
// application code calls [Embedder.Embed].
func (e *Embedder) RunJSON(ctx context.Context, input json.RawMessage, cb func(context.Context, json.RawMessage) error) (action.RunResult, error) {
	return e.action.RunJSON(ctx, input, cb)
}

// NewEmbedder creates an unregistered [Embedder]: return it from a
// plugin's Init for the framework to register, or register it with
// [Genkit.RegisterActions]. Applications should define embedders with [Genkit.DefineEmbedder].
//
// Config is the embedder's typed configuration; it is usually inferred from
// fn's signature. The framework deserializes the request's raw options into
// Config before calling fn: the exact Config type (or a pointer to it) and
// map[string]any (from the Dev UI and other JSON callers) are accepted, and
// mismatched types are rejected. The request's [EmbedRequest.Options] is
// normalized to the converted value, so it always matches the typed
// parameter. The config's JSON schema is inferred from Config unless
// [EmbedderOptions.ConfigSchema] overrides it.
func NewEmbedder[Config any](
	name string,
	opts *EmbedderOptions,
	fn EmbedderFunc[Config],
) *Embedder {
	if name == "" {
		panic("NewEmbedder: name is required")
	}

	o := EmbedderOptions{}
	if opts != nil {
		o = *opts
	}
	if o.Label == "" {
		o.Label = name
	}
	o.Supports = cloneEmbedderSupports(o.Supports)

	configSchema, inputSchema := actionConfigSchemas[Config](o.ConfigSchema, EmbedRequest{}, "options")
	metadata := actionMetadata(action.TypeEmbedder, map[string]any{
		// TODO: This should be under "embedder" but JS has it as "info".
		"info": map[string]any{
			"label":      o.Label,
			"dimensions": o.Dimensions,
			"supports": map[string]any{
				"input":        o.Supports.Input,
				"multilingual": o.Supports.Multilingual,
			},
		},
		"embedder": map[string]any{"customOptions": configSchema},
	}, o.Metadata)

	return newEmbedderHandle(action.New(action.TypeEmbedder, name, &action.Options{
		Metadata:    metadata,
		InputSchema: inputSchema,
	}, typedConfigFn(func(r *EmbedRequest) *any { return &r.Options }, fn)))
}

// LookupEmbedder looks up a registered [Embedder] by name (or full
// "/embedder/<name>" action key). It will try to resolve the embedder
// dynamically if not found. It returns nil if not resolved or if a key with a
// different action type prefix is passed.
func (g *Genkit) LookupEmbedder(name string) *Embedder {
	act := resolveActionFor[*EmbedRequest, *EmbedResponse, struct{}](g, action.TypeEmbedder, name)
	if act == nil {
		return nil
	}
	return newEmbedderHandle(act)
}

// Embed runs the given [Embedder].
func (e *Embedder) Embed(ctx context.Context, req *EmbedRequest) (*EmbedResponse, error) {
	if e == nil {
		return nil, status.Errorf(status.ErrInvalidArgument, "Embedder.Embed: embedder called on a nil embedder; check that all embedders are defined")
	}

	return e.action.Run(ctx, req, nil)
}

// Embed performs an embedding request using a flexible set of options
// provided via [EmbedderOption] arguments. It's a convenient way to generate
// embeddings from registered embedders without directly calling the embedder instance.
//
// # Options
//
//   - [WithEmbedder]: Specify the embedder (accepts an [Embedder] or [EmbedderRef])
//   - [WithEmbedderName]: Specify embedder by name string
//   - [WithConfig]: Set embedder-specific configuration
//   - [WithTextDocs]: Provide text to embed
//   - [WithDocs]: Provide [Document] instances to embed
//
// Example:
//
//	resp, err := g.Embed(ctx,
//		genkit.WithEmbedderName("myEmbedder"),
//		genkit.WithTextDocs("Hello, world!"),
//	)
//	if err != nil {
//		log.Fatalf("Embed failed: %v", err)
//	}
//
//	for i, embedding := range resp.Embeddings {
//		fmt.Printf("Embedding %d: %v\n", i, embedding.Embedding)
//	}
func (g *Genkit) Embed(ctx context.Context, opts ...EmbedderOption) (*EmbedResponse, error) {
	embedOpts := &embedderOptions{}
	for _, opt := range opts {
		if base.IsNil(opt) {
			continue
		}
		opt.applyEmbedder(embedOpts)
	}

	// IsNil also catches a nil *Embedder, which a lookup that found nothing
	// returns and which is not a nil EmbedderArg.
	if base.IsNil(embedOpts.Embedder) {
		return nil, status.Errorf(status.ErrInvalidArgument, "Embed: embedder must be set")
	}
	e, ok := embedOpts.Embedder.(*Embedder)
	if !ok {
		e = g.LookupEmbedder(embedOpts.Embedder.Name())
	}
	if e == nil {
		return nil, status.Errorf(status.ErrNotFound, "Embed: embedder not found: %s", embedOpts.Embedder.Name())
	}

	if embedRef, ok := embedOpts.Embedder.(EmbedderRef); ok && embedOpts.Config == nil {
		if cfg := embedRef.Config(); !base.IsNil(cfg) {
			embedOpts.Config = cfg
		}
	}

	req := &EmbedRequest{
		Input:   embedOpts.Documents,
		Options: embedOpts.Config,
	}

	return e.Embed(ctx, req)
}

// Overlay returns o with every field set in override replacing o's. A field
// left at its zero value in override keeps o's.
func (o EmbedderOptions) Overlay(override EmbedderOptions) EmbedderOptions {
	if override.ConfigSchema != nil {
		o.ConfigSchema = override.ConfigSchema
	}
	if override.Label != "" {
		o.Label = override.Label
	}
	if override.Supports != nil {
		o.Supports = override.Supports
	}
	if override.Dimensions != 0 {
		o.Dimensions = override.Dimensions
	}
	if override.Metadata != nil {
		o.Metadata = override.Metadata
	}
	return o
}

func cloneEmbedderSupports(s *EmbedderSupports) *EmbedderSupports {
	if s == nil {
		return &EmbedderSupports{}
	}
	c := *s
	c.Input = slices.Clone(s.Input)
	return &c
}
