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
	"maps"
	"slices"
	"strings"

	"genkit.dev/genkit/v2/action"
	"genkit.dev/genkit/v2/internal/base"
	"genkit.dev/genkit/v2/status"
	"github.com/yosida95/uritemplate/v3"
)

// ResourceArg is the interface for resource arguments passed to [WithResources].
// It is a [*Resource], a [ResourceName] referring to a registered resource, or
// a [ResourceSet] resolved when a resource part is expanded.
//
// ResourceArg is sealed: only the resource types and names of this package
// satisfy it.
type ResourceArg interface {
	// Name returns the name of the resource or resource set.
	Name() string
	resourceArg()
}

// ResourceName is a distinct type for a registered resource's name.
// Pass it to [WithResources] when no [*Resource] handle is at hand.
type ResourceName string

func (ResourceName) resourceArg() {}

// Name returns the name of the resource.
func (r ResourceName) Name() string {
	return string(r)
}

// ResourceSetFunc returns the resources of a [ResourceSet] for one generation.
type ResourceSetFunc = func(ctx context.Context) ([]*Resource, error)

// ResourceSet is a named set of resources resolved lazily when a generation
// expands a resource part, with that generation's context. Pass it to
// [WithResources] like a single resource:
//
//	genkit.Generate(ctx, g,
//		genkit.WithPromptParts(genkit.NewTextPart("Summarize:"), genkit.NewResourcePart("docs://readme")),
//		genkit.WithResources(docs),
//	)
//
// Create one with [NewResourceSet]. A type that embeds a ResourceSet is one
// too, so a client of a resource source (such as an MCP client) can be passed
// to [WithResources] directly.
type ResourceSet interface {
	ResourceArg
	// Resources returns the resources of the set for one generation.
	Resources(ctx context.Context) ([]*Resource, error)
}

// NewResourceSet returns a [ResourceSet] named name whose resources fn returns.
// The name identifies the set in errors and traces.
func NewResourceSet(name string, fn ResourceSetFunc) ResourceSet {
	if name == "" {
		panic("genkit.NewResourceSet: name is required")
	}
	if fn == nil {
		panic("genkit.NewResourceSet: fn is required")
	}
	return &resourceSet{name: name, fn: fn}
}

type resourceSet struct {
	name string
	fn   ResourceSetFunc
}

func (*resourceSet) resourceArg() {}

func (s *resourceSet) Name() string { return s.name }

func (s *resourceSet) Resources(ctx context.Context) ([]*Resource, error) {
	resources, err := s.fn(ctx)
	if err != nil {
		return nil, err
	}
	for _, res := range resources {
		if res == nil {
			return nil, errors.New("resource set returned a nil resource")
		}
	}
	return resources, nil
}

// ResourceInput represents the input to a resource function.
type ResourceInput struct {
	URI       string            `json:"uri"`                 // The resource URI.
	Variables map[string]string `json:"variables,omitempty"` // Variables extracted from URI template matching.
}

// ResourceOutput represents the output from a resource function.
type ResourceOutput struct {
	Content []*Part `json:"content"` // The content parts returned by the resource.
}

// ResourceFunc is a function that loads content for a resource.
type ResourceFunc = func(context.Context, *ResourceInput) (*ResourceOutput, error)

// Resource is a URI-addressed content provider backed by a registry action.
// Create one with [NewResource] or [NewResourceTemplate], or with
// [DefineResource] and [DefineResourceTemplate] in an application, and find a
// registered one with [LookupResource] or [FindMatchingResource]. Pass it to
// [WithResources] to make it available during generation ahead of registered
// resources.
//
// It implements [ResourceArg] and [action.Any].
type Resource struct {
	regBinder
	action   *action.Action[*ResourceInput, *ResourceOutput, struct{}] // named, not embedded; see Model
	uri      string                                                    // static URI; mutually exclusive with template
	template string                                                    // RFC 6570 URI template; mutually exclusive with uri
	tmpl     *uritemplate.Template                                     // pre-compiled template when template != ""
}

func newResourceHandle(act *action.Action[*ResourceInput, *ResourceOutput, struct{}], uri, template string, tmpl *uritemplate.Template) *Resource {
	h := &Resource{
		action:   act,
		uri:      uri,
		template: template,
		tmpl:     tmpl,
	}
	h.regBinder = base.NewRegisterBinder(h, func(g any) { registerAction(g.(*Genkit), act) })
	return h
}

func newResourceHandleFromAction(act *action.Action[*ResourceInput, *ResourceOutput, struct{}]) *Resource {
	var uri, template string
	var tmpl *uritemplate.Template
	if resourceMeta, ok := act.Desc().Metadata["resource"].(map[string]any); ok {
		uri, _ = resourceMeta["uri"].(string)
		template, _ = resourceMeta["template"].(string)
		if template != "" {
			tmpl, _ = uritemplate.New(template)
		}
	}
	return newResourceHandle(act, uri, template, tmpl)
}

// Pinned here so that breaking the interfaces fails the build at the type
// rather than at a call site.
var (
	_ action.Any  = (*Resource)(nil)
	_ ResourceArg = (*Resource)(nil)
)

func (*Resource) resourceArg() {}

// Name returns the registry name of the resource, or "" for a nil resource.
func (r *Resource) Name() string {
	if r == nil {
		return ""
	}
	return r.action.Name()
}

// URI returns the resource's static URI, or "" for a template or nil resource.
func (r *Resource) URI() string {
	if r == nil {
		return ""
	}
	return r.uri
}

// Template returns the resource's RFC 6570 URI template, or "" for a static or
// nil resource.
func (r *Resource) Template() string {
	if r == nil {
		return ""
	}
	return r.template
}

// Description returns the resource's human-readable description, or "" for a
// nil resource.
func (r *Resource) Description() string {
	if r == nil {
		return ""
	}
	return r.action.Desc().Description
}

// Desc returns the resource's action descriptor: its name, description,
// schemas, and metadata.
func (r *Resource) Desc() action.Desc {
	if r == nil {
		return action.Desc{}
	}
	return r.action.Desc()
}

// RunJSON runs the resource with a JSON-encoded [ResourceInput] and returns the
// JSON-encoded [ResourceOutput]. The framework calls it to serve the resource;
// application code calls [Resource.Execute].
func (r *Resource) RunJSON(ctx context.Context, input json.RawMessage, cb func(context.Context, json.RawMessage) error) (action.RunResult, error) {
	if r == nil {
		return action.RunResult{}, status.Errorf(status.ErrInvalidArgument, "Resource.RunJSON: resource called on a nil resource")
	}
	return r.action.RunJSON(ctx, input, cb)
}

// NewResource creates an unregistered [Resource] for a static URI.
// Register it later with [RegisterAction], or pass it per call via
// [WithResources]. Applications should define registered resources with
// [DefineResource].
//
// # Options
//
//   - [WithDescription]: Set a human-readable description
//   - [WithMetadata]: Attach arbitrary metadata to the action descriptor
func NewResource(name, uri string, fn ResourceFunc, opts ...ResourceOption) *Resource {
	if name == "" {
		panic("genkit.NewResource: name is required")
	}
	if uri == "" {
		panic("genkit.NewResource: uri is required")
	}
	if fn == nil {
		panic("genkit.NewResource: fn is required")
	}
	return newResource(name, uri, "", nil, fn, opts)
}

// NewResourceTemplate creates an unregistered [Resource] matching an RFC 6570
// URI template (for example "user://profile/{id}"). Register it later with
// [RegisterAction], or pass it per call via [WithResources]. Applications
// should define registered resources with [DefineResourceTemplate].
//
// It panics if template is empty or not a valid RFC 6570 URI template.
//
// # Options
//
//   - [WithDescription]: Set a human-readable description
//   - [WithMetadata]: Attach arbitrary metadata to the action descriptor
func NewResourceTemplate(name, template string, fn ResourceFunc, opts ...ResourceOption) *Resource {
	if name == "" {
		panic("genkit.NewResourceTemplate: name is required")
	}
	if template == "" {
		panic("genkit.NewResourceTemplate: template is required")
	}
	if fn == nil {
		panic("genkit.NewResourceTemplate: fn is required")
	}
	tmpl, err := uritemplate.New(template)
	if err != nil {
		panic(fmt.Sprintf("ai.NewResourceTemplate: invalid URI template %q: %v", template, err))
	}
	return newResource(name, "", template, tmpl, fn, opts)
}

func newResource(name, uri, template string, tmpl *uritemplate.Template, fn ResourceFunc, opts []ResourceOption) *Resource {
	rOpts := &resourceOptions{}
	for _, opt := range opts {
		if opt != nil {
			opt.applyResource(rOpts)
		}
	}

	resourceMeta := map[string]any{}
	if uri != "" {
		resourceMeta["uri"] = uri
	}
	if template != "" {
		resourceMeta["template"] = template
	}

	metadata := actionMetadata(action.TypeResource, map[string]any{
		"name":        name,
		"description": rOpts.Description,
		"resource":    resourceMeta,
		"dynamic":     true,
	}, rOpts.Metadata)

	wrapped := func(ctx context.Context, input *ResourceInput) (*ResourceOutput, error) {
		if input == nil || input.URI == "" {
			return nil, status.Errorf(status.ErrInvalidArgument, "resource %q: URI is required", name)
		}
		vars, ok := matchURI(uri, tmpl, input.URI)
		if !ok {
			return nil, status.Errorf(status.ErrInvalidArgument, "resource %q: URI %q does not match", name, input.URI)
		}
		out, err := fn(ctx, &ResourceInput{
			URI:       input.URI,
			Variables: vars,
		})
		if err != nil {
			return nil, err
		}
		if out == nil {
			return &ResourceOutput{Content: []*Part{}}, nil
		}
		return stampResourceMetadata(out, input.URI, template), nil
	}

	act := action.New(action.TypeResource, name, &action.Options{
		Description: rOpts.Description,
		Metadata:    metadata,
	}, wrapped)
	return newResourceHandle(act, uri, template, tmpl)
}

// matchURI checks whether candidate matches either staticURI or tmpl, and
// returns any extracted template variables.
func matchURI(staticURI string, tmpl *uritemplate.Template, candidate string) (map[string]string, bool) {
	if staticURI != "" {
		if candidate == staticURI {
			return map[string]string{}, true
		}
		return nil, false
	}
	if tmpl == nil {
		return nil, false
	}
	values := tmpl.Match(candidate)
	if values == nil {
		return nil, false
	}
	result := make(map[string]string, len(values))
	for name, value := range values {
		result[name] = value.String()
	}
	return result, true
}

// stampResourceMetadata clones each content part of out and records the
// resource's URI (and template, if any) under part.Metadata["resource"],
// preserving any nested resource as the inner entry with this resource as its
// parent (matching JS).
func stampResourceMetadata(out *ResourceOutput, uri, template string) *ResourceOutput {
	parts := make([]*Part, 0, len(out.Content))
	for _, p := range out.Content {
		if p == nil {
			continue
		}
		clone := p.Clone()
		if clone.Metadata == nil {
			clone.Metadata = map[string]any{}
		}
		info := map[string]any{"uri": uri}
		if template != "" {
			info["template"] = template
		}
		if existing, ok := clone.Metadata["resource"].(map[string]any); ok {
			resMeta := maps.Clone(existing)
			if _, hasParent := resMeta["parent"]; !hasParent {
				resMeta["parent"] = info
			}
			clone.Metadata["resource"] = resMeta
		} else {
			clone.Metadata["resource"] = info
		}
		parts = append(parts, clone)
	}
	return &ResourceOutput{Content: parts}
}

// Matches reports whether this resource matches the given URI.
func (r *Resource) Matches(uri string) bool {
	if r == nil {
		return false
	}
	_, ok := matchURI(r.uri, r.tmpl, uri)
	return ok
}

// ExtractVariables matches uri against this resource and returns any extracted
// template variables and whether it matched. For a static resource, a matching
// URI returns an empty map and true.
func (r *Resource) ExtractVariables(uri string) (map[string]string, bool) {
	if r == nil {
		return nil, false
	}
	return matchURI(r.uri, r.tmpl, uri)
}

// Execute runs the resource with the given input. For a template resource,
// template variables are extracted from input.URI automatically before calling
// the resource function.
func (r *Resource) Execute(ctx context.Context, input *ResourceInput) (*ResourceOutput, error) {
	if r == nil {
		return nil, status.Errorf(status.ErrInvalidArgument, "Resource.Execute: resource called on a nil resource; check that all resources are defined")
	}
	if input == nil {
		return nil, status.Errorf(status.ErrInvalidArgument, "Resource.Execute: input is required")
	}
	return r.action.Run(ctx, input, nil)
}

// FindMatchingResource finds a registered resource matching uri, or returns nil
// if none matches. Static URI matches take precedence over URI template
// matches; ties are broken by resource name.
func FindMatchingResource(g *Genkit, uri string) *Resource {
	var staticMatches, templateMatches []*Resource
	for _, a := range g.reg.listActions() {
		act, ok := a.(*action.Action[*ResourceInput, *ResourceOutput, struct{}])
		if !ok {
			continue
		}
		res := newResourceHandleFromAction(act)
		if !res.Matches(uri) {
			continue
		}
		if res.URI() != "" {
			staticMatches = append(staticMatches, res)
		} else {
			templateMatches = append(templateMatches, res)
		}
	}
	if len(staticMatches) > 0 {
		slices.SortFunc(staticMatches, func(a, b *Resource) int {
			return strings.Compare(a.Name(), b.Name())
		})
		return staticMatches[0]
	}
	if len(templateMatches) > 0 {
		slices.SortFunc(templateMatches, func(a, b *Resource) int {
			return strings.Compare(a.Name(), b.Name())
		})
		return templateMatches[0]
	}
	return nil
}

// LookupResource looks up a registered [Resource] by name and returns it, or
// nil if none is registered.
func LookupResource(g *Genkit, name string) *Resource {
	act := resolveActionFor[*ResourceInput, *ResourceOutput, struct{}](g, action.TypeResource, name)
	if act == nil {
		return nil
	}
	return newResourceHandleFromAction(act)
}

// resourceEntry holds one validated [WithResources] argument: either a concrete
// resource or a [ResourceSet] expanded only if a message contains a resource
// part.
type resourceEntry struct {
	res *Resource
	set ResourceSet
}

// validateResourceArgs validates resource arguments upfront, resolving any
// [ResourceName] against g so missing names fail fast even when no message
// references a resource part.
func validateResourceArgs(g *Genkit, args []ResourceArg) ([]resourceEntry, error) {
	if len(args) == 0 {
		return nil, nil
	}
	entries := make([]resourceEntry, 0, len(args))
	for _, arg := range args {
		if base.IsNil(arg) {
			return nil, status.Errorf(status.ErrInvalidArgument, "nil resource in WithResources")
		}
		switch v := arg.(type) {
		case *Resource:
			entries = append(entries, resourceEntry{res: v})
		case ResourceName:
			res := LookupResource(g, string(v))
			if res == nil {
				return nil, status.Errorf(ErrResourceNotFound, "resource %q not found", v)
			}
			entries = append(entries, resourceEntry{res: res})
		case ResourceSet:
			entries = append(entries, resourceEntry{set: v})
		default:
			return nil, status.Errorf(status.ErrInvalidArgument, "unsupported resource argument type %T", arg)
		}
	}
	return entries, nil
}

// hasResourcePart reports whether any message contains a resource part.
func hasResourcePart(messages []*Message) bool {
	for _, msg := range messages {
		if msg == nil {
			continue
		}
		for _, part := range msg.Content {
			if part.IsResource() {
				return true
			}
		}
	}
	return false
}

// expandResourceEntries resolves any [ResourceSet] entries with ctx.
func expandResourceEntries(ctx context.Context, entries []resourceEntry) ([]*Resource, error) {
	if len(entries) == 0 {
		return nil, nil
	}
	out := make([]*Resource, 0, len(entries))
	for _, e := range entries {
		if e.res != nil {
			out = append(out, e.res)
			continue
		}
		resources, err := e.set.Resources(ctx)
		if err != nil {
			return nil, fmt.Errorf("resource set %q: %w", e.set.Name(), err)
		}
		for _, res := range resources {
			if res == nil {
				return nil, status.Errorf(status.ErrInvalidArgument, "resource set %q returned a nil resource", e.set.Name())
			}
			out = append(out, res)
		}
	}
	return out, nil
}

// processResources validates args and replaces any resource parts in messages
// with their resolved content. Explicit args are checked last-to-first (so
// later resources override earlier ones with the same URI) before registered
// resources. When no message contains a resource part, messages is returned
// unchanged without expanding any [ResourceSet].
func processResources(ctx context.Context, g *Genkit, messages []*Message, args []ResourceArg) ([]*Message, error) {
	entries, err := validateResourceArgs(g, args)
	if err != nil {
		return nil, err
	}
	if !hasResourcePart(messages) {
		return messages, nil
	}
	explicit, err := expandResourceEntries(ctx, entries)
	if err != nil {
		return nil, err
	}

	processed := make([]*Message, len(messages))
	for i, msg := range messages {
		if msg == nil || !slices.ContainsFunc(msg.Content, func(p *Part) bool { return p.IsResource() }) {
			processed[i] = msg
			continue
		}
		content := make([]*Part, 0, len(msg.Content))
		for _, part := range msg.Content {
			if !part.IsResource() {
				content = append(content, part)
				continue
			}
			if part.Resource == nil || part.Resource.URI == "" {
				return nil, status.Errorf(ErrInvalidPart, "resource part has empty URI")
			}
			uri := part.Resource.URI
			res := matchExplicitResource(explicit, uri)
			if res == nil {
				res = FindMatchingResource(g, uri)
			}
			if res == nil {
				return nil, status.Errorf(ErrResourceNotFound, "no resource found for URI %q", uri)
			}
			out, err := res.Execute(ctx, &ResourceInput{URI: uri})
			if err != nil {
				return nil, fmt.Errorf("resource %q (%s): %w", res.Name(), uri, err)
			}
			if out != nil {
				content = append(content, out.Content...)
			}
		}
		processed[i] = &Message{
			Role:     msg.Role,
			Content:  content,
			Metadata: msg.Metadata,
		}
	}
	return processed, nil
}

func matchExplicitResource(resources []*Resource, uri string) *Resource {
	for i := len(resources) - 1; i >= 0; i-- {
		if resources[i].Matches(uri) {
			return resources[i]
		}
	}
	return nil
}
