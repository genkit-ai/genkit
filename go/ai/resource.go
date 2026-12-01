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

package ai

import (
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"net/url"
	"strings"

	"github.com/firebase/genkit/go/v2/core"
	"github.com/firebase/genkit/go/v2/core/api"
	"github.com/firebase/genkit/go/v2/core/status"
	"github.com/yosida95/uritemplate/v3"
)

// normalizeURI normalizes a URI for template matching by removing query parameters,
// fragments, and trailing slashes from the path.
func normalizeURI(rawURI string) string {
	// Parse the URI
	u, err := url.Parse(rawURI)
	if err != nil {
		// If parsing fails, return the original URI
		return rawURI
	}

	// Remove query parameters and fragment
	u.RawQuery = ""
	u.Fragment = ""

	// Remove trailing slash from path (but not from the root path)
	if len(u.Path) > 1 && strings.HasSuffix(u.Path, "/") {
		u.Path = strings.TrimSuffix(u.Path, "/")
	}

	return u.String()
}

// matches checks if a URI matches the given URI template.
func matches(templateStr, uri string) (bool, error) {
	template, err := uritemplate.New(templateStr)
	if err != nil {
		return false, fmt.Errorf("invalid URI template %q: %w", templateStr, err)
	}

	normalizedURI := normalizeURI(uri)
	values := template.Match(normalizedURI)
	return len(values) > 0, nil
}

// extractVariables extracts variables from a URI using the given URI template.
func extractVariables(templateStr, uri string) (map[string]string, error) {
	template, err := uritemplate.New(templateStr)
	if err != nil {
		return nil, fmt.Errorf("invalid URI template %q: %w", templateStr, err)
	}

	normalizedURI := normalizeURI(uri)
	values := template.Match(normalizedURI)
	if len(values) == 0 {
		return nil, fmt.Errorf("URI %q does not match template", uri)
	}

	// Convert uritemplate.Values to string map
	result := make(map[string]string)
	for name, value := range values {
		result[name] = value.String()
	}
	return result, nil
}

// ResourceInput represents the input to a resource function.
type ResourceInput struct {
	URI       string            `json:"uri"`                 // The resource URI
	Variables map[string]string `json:"variables,omitempty"` // Extracted variables from URI template matching
}

// ResourceOutput represents the output from a resource function.
type ResourceOutput struct {
	Content []*Part `json:"content"` // The content parts returned by the resource
}

// ResourceOptions configures a resource definition.
type ResourceOptions struct {
	// URI is the resource's static URI. Mutually exclusive with Template.
	URI string
	// Template is a URI template the resource matches. Mutually exclusive with URI.
	Template string
	// Description is the resource's human-readable description.
	Description string
	// Metadata is arbitrary key-value data attached to the action descriptor.
	Metadata map[string]any
}

// ResourceFunc is a function that loads content for a resource.
type ResourceFunc = func(context.Context, *ResourceInput) (*ResourceOutput, error)

// Resource is a URI-addressed content provider backed by a registry action.
// Create one with [NewResource], or [genkit.DefineResource] in an
// application, and find a registered one with [LookupResource] or
// [FindMatchingResource]. Pass it to [WithResources] to make it available
// during generation.
//
// It implements [api.Action]. It also promotes [core.Action.Run], the typed
// equivalent of [Resource.Execute].
type Resource struct {
	action[*ResourceInput, *ResourceOutput, struct{}]
}

// Pinned here so that breaking the interface fails the build at the type
// rather than at a call site.
var _ api.Action = (*Resource)(nil)

// Name returns the registry name of the resource, or "" for a nil resource.
func (r *Resource) Name() string {
	if r == nil {
		return ""
	}
	return r.action.Name()
}

// Register registers the resource with reg, making it available to lookups
// and to the Dev UI.
func (r *Resource) Register(reg api.Registry) { r.action.Register(reg) }

// Desc returns the resource's action descriptor: its name, schemas, and
// metadata.
func (r *Resource) Desc() api.ActionDesc { return r.action.Desc() }

// RunJSON runs the resource on a JSON-encoded [ResourceInput] and returns the
// JSON-encoded [ResourceOutput] with the run's trace and span IDs. The
// framework uses it to serve reflection and registry-driven calls; prefer
// [Resource.Execute].
func (r *Resource) RunJSON(ctx context.Context, input json.RawMessage, cb core.StreamCallback[json.RawMessage]) (*api.ActionRunResult[json.RawMessage], error) {
	if r == nil {
		return nil, status.Errorf(status.ErrInvalidArgument, "Resource.RunJSON: resource called on a nil resource; check that all resources are defined")
	}
	return r.action.RunJSON(ctx, input, cb)
}

// NewResource creates a resource but does not register it in the registry.
// It can be registered later via the Register method.
func NewResource(name string, opts *ResourceOptions, fn ResourceFunc) *Resource {
	metadata := resourceMetadata(name, opts)
	metadata["dynamic"] = true
	return &Resource{action: *core.NewAction(api.ActionTypeResource, name, &core.ActionOptions{Metadata: metadata}, fn)}
}

// resourceMetadata creates the metadata common to both DefineResource and NewResource.
func resourceMetadata(name string, opts *ResourceOptions) map[string]any {
	// Validate options - panic like other Define* functions
	if name == "" {
		panic("resource name is required")
	}
	if opts.URI != "" && opts.Template != "" {
		panic("cannot specify both URI and Template")
	}
	if opts.URI == "" && opts.Template == "" {
		panic("must specify either URI or Template")
	}

	// Create metadata with resource-specific information
	metadata := map[string]any{
		"type":        api.ActionTypeResource,
		"name":        name,
		"description": opts.Description,
		"resource": map[string]any{
			"uri":      opts.URI,
			"template": opts.Template,
		},
	}

	// Add user metadata
	if opts.Metadata != nil {
		maps.Copy(metadata, opts.Metadata)
	}

	return metadata
}

// Matches reports whether this resource matches the given URI.
func (r *Resource) Matches(uri string) bool {
	resourceMeta, ok := r.Desc().Metadata["resource"].(map[string]any)
	if !ok {
		return false
	}

	// Check static URI
	if staticURI, ok := resourceMeta["uri"].(string); ok && staticURI != "" {
		return staticURI == uri
	}

	// Check template
	if template, ok := resourceMeta["template"].(string); ok && template != "" {
		matches, err := matches(template, uri)
		if err != nil {
			return false
		}
		return matches
	}

	return false
}

// ExtractVariables extracts variables from a URI using this resource's template.
func (r *Resource) ExtractVariables(uri string) (map[string]string, error) {
	resourceMeta, ok := r.Desc().Metadata["resource"].(map[string]any)
	if !ok {
		return nil, fmt.Errorf("no resource metadata found")
	}

	// Static URI has no variables
	if staticURI, ok := resourceMeta["uri"].(string); ok && staticURI != "" {
		if staticURI == uri {
			return map[string]string{}, nil
		}
		return nil, fmt.Errorf("URI %q does not match static URI %q", uri, staticURI)
	}

	// Extract from template
	if template, ok := resourceMeta["template"].(string); ok && template != "" {
		return extractVariables(template, uri)
	}

	return nil, fmt.Errorf("no URI or template found in resource metadata")
}

// Execute runs the resource with the given input.
func (r *Resource) Execute(ctx context.Context, input *ResourceInput) (*ResourceOutput, error) {
	if r == nil {
		return nil, status.Errorf(status.ErrInvalidArgument, "Resource.Execute: resource called on a nil resource; check that all resources are defined")
	}
	return r.Run(ctx, input, nil)
}

// FindMatchingResource finds a resource that matches the given URI.
func FindMatchingResource(r api.Registry, uri string) (*Resource, *ResourceInput, error) {
	for _, a := range r.ListActions() {
		if action, ok := a.(*core.Action[*ResourceInput, *ResourceOutput, struct{}]); ok {
			res := &Resource{action: *action}
			if res.Matches(uri) {
				variables, err := res.ExtractVariables(uri)
				if err != nil {
					return nil, nil, err
				}
				return res, &ResourceInput{URI: uri, Variables: variables}, nil
			}
		}
	}

	return nil, nil, fmt.Errorf("no resource found for URI %q", uri)
}

// LookupResource looks up the resource in the registry by provided name and returns it.
func LookupResource(r api.Registry, name string) *Resource {
	action := core.ResolveActionFor[*ResourceInput, *ResourceOutput, struct{}](r, api.ActionTypeResource, name)
	if action == nil {
		return nil
	}
	return &Resource{action: *action}
}
