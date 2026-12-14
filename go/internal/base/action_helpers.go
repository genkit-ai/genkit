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

package base

import (
	"fmt"
	"maps"
	"reflect"
	"strings"
)

// ResolveSchema returns schema with a "genkit:" $ref replaced by the schema
// registered under that name. A nil schema, or one without such a reference,
// is returned as it is. A reference to a name that is not registered is an
// error.
func ResolveSchema(r SchemaLookup, schema map[string]any) (map[string]any, error) {
	if schema == nil {
		return nil, nil
	}
	ref, ok := schema["$ref"].(string)
	if !ok {
		return schema, nil
	}
	name, found := strings.CutPrefix(ref, "genkit:")
	if !found {
		return schema, nil
	}
	if r == nil {
		return nil, fmt.Errorf("schema %q not found", name)
	}
	resolved := r.LookupSchema(name)
	if resolved == nil {
		return nil, fmt.Errorf("schema %q not found", name)
	}
	return resolved, nil
}

// SchemaFor returns the JSON schema describing values of type T: a deep copy
// of the explicit override when non-nil, otherwise a schema inferred from T.
// When unitMeansNone is true, the struct{} sentinel type ("no value") yields no
// schema at all; the stream and init slots use it so that actions without
// streaming or init don't advertise a schema for the sentinel.
func SchemaFor[T any](override map[string]any, unitMeansNone bool) map[string]any {
	if override != nil {
		return CloneMap(override)
	}
	if unitMeansNone && IsUnitType[T]() {
		return nil
	}
	return SchemaMapFor[T]()
}

// IsUnitType reports whether T is exactly struct{}, the sentinel type
// parameter meaning "no value" (no stream chunks, no init). Named empty
// struct types do not match and are treated as real types.
func IsUnitType[T any]() bool {
	return reflect.TypeFor[T]() == reflect.TypeFor[struct{}]()
}

// ShouldStripDynamicMarker reports whether registering into r makes the
// "dynamic" metadata marker stale. Definition-time registration drops it;
// registration into a per-request child registry leaves it intact so detached
// actions shared across concurrent requests are never mutated.
func ShouldStripDynamicMarker(metadata map[string]any, r ActionRegistrar) bool {
	if r.IsChild() {
		return false
	}
	_, ok := metadata["dynamic"]
	return ok
}

// WithoutDynamicMarker returns a copy of metadata without the "dynamic"
// marker. It copies rather than deletes in place: the map may be caller-owned
// or shared with another action.
func WithoutDynamicMarker(metadata map[string]any) map[string]any {
	m := maps.Clone(metadata)
	delete(m, "dynamic")
	return m
}
