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

package base

import (
	"net/url"
	"strconv"
	"strings"
)

// InlineSchemaRefs returns schema with each local reference into its "$defs"
// or "definitions", such as "#/$defs/Node" or "#/$defs/Node/properties/x",
// replaced by the schema it points to, and the definitions removed, for
// providers that do not resolve references.
//
// A reference back into a definition it is already inside, which recursion
// produces, becomes an open object schema, since inlining it would never
// end, and so does a reference into the definitions that points at nothing.
// Other references are left as they are. schema is not modified; when it has
// no definitions it is returned as is.
//
// A recursive type is therefore only described down to its first repeat: for
// a Node whose root is written out, the root and one level of children. Below
// that, any object is accepted, and a provider's strict mode, which closes
// every object, accepts only {} there. Output deeper than that then fails
// validation against the original schema if the type has required fields.
func InlineSchemaRefs(schema map[string]any) map[string]any {
	out, _ := InlineSchemaRefsAndReport(schema)
	return out
}

// IsRecursiveSchema reports whether schema has a reference into its
// definitions that leads back to itself, which [InlineSchemaRefs] has to cut.
func IsRecursiveSchema(schema map[string]any) bool {
	_, recursive := InlineSchemaRefsAndReport(schema)
	return recursive
}

// InlineSchemaRefsAndReport is [InlineSchemaRefs], and also reports whether
// any recursion was cut, for callers that need both.
func InlineSchemaRefsAndReport(schema map[string]any) (map[string]any, bool) {
	defs, _ := schema["$defs"].(map[string]any)
	legacy, _ := schema["definitions"].(map[string]any)
	if len(defs) == 0 && len(legacy) == 0 {
		return schema, false
	}
	// lookup reports whether ref points into the definitions, and the schema
	// it points to, which is nil when there is none.
	lookup := func(ref string) (map[string]any, bool) {
		for prefix, from := range map[string]map[string]any{"#/$defs/": defs, "#/definitions/": legacy} {
			if pointer, ok := strings.CutPrefix(ref, prefix); ok {
				def, _ := resolvePointer(from, pointer).(map[string]any)
				return def, true
			}
		}
		return nil, false
	}
	open := func() map[string]any {
		return map[string]any{"type": "object", "additionalProperties": true}
	}

	expanding := map[string]bool{}
	recursive := false
	var inline func(v any, root bool) any
	inline = func(v any, root bool) any {
		switch v := v.(type) {
		case map[string]any:
			if ref, ok := v["$ref"].(string); ok {
				if def, ok := lookup(ref); ok {
					if expanding[ref] {
						recursive = true
						return open()
					}
					// A ref to a definition that does not exist would point at
					// nothing once the definitions are removed.
					resolved := open()
					if def != nil {
						expanding[ref] = true
						resolved = inline(def, false).(map[string]any)
						delete(expanding, ref)
					}
					if len(v) == 1 {
						return resolved
					}
					// Keywords beside the $ref apply too, and win where they
					// overlap.
					out := make(map[string]any, len(resolved)+len(v))
					for k, x := range resolved {
						out[k] = x
					}
					for k, x := range v {
						if k == "$ref" || root && (k == "$defs" || k == "definitions") {
							continue
						}
						out[k] = inline(x, false)
					}
					return out
				}
			}
			out := make(map[string]any, len(v))
			for k, x := range v {
				if root && (k == "$defs" || k == "definitions") {
					continue
				}
				out[k] = inline(x, false)
			}
			return out
		case []any:
			out := make([]any, len(v))
			for i, x := range v {
				out[i] = inline(x, false)
			}
			return out
		case []map[string]any:
			out := make([]any, len(v))
			for i, x := range v {
				out[i] = inline(x, false)
			}
			return out
		default:
			return v
		}
	}
	return inline(schema, true).(map[string]any), recursive
}

// resolvePointer follows the JSON Pointer segments in pointer, as they appear
// in a URI fragment, from v. It returns nil when a segment is missing.
func resolvePointer(v any, pointer string) any {
	for _, segment := range strings.Split(pointer, "/") {
		segment, err := url.PathUnescape(segment)
		if err != nil {
			return nil
		}
		segment = strings.NewReplacer("~1", "/", "~0", "~").Replace(segment)
		switch x := v.(type) {
		case map[string]any:
			v = x[segment]
		case []any:
			i, err := strconv.Atoi(segment)
			if err != nil || i < 0 || i >= len(x) {
				return nil
			}
			v = x[i]
		default:
			return nil
		}
	}
	return v
}
