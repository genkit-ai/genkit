// Copyright 2024 Google LLC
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
	"encoding/json"
	"fmt"
	"reflect"
	"slices"
	"strings"
)

// NormalizeInput recursively traverses a data structure and performs normalization:
//  1. Removes fields whose value is null, unless the schema says the field
//     may be null, as a "null" type, a branch of anyOf or oneOf, or an enum or
//     const of null does
//  2. Converts instances of float64 into int64 or float64 based on the schema's "type" property
//
// References to the schema's own $defs or definitions are followed, and the
// properties of every anyOf, oneOf and allOf branch are read, so a value is
// normalized against whichever of them describe it.
func NormalizeInput(data any, schema map[string]any) (any, error) {
	n := normalizer{root: schema}
	return n.normalize(data, n.expand(schema))
}

// normalizer carries the root schema, which references resolve against.
type normalizer struct {
	root map[string]any
}

func (n normalizer) normalize(data any, schemas []map[string]any) (any, error) {
	if data == nil {
		return data, nil
	}

	switch d := data.(type) {
	case float64:
		return convertFloat64(d, schemas)
	case map[string]any:
		return n.normalizeObject(d, schemas)
	case []any:
		return n.normalizeArray(d, schemas)
	default:
		return data, nil
	}
}

// expand is schema with each reference resolved and each anyOf, oneOf and
// allOf branch listed beside it, every one of them a schema the value may be
// read against.
func (n normalizer) expand(schema map[string]any) []map[string]any {
	var out []map[string]any
	seen := map[string]bool{}
	var walk func(map[string]any)
	walk = func(s map[string]any) {
		if s == nil {
			return
		}
		if ref, ok := s["$ref"].(string); ok {
			if seen[ref] {
				return
			}
			seen[ref] = true
			walk(n.resolve(ref))
		}
		out = append(out, s)
		for _, key := range []string{"anyOf", "oneOf", "allOf"} {
			branches, _ := s[key].([]any)
			for _, branch := range branches {
				if b, ok := branch.(map[string]any); ok {
					walk(b)
				}
			}
		}
	}
	walk(schema)
	return out
}

// resolve is the definition a local reference names, or nil for any other.
func (n normalizer) resolve(ref string) map[string]any {
	for _, prefix := range []string{"#/$defs/", "#/definitions/"} {
		if name, ok := strings.CutPrefix(ref, prefix); ok {
			defs, _ := n.root[strings.Trim(prefix[1:], "/")].(map[string]any)
			def, _ := defs[name].(map[string]any)
			return def
		}
	}
	return nil
}

// types is the type or list of types a schema declares.
func types(schema map[string]any) []any {
	switch t := schema["type"].(type) {
	case string:
		return []any{t}
	case []any:
		return t
	}
	return nil
}

// allowsNull reports whether any of schemas accepts null.
func allowsNull(schemas []map[string]any) bool {
	for _, s := range schemas {
		if slices.Contains(types(s), "null") {
			return true
		}
		if enum, ok := s["enum"].([]any); ok && slices.Contains(enum, nil) {
			return true
		}
		if c, ok := s["const"]; ok && c == nil {
			return true
		}
	}
	return false
}

// convertFloat64 converts a float64 to an int64 when the schemas describe an
// integer and not a number.
func convertFloat64(f float64, schemas []map[string]any) (any, error) {
	integer := false
	for _, s := range schemas {
		declared := types(s)
		if slices.Contains(declared, "number") {
			return f, nil
		}
		integer = integer || slices.Contains(declared, "integer")
	}
	if !integer {
		return f, nil
	}
	// Convert float64 to int64 if it represents a whole number
	if f == float64(int64(f)) {
		return int64(f), nil
	}
	return nil, fmt.Errorf("cannot convert %f to integer: not a whole number", f)
}

// normalizeObject normalizes map values by removing null fields the schemas
// do not allow and converting JSON numbers.
func (n normalizer) normalizeObject(obj map[string]any, schemas []map[string]any) (map[string]any, error) {
	newObj := make(map[string]any)
	for k, v := range obj {
		var props []map[string]any
		for _, s := range schemas {
			properties, _ := s["properties"].(map[string]any)
			if prop, ok := properties[k].(map[string]any); ok {
				props = append(props, n.expand(prop)...)
			}
		}
		if v == nil {
			if allowsNull(props) {
				newObj[k] = nil
			}
			continue
		}
		normalized, err := n.normalize(v, props)
		if err != nil {
			return nil, err
		}
		newObj[k] = normalized
	}
	return newObj, nil
}

// normalizeArray normalizes array values by converting JSON numbers and handling null elements.
func (n normalizer) normalizeArray(arr []any, schemas []map[string]any) ([]any, error) {
	var items []map[string]any
	for _, s := range schemas {
		if item, ok := s["items"].(map[string]any); ok {
			items = append(items, n.expand(item)...)
		}
	}
	newArr := make([]any, len(arr))
	for i, v := range arr {
		normalized, err := n.normalize(v, items)
		if err != nil {
			return nil, err
		}
		newArr[i] = normalized
	}
	return newArr, nil
}

// UnmarshalAndNormalize unmarshals JSON input, normalizes it according to the schema,
// validates it, and converts it to the target type T.
// For 'any' types, it preserves the actual types from the normalized data.
// For structured types, it marshals and unmarshals to properly populate the fields.
func UnmarshalAndNormalize[T any](input json.RawMessage, schema map[string]any) (T, error) {
	return UnmarshalAndNormalizeWith[T](input, schema, nil)
}

// UnmarshalAndNormalizeWith is UnmarshalAndNormalize with an optional
// precompiled schema: when compiled is non-nil, validation uses it instead of
// recompiling schema, which matters on per-chunk streaming hot paths. schema
// is still used for normalization and must describe the same schema.
func UnmarshalAndNormalizeWith[T any](input json.RawMessage, schema map[string]any, compiled *CompiledSchema) (T, error) {
	var zero T

	if len(input) == 0 {
		return zero, nil
	}

	var rawData any
	if err := json.Unmarshal(input, &rawData); err != nil {
		return zero, fmt.Errorf("failed to unmarshal input: %w", err)
	}

	normalized, err := NormalizeInput(rawData, schema)
	if err != nil {
		return zero, fmt.Errorf("invalid input: %w", err)
	}

	if compiled != nil {
		err = compiled.ValidateValue(normalized)
	} else {
		err = ValidateValue(normalized, schema)
	}
	if err != nil {
		return zero, err
	}

	// Check if T is 'any' type by comparing with a typed nil interface
	if reflect.TypeOf(zero) == nil || reflect.TypeOf(zero).Kind() == reflect.Interface && reflect.TypeOf(zero).NumMethod() == 0 {
		// Type T is 'any', use normalized value directly to preserve types
		// Handle nil specially since it can't be type-asserted
		if normalized == nil {
			return zero, nil
		}
		result, ok := normalized.(T)
		if !ok {
			return zero, fmt.Errorf("failed to convert normalized input to target type")
		}
		return result, nil
	}

	// For structured types, marshal/unmarshal to properly populate fields
	normalizedBytes, err := json.Marshal(normalized)
	if err != nil {
		return zero, fmt.Errorf("failed to marshal normalized input: %w", err)
	}

	var result T
	if err := json.Unmarshal(normalizedBytes, &result); err != nil {
		return zero, fmt.Errorf("failed to unmarshal normalized input: %w", err)
	}

	return result, nil
}
