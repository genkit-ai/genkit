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
	"maps"
	"reflect"
	"slices"
)

// WalkSubschemas replaces every subschema reachable from schema with visit's
// result: the members of properties, the items schema, a schema-valued
// additionalProperties, and the branches of anyOf, oneOf, and allOf, at every
// depth. Non-schema values (a boolean subschema, say) are left alone.
//
// schema itself is not visited, since a transform that widens or annotates
// fields usually means something different for the root. Apply visit to it
// directly when it should be included.
func WalkSubschemas(schema map[string]any, visit func(map[string]any) map[string]any) {
	if schema == nil {
		return
	}
	replace := func(sub any) (any, bool) {
		m, ok := sub.(map[string]any)
		if !ok {
			return sub, false
		}
		WalkSubschemas(m, visit)
		return visit(m), true
	}
	if props, ok := schema["properties"].(map[string]any); ok {
		for name, sub := range props {
			if next, ok := replace(sub); ok {
				props[name] = next
			}
		}
	}
	for _, key := range []string{"items", "additionalProperties"} {
		if next, ok := replace(schema[key]); ok {
			schema[key] = next
		}
	}
	for _, key := range []string{"anyOf", "oneOf", "allOf"} {
		branches, ok := schema[key].([]any)
		if !ok {
			continue
		}
		for i, sub := range branches {
			if next, ok := replace(sub); ok {
				branches[i] = next
			}
		}
	}
}

// CloneMap returns a deep copy of m, recursively copying nested maps, slices,
// exported fields of struct values, and pointers to plain-data structs and
// scalars so mutations to the result cannot reach the caller's data. Live
// objects (values with methods on their pointer type or unexported fields) pass
// through unchanged.
func CloneMap(m map[string]any) map[string]any {
	return cloneMap(m, nil)
}

// CloneValue returns a deep copy of plain-data value v using the same rules as
// [CloneMap].
func CloneValue(v any) any {
	return cloneDataValue(v, nil)
}

// CloneSchema returns a deep copy of schema, so a transform applied to the
// result cannot reach the caller's map.
func CloneSchema(schema map[string]any) map[string]any {
	return CloneMap(schema)
}

type visitKey struct {
	ptr uintptr
	typ reflect.Type
}

func cloneMap(m map[string]any, seen map[visitKey]reflect.Value) map[string]any {
	if m == nil {
		return nil
	}
	out := make(map[string]any, len(m))
	for k, v := range m {
		out[k] = cloneDataValue(v, seen)
	}
	return out
}

func isScalarKind(k reflect.Kind) bool {
	switch k {
	case reflect.Bool,
		reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64,
		reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr,
		reflect.Float32, reflect.Float64, reflect.Complex64, reflect.Complex128,
		reflect.String:
		return true
	}
	return false
}

// isPlainDataStruct reports whether t is a struct whose fields are all exported
// and whose pointer type has no methods, distinguishing plain wire/config data
// (such as MiddlewareRef, AgentMetadata, or ModelSupports) from live objects.
func isPlainDataStruct(t reflect.Type) bool {
	if t.Kind() != reflect.Struct || reflect.PointerTo(t).NumMethod() > 0 {
		return false
	}
	for i := range t.NumField() {
		if !t.Field(i).IsExported() {
			return false
		}
	}
	return true
}

func cloneStruct(rv reflect.Value, seen map[visitKey]reflect.Value) reflect.Value {
	t := rv.Type()
	var out reflect.Value
	for i := range t.NumField() {
		f := t.Field(i)
		if !f.IsExported() || isScalarKind(f.Type.Kind()) {
			continue
		}
		if !out.IsValid() {
			out = reflect.New(t).Elem()
			out.Set(rv)
		}
		fv := rv.Field(i)
		cloned := cloneDataValue(fv.Interface(), seen)
		if cloned == nil {
			out.Field(i).Set(reflect.Zero(f.Type))
		} else {
			out.Field(i).Set(reflect.ValueOf(cloned))
		}
	}
	if !out.IsValid() {
		return rv
	}
	return out
}

func cloneDataValue(v any, seen map[visitKey]reflect.Value) any {
	switch v := v.(type) {
	case nil, string, bool, int, int64, float64:
		return v
	case map[string]any:
		return cloneMap(v, seen)
	case map[string]string:
		return maps.Clone(v)
	case []any:
		if v == nil {
			return ([]any)(nil)
		}
		out := make([]any, len(v))
		for i, e := range v {
			out[i] = cloneDataValue(e, seen)
		}
		return out
	case []string:
		return slices.Clone(v)
	}

	rv := reflect.ValueOf(v)
	switch rv.Kind() {
	case reflect.Map:
		if rv.IsNil() {
			return v
		}
		out := reflect.MakeMapWithSize(rv.Type(), rv.Len())
		iter := rv.MapRange()
		for iter.Next() {
			val := cloneDataValue(iter.Value().Interface(), seen)
			if val == nil {
				out.SetMapIndex(iter.Key(), reflect.Zero(rv.Type().Elem()))
			} else {
				out.SetMapIndex(iter.Key(), reflect.ValueOf(val))
			}
		}
		return out.Interface()
	case reflect.Slice:
		if rv.IsNil() {
			return v
		}
		out := reflect.MakeSlice(rv.Type(), rv.Len(), rv.Len())
		for i := range rv.Len() {
			val := cloneDataValue(rv.Index(i).Interface(), seen)
			if val != nil {
				out.Index(i).Set(reflect.ValueOf(val))
			}
		}
		return out.Interface()
	case reflect.Struct:
		return cloneStruct(rv, seen).Interface()
	case reflect.Pointer:
		if rv.IsNil() {
			return v
		}
		et := rv.Type().Elem()
		if isScalarKind(et.Kind()) {
			ptr := reflect.New(et)
			ptr.Elem().Set(rv.Elem())
			return ptr.Interface()
		}
		if isPlainDataStruct(et) {
			key := visitKey{ptr: rv.Pointer(), typ: rv.Type()}
			if seen != nil {
				if prev, ok := seen[key]; ok {
					return prev.Interface()
				}
			} else {
				seen = make(map[visitKey]reflect.Value)
			}
			ptr := reflect.New(et)
			seen[key] = ptr
			ptr.Elem().Set(cloneStruct(rv.Elem(), seen))
			return ptr.Interface()
		}
	}
	return v
}
