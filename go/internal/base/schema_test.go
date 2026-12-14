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
	"reflect"
	"testing"
)

// walkTestSchema is shaped like a reflected SDK params struct: nested objects,
// an array of objects, and a branch schema, each of which the walker must reach.
func walkTestSchema() map[string]any {
	return map[string]any{
		"type":                 "object",
		"additionalProperties": false,
		"required":             []any{"model", "temperature"},
		"properties": map[string]any{
			"model":       map[string]any{"type": "string"},
			"temperature": map[string]any{"type": "number"},
			"thinking": map[string]any{
				"type":     "object",
				"required": []any{"budget"},
				"properties": map[string]any{
					"budget": map[string]any{"type": "integer"},
				},
			},
			"tools": map[string]any{
				"type": "array",
				"items": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"name": map[string]any{"type": "string"},
					},
				},
			},
			"effort": map[string]any{
				"oneOf": []any{
					map[string]any{"type": "string"},
					map[string]any{"type": "integer"},
				},
			},
		},
	}
}

func TestWalkSubschemasReachesEveryBranch(t *testing.T) {
	schema := walkTestSchema()
	var seen []string
	WalkSubschemas(schema, func(sub map[string]any) map[string]any {
		if t, ok := sub["type"].(string); ok {
			seen = append(seen, t)
		}
		sub["visited"] = true
		return sub
	})

	// One per named property, the array's items, the object inside it, and both
	// oneOf branches. The root is deliberately not visited.
	for _, want := range []string{"string", "number", "object", "array", "integer"} {
		if !contains(seen, want) {
			t.Errorf("walk never reached a %q subschema; saw %v", want, seen)
		}
	}
	if _, ok := schema["visited"]; ok {
		t.Error("walk visited the root, which callers handle themselves")
	}
	props := schema["properties"].(map[string]any)
	items := props["tools"].(map[string]any)["items"].(map[string]any)
	if got := items["properties"].(map[string]any)["name"].(map[string]any)["visited"]; got != true {
		t.Error("walk did not reach a property inside an array's items")
	}
	branch := props["effort"].(map[string]any)["oneOf"].([]any)[0]
	if got := branch.(map[string]any)["visited"]; got != true {
		t.Error("walk did not reach a oneOf branch")
	}
}

// A visit that returns a different map must replace the original, which is what
// lets a transform widen a subschema rather than only annotate it.
func TestWalkSubschemasHonorsReplacement(t *testing.T) {
	schema := walkTestSchema()
	WalkSubschemas(schema, func(sub map[string]any) map[string]any {
		return map[string]any{"replaced": true}
	})
	props := schema["properties"].(map[string]any)
	if got := props["model"].(map[string]any)["replaced"]; got != true {
		t.Error("a replaced property schema was not written back")
	}
}

// Reflected schemas carry non-schema values in the same slots (a boolean
// subschema, or additionalProperties: false), and the walker must step over
// them rather than panicking.
func TestWalkSubschemasSkipsNonSchemas(t *testing.T) {
	schema := map[string]any{
		"additionalProperties": false,
		"properties": map[string]any{
			"hidden": true,
			"real":   map[string]any{"type": "string"},
		},
	}
	WalkSubschemas(schema, func(sub map[string]any) map[string]any {
		sub["visited"] = true
		return sub
	})
	props := schema["properties"].(map[string]any)
	if props["hidden"] != true {
		t.Errorf("boolean subschema was rewritten to %v", props["hidden"])
	}
	if schema["additionalProperties"] != false {
		t.Errorf("additionalProperties: false was rewritten to %v", schema["additionalProperties"])
	}
	if props["real"].(map[string]any)["visited"] != true {
		t.Error("walk skipped the real subschema alongside the boolean one")
	}
}

func TestCloneSchemaIsDeep(t *testing.T) {
	original := walkTestSchema()
	clone := CloneSchema(original)
	if !reflect.DeepEqual(original, clone) {
		t.Fatal("clone does not equal the original")
	}
	clone["properties"].(map[string]any)["thinking"].(map[string]any)["properties"].(map[string]any)["budget"].(map[string]any)["type"] = "mutated"
	clone["required"].([]any)[0] = "mutated"

	origBudget := original["properties"].(map[string]any)["thinking"].(map[string]any)["properties"].(map[string]any)["budget"].(map[string]any)
	if got := origBudget["type"]; got != "integer" {
		t.Errorf("mutating the clone reached the original: type = %v", got)
	}
	if got := original["required"].([]any)[0]; got != "model" {
		t.Errorf("mutating the clone's array reached the original: %v", got)
	}
}

func TestCloneMapDeep(t *testing.T) {
	original := map[string]any{
		"nested":   map[string]any{"a": "b"},
		"strMap":   map[string]string{"k": "v"},
		"anySlice": []any{"x", map[string]any{"y": 1}},
		"strSlice": []string{"v1", "v2"},
		"intSlice": []int{1, 2},
		"intMap":   map[string]int{"n": 7},
		"nilSlice": ([]string)(nil),
		"empty":    []string{},
	}
	clone := CloneMap(original)
	if !reflect.DeepEqual(original, clone) {
		t.Fatal("clone does not equal original")
	}

	clone["nested"].(map[string]any)["a"] = "mutated"
	clone["strMap"].(map[string]string)["k"] = "mutated"
	clone["anySlice"].([]any)[0] = "mutated"
	clone["anySlice"].([]any)[1].(map[string]any)["y"] = 99
	clone["strSlice"].([]string)[0] = "mutated"
	clone["intSlice"].([]int)[0] = 99
	clone["intMap"].(map[string]int)["n"] = 99

	if got := original["nested"].(map[string]any)["a"]; got != "b" {
		t.Errorf("nested map mutated: got %v", got)
	}
	if got := original["strMap"].(map[string]string)["k"]; got != "v" {
		t.Errorf("strMap mutated: got %v", got)
	}
	if got := original["anySlice"].([]any)[0]; got != "x" {
		t.Errorf("anySlice mutated: got %v", got)
	}
	if got := original["anySlice"].([]any)[1].(map[string]any)["y"]; got != 1 {
		t.Errorf("nested map in slice mutated: got %v", got)
	}
	if got := original["strSlice"].([]string)[0]; got != "v1" {
		t.Errorf("strSlice mutated: got %v", got)
	}
	if got := original["intSlice"].([]int)[0]; got != 1 {
		t.Errorf("intSlice mutated: got %v", got)
	}
	if got := original["intMap"].(map[string]int)["n"]; got != 7 {
		t.Errorf("intMap mutated: got %v", got)
	}
	if clone["nilSlice"].([]string) != nil {
		t.Error("nil slice became non-nil")
	}
	if s := clone["empty"].([]string); s == nil || len(s) != 0 {
		t.Errorf("empty slice changed: %#v", s)
	}
}

type testLiveObj struct {
	Label string
}

func (o *testLiveObj) Ping() string { return o.Label }

func TestCloneMapStructsAndPlainPointers(t *testing.T) {
	type plainMeta struct {
		Name   string
		Schema map[string]any
		Tags   []string
	}
	type plainRef struct {
		Name   string
		Config any
	}
	type cyclicNode struct {
		Name string
		Next *cyclicNode
	}

	cycle := &cyclicNode{Name: "a"}
	cycle.Next = cycle
	live := &testLiveObj{Label: "live"}
	temp := 0.5

	original := map[string]any{
		"meta": plainMeta{
			Name:   "agent",
			Schema: map[string]any{"type": "object", "properties": map[string]any{"x": map[string]any{"type": "string"}}},
			Tags:   []string{"t1"},
		},
		"refs": []*plainRef{
			{Name: "mw", Config: map[string]any{"k": "v"}},
		},
		"temp":  &temp,
		"live":  live,
		"cycle": cycle,
	}

	clone := CloneMap(original)

	// Mutate struct value's nested map and slice.
	cm := clone["meta"].(plainMeta)
	cm.Schema["properties"].(map[string]any)["x"].(map[string]any)["type"] = "integer"
	cm.Tags[0] = "mutated"
	if got := original["meta"].(plainMeta).Schema["properties"].(map[string]any)["x"].(map[string]any)["type"]; got != "string" {
		t.Errorf("struct value map mutated: %v", got)
	}
	if got := original["meta"].(plainMeta).Tags[0]; got != "t1" {
		t.Errorf("struct value slice mutated: %v", got)
	}

	// Mutate plain-data pointer struct and its Config map.
	cr := clone["refs"].([]*plainRef)[0]
	cr.Name = "mutated"
	cr.Config.(map[string]any)["k"] = "mutated"
	if origRef := original["refs"].([]*plainRef)[0]; origRef.Name != "mw" || origRef.Config.(map[string]any)["k"] != "v" {
		t.Errorf("plain pointer struct mutated: %+v", origRef)
	}

	// Mutate scalar pointer.
	*clone["temp"].(*float64) = 0.9
	if temp != 0.5 {
		t.Errorf("scalar pointer mutated: %v", temp)
	}

	// Live object pointer with methods passes through unchanged.
	if clone["live"].(*testLiveObj) != live {
		t.Error("live object pointer was copied instead of kept by reference")
	}

	// Cyclic plain struct pointer is copied without infinite recursion.
	cc := clone["cycle"].(*cyclicNode)
	if cc == cycle || cc.Next != cc || cc.Name != "a" {
		t.Errorf("cyclic struct clone broken: %+v", cc)
	}
}

func contains(haystack []string, needle string) bool {
	for _, s := range haystack {
		if s == needle {
			return true
		}
	}
	return false
}
