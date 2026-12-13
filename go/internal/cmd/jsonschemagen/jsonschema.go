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

package main

import (
	"bytes"
	"encoding/json"
	"fmt"
)

// Schema represents the subset of JSON Schema used for Go type generation.
type Schema struct {
	Type                 *OneOf[string, []string] `json:"type,omitempty"`
	Description          string                   `json:"description,omitempty"`
	Properties           map[string]*Schema       `json:"properties,omitempty"`
	AdditionalProperties *Schema                  `json:"additionalProperties,omitempty"`
	Required             []string                 `json:"required,omitempty"`
	Items                *Schema                  `json:"items,omitempty"`
	Enum                 []string                 `json:"enum,omitempty"`
	Not                  any                      `json:"not,omitempty"`
	AnyOf                []*Schema                `json:"anyOf,omitempty"`
	AllOf                []*Schema                `json:"allOf,omitempty"`
	Ref                  string                   `json:"$ref,omitempty"`
	Defs                 map[string]*Schema       `json:"$defs,omitempty"`
}

var (
	trueBytes  = []byte("true")
	falseBytes = []byte("false")
	nullBytes  = []byte("null")
)

// UnmarshalJSON handles boolean JSON Schemas ("true" and "false") in addition
// to standard schema objects.
func (s *Schema) UnmarshalJSON(data []byte) error {
	if bytes.Equal(data, trueBytes) {
		return nil
	}
	if bytes.Equal(data, falseBytes) {
		// False is equivalent to {"not": {}}.
		s.Not = &Schema{}
		return nil
	}
	type nomethod Schema
	return json.Unmarshal(data, (*nomethod)(s))
}

// OneOf[T1, T2] JSON-unmarshals as either T1 or T2.
type OneOf[T1, T2 any] struct{ any }

func (o *OneOf[T1, T2]) UnmarshalJSON(data []byte) error {
	if bytes.Equal(data, nullBytes) {
		return nil
	}
	var t1 T1
	if err := json.Unmarshal(data, &t1); err == nil {
		o.any = t1
		return nil
	}
	var t2 T2
	if err := json.Unmarshal(data, &t2); err == nil {
		o.any = t2
		return nil
	}
	return fmt.Errorf("could not unmarshal %q as %T or %T", data, t1, t2)
}

func (o *OneOf[T1, T2]) Any() any {
	if o == nil {
		return nil
	}
	return o.any
}
