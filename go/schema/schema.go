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

// Package schema builds and edits the JSON schemas Genkit exchanges as
// map[string]any: inferring one from a Go type, referring to a registered one
// by name, and the curation a plugin applies to a config schema reflected from
// a provider SDK's params struct.
package schema

import (
	"github.com/genkit-ai/genkit-go/v2/internal/base"
)

// Infer returns the JSON schema of v's type. The map is built fresh on every
// call, so the caller owns it and may change it. A type that implements
// [Provider], at any depth, contributes the schema it provides.
//
//	cfg := schema.Infer(MyConfig{})
func Infer(v any) map[string]any {
	return base.SchemaAsMap(base.InferJSONSchema(v))
}

// Provider is implemented by a type that describes its own JSON schema, such
// as one with a custom JSON encoding or only unexported fields. [Infer], and
// every schema Genkit infers from a Go type, uses the schema JSONSchema returns
// in place of reflecting over the type's fields. The method is called on the
// zero value, so it describes the type, not a value of it.
//
//	func (Celsius) JSONSchema() map[string]any {
//		return map[string]any{"type": "number", "minimum": -273.15}
//	}
type Provider interface {
	JSONSchema() map[string]any
}

// Ref returns a schema that refers to the schema registered under name, as
// [genkit.Genkit.RegisterSchema] and [genkit.Genkit.RegisterSchemaFor] register them. Genkit
// resolves the reference when it uses the schema.
func Ref(name string) map[string]any {
	return map[string]any{"$ref": "genkit:" + name}
}

// Walk replaces each subschema of s with what visit returns for it, after
// walking that subschema's own subschemas first. The subschemas are the
// members of properties, the items schema, a schema-valued
// additionalProperties, and the branches of anyOf, oneOf, and allOf, at every
// depth. A boolean subschema is not visited.
//
// s itself is not visited, since a transform of fields usually means
// something different for the root. Call visit on it directly when it should
// be included.
func Walk(s map[string]any, visit func(map[string]any) map[string]any) {
	base.WalkSubschemas(s, visit)
}
