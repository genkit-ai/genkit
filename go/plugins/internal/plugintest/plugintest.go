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

// Package plugintest holds helpers that the plugins' tests share. Plugins
// import only Genkit's public API, so a test that needs what the framework
// does internally, such as validating a value against a JSON schema the way
// an action boundary does, finds it here.
package plugintest

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	genkit "github.com/genkit-ai/genkit-go/v2"

	"github.com/xeipuuv/gojsonschema"
)

// ValidateValue reports whether v, marshaled to JSON, matches schema, with
// the validator Genkit's action boundary uses. A nil schema accepts every
// value.
func ValidateValue(v any, schema map[string]any) error {
	if schema == nil {
		return nil
	}
	data, err := json.Marshal(v)
	if err != nil {
		return fmt.Errorf("value is not valid JSON: %w", err)
	}
	s, err := json.Marshal(schema)
	if err != nil {
		return fmt.Errorf("schema is not valid JSON: %w", err)
	}
	result, err := gojsonschema.Validate(gojsonschema.NewBytesLoader(s), gojsonschema.NewBytesLoader(data))
	if err != nil {
		return fmt.Errorf("validating against the schema: %w", err)
	}
	if result.Valid() {
		return nil
	}
	var errs []string
	for _, e := range result.Errors() {
		errs = append(errs, "- "+e.String())
	}
	return fmt.Errorf("value does not match the schema:\n%s", strings.Join(errs, "\n"))
}

// JSONString returns v marshaled as JSON, or the marshaling error as a JSON
// string beginning "ERROR:".
func JSONString(v any) string {
	b, err := json.Marshal(v)
	if err != nil {
		b, _ = json.Marshal(fmt.Sprintf("ERROR: %v", err))
	}
	return string(b)
}

// DecodeConfig returns what a model function typed on C receives for a
// request with config: the framework's conversion of the raw config value.
// The exact type C, a pointer to it, map[string]any, and nil convert; another
// type is an error matching [status.ErrInvalidArgument].
func DecodeConfig[C any](config any) (C, error) {
	var got C
	m := genkit.NewModel("plugintest/decode", &genkit.ModelOptions{ConfigSchema: map[string]any{}},
		func(ctx context.Context, req *genkit.ModelRequest, cfg C, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			got = cfg
			return &genkit.ModelResponse{Message: genkit.NewModelTextMessage("")}, nil
		})
	_, err := m.Generate(context.Background(), &genkit.ModelRequest{
		Messages: []*genkit.Message{genkit.NewUserTextMessage("hi")},
		Config:   config,
	}, nil)
	return got, err
}
