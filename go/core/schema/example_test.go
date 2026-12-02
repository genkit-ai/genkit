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

package schema_test

import (
	"encoding/json"
	"fmt"

	"github.com/genkit-ai/genkit-go/v2/core/schema"
)

// A plugin curates the config schema it reflects from a provider SDK: it
// describes the fields a caller may set and hides the one a Genkit option
// owns.
func ExampleOverrides() {
	type Config struct {
		Temperature float64 `json:"temperature,omitempty"`
		Model       string  `json:"model,omitempty"`
	}
	s := schema.Infer(Config{})

	o := schema.Overrides{
		Descriptions: map[string]string{"temperature": "Sampling temperature."},
		Hidden:       []string{"model"}, // set with ai.WithModel instead
	}
	o.Apply(s)

	props, _ := json.Marshal(s["properties"])
	fmt.Println(string(props))
	// Output: {"model":true,"temperature":{"description":"Sampling temperature.","type":"number"}}
}
