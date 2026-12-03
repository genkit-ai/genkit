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

package genkit

import "github.com/genkit-ai/genkit-go/v2/core"

// ContextKey is a typed key for storing and retrieving request-scoped values in
// a [context.Context], with fallback to Dev UI / CLI (--context) and Dotprompt
// [core.ActionContext] entries.
type ContextKey[T any] = core.ContextKey[T]

// NewContextKey returns a new typed [ContextKey] associated with name for Dev
// UI (--context) and Dotprompt interoperability.
func NewContextKey[T any](name string) ContextKey[T] {
	return core.NewContextKey[T](name)
}
