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

// ToolFailScope identifies a single tool invocation so a [ToolFailError]
// raised inside a nested Generate loop does not leak into an enclosing loop.
// The non-zero field guarantees distinct allocations compare unequal.
type ToolFailScope struct {
	_ byte
}

// ToolFailError marks a tool error as a hard failure of the tool loop rather
// than a soft error returned to the model. Created by tool.Fail, read by
// generate.go, which fails the generation loop with ErrToolFailed.
type ToolFailError struct {
	Err   error
	Scope *ToolFailScope
}

func (e *ToolFailError) Error() string { return e.Err.Error() }

func (e *ToolFailError) Unwrap() error { return e.Err }
