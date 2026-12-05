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

// Package genkitbridge is an internal bridge that lets first-party Genkit
// subpackages (ai and exp) seed the active *genkit.Genkit into a context for
// genkit.FromContext without creating an import cycle or exposing a public
// setter on genkit.
package genkitbridge

import (
	"context"

	"github.com/genkit-ai/genkit-go/v2/core"
)

// SeedContext attaches host (a *genkit.Genkit) to ctx so it can be retrieved
// with genkit.FromContext. Installed by the genkit package's init.
//
// The host parameter is typed as any rather than *genkit.Genkit to keep this
// package free of an import cycle with genkit.
var SeedContext func(ctx context.Context, host any) context.Context

// SeedContextForRegistry returns ctx with a *genkit.Genkit backing reg
// attached, so it can be retrieved with genkit.FromContext. Installed by the
// genkit package's init; ai's generate loop calls it to seed each generation
// when called through its registry-level entry point.
var SeedContextForRegistry func(ctx context.Context, reg core.Registry) context.Context
