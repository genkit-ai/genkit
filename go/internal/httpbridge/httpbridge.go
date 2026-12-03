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

// Package httpbridge lets the experimental genkithttp/exp package build
// genkithttp handler options that the stable genkithttp package does not
// export. genkithttp sets the functions in its init; each returns a
// genkithttp.HandlerOption as any, because this package cannot import
// genkithttp.
package httpbridge

import (
	"time"

	"github.com/genkit-ai/genkit-go/v2/core/x/streaming"
)

// StreamManagerOption returns a genkithttp.HandlerOption that sets the
// handler's durable stream manager.
var StreamManagerOption func(sm streaming.StreamManager) any

// StreamTimeoutOption returns a genkithttp.HandlerOption that bounds a
// durable run.
var StreamTimeoutOption func(d time.Duration) any
