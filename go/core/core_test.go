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

package core

import (
	"os"
	"testing"

	"github.com/genkit-ai/genkit-go/v2/internal/tracingtest"
)

// TestMain routes the package's spans through an in-memory Direct
// instrumentation, so runs carry real trace ids with no OpenTelemetry SDK.
// Tests that inspect traces use tracingtest.Capture.
func TestMain(m *testing.M) {
	tracingtest.InstallDefault()
	os.Exit(m.Run())
}
