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

package internal

import (
	"runtime"
	"strings"

	genkitinternal "github.com/firebase/genkit/go/internal"
)

// XGoogAPIClientHeader is the canonical HTTP header name Google Cloud APIs
// inspect for client library attribution.
const XGoogAPIClientHeader = "X-Goog-Api-Client"

// googleAPIClientHeader is computed once: neither the Genkit version nor the
// Go runtime version changes while the process runs.
var googleAPIClientHeader = "genkit-go/" + genkitinternal.Version + " gl-go/" + strings.TrimPrefix(runtime.Version(), "go")

// GoogleAPIClientHeader returns the X-Goog-Api-Client header value for Genkit
// Go requests sent to Google Cloud APIs (for example,
// "genkit-go/1.14.0 gl-go/1.24.2"). Including the gl-go runtime token ensures
// language attribution works even when requests go through non-Google SDKs
// (such as anthropic-sdk-go or openai-go) that do not append it themselves.
func GoogleAPIClientHeader() string {
	return googleAPIClientHeader
}

// IsGoogleAPIHost reports whether host targets a Google Cloud API endpoint
// (googleapis.com or any subdomain such as aiplatform.googleapis.com).
func IsGoogleAPIHost(host string) bool {
	host = strings.ToLower(strings.TrimSuffix(host, "."))
	return host == "googleapis.com" || strings.HasSuffix(host, ".googleapis.com")
}
