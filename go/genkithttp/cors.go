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

package genkithttp

import (
	"net/http"
	"slices"
	"strconv"
	"strings"
	"time"
)

// CORSOptions configures the [CORS] middleware.
type CORSOptions struct {
	// AllowedOrigins lists permitted origins. Default: []string{"*"}.
	AllowedOrigins []string
	// AllowedMethods lists permitted HTTP methods. Default: []string{"POST", "OPTIONS"}.
	AllowedMethods []string
	// AllowedHeaders lists permitted request headers. Default: [DefaultAllowedHeaders].
	AllowedHeaders []string
	// ExposedHeaders lists response headers exposed to browsers. Default: [DefaultExposedHeaders].
	ExposedHeaders []string
	// AllowCredentials sets Access-Control-Allow-Credentials: true.
	AllowCredentials bool
	// MaxAge sets Access-Control-Max-Age on preflight responses when > 0.
	MaxAge time.Duration
}

// CORS returns standard [net/http] middleware applying CORS headers and
// answering OPTIONS preflight requests with 204 No Content.
//
// When specific origins are configured, a matching Origin is echoed back with
// "Vary: Origin"; non-matching origins receive no CORS headers.
func CORS(opts CORSOptions) func(http.Handler) http.Handler {
	allowedOrigins := slices.Clone(opts.AllowedOrigins)
	if len(allowedOrigins) == 0 {
		allowedOrigins = []string{"*"}
	}
	allowAll := slices.Contains(allowedOrigins, "*")

	allowedMethods := slices.Clone(opts.AllowedMethods)
	if len(allowedMethods) == 0 {
		allowedMethods = []string{http.MethodPost, http.MethodOptions}
	}
	methodsHeader := strings.Join(allowedMethods, ", ")

	allowedHeaders := slices.Clone(opts.AllowedHeaders)
	if len(allowedHeaders) == 0 {
		allowedHeaders = DefaultAllowedHeaders()
	}
	headersHeader := strings.Join(allowedHeaders, ", ")

	exposedHeaders := slices.Clone(opts.ExposedHeaders)
	if len(exposedHeaders) == 0 {
		exposedHeaders = DefaultExposedHeaders()
	}
	exposedHeader := strings.Join(exposedHeaders, ", ")

	allowCredentials := opts.AllowCredentials
	var maxAgeHeader string
	if opts.MaxAge > 0 {
		maxAgeHeader = strconv.Itoa(int(opts.MaxAge.Seconds()))
	}

	return func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			origin := r.Header.Get("Origin")
			var allowOrigin string
			var varyOrigin bool

			if allowAll {
				if allowCredentials && origin != "" {
					allowOrigin = origin
					varyOrigin = true
				} else {
					allowOrigin = "*"
				}
			} else if origin != "" && slices.Contains(allowedOrigins, origin) {
				allowOrigin = origin
				varyOrigin = true
			}

			if allowOrigin != "" {
				w.Header().Set("Access-Control-Allow-Origin", allowOrigin)
				if varyOrigin {
					w.Header().Add("Vary", "Origin")
				}
				if allowCredentials {
					w.Header().Set("Access-Control-Allow-Credentials", "true")
				}
				if exposedHeader != "" {
					w.Header().Set("Access-Control-Expose-Headers", exposedHeader)
				}
			}

			if r.Method == http.MethodOptions {
				if allowOrigin != "" {
					w.Header().Set("Access-Control-Allow-Methods", methodsHeader)
					w.Header().Set("Access-Control-Allow-Headers", headersHeader)
					if maxAgeHeader != "" {
						w.Header().Set("Access-Control-Max-Age", maxAgeHeader)
					}
				}
				w.WriteHeader(http.StatusNoContent)
				return
			}

			next.ServeHTTP(w, r)
		})
	}
}
