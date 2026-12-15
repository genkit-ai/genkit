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

import (
	"net/url"
	"os"
	"reflect"
	"strings"
)

// An Environment is the execution context in which the program is running.
type Environment string

const (
	EnvironmentDev  Environment = "dev"  // development: testing, debugging, etc.
	EnvironmentProd Environment = "prod" // production: user data, SLOs, etc.
)

// CurrentEnvironment returns the currently active environment.
func CurrentEnvironment() Environment {
	if v := os.Getenv("GENKIT_ENV"); v != "" {
		return Environment(v)
	}
	return EnvironmentProd
}

// Internal registry value keys shared across Genkit packages.
const (
	DefaultModelKey          = "genkit/defaultModel"
	DefaultUseKey            = "genkit/defaultUse"
	PromptDirKey             = "genkit/promptDir"
	ExperimentalKey          = "genkit/experimental"
	MiddlewareRegistryPrefix = "/middleware/"
)

// Zero returns the Zero value for T.
func Zero[T any]() T {
	var z T
	return z
}

// Clean returns a valid filename for id.
func Clean(id string) string {
	return url.PathEscape(id)
}

// IsNil returns true if v is nil or a nil pointer/interface/map/slice/channel/func.
func IsNil[T any](v T) bool {
	rv := reflect.ValueOf(v)
	switch rv.Kind() {
	case reflect.Invalid:
		return true
	case reflect.Ptr, reflect.Interface, reflect.Map, reflect.Slice, reflect.Chan, reflect.Func:
		return rv.IsNil()
	default:
		return false
	}
}

// NormalizeLookupName strips an optional "/<expectedType>/" key prefix from a
// lookup name. Plain names (without a leading "/") pass through unchanged. A
// leading "/" with a different type, or an empty or malformed key, returns
// ok == false.
func NormalizeLookupName(name, expectedType string) (string, bool) {
	if name == "" {
		return "", false
	}
	if !strings.HasPrefix(name, "/") {
		return name, true
	}
	typ, rest, found := strings.Cut(name[1:], "/")
	if !found || typ != expectedType || rest == "" || strings.HasPrefix(rest, "/") {
		return "", false
	}
	return rest, true
}
