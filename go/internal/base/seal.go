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

package base

// RegistrySealed is embedded in core.Registry so that only this module can
// implement it: its method is unexported here, and code outside the module
// cannot import this package to embed [RegistrySeal]. Genkit can then add a
// method to the registry in a minor release.
type RegistrySealed interface {
	sealedRegistry()
}

// RegistrySeal implements [RegistrySealed]. The registry implementation
// embeds it.
type RegistrySeal struct{}

func (RegistrySeal) sealedRegistry() {}
