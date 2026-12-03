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

/*
Package exp provides experimental HTTP routing helpers built on top of
[github.com/genkit-ai/genkit-go/v2/genkithttp] for serving experimental Genkit
primitives such as agents.

It is commonly imported under the alias genkithttpx:

	import (
		"github.com/genkit-ai/genkit-go/v2/genkithttp"
		genkithttpx "github.com/genkit-ai/genkit-go/v2/genkithttp/exp"
	)

	api := genkithttp.NewMux()
	genkithttpx.HandleAgent(api, weatherAgent)

Keeping agent HTTP routing in this experimental subpackage decouples stable
[genkithttp] from [github.com/genkit-ai/genkit-go/v2/ai/exp].
*/
package exp
