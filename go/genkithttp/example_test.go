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

package genkithttp_test

import (
	"context"
	"fmt"
	"net/http"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/genkithttp"
)

func ExampleNewMux() {
	g := genkit.MustInit(context.Background())

	greetFlow := genkit.DefineFlow(g, "greet", func(ctx context.Context, name string) (string, error) {
		return fmt.Sprintf("Hello, %s!", name), nil
	})

	api := genkithttp.NewMux(genkithttp.WithBasePath("/api"))
	genkithttp.HandleAction(api, greetFlow)

	for _, rt := range api.Routes() {
		fmt.Println(rt.Pattern())
	}
	// Output: POST /api/greet
}

func ExampleNewHandler() {
	g := genkit.MustInit(context.Background())

	helloFlow := genkit.DefineFlow(g, "hello", func(ctx context.Context, name string) (string, error) {
		return "Hello, " + name, nil
	})

	mux := http.NewServeMux()
	mux.Handle("POST /hello", genkithttp.NewHandler(helloFlow))
	fmt.Println("Mounted POST /hello")
	// Output: Mounted POST /hello
}
