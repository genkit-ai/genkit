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
	"io"
	"net/http"
	"net/http/httptest"
	"strings"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/core/status"
	"github.com/genkit-ai/genkit-go/v2/genkithttp"
)

func ExampleNewHandler() {
	g := genkit.MustInit(context.Background())

	helloFlow := genkit.DefineFlow(g, "hello", func(ctx context.Context, name string) (string, error) {
		return "Hello, " + name, nil
	})

	mux := http.NewServeMux()
	mux.Handle("POST /hello", genkithttp.NewHandler(helloFlow))

	req := httptest.NewRequest(http.MethodPost, "/hello", strings.NewReader(`{"data": "Ada"}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	mux.ServeHTTP(rec, req)
	fmt.Print(rec.Body.String())
	// Output: {"result":"Hello, Ada"}
}

// userKey carries the authenticated user in a request context.
type userKey struct{}

// This example rejects unauthenticated requests in standard HTTP middleware
// and stores the caller in the request context for the flow to read.
func ExampleWriteError() {
	g := genkit.MustInit(context.Background())

	whoamiFlow := genkit.DefineFlow(g, "whoami", func(ctx context.Context, _ struct{}) (string, error) {
		user, _ := ctx.Value(userKey{}).(string)
		return user, nil
	})

	requireUser := func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			user := r.Header.Get("X-User")
			if user == "" {
				genkithttp.WriteError(w, status.PublicErrorf(status.ErrUnauthenticated, "sign in required"))
				return
			}
			next.ServeHTTP(w, r.WithContext(context.WithValue(r.Context(), userKey{}, user)))
		})
	}

	mux := http.NewServeMux()
	mux.Handle("POST /whoami", requireUser(genkithttp.NewHandler(whoamiFlow)))

	for _, user := range []string{"", "ada"} {
		req := httptest.NewRequest(http.MethodPost, "/whoami", strings.NewReader(`{"data": {}}`))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-User", user)
		rec := httptest.NewRecorder()
		mux.ServeHTTP(rec, req)
		body, _ := io.ReadAll(rec.Body)
		fmt.Print(rec.Code, " ", string(body))
	}
	// Output:
	// 401 {"status":"UNAUTHENTICATED","message":"sign in required"}
	// 200 {"result":"ada"}
}
