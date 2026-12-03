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

package firebase

import (
	"context"
	"net/http"
	"strings"

	"firebase.google.com/go/v4/auth"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/core/status"
	"github.com/genkit-ai/genkit-go/v2/genkithttp"
)

// AuthContext is the verified Firebase ID token of an authenticated request.
type AuthContext = *auth.Token

// AuthKey is the typed context key under which [AuthMiddleware] stores the
// verified Firebase ID token. Because it is registered under the name "auth",
// [AuthKey.FromContext] also reads auth payloads supplied via Dev UI / CLI
// --context JSON.
var AuthKey = genkit.NewContextKey[AuthContext]("auth")

// AuthPolicy validates an authenticated request. Returning a non-nil error
// rejects the request; use [status.PublicErrorf] to control the client-visible
// status and message.
type AuthPolicy = func(ctx context.Context, token AuthContext, r *http.Request) error

// AuthClient is a client for the Firebase Auth service.
type AuthClient interface {
	VerifyIDToken(context.Context, string) (*auth.Token, error)
}

// AuthMiddleware returns standard [net/http] middleware that verifies the
// Firebase ID token in the Authorization Bearer header, runs policy (if
// non-nil), and attaches the verified token to the request context under
// [AuthKey]. Rejections are written with [genkithttp.WriteError].
func AuthMiddleware(ctx context.Context, g *genkit.Genkit, policy AuthPolicy) (func(http.Handler) http.Handler, error) {
	f, err := resolvePlugin(g)
	if err != nil {
		return nil, err
	}
	client, err := f.Auth(ctx)
	if err != nil {
		return nil, err
	}
	return authMiddleware(client, policy), nil
}

func authMiddleware(client AuthClient, policy AuthPolicy) func(http.Handler) http.Handler {
	return func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			authHeader := r.Header.Get("Authorization")
			if authHeader == "" {
				genkithttp.WriteError(w, status.PublicErrorf(status.ErrUnauthenticated, "authorization header is required but not provided"))
				return
			}

			const bearerPrefix = "bearer "
			if !strings.HasPrefix(strings.ToLower(authHeader), bearerPrefix) {
				genkithttp.WriteError(w, status.PublicErrorf(status.ErrUnauthenticated, "invalid authorization header format"))
				return
			}

			tokenStr := authHeader[len(bearerPrefix):]
			token, err := client.VerifyIDToken(r.Context(), tokenStr)
			if err != nil {
				// Not public: the Admin SDK's text can name the project (an audience
				// claim mismatch quotes the expected project ID). The caller gets
				// UNAUTHENTICATED; the detail stays server-side outside GENKIT_ENV=dev.
				genkithttp.WriteError(w, status.Errorf(status.ErrUnauthenticated, "error verifying ID token: %w", err))
				return
			}

			if policy != nil {
				if err := policy(r.Context(), token, r); err != nil {
					genkithttp.WriteError(w, err)
					return
				}
			}

			ctx := AuthKey.WithValue(r.Context(), token)
			next.ServeHTTP(w, r.WithContext(ctx))
		})
	}
}
