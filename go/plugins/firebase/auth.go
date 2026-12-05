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
	"encoding/json"
	"maps"
	"net/http"
	"strings"

	"firebase.google.com/go/v4/auth"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/core"
	"github.com/genkit-ai/genkit-go/v2/core/logger"
	"github.com/genkit-ai/genkit-go/v2/core/status"
	"github.com/genkit-ai/genkit-go/v2/genkithttp"
)

// AuthContext is the verified Firebase ID token of an authenticated request.
type AuthContext = *auth.Token

// authContextName is the action context entry that holds the verified token.
const authContextName = "auth"

// standardClaims are the JWT claims that [auth.Token] holds in its own fields;
// every other claim belongs in [auth.Token.Claims].
var standardClaims = []string{"iss", "aud", "exp", "iat", "sub", "uid"}

// authContextValue wraps a verified *auth.Token for storage in the action
// context. Because [auth.Token.Claims] has a `json:"-"` tag, marshaling
// *auth.Token directly omits custom claims (including email, email_verified,
// and user-defined claims) from Dotprompt templates. authContextValue emits
// both the standard token fields and custom claims as a flat JSON object,
// matching the shape the Dev UI sends.
type authContextValue struct {
	token *auth.Token
}

func (a authContextValue) MarshalJSON() ([]byte, error) {
	if a.token == nil {
		return []byte("null"), nil
	}
	b, err := json.Marshal(a.token)
	if err != nil {
		return nil, err
	}
	var m map[string]any
	if err := json.Unmarshal(b, &m); err != nil {
		return nil, err
	}
	if m == nil {
		m = map[string]any{}
	}
	for k, v := range a.token.Claims {
		if _, exists := m[k]; !exists {
			m[k] = v
		}
	}
	return json.Marshal(m)
}

// AuthFromContext returns the verified Firebase ID token that [AuthMiddleware]
// or [NewAuthMiddleware] added to ctx. For a run from the Dev UI or the CLI
// (--context), it decodes the "auth" JSON object instead, the way the Admin
// SDK decodes a token: the standard claims fill the token's fields and the
// rest go into Claims. ok is false when ctx carries no auth object.
func AuthFromContext(ctx context.Context) (token AuthContext, ok bool) {
	v, _ := core.ActionContextValue[any](ctx, authContextName)
	switch v := v.(type) {
	case authContextValue:
		return v.token, v.token != nil
	case *auth.Token:
		return v, v != nil
	case map[string]any:
		return tokenFromJSON(v)
	}
	return nil, false
}

// tokenFromJSON builds a token from a decoded JSON object.
func tokenFromJSON(m map[string]any) (*auth.Token, bool) {
	b, err := json.Marshal(m)
	if err != nil {
		return nil, false
	}
	token := &auth.Token{}
	if err := json.Unmarshal(b, token); err != nil {
		return nil, false
	}
	if token.UID == "" {
		token.UID = token.Subject
	}
	token.Claims = maps.Clone(m)
	for _, c := range standardClaims {
		delete(token.Claims, c)
	}
	return token, true
}

// AuthPolicy validates an authenticated request. Returning a non-nil error
// rejects the request; use [status.PublicErrorf] to control the client-visible
// status and message. Read request context from r.Context().
type AuthPolicy = func(r *http.Request, token AuthContext) error

// AuthClient is a client for the Firebase Auth service.
type AuthClient interface {
	VerifyIDToken(context.Context, string) (*auth.Token, error)
}

// AuthMiddleware returns standard [net/http] middleware backed by the Firebase
// plugin's auth client. See [NewAuthMiddleware] for behavior.
func AuthMiddleware(ctx context.Context, g *genkit.Genkit, policy AuthPolicy) (func(http.Handler) http.Handler, error) {
	f, err := resolvePlugin(g)
	if err != nil {
		return nil, err
	}
	client, err := f.Auth(ctx)
	if err != nil {
		return nil, err
	}
	return NewAuthMiddleware(client, policy), nil
}

// NewAuthMiddleware returns standard [net/http] middleware that verifies the
// Firebase ID token in the Authorization Bearer header using client, runs
// policy (if non-nil), and adds the verified token to the request's action
// context as "auth". Flows and tools read it with [AuthFromContext]. Dotprompt
// templates read both standard token fields ({{@auth.uid}}, {{@auth.exp}},
// {{@auth.firebase.sign_in_provider}}) and custom claims ({{@auth.email}},
// {{@auth.role}}), matching Dev UI runs.
//
// Client-caused public 4xx rejections log at DEBUG; verification and internal
// errors log at ERROR. Responses use [genkithttp.WriteError], setting
// WWW-Authenticate: Bearer on 401 Unauthorized responses. It panics if client
// is nil.
func NewAuthMiddleware(client AuthClient, policy AuthPolicy) func(http.Handler) http.Handler {
	if client == nil {
		panic("firebase.NewAuthMiddleware: client is nil")
	}
	return func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			reject := func(err error) {
				log := logger.Error
				if _, public := status.PublicMessage(err); public && status.Of(err).HTTPCode() < http.StatusInternalServerError {
					log = logger.Debug
				}
				log(r.Context(), "auth rejected request",
					"method", r.Method,
					"path", r.URL.Path,
					"error", err)
				if status.Of(err) == status.Unauthenticated {
					w.Header().Set("WWW-Authenticate", "Bearer")
				}
				genkithttp.WriteError(w, err)
			}

			authHeader := r.Header.Get("Authorization")
			if authHeader == "" {
				reject(status.PublicErrorf(status.ErrUnauthenticated, "authorization header is required but not provided"))
				return
			}

			const bearerPrefix = "bearer "
			if !strings.HasPrefix(strings.ToLower(authHeader), bearerPrefix) {
				reject(status.PublicErrorf(status.ErrUnauthenticated, "invalid authorization header format"))
				return
			}

			tokenStr := authHeader[len(bearerPrefix):]
			token, err := client.VerifyIDToken(r.Context(), tokenStr)
			if err != nil {
				// Not public: the Admin SDK's text can name the project (an audience
				// claim mismatch quotes the expected project ID). The caller gets
				// UNAUTHENTICATED; the detail goes to the log and to GENKIT_ENV=dev.
				reject(status.Errorf(status.ErrUnauthenticated, "error verifying ID token: %w", err))
				return
			}

			if policy != nil {
				if err := policy(r, token); err != nil {
					reject(err)
					return
				}
			}

			ctx := core.WithActionContextValue(r.Context(), authContextName, authContextValue{token: token})
			next.ServeHTTP(w, r.WithContext(ctx))
		})
	}
}
