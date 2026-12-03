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

package firebase

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"firebase.google.com/go/v4/auth"

	"github.com/genkit-ai/genkit-go/v2/core"
	"github.com/genkit-ai/genkit-go/v2/core/status"
	"github.com/google/go-cmp/cmp"
)

type fakeAuthClient struct {
	token *auth.Token
	err   error
}

func (f fakeAuthClient) VerifyIDToken(_ context.Context, _ string) (*auth.Token, error) {
	return f.token, f.err
}

func TestAuthMiddleware(t *testing.T) {
	t.Run("missing header returns 401", func(t *testing.T) {
		mw := authMiddleware(fakeAuthClient{}, nil)
		h := mw(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			t.Fatal("next handler should not be called")
		}))

		w := httptest.NewRecorder()
		h.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/flow", nil))
		if w.Code != http.StatusUnauthorized {
			t.Errorf("status = %d, want %d", w.Code, http.StatusUnauthorized)
		}
		if !strings.Contains(w.Body.String(), "UNAUTHENTICATED") {
			t.Errorf("body = %q, want UNAUTHENTICATED", w.Body.String())
		}
	})

	t.Run("invalid prefix returns 401", func(t *testing.T) {
		mw := authMiddleware(fakeAuthClient{}, nil)
		h := mw(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			t.Fatal("next handler should not be called")
		}))

		req := httptest.NewRequest(http.MethodPost, "/flow", nil)
		req.Header.Set("Authorization", "Basic abc")
		w := httptest.NewRecorder()
		h.ServeHTTP(w, req)
		if w.Code != http.StatusUnauthorized {
			t.Errorf("status = %d, want %d", w.Code, http.StatusUnauthorized)
		}
	})

	t.Run("verify failure redacts internal details in prod", func(t *testing.T) {
		t.Setenv("GENKIT_ENV", "prod")
		mw := authMiddleware(fakeAuthClient{err: errors.New("expected project acme-secret-123")}, nil)
		h := mw(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			t.Fatal("next handler should not be called")
		}))

		req := httptest.NewRequest(http.MethodPost, "/flow", nil)
		req.Header.Set("Authorization", "Bearer bad-token")
		w := httptest.NewRecorder()
		h.ServeHTTP(w, req)
		if w.Code != http.StatusUnauthorized {
			t.Errorf("status = %d, want %d", w.Code, http.StatusUnauthorized)
		}
		if strings.Contains(w.Body.String(), "acme-secret-123") {
			t.Errorf("response leaked project ID: %q", w.Body.String())
		}
	})

	t.Run("valid token reaches the handler and enforces policy", func(t *testing.T) {
		want := &auth.Token{UID: "user-42"}
		var gotUID string
		mw := authMiddleware(fakeAuthClient{token: want}, func(ctx context.Context, tok AuthContext, r *http.Request) error {
			if tok.UID != "user-42" {
				return status.PublicErrorf(status.ErrPermissionDenied, "wrong user")
			}
			return nil
		})
		h := mw(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			tok, ok := AuthFromContext(r.Context())
			if !ok {
				t.Fatal("AuthFromContext found no token")
			}
			gotUID = tok.UID
			w.WriteHeader(http.StatusOK)
		}))

		req := httptest.NewRequest(http.MethodPost, "/flow", nil)
		req.Header.Set("Authorization", "Bearer good-token")
		w := httptest.NewRecorder()
		h.ServeHTTP(w, req)
		if w.Code != http.StatusOK {
			t.Errorf("status = %d, want %d", w.Code, http.StatusOK)
		}
		if gotUID != "user-42" {
			t.Errorf("UID = %q, want %q", gotUID, "user-42")
		}
	})

	t.Run("policy rejection returns mapped status", func(t *testing.T) {
		mw := authMiddleware(fakeAuthClient{token: &auth.Token{UID: "u"}}, func(ctx context.Context, tok AuthContext, r *http.Request) error {
			return status.PublicErrorf(status.ErrPermissionDenied, "email not verified")
		})
		h := mw(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			t.Fatal("next handler should not be called")
		}))

		req := httptest.NewRequest(http.MethodPost, "/flow", nil)
		req.Header.Set("Authorization", "Bearer good-token")
		w := httptest.NewRecorder()
		h.ServeHTTP(w, req)
		if w.Code != http.StatusForbidden {
			t.Errorf("status = %d, want %d", w.Code, http.StatusForbidden)
		}
		if !strings.Contains(w.Body.String(), "email not verified") {
			t.Errorf("body = %q, want public message", w.Body.String())
		}
	})
}

func TestAuthFromContext(t *testing.T) {
	t.Run("decodes a Dev UI auth object with its custom claims", func(t *testing.T) {
		ctx := core.WithActionContext(context.Background(), core.ActionContext{
			"auth": map[string]any{"sub": "user-42", "exp": float64(1733265000), "email": "ada@example.com"},
		})
		got, ok := AuthFromContext(ctx)
		if !ok {
			t.Fatal("AuthFromContext found no token")
		}
		want := &auth.Token{
			Subject: "user-42",
			UID:     "user-42",
			Expires: 1733265000,
			Claims:  map[string]any{"email": "ada@example.com"},
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("token mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("reports no token when the auth entry is missing or not an object", func(t *testing.T) {
		for _, ctx := range []context.Context{
			context.Background(),
			core.WithActionContextValue(context.Background(), "auth", "not-an-object"),
		} {
			if tok, ok := AuthFromContext(ctx); ok {
				t.Errorf("AuthFromContext = %v, true; want nil, false", tok)
			}
		}
	})
}
