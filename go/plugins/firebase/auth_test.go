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
	"encoding/json"
	"errors"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"

	"firebase.google.com/go/v4/auth"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/ai"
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

type authLogRecorder struct {
	mu      sync.Mutex
	records []slog.Record
}

func (r *authLogRecorder) Enabled(context.Context, slog.Level) bool { return true }
func (r *authLogRecorder) Handle(_ context.Context, rec slog.Record) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.records = append(r.records, rec.Clone())
	return nil
}
func (r *authLogRecorder) WithAttrs([]slog.Attr) slog.Handler { return r }
func (r *authLogRecorder) WithGroup(string) slog.Handler      { return r }

func (r *authLogRecorder) messages(level slog.Level) []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	var out []string
	for _, rec := range r.records {
		if rec.Level == level {
			out = append(out, rec.Message)
		}
	}
	return out
}

func TestNewAuthMiddleware(t *testing.T) {
	t.Run("nil client panics", func(t *testing.T) {
		defer func() {
			if recover() == nil {
				t.Fatal("expected panic on nil client")
			}
		}()
		NewAuthMiddleware(nil, nil)
	})

	t.Run("missing header returns 401 with WWW-Authenticate and logs at debug", func(t *testing.T) {
		rec := &authLogRecorder{}
		prev := slog.Default()
		slog.SetDefault(slog.New(rec))
		t.Cleanup(func() { slog.SetDefault(prev) })

		mw := NewAuthMiddleware(fakeAuthClient{}, nil)
		h := mw(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			t.Fatal("next handler should not be called")
		}))

		w := httptest.NewRecorder()
		h.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/flow", nil))
		if w.Code != http.StatusUnauthorized {
			t.Errorf("status = %d, want %d", w.Code, http.StatusUnauthorized)
		}
		if got := w.Header().Get("WWW-Authenticate"); got != "Bearer" {
			t.Errorf("WWW-Authenticate = %q, want Bearer", got)
		}
		if !strings.Contains(w.Body.String(), "UNAUTHENTICATED") {
			t.Errorf("body = %q, want UNAUTHENTICATED", w.Body.String())
		}
		if errs := rec.messages(slog.LevelError); len(errs) != 0 {
			t.Errorf("expected no ERROR logs for missing header, got %v", errs)
		}
		if debug := rec.messages(slog.LevelDebug); !slices.Contains(debug, "auth rejected request") {
			t.Errorf("expected DEBUG log for missing header, got %v", debug)
		}
	})

	t.Run("invalid prefix returns 401 with WWW-Authenticate", func(t *testing.T) {
		mw := NewAuthMiddleware(fakeAuthClient{}, nil)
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
		if got := w.Header().Get("WWW-Authenticate"); got != "Bearer" {
			t.Errorf("WWW-Authenticate = %q, want Bearer", got)
		}
	})

	t.Run("verify failure redacts internal details in prod and logs at error", func(t *testing.T) {
		t.Setenv("GENKIT_ENV", "prod")
		rec := &authLogRecorder{}
		prev := slog.Default()
		slog.SetDefault(slog.New(rec))
		t.Cleanup(func() { slog.SetDefault(prev) })

		mw := NewAuthMiddleware(fakeAuthClient{err: errors.New("expected project acme-secret-123")}, nil)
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
		if got := w.Header().Get("WWW-Authenticate"); got != "Bearer" {
			t.Errorf("WWW-Authenticate = %q, want Bearer", got)
		}
		if strings.Contains(w.Body.String(), "acme-secret-123") {
			t.Errorf("response leaked project ID: %q", w.Body.String())
		}
		if errs := rec.messages(slog.LevelError); !slices.Contains(errs, "auth rejected request") {
			t.Errorf("expected ERROR log for verification failure, got %v", errs)
		}
	})

	t.Run("valid token reaches the handler, enforces policy, and exposes custom claims to Dotprompt", func(t *testing.T) {
		g := genkit.MustInit(context.Background())
		prompt := genkit.DefinePrompt[struct{}](g, "authClaimsPrompt",
			ai.WithPrompt("uid={{@auth.uid}} email={{@auth.email}} role={{@auth.role}}"),
		)

		want := &auth.Token{
			UID: "user-42",
			Claims: map[string]any{
				"email": "ada@example.com",
				"role":  "admin",
			},
		}
		var gotUID, gotRendered string
		mw := NewAuthMiddleware(fakeAuthClient{token: want}, func(r *http.Request, tok AuthContext) error {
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
			opts, err := prompt.Render(r.Context(), struct{}{})
			if err != nil {
				t.Fatalf("prompt.Render: %v", err)
			}
			gotRendered = opts.Messages[0].Text()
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
		if wantRendered := "uid=user-42 email=ada@example.com role=admin"; gotRendered != wantRendered {
			t.Errorf("rendered prompt = %q, want %q", gotRendered, wantRendered)
		}
	})

	t.Run("policy rejection returns mapped status and preserves public details", func(t *testing.T) {
		mw := NewAuthMiddleware(fakeAuthClient{token: &auth.Token{UID: "u"}}, func(r *http.Request, tok AuthContext) error {
			return status.PublicErrorf(status.ErrPermissionDenied, "email not verified").
				WithDetails(map[string]any{"field": "email_verified"})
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
		if got := w.Header().Get("WWW-Authenticate"); got != "" {
			t.Errorf("WWW-Authenticate = %q on 403, want empty", got)
		}
		var body struct {
			Status  string         `json:"status"`
			Message string         `json:"message"`
			Details map[string]any `json:"details"`
		}
		if err := json.Unmarshal(w.Body.Bytes(), &body); err != nil {
			t.Fatalf("unmarshal body: %v", err)
		}
		if body.Message != "email not verified" || body.Details["field"] != "email_verified" {
			t.Errorf("body = %+v, want message + details", body)
		}
	})
}

func TestAuthFromContext(t *testing.T) {
	t.Run("decodes a Dev UI auth object with its custom claims", func(t *testing.T) {
		ctx := core.WithActionContextValue(context.Background(), "auth",
			map[string]any{"sub": "user-42", "exp": float64(1733265000), "email": "ada@example.com"})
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
