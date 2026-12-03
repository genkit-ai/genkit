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
	"context"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func TestDefaultHeaderSlicesAreFresh(t *testing.T) {
	a := DefaultAllowedHeaders()
	a[0] = "Mutated"
	if got := DefaultAllowedHeaders()[0]; got == "Mutated" {
		t.Error("DefaultAllowedHeaders returned shared slice")
	}

	e := DefaultExposedHeaders()
	e[0] = "Mutated"
	if got := DefaultExposedHeaders()[0]; got == "Mutated" {
		t.Error("DefaultExposedHeaders returned shared slice")
	}
}

func TestCORS(t *testing.T) {
	okHandler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("ok"))
	})

	t.Run("wildcard defaults and OPTIONS preflight", func(t *testing.T) {
		h := CORS(CORSOptions{MaxAge: 5 * time.Minute})(okHandler)

		req := httptest.NewRequest(http.MethodOptions, "/flow", nil)
		req.Header.Set("Origin", "https://app.example")
		w := httptest.NewRecorder()
		h.ServeHTTP(w, req)

		if w.Code != http.StatusNoContent {
			t.Errorf("OPTIONS status = %d, want 204", w.Code)
		}
		if got := w.Header().Get("Access-Control-Allow-Origin"); got != "*" {
			t.Errorf("Allow-Origin = %q, want *", got)
		}
		if got := w.Header().Get("Access-Control-Allow-Methods"); got != "POST, OPTIONS" {
			t.Errorf("Allow-Methods = %q, want POST, OPTIONS", got)
		}
		allowHeaders := w.Header().Get("Access-Control-Allow-Headers")
		for _, want := range []string{"Content-Type", "Accept", "Authorization", HeaderStreamID} {
			if !strings.Contains(allowHeaders, want) {
				t.Errorf("Allow-Headers = %q, missing %q", allowHeaders, want)
			}
		}
		exposeHeaders := w.Header().Get("Access-Control-Expose-Headers")
		for _, want := range []string{HeaderTraceID, HeaderSpanID, HeaderStreamID} {
			if !strings.Contains(exposeHeaders, want) {
				t.Errorf("Expose-Headers = %q, missing %q", exposeHeaders, want)
			}
		}
		if got := w.Header().Get("Access-Control-Max-Age"); got != "300" {
			t.Errorf("Max-Age = %q, want 300", got)
		}
	})

	t.Run("allowlist echoes matching origin with Vary and blocks others", func(t *testing.T) {
		h := CORS(CORSOptions{
			AllowedOrigins:   []string{"https://myapp.dev"},
			AllowCredentials: true,
		})(okHandler)

		// Matching origin.
		reqOK := httptest.NewRequest(http.MethodPost, "/flow", nil)
		reqOK.Header.Set("Origin", "https://myapp.dev")
		wOK := httptest.NewRecorder()
		h.ServeHTTP(wOK, reqOK)

		if wOK.Code != http.StatusOK {
			t.Errorf("status = %d, want 200", wOK.Code)
		}
		if got := wOK.Header().Get("Access-Control-Allow-Origin"); got != "https://myapp.dev" {
			t.Errorf("Allow-Origin = %q, want https://myapp.dev", got)
		}
		if got := wOK.Header().Get("Vary"); !strings.Contains(got, "Origin") {
			t.Errorf("Vary = %q, want Origin", got)
		}
		if got := wOK.Header().Get("Access-Control-Allow-Credentials"); got != "true" {
			t.Errorf("Allow-Credentials = %q, want true", got)
		}

		// Blocked origin receives NO CORS headers.
		reqBad := httptest.NewRequest(http.MethodPost, "/flow", nil)
		reqBad.Header.Set("Origin", "https://evil.example")
		wBad := httptest.NewRecorder()
		h.ServeHTTP(wBad, reqBad)

		for _, hdr := range []string{
			"Access-Control-Allow-Origin",
			"Access-Control-Allow-Credentials",
			"Access-Control-Expose-Headers",
		} {
			if got := wBad.Header().Get(hdr); got != "" {
				t.Errorf("blocked origin received %s = %q, want empty", hdr, got)
			}
		}

		// Blocked origin preflight returns 204 with no CORS headers.
		reqBadOpt := httptest.NewRequest(http.MethodOptions, "/flow", nil)
		reqBadOpt.Header.Set("Origin", "https://evil.example")
		wBadOpt := httptest.NewRecorder()
		h.ServeHTTP(wBadOpt, reqBadOpt)
		if wBadOpt.Code != http.StatusNoContent {
			t.Errorf("blocked OPTIONS status = %d, want 204", wBadOpt.Code)
		}
		if got := wBadOpt.Header().Get("Access-Control-Allow-Origin"); got != "" {
			t.Errorf("blocked OPTIONS received Allow-Origin = %q", got)
		}
	})
}

func TestListenAndServe(t *testing.T) {
	t.Run("server defaults set ReadHeaderTimeout and leave WriteTimeout unset", func(t *testing.T) {
		t.Setenv("PORT", "")
		srv := newHTTPServer("", http.NewServeMux(), defaultServerConfig())
		if srv.Addr != "0.0.0.0:3400" {
			t.Errorf("default Addr = %q, want 0.0.0.0:3400", srv.Addr)
		}
		if srv.ReadHeaderTimeout <= 0 {
			t.Errorf("ReadHeaderTimeout = %v, want > 0", srv.ReadHeaderTimeout)
		}
		if srv.WriteTimeout != 0 {
			t.Errorf("WriteTimeout = %v, want 0", srv.WriteTimeout)
		}

		t.Setenv("PORT", "9090")
		srv2 := newHTTPServer("", http.NewServeMux(), defaultServerConfig())
		if srv2.Addr != "0.0.0.0:9090" {
			t.Errorf("PORT Addr = %q, want 0.0.0.0:9090", srv2.Addr)
		}
	})

	t.Run("rejects nil handler and negative options", func(t *testing.T) {
		if err := ListenAndServe(context.Background(), "127.0.0.1:0", nil); err == nil {
			t.Error("expected error for nil handler")
		}
		if err := ListenAndServe(context.Background(), "127.0.0.1:0", http.NewServeMux(), WithShutdownTimeout(-time.Second)); err == nil {
			t.Error("expected error for negative shutdown timeout")
		}
		if err := ListenAndServe(context.Background(), "127.0.0.1:0", http.NewServeMux(), WithReadHeaderTimeout(-time.Second)); err == nil {
			t.Error("expected error for negative read header timeout")
		}
	})

	t.Run("gracefully drains in-flight requests on context cancellation", func(t *testing.T) {
		inFlight := make(chan struct{})
		release := make(chan struct{})
		h := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			close(inFlight)
			<-release
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte("drained"))
		})

		ln, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		addr := ln.Addr().String()

		ctx, cancel := context.WithCancel(context.Background())
		srv := newHTTPServer(addr, h, defaultServerConfig())

		srvErr := make(chan error, 1)
		go func() {
			srvErr <- serve(ctx, srv, ln, defaultServerConfig())
		}()

		respCh := make(chan *http.Response, 1)
		reqErrCh := make(chan error, 1)
		go func() {
			resp, err := http.Get("http://" + addr + "/")
			if err != nil {
				reqErrCh <- err
				return
			}
			respCh <- resp
		}()

		<-inFlight
		// Trigger graceful shutdown while request is still in-flight.
		cancel()

		// Release handler slightly later; Shutdown should wait for it.
		time.Sleep(30 * time.Millisecond)
		close(release)

		select {
		case err := <-reqErrCh:
			t.Fatalf("in-flight HTTP request failed during drain: %v", err)
		case resp := <-respCh:
			resp.Body.Close()
			if resp.StatusCode != http.StatusOK {
				t.Errorf("in-flight status = %d, want 200", resp.StatusCode)
			}
		case <-time.After(2 * time.Second):
			t.Fatal("timed out waiting for in-flight request")
		}

		select {
		case err := <-srvErr:
			if err != nil {
				t.Errorf("serve returned error: %v", err)
			}
		case <-time.After(2 * time.Second):
			t.Fatal("timed out waiting for server shutdown")
		}
	})
}
