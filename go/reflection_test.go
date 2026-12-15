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

package genkit

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"genkit.dev/genkit/v2/action"
	actionx "genkit.dev/genkit/v2/action/exp"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"genkit.dev/genkit/v2/internal/tracingtest"
	"genkit.dev/genkit/v2/logger"
	"genkit.dev/genkit/v2/schema"
	"genkit.dev/genkit/v2/status"
	"genkit.dev/genkit/v2/tracing"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/trace/noop"
)

func inc(_ context.Context, x int) (int, error) {
	return x + 1, nil
}

func dec(_ context.Context, x int) (int, error) {
	return x - 1, nil
}

// isolateReflectionEnv clears reflection settings a developer may have
// exported, so tests that call Init get the server (or no server) they expect
// regardless of the shell. Empty counts as unset.
func isolateReflectionEnv(t *testing.T) {
	t.Helper()
	for _, k := range []string{
		"GENKIT_ENV",
		"GENKIT_REFLECTION_ENABLED",
		"GENKIT_REFLECTION_PORT",
		"GENKIT_REFLECTION_HOST",
		"GENKIT_REFLECTION_V2_SERVER",
		"GENKIT_REFLECTION_SECRET_TOKEN",
	} {
		t.Setenv(k, "")
	}
}

// devEnvWithoutInitServer sets GENKIT_ENV=dev, which the runtime file needs,
// while keeping Init from starting its own server: these tests start one
// directly, and one started by Init (with its own context) would outlive the
// test and leave a stale runtime file behind.
func devEnvWithoutInitServer(t *testing.T) {
	t.Helper()
	isolateReflectionEnv(t)
	t.Setenv("GENKIT_ENV", "dev")
	t.Setenv("GENKIT_REFLECTION_ENABLED", "false")
}

// TestMain routes every test's spans through a Direct instrumentation over an
// in-memory client, so runs carry real trace ids without an OpenTelemetry SDK.
// Configured package-wide (rather than per test) because the instrumentation
// registry is a global and TestServeMux runs parallel; per-test reset would
// race it. TestRunActionWithoutProviderIDs swaps it out temporarily; it is not
// parallel.
func TestMain(m *testing.M) {
	tracingtest.InstallDefault()
	os.Exit(m.Run())
}

func TestReflectionServer(t *testing.T) {
	t.Run("server startup and shutdown", func(t *testing.T) {
		// The runtime file is dev-only now, and this case asserts on it.
		devEnvWithoutInitServer(t)
		g := MustInit(context.Background())

		srv, err := startReflectionServer(context.Background(), g, reflectionConfig{
			mode: reflectionV1,
			host: defaultReflectionHost,
			port: defaultReflectionPort,
		})
		if err != nil {
			t.Fatalf("failed to start reflection server: %v", err)
		}

		if _, err := os.Stat(srv.RuntimeFilePath); err != nil {
			t.Errorf("runtime file not created: %v", err)
		}

		if err := srv.shutdown(context.Background()); err != nil {
			t.Fatalf("shutdown failed: %v", err)
		}

		if _, err := os.Stat(srv.RuntimeFilePath); !os.IsNotExist(err) {
			t.Error("runtime file was not cleaned up")
		}
	})

	t.Run("OS-assigned port is written to the runtime file", func(t *testing.T) {
		devEnvWithoutInitServer(t)
		g := MustInit(context.Background())

		srv, err := startReflectionServer(context.Background(), g, reflectionConfig{
			mode:   reflectionV1,
			host:   defaultReflectionHost,
			port:   0,
			pinned: true,
		})
		if err != nil {
			t.Fatalf("failed to start reflection server: %v", err)
		}
		t.Cleanup(func() {
			if err := srv.shutdown(context.Background()); err != nil {
				t.Errorf("shutdown failed: %v", err)
			}
		})

		data, err := os.ReadFile(srv.RuntimeFilePath)
		if err != nil {
			t.Fatalf("reading runtime file: %v", err)
		}
		var rf runtimeFileData
		if err := json.Unmarshal(data, &rf); err != nil {
			t.Fatal(err)
		}
		if strings.HasSuffix(rf.ReflectionServerURL, ":0") {
			t.Fatalf("runtime file advertises port 0: %s", rf.ReflectionServerURL)
		}
		res, err := http.Get(rf.ReflectionServerURL + "/api/__health")
		if err != nil {
			t.Fatalf("advertised URL %s is not reachable: %v", rf.ReflectionServerURL, err)
		}
		res.Body.Close()
	})

	t.Run("a taken pinned port fails instead of shifting", func(t *testing.T) {
		taken, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		defer taken.Close()
		port := taken.Addr().(*net.TCPAddr).Port

		isolateReflectionEnv(t)
		g := MustInit(context.Background())
		srv, err := startReflectionServer(context.Background(), g, reflectionConfig{
			mode:   reflectionV1,
			host:   defaultReflectionHost,
			port:   port,
			pinned: true,
		})
		if srv != nil {
			t.Fatal("expected startup to fail on a taken pinned port")
		}
		if err == nil {
			t.Fatal("expected an error")
		}
	})
}

func TestWithReflectionPort(t *testing.T) {
	t.Run("last value wins when set twice", func(t *testing.T) {
		opts := &genkitOptions{}
		if err := WithReflectionPort(3200).apply(opts); err != nil {
			t.Fatal(err)
		}
		if err := WithReflectionPort(3300).apply(opts); err != nil {
			t.Fatal(err)
		}
		if opts.ReflectionPort == nil || *opts.ReflectionPort != 3300 {
			t.Fatalf("ReflectionPort = %v, want 3300", opts.ReflectionPort)
		}
	})

	t.Run("Init binds the chosen port exactly", func(t *testing.T) {
		l, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		port := l.Addr().(*net.TCPAddr).Port
		l.Close()

		isolateReflectionEnv(t)
		t.Setenv("GENKIT_ENV", "dev")
		g := MustInit(context.Background(), WithReflectionPort(port))
		t.Cleanup(func() {
			if err := g.Close(); err != nil {
				t.Errorf("Close() error = %v", err)
			}
		})

		res, err := http.Get(fmt.Sprintf("http://127.0.0.1:%d/api/__health", port))
		if err != nil {
			t.Fatalf("reflection server not on port %d: %v", port, err)
		}
		res.Body.Close()
	})

	t.Run("Init panics on an invalid port", func(t *testing.T) {
		defer func() {
			if recover() == nil {
				t.Fatal("expected Init to panic")
			}
		}()
		MustInit(context.Background(), WithReflectionPort(-1))
	})
}

func TestGenkitLifecycle(t *testing.T) {
	freePort := func(t *testing.T) int {
		t.Helper()
		l, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		port := l.Addr().(*net.TCPAddr).Port
		l.Close()
		return port
	}

	t.Run("init context cancellation does not stop reflection server; Close does", func(t *testing.T) {
		isolateReflectionEnv(t)
		t.Setenv("GENKIT_ENV", "dev")
		port := freePort(t)

		initCtx, cancelInit := context.WithCancel(context.Background())
		g, err := Init(initCtx, WithReflectionPort(port))
		if err != nil {
			t.Fatalf("Init() error = %v", err)
		}
		t.Cleanup(func() { _ = g.Close() })

		// Canceling the init context (e.g., a startup timeout) must not tear
		// down the running reflection server.
		cancelInit()

		url := fmt.Sprintf("http://127.0.0.1:%d/api/__health", port)
		res, err := http.Get(url)
		if err != nil {
			t.Fatalf("reflection server stopped after initCtx cancel: %v", err)
		}
		res.Body.Close()

		if err := g.Close(); err != nil {
			t.Fatalf("Close() error = %v", err)
		}
		// Close is idempotent.
		if err := g.Close(); err != nil {
			t.Fatalf("second Close() error = %v", err)
		}

		// Server must no longer accept connections immediately after Close.
		if res, err := http.Get(url); err == nil {
			res.Body.Close()
			t.Fatal("reflection server still reachable after Close")
		}
	})

	t.Run("Init fails when startup context is already canceled", func(t *testing.T) {
		isolateReflectionEnv(t)
		t.Setenv("GENKIT_ENV", "dev")
		port := freePort(t)

		ctx, cancel := context.WithCancel(context.Background())
		cancel()

		g, err := Init(ctx, WithReflectionPort(port))
		if err == nil {
			_ = g.Close()
			t.Fatal("expected Init to fail with canceled context")
		}
		if !errors.Is(err, context.Canceled) {
			t.Errorf("Init error = %v, want context.Canceled", err)
		}
	})

	t.Run("Close and Shutdown are safe on nil and when reflection is off", func(t *testing.T) {
		var nilG *Genkit
		if err := nilG.Close(); err != nil {
			t.Errorf("(*Genkit)(nil).Close() = %v, want nil", err)
		}
		if err := nilG.Shutdown(context.Background()); err != nil {
			t.Errorf("(*Genkit)(nil).Shutdown() = %v, want nil", err)
		}

		isolateReflectionEnv(t)
		g, err := Init(context.Background())
		if err != nil {
			t.Fatalf("Init() error = %v", err)
		}
		if err := g.Shutdown(context.Background()); err != nil {
			t.Errorf("Shutdown() = %v, want nil", err)
		}
		if err := g.Close(); err != nil {
			t.Errorf("Close() after Shutdown() = %v, want nil", err)
		}
	})
}

func TestServeMux(t *testing.T) {
	g := MustInit(context.Background())

	defineTestAction(g, "test/inc", action.TypeCustom, nil, nil, inc)
	defineTestAction(g, "test/dec", action.TypeCustom, nil, nil, dec)

	s := &reflectionServer{
		Server:        &http.Server{},
		activeActions: newActiveActionsMap(),
	}
	ts := httptest.NewServer(serveMux(g, s))
	s.Addr = strings.TrimPrefix(ts.URL, "http://")
	defer ts.Close()

	t.Parallel()

	t.Run("health check", func(t *testing.T) {
		res, err := http.Get(ts.URL + "/api/__health")
		if err != nil {
			t.Fatal(err)
		}
		defer res.Body.Close()
		if res.StatusCode != http.StatusOK {
			t.Errorf("health check failed: got status %d, want %d", res.StatusCode, http.StatusOK)
		}

		// Test with correct runtime ID
		res, err = http.Get(ts.URL + "/api/__health?id=" + s.runtimeID())
		if err != nil {
			t.Fatal(err)
		}
		defer res.Body.Close()
		if res.StatusCode != http.StatusOK {
			t.Errorf("health check with correct id failed: got status %d, want %d", res.StatusCode, http.StatusOK)
		}

		// Test with incorrect runtime ID
		res, err = http.Get(ts.URL + "/api/__health?id=invalid-id")
		if err != nil {
			t.Fatal(err)
		}
		defer res.Body.Close()
		if res.StatusCode != http.StatusServiceUnavailable {
			t.Errorf("health check with incorrect id failed: got status %d, want %d", res.StatusCode, http.StatusServiceUnavailable)
		}
	})

	t.Run("list actions", func(t *testing.T) {
		res, err := http.Get(ts.URL + "/api/actions")
		if err != nil {
			t.Fatal(err)
		}
		defer res.Body.Close()

		var actions map[string]action.Desc
		if err := json.NewDecoder(res.Body).Decode(&actions); err != nil {
			t.Fatal(err)
		}

		expectedKeys := []string{"/custom/test/inc", "/custom/test/dec"}
		for _, key := range expectedKeys {
			if _, ok := actions[key]; !ok {
				t.Errorf("action %q not found in response", key)
			}
		}
	})

	t.Run("list actions resolves schema references", func(t *testing.T) {
		g.reg.registerSchema("AgentRequest", map[string]any{
			"type": "object",
			"properties": map[string]any{
				"query": map[string]any{"type": "string"},
			},
		})
		defineTestAction(g, "test/withRef", action.TypeCustom, nil,
			schema.Ref("AgentRequest"),
			func(ctx context.Context, in any) (any, error) { return nil, nil })

		res, err := http.Get(ts.URL + "/api/actions")
		if err != nil {
			t.Fatal(err)
		}
		defer res.Body.Close()

		var actions map[string]action.Desc
		if err := json.NewDecoder(res.Body).Decode(&actions); err != nil {
			t.Fatal(err)
		}

		desc, ok := actions["/custom/test/withRef"]
		if !ok {
			t.Fatal("action /custom/test/withRef not found in response")
		}
		if _, hasRef := desc.InputSchema["$ref"]; hasRef {
			t.Errorf("InputSchema still contains $ref, expected resolved schema: %v", desc.InputSchema)
		}
		if got, want := desc.InputSchema["type"], "object"; got != want {
			t.Errorf("InputSchema type = %v, want %v", got, want)
		}
	})

	t.Run("run action", func(t *testing.T) {
		defineTestAction(g, "test/checkLabels", action.TypeCustom, nil,
			nil,
			func(ctx context.Context, in any) (any, error) {
				labels := tracing.TelemetryLabelsFromContext(ctx)
				if labels == nil {
					return nil, errors.New("no telemetry labels found in context")
				}
				if labels["test_k"] != "test_v" {
					return nil, fmt.Errorf("unexpected telemetry labels: %v", labels)
				}
				return "ok", nil
			})

		tests := []struct {
			name       string
			body       string
			wantStatus int
			wantResult string
		}{
			{
				name:       "valid increment",
				body:       `{"key": "/custom/test/inc", "input": 3}`,
				wantStatus: http.StatusOK,
				wantResult: "4",
			},
			{
				name:       "valid decrement",
				body:       `{"key": "/custom/test/dec", "input": 3}`,
				wantStatus: http.StatusOK,
				wantResult: "2",
			},
			{
				name:       "verify telemetry labels in context",
				body:       `{"key": "/custom/test/checkLabels", "input": null, "telemetryLabels": {"test_k": "test_v"}}`,
				wantStatus: http.StatusOK,
				wantResult: "\"ok\"",
			},
			{
				name:       "invalid action key",
				body:       `{"key": "/custom/test/invalid", "input": 3}`,
				wantStatus: http.StatusOK,
			},
			{
				name:       "invalid input type",
				body:       `{"key": "/custom/test/inc", "input": "not a number"}`,
				wantStatus: http.StatusOK,
			},
		}

		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				res, err := http.Post(ts.URL+"/api/runAction", "application/json", strings.NewReader(tt.body))
				if err != nil {
					t.Fatal(err)
				}
				defer res.Body.Close()

				if res.StatusCode != tt.wantStatus {
					t.Errorf("got status %d, want %d", res.StatusCode, tt.wantStatus)
					return
				}

				if tt.wantResult != "" {
					var resp runActionResponse
					if err := json.NewDecoder(res.Body).Decode(&resp); err != nil {
						t.Fatal(err)
					}
					if g := string(resp.Result); g != tt.wantResult {
						t.Errorf("got result %q, want %q", g, tt.wantResult)
					}
					if resp.Telemetry.TraceID == "" {
						t.Error("expected non-empty trace ID")
					}
				}
			})
		}
	})

	t.Run("streaming action", func(t *testing.T) {
		streamingInc := func(_ context.Context, x int, cb streamingCallback[json.RawMessage]) (int, error) {
			for i := range x {
				msg, _ := json.Marshal(i)
				if err := cb(context.Background(), msg); err != nil {
					return 0, err
				}
			}
			return x, nil
		}
		defineTestStreamingAction(g, "test/streaming", action.TypeCustom, nil, nil, streamingInc)

		body := `{"key": "/custom/test/streaming", "input": 3}`
		req, err := http.NewRequest("POST", ts.URL+"/api/runAction?stream=true", strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		res, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		defer res.Body.Close()

		scanner := bufio.NewScanner(res.Body)

		for i := range 3 {
			if !scanner.Scan() {
				t.Fatalf("expected streaming chunk %d", i)
			}
			got := scanner.Text()
			want := fmt.Sprintf("%d", i)
			if got != want {
				t.Errorf("chunk %d: got %q, want %q", i, got, want)
			}
		}

		if !scanner.Scan() {
			t.Fatal("expected final response")
		}
		var resp runActionResponse
		if err := json.Unmarshal([]byte(scanner.Text()), &resp); err != nil {
			t.Fatal(err)
		}
		if g := string(resp.Result); g != "3" {
			t.Errorf("got final result %q, want %q", g, "3")
		}
		if resp.Telemetry.TraceID == "" {
			t.Error("expected non-empty trace ID")
		}

		if scanner.Scan() {
			t.Errorf("unexpected additional data: %q", scanner.Text())
		}
		if err := scanner.Err(); err != nil {
			t.Errorf("scanner error: %v", err)
		}
	})

	t.Run("notify endpoint", func(t *testing.T) {
		body := `{
			"telemetryServerURL": "http://localhost:9999",
			"reflectionApiSpecVersion": 1
		}`
		res, err := http.Post(ts.URL+"/api/notify", "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		defer res.Body.Close()

		if res.StatusCode != http.StatusOK {
			t.Errorf("got status %d, want %d", res.StatusCode, http.StatusOK)
		}
	})
}

// TestEarlyTraceIDTransmission verifies that trace ID headers are sent BEFORE the action completes.
//
// The key thing we're testing: headers arrive while the action is still running, not after.
// This allows clients to get the trace ID immediately for cancellation or logging.
func TestEarlyTraceIDTransmission(t *testing.T) {
	g := MustInit(context.Background())

	s := &reflectionServer{Server: &http.Server{}, activeActions: newActiveActionsMap()}
	ts := httptest.NewServer(serveMux(g, s))
	defer ts.Close()

	t.Run("headers arrive before body completes", func(t *testing.T) {
		// Subtest-local channels and action so the server goroutine for
		// this subtest doesn't read variables that the next subtest is
		// about to reassign. The previous shared-state setup raced under
		// -race because t.Run only synchronizes with the subtest
		// goroutine, not with the httptest server's request goroutine.
		actionStarted := make(chan struct{})
		actionCanProceed := make(chan struct{})
		defineTestAction(g, "test/slow", action.TypeCustom, nil, nil,
			func(ctx context.Context, input any) (any, error) {
				close(actionStarted)
				<-actionCanProceed
				return "completed", nil
			})
		// Channel to receive headers as soon as they arrive
		type headerResult struct {
			traceID string
			spanID  string
			version string
		}
		gotHeaders := make(chan headerResult)

		go func() {
			req, _ := http.NewRequest("POST", ts.URL+"/api/runAction",
				strings.NewReader(`{"key":"/custom/test/slow","input":null}`))
			req.Header.Set("Content-Type", "application/json")

			// Do() returns as soon as headers are received (before body is read)
			resp, err := http.DefaultClient.Do(req)
			if err != nil {
				return
			}
			defer resp.Body.Close()

			// Send headers immediately - body isn't done yet!
			gotHeaders <- headerResult{
				traceID: resp.Header.Get("X-Genkit-Trace-Id"),
				spanID:  resp.Header.Get("X-Genkit-Span-Id"),
				version: resp.Header.Get("X-Genkit-Version"),
			}

			// Now read body (which will block until action completes)
			io.ReadAll(resp.Body)
		}()

		// Wait for action to start
		<-actionStarted

		// Check headers arrived WHILE action is still running
		select {
		case h := <-gotHeaders:
			if h.traceID == "" {
				t.Error("Expected X-Genkit-Trace-Id header")
			}
			if h.spanID == "" {
				t.Error("Expected X-Genkit-Span-Id header")
			}
			if !strings.HasPrefix(h.version, "go/") {
				t.Errorf("Expected X-Genkit-Version to start with 'go/', got %q", h.version)
			}
			t.Logf("Got headers while action running: traceID=%s", h.traceID)
		case <-time.After(1 * time.Second):
			t.Fatal("Headers did not arrive while action was still running")
		}

		// Let action complete
		close(actionCanProceed)
	})

	// Backwards compatability
	t.Run("trace ID in headers matches body", func(t *testing.T) {
		// Subtest-local channels and action; see the comment on the
		// previous subtest.
		actionStarted := make(chan struct{})
		actionCanProceed := make(chan struct{})
		defineTestAction(g, "test/slow2", action.TypeCustom, nil, nil,
			func(ctx context.Context, input any) (any, error) {
				close(actionStarted)
				<-actionCanProceed
				return "completed", nil
			})

		req, _ := http.NewRequest("POST", ts.URL+"/api/runAction",
			strings.NewReader(`{"key":"/custom/test/slow2","input":null}`))
		req.Header.Set("Content-Type", "application/json")

		// Start request in background
		type result struct {
			headerTraceID string
			bodyTraceID   string
		}
		done := make(chan result)

		go func() {
			resp, err := http.DefaultClient.Do(req)
			if err != nil {
				done <- result{}
				return
			}
			defer resp.Body.Close()
			headerTraceID := resp.Header.Get("X-Genkit-Trace-Id")

			var body map[string]interface{}
			json.NewDecoder(resp.Body).Decode(&body)
			bodyTraceID := ""
			if tel, ok := body["telemetry"].(map[string]interface{}); ok {
				bodyTraceID, _ = tel["traceId"].(string)
			}
			done <- result{headerTraceID, bodyTraceID}
		}()

		<-actionStarted
		close(actionCanProceed)

		r := <-done
		if r.headerTraceID == "" {
			t.Error("No trace ID in headers")
		}
		if r.bodyTraceID == "" {
			t.Error("No trace ID in body")
		}
		if r.headerTraceID != r.bodyTraceID {
			t.Errorf("Trace ID mismatch: header=%q, body=%q", r.headerTraceID, r.bodyTraceID)
		}
	})
}

// TestActionCancellation verifies that running actions can be cancelled via /api/cancelAction.
//
// Flow:
//  1. Start a long-running action that sends its trace ID via channel when it starts
//  2. Call POST /api/cancelAction with that trace ID
//  3. Verify: cancel endpoint returns 200, action's ctx.Done() fires, response has error code 1 (gRPC CANCELLED)
func TestActionCancellation(t *testing.T) {
	g := MustInit(context.Background())

	gotTraceID := make(chan string, 1)
	gotCancelled := make(chan struct{})

	// Long-running action that respects cancellation
	defineTestStreamingAction(g, "test/cancellable", action.TypeCustom, nil, nil,
		func(ctx context.Context, input any, cb func(context.Context, any) error) (any, error) {
			// Send trace ID so test can cancel us
			gotTraceID <- tracing.SpanTraceInfo(ctx).TraceID

			for i := 0; i < 100; i++ {
				select {
				case <-ctx.Done():
					if ctx.Err() != context.Canceled {
						return nil, fmt.Errorf("expected context.Canceled, got %v", ctx.Err())
					}
					close(gotCancelled)
					return nil, ctx.Err()
				case <-time.After(50 * time.Millisecond):
					if cb != nil && i%10 == 0 {
						cb(ctx, fmt.Sprintf("progress: %d", i))
					}
				}
			}
			return "completed", nil
		})

	s := &reflectionServer{Server: &http.Server{}, activeActions: newActiveActionsMap()}
	ts := httptest.NewServer(serveMux(g, s))
	defer ts.Close()

	// Start action in background
	actionDone := make(chan string) // receives response body when done
	go func() {
		req, _ := http.NewRequest("POST", ts.URL+"/api/runAction?stream=true",
			strings.NewReader(`{"key":"/custom/test/cancellable","input":null}`))
		req.Header.Set("Content-Type", "application/json")
		resp, _ := http.DefaultClient.Do(req)
		body, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		actionDone <- string(body)
	}()

	// Wait for action to start
	traceID := <-gotTraceID
	time.Sleep(50 * time.Millisecond) // ensure it's tracked

	// Cancel it
	cancelReq, _ := http.NewRequest("POST", ts.URL+"/api/cancelAction",
		strings.NewReader(fmt.Sprintf(`{"traceId":"%s"}`, traceID)))
	cancelReq.Header.Set("Content-Type", "application/json")
	cancelResp, err := http.DefaultClient.Do(cancelReq)
	if err != nil {
		t.Fatal(err)
	}
	defer cancelResp.Body.Close()

	if cancelResp.StatusCode != http.StatusOK {
		t.Fatalf("Cancel failed with status %d", cancelResp.StatusCode)
	}

	// Verify action acknowledged cancellation
	select {
	case <-gotCancelled:
	case <-time.After(1 * time.Second):
		t.Fatal("Action did not acknowledge cancellation")
	}

	// Verify response indicates cancellation
	responseBody := <-actionDone
	if !strings.Contains(responseBody, "\"code\":1") {
		t.Errorf("Expected error code 1 (gRPC CANCELLED) in response, got: %s", responseBody)
	}
	if !strings.Contains(responseBody, "Action was cancelled") {
		t.Errorf("Expected 'Action was cancelled' message in response, got: %s", responseBody)
	}
}

// TestRunActionWithoutProviderIDs covers a chain where no provider supplies
// ids: the default OTel instrumentation over OTel's no-op provider (e.g. under
// `genkit start --experimental-use-otel` with no OTel SDK configured). The trace headers
// and cancellation must still work, on the ids the dispatcher mints.
func TestRunActionWithoutProviderIDs(t *testing.T) {
	prevTP := otel.GetTracerProvider()
	otel.SetTracerProvider(noop.NewTracerProvider())
	tracing.SetInstrumentation()
	t.Cleanup(func() {
		otel.SetTracerProvider(prevTP)
		tracingtest.InstallDefault()
	})

	g := MustInit(context.Background())
	gotTraceID := make(chan string, 1)
	defineTestAction(g, "test/blocking", action.TypeCustom, nil, nil,
		func(ctx context.Context, _ any) (any, error) {
			gotTraceID <- tracing.SpanTraceInfo(ctx).TraceID
			<-ctx.Done()
			return nil, ctx.Err()
		})

	s := &reflectionServer{Server: &http.Server{}, activeActions: newActiveActionsMap()}
	ts := httptest.NewServer(serveMux(g, s))
	defer ts.Close()

	type result struct {
		traceID string
		body    string
	}
	done := make(chan result, 1)
	go func() {
		req, _ := http.NewRequest("POST", ts.URL+"/api/runAction",
			strings.NewReader(`{"key":"/custom/test/blocking","input":null}`))
		req.Header.Set("Content-Type", "application/json")
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			done <- result{}
			return
		}
		defer resp.Body.Close()
		body, _ := io.ReadAll(resp.Body)
		done <- result{resp.Header.Get("X-Genkit-Trace-Id"), string(body)}
	}()
	traceID := <-gotTraceID
	if traceID == "" {
		t.Fatal("span has no trace id")
	}
	if _, ok := s.activeActions.Get(traceID); !ok {
		t.Fatal("running action is not registered for cancellation")
	}
	cancelResp, err := http.Post(ts.URL+"/api/cancelAction", "application/json",
		strings.NewReader(fmt.Sprintf(`{"traceId":%q}`, traceID)))
	if err != nil {
		t.Fatal(err)
	}
	cancelResp.Body.Close()
	if cancelResp.StatusCode != http.StatusOK {
		t.Fatalf("cancel status = %d, want 200", cancelResp.StatusCode)
	}

	select {
	case r := <-done:
		if r.traceID != traceID {
			t.Errorf("X-Genkit-Trace-Id = %q, want %q", r.traceID, traceID)
		}
		if !strings.Contains(r.body, "Action was cancelled") {
			t.Errorf("response body = %s, want a cancellation error", r.body)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("action did not finish after cancel")
	}
}

func TestCancelActionEndpoint(t *testing.T) {
	g := MustInit(context.Background())

	s := &reflectionServer{
		Server:        &http.Server{},
		activeActions: newActiveActionsMap(),
	}
	ts := httptest.NewServer(serveMux(g, s))
	defer ts.Close()

	t.Run("cancel non-existent action", func(t *testing.T) {
		cancelReq, _ := http.NewRequest("POST", ts.URL+"/api/cancelAction",
			strings.NewReader(`{"traceId":"non-existent-trace-id"}`))
		cancelReq.Header.Set("Content-Type", "application/json")

		resp, err := http.DefaultClient.Do(cancelReq)
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()

		if resp.StatusCode != http.StatusNotFound {
			t.Errorf("Expected 404 for non-existent action, got %d", resp.StatusCode)
		}

		var result map[string]interface{}
		json.NewDecoder(resp.Body).Decode(&result)
		if error, ok := result["error"].(string); !ok || error != "Action not found or already completed" {
			t.Errorf("Unexpected error message: %v", result)
		}
	})

	t.Run("cancel with missing traceId", func(t *testing.T) {
		cancelReq, _ := http.NewRequest("POST", ts.URL+"/api/cancelAction",
			strings.NewReader(`{}`))
		cancelReq.Header.Set("Content-Type", "application/json")

		resp, err := http.DefaultClient.Do(cancelReq)
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()

		if resp.StatusCode != http.StatusBadRequest && resp.StatusCode != http.StatusInternalServerError {
			t.Errorf("Expected 400 or 500 for missing traceId, got %d", resp.StatusCode)
		}
	})

	t.Run("cancel active action", func(t *testing.T) {
		// Manually add an action to activeActions
		testTraceID := "test-trace-id-12345"
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()

		s.activeActions.Set(testTraceID, &activeAction{
			cancel:    cancel,
			startTime: time.Now(),
			traceID:   testTraceID,
		})

		// Send cancel request
		cancelReq, _ := http.NewRequest("POST", ts.URL+"/api/cancelAction",
			strings.NewReader(fmt.Sprintf(`{"traceId":"%s"}`, testTraceID)))
		cancelReq.Header.Set("Content-Type", "application/json")

		resp, err := http.DefaultClient.Do(cancelReq)
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()

		if resp.StatusCode != http.StatusOK {
			t.Errorf("Expected 200 for successful cancellation, got %d", resp.StatusCode)
		}

		var result map[string]interface{}
		json.NewDecoder(resp.Body).Decode(&result)
		if message, ok := result["message"].(string); !ok || message != "Action cancelled" {
			t.Errorf("Expected 'Action cancelled' message, got: %v", result)
		}

		// Verify action was removed from activeActions
		if action, exists := s.activeActions.Get(testTraceID); exists {
			t.Errorf("Action should have been removed from activeActions, but still exists: %v", action)
		}

		// Verify context was cancelled
		select {
		case <-ctx.Done():
			// Good, context was cancelled
		default:
			t.Error("Context should have been cancelled")
		}
	})
}

// TestRunActionWithInit verifies that the v1 reflection API forwards the
// request's init payload to the action (matching the JS runtime) and that
// init on an action without init support fails loudly.
func TestRunActionWithInit(t *testing.T) {
	g := MustInit(context.Background())

	type initConfig struct {
		Prefix string `json:"prefix"`
	}
	defineTestBidiAction(g, action.TypeCustom, "test/bidi-prefix", nil,
		func(ctx context.Context, cfg initConfig, inCh <-chan string, outCh chan<- string) (string, error) {
			var out string
			for chunk := range inCh {
				out = cfg.Prefix + chunk
			}
			return out, nil
		})
	defineTestAction(g, "test/no-init", action.TypeCustom, nil, nil, inc)

	s := &reflectionServer{
		Server:        &http.Server{},
		activeActions: newActiveActionsMap(),
	}
	ts := httptest.NewServer(serveMux(g, s))
	s.Addr = strings.TrimPrefix(ts.URL, "http://")
	defer ts.Close()

	t.Run("init reaches bidi action", func(t *testing.T) {
		body := `{"key": "/custom/test/bidi-prefix", "input": "hello", "init": {"prefix": ">> "}}`
		res, err := http.Post(ts.URL+"/api/runAction", "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		defer res.Body.Close()
		if res.StatusCode != http.StatusOK {
			b, _ := io.ReadAll(res.Body)
			t.Fatalf("status = %d, body: %s", res.StatusCode, b)
		}
		var resp runActionResponse
		if err := json.NewDecoder(res.Body).Decode(&resp); err != nil {
			t.Fatal(err)
		}
		var out string
		if err := json.Unmarshal(resp.Result, &out); err != nil {
			t.Fatal(err)
		}
		if out != ">> hello" {
			t.Errorf("result = %q, want %q", out, ">> hello")
		}
	})

	t.Run("init on non-bidi action is rejected", func(t *testing.T) {
		body := `{"key": "/custom/test/no-init", "input": 1, "init": {"x": 1}}`
		res, err := http.Post(ts.URL+"/api/runAction", "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		defer res.Body.Close()
		// The v1 handler reports action errors as an error JSON body
		// (matching the TS runtime), not via the HTTP status.
		var resp struct {
			Error *reflectionError `json:"error"`
		}
		if err := json.NewDecoder(res.Body).Decode(&resp); err != nil {
			t.Fatal(err)
		}
		if resp.Error == nil {
			t.Fatal("expected error response for init on non-bidi action")
		}
		if !strings.Contains(resp.Error.Message, "does not accept init") {
			t.Errorf("error message = %q, want mention of init rejection", resp.Error.Message)
		}
	})
}

// TestToReflectionError covers the envelope the reflection API answers a
// failed run with: the code is the canonical status code (the numbering the
// dev UI's Status schema validates, not an HTTP status) taken from the error's
// status however deeply it is wrapped, and the details ride along only when
// the error carried them.
func TestToReflectionError(t *testing.T) {
	tests := []struct {
		name      string
		err       error
		wantCode  int
		wantMsg   string
		wantStack bool
	}{
		{
			"classified error carries its stack",
			status.Errorf(status.ErrInvalidInput, "invalid input to action %q: %w", "/tool/test", errors.New("value must be a number")),
			status.InvalidArgument.Code(),
			`invalid input to action "/tool/test": value must be a number`,
			true,
		},
		{
			"plain error is internal",
			errors.New("plain error"),
			status.Internal.Code(),
			"plain error",
			false,
		},
		{
			"status survives one fmt.Errorf",
			fmt.Errorf("context: %w", status.Errorf(status.ErrNotFound, "not found")),
			status.NotFound.Code(),
			"not found",
			true,
		},
		{
			"status survives two",
			fmt.Errorf("layer2: %w", fmt.Errorf("layer1: %w", status.Errorf(status.ErrPermissionDenied, "denied"))),
			status.PermissionDenied.Code(),
			"denied",
			true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			re := toReflectionError(tt.err)
			if re.Code != tt.wantCode {
				t.Errorf("Code = %d, want %d", re.Code, tt.wantCode)
			}
			if re.Message != tt.wantMsg {
				t.Errorf("Message = %q, want %q", re.Message, tt.wantMsg)
			}
			gotStack := re.Details != nil && re.Details.Stack != nil
			if gotStack != tt.wantStack {
				t.Errorf("stack present = %v, want %v", gotStack, tt.wantStack)
			}
		})
	}

	t.Run("carries a traceId the error already had", func(t *testing.T) {
		err := status.Errorf(status.ErrInternal, "boom").WithDetails(map[string]any{"traceId": "trace-123"})
		re := toReflectionError(err)
		if re.Details == nil || re.Details.TraceID == nil {
			t.Fatal("expected traceId in details")
		}
		if *re.Details.TraceID != "trace-123" {
			t.Errorf("TraceID = %q, want %q", *re.Details.TraceID, "trace-123")
		}
	})

	// setTraceID is what the handler uses to stamp the run's trace onto an
	// error that arrived without details of its own.
	t.Run("setTraceID allocates missing details", func(t *testing.T) {
		re := toReflectionError(errors.New("plain"))
		if re.Details != nil {
			t.Fatalf("precondition failed, a plain error now carries details: %+v", re.Details)
		}
		re.setTraceID("trace-abc")
		if re.Details == nil || re.Details.TraceID == nil || *re.Details.TraceID != "trace-abc" {
			t.Errorf("setTraceID did not record the trace: %+v", re.Details)
		}
	})

	t.Run("setTraceID ignores an empty trace", func(t *testing.T) {
		re := toReflectionError(errors.New("plain"))
		re.setTraceID("")
		if re.Details != nil {
			t.Errorf("an empty trace allocated details: %+v", re.Details)
		}
	})
}

// TestReflectionErrorCodeYieldsValidHTTPStatus pins the split between the two
// numbering schemes the error envelope touches. The body's code is canonical
// (INVALID_ARGUMENT is 3), while wrapReflectionHandler still has to put an HTTP
// status on the response, which it derives from that code. Feeding a canonical
// code straight to WriteHeader would panic, since 3 is not a valid HTTP status.
func TestReflectionErrorCodeYieldsValidHTTPStatus(t *testing.T) {
	tests := []struct {
		err      error
		wantHTTP int
	}{
		{status.Errorf(status.ErrInvalidArgument, "bad"), http.StatusBadRequest},
		{status.Errorf(status.ErrNotFound, "missing"), http.StatusNotFound},
		{status.Errorf(status.ErrPermissionDenied, "denied"), http.StatusForbidden},
		{status.Errorf(status.ErrUnauthenticated, "who"), http.StatusUnauthorized},
		{status.Errorf(status.ErrResourceExhausted, "slow down"), http.StatusTooManyRequests},
		{errors.New("plain"), http.StatusInternalServerError},
	}
	for _, tt := range tests {
		re := toReflectionError(tt.err)
		if re.Code < 0 || re.Code > 16 {
			t.Errorf("Code = %d, want a canonical status code the dev UI's enum accepts", re.Code)
		}
		got := status.FromCode(re.Code).HTTPCode()
		if got != tt.wantHTTP {
			t.Errorf("HTTP status for code %d = %d, want %d", re.Code, got, tt.wantHTTP)
		}
		if got < 100 || got > 999 {
			t.Errorf("HTTP status %d is outside the range WriteHeader accepts", got)
		}
	}
}

// TestRunActionPlainErrorResponse pins that an action failing with an error the
// framework never classified still produces an error response.
//
// toReflectionError fills in the details envelope only from a stack or trace
// the error itself carried, and leaves the pointer nil otherwise. A plain error
// returned by a plugin or a user's own function hits that case, and the handler
// then wrote the run's trace ID into the nil envelope, panicking the reflection
// server mid-response. That is every unclassified failure, which is the common
// one: a provider SDK rejecting a request reaches here as its own error type.
func TestRunActionPlainErrorResponse(t *testing.T) {

	g := MustInit(context.Background())
	defineTestAction(g, "test/boom", action.TypeCustom, nil, nil,
		func(_ context.Context, x int) (int, error) {
			// Deliberately unclassified, as a provider SDK's error would be.
			return 0, errors.New("provider rejected the request")
		})

	s := &reflectionServer{Server: &http.Server{}, activeActions: newActiveActionsMap()}
	ts := httptest.NewServer(serveMux(g, s))
	s.Addr = strings.TrimPrefix(ts.URL, "http://")
	defer ts.Close()

	for _, tt := range []struct {
		name string
		path string
	}{
		{"non-streaming", "/api/runAction"},
		{"streaming", "/api/runAction?stream=true"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			res, err := http.Post(ts.URL+tt.path, "application/json",
				strings.NewReader(`{"key":"/custom/test/boom","input":3}`))
			if err != nil {
				// A panic in the handler closes the connection mid-response,
				// so it surfaces here rather than as a 500.
				t.Fatalf("request failed, the handler likely panicked: %v", err)
			}
			defer res.Body.Close()

			body, err := io.ReadAll(res.Body)
			if err != nil {
				t.Fatalf("reading body: %v", err)
			}

			var got struct {
				Error struct {
					Message string `json:"message"`
					Code    int    `json:"code"`
					Details *struct {
						TraceID *string `json:"traceId"`
					} `json:"details"`
				} `json:"error"`
			}
			if err := json.Unmarshal(body, &got); err != nil {
				t.Fatalf("response is not the error envelope: %v\nbody: %s", err, body)
			}
			if !strings.Contains(got.Error.Message, "provider rejected the request") {
				t.Errorf("message = %q, want the action's error", got.Error.Message)
			}
			// The trace ID is why the envelope gets written to at all, so an
			// error that arrived without one must still come back carrying it.
			if got.Error.Details == nil || got.Error.Details.TraceID == nil {
				t.Errorf("no trace ID on the error response: %s", body)
			}
		})
	}
}

// defineTestBidiAction creates and registers a bidi action in one call for
// the reflection and server tests in this package.
func defineTestBidiAction[In, Out, Stream, Init any](r *Genkit, atype action.Type, name string, opts *actionx.BidiOptions, fn actionx.BidiFunc[In, Out, Stream, Init]) *actionx.Bidi[In, Out, Stream, Init] {
	b := actionx.NewBidi(atype, name, opts, fn)
	registerAction(r, b)
	return b
}

// defineTestAction and defineTestStreamingAction register actions in one
// call for the tests in this package, mirroring the removed registry-taking
// Define* helpers.
func defineTestAction[In, Out any](r *Genkit, name string, atype action.Type, metadata map[string]any, inputSchema map[string]any, fn action.Func[In, Out]) *action.Action[In, Out, struct{}] {
	a := action.New(atype, name, &action.Options{Metadata: metadata, InputSchema: inputSchema}, fn)
	registerAction(r, a)
	return a
}

func defineTestStreamingAction[In, Out, Stream any](r *Genkit, name string, atype action.Type, metadata map[string]any, inputSchema map[string]any, fn action.StreamingFunc[In, Out, Stream]) *action.Action[In, Out, Stream] {
	a := action.NewStreaming(atype, name, &action.Options{Metadata: metadata, InputSchema: inputSchema}, fn)
	registerAction(r, a)
	return a
}

// TestLogListFailure pins the logging of failed plugin listings: a failure
// warns once, each repeat logs at debug level, and a success re-arms the
// warning. A cancelled listing logs at debug level and leaves the warning
// armed; one past its deadline warns.
func TestLogListFailure(t *testing.T) {
	var logged bytes.Buffer
	handler := slog.NewTextHandler(&logged, &slog.HandlerOptions{Level: slog.LevelDebug})
	ctx := logger.WithContext(context.Background(), slog.New(handler))
	g := &Genkit{}
	broke := errors.New("listing broke")
	check := func(step string, ctx context.Context, err error, warns, debugs int) {
		t.Helper()
		logged.Reset()
		logListFailure(ctx, g, "p", err)
		log := logged.String()
		if got := strings.Count(log, "level=WARN"); got != warns {
			t.Errorf("%s: %d warn records, want %d; log %q", step, got, warns, log)
		}
		if got := strings.Count(log, "level=DEBUG"); got != debugs {
			t.Errorf("%s: %d debug records, want %d; log %q", step, got, debugs, log)
		}
	}

	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	check("cancelled", cancelled, context.Canceled, 0, 1)
	check("first failure", ctx, broke, 1, 0)
	check("repeat failure", ctx, broke, 0, 1)
	check("success", ctx, nil, 0, 0)
	check("failure after a success", ctx, broke, 1, 0)

	expired, cancelExpired := context.WithDeadline(ctx, time.Now().Add(-time.Second))
	defer cancelExpired()
	check("success before a deadline", ctx, nil, 0, 0)
	check("past its deadline", expired, context.DeadlineExceeded, 1, 0)
}

// ptr returns a pointer to v, for optional option values.
func ptr[T any](v T) *T { return &v }

// envFunc turns a map into the getenv signature resolveReflectionConfig takes.
func envFunc(env map[string]string) func(string) string {
	return func(key string) string { return env[key] }
}

func TestResolveReflectionConfig(t *testing.T) {
	tests := []struct {
		name    string
		env     map[string]string
		optPort *int
		want    reflectionConfig
	}{
		{
			name: "off when nothing is set",
			env:  map[string]string{},
			want: reflectionConfig{mode: reflectionOff},
		},
		{
			name: "enabled=false beats everything, even dev",
			env: map[string]string{
				"GENKIT_REFLECTION_ENABLED":   "false",
				"GENKIT_ENV":                  "dev",
				"GENKIT_REFLECTION_PORT":      "3100",
				"GENKIT_REFLECTION_V2_SERVER": "ws://127.0.0.1:3200",
			},
			want: reflectionConfig{mode: reflectionOff},
		},
		{
			name: "enabled=true turns it on outside dev",
			env:  map[string]string{"GENKIT_REFLECTION_ENABLED": "true"},
			want: reflectionConfig{mode: reflectionV1, host: defaultReflectionHost, port: defaultReflectionPort},
		},
		{
			name: "host alone does not turn it on",
			env:  map[string]string{"GENKIT_REFLECTION_HOST": "0.0.0.0"},
			want: reflectionConfig{mode: reflectionOff},
		},
		{
			name: "port alone does not turn it on, and is not parsed",
			env:  map[string]string{"GENKIT_REFLECTION_PORT": "abc"},
			want: reflectionConfig{mode: reflectionOff},
		},
		{
			name: "v2 URL alone does not turn it on",
			env:  map[string]string{"GENKIT_REFLECTION_V2_SERVER": "ws://127.0.0.1:3200"},
			want: reflectionConfig{mode: reflectionOff},
		},
		{
			name: "v2 beats a configured v1 port",
			env: map[string]string{
				"GENKIT_REFLECTION_ENABLED":      "true",
				"GENKIT_REFLECTION_V2_SERVER":    "ws://127.0.0.1:3200",
				"GENKIT_REFLECTION_PORT":         "3100",
				"GENKIT_REFLECTION_SECRET_TOKEN": "s3cret",
			},
			want: reflectionConfig{mode: reflectionV2, v2URL: "ws://127.0.0.1:3200", secret: "s3cret"},
		},
		{
			name: "uses the configured host",
			env:  map[string]string{"GENKIT_REFLECTION_ENABLED": "true", "GENKIT_REFLECTION_HOST": "0.0.0.0"},
			want: reflectionConfig{mode: reflectionV1, host: "0.0.0.0", port: defaultReflectionPort},
		},
		{
			name: "pins the configured port",
			env:  map[string]string{"GENKIT_ENV": "dev", "GENKIT_REFLECTION_PORT": "4200"},
			want: reflectionConfig{mode: reflectionV1, host: defaultReflectionHost, port: 4200, pinned: true},
		},
		{
			name: "dev probes from 3100",
			env:  map[string]string{"GENKIT_ENV": "dev"},
			want: reflectionConfig{mode: reflectionV1, host: defaultReflectionHost, port: defaultReflectionPort},
		},
		{
			name:    "env port beats the option",
			env:     map[string]string{"GENKIT_ENV": "dev", "GENKIT_REFLECTION_PORT": "4200"},
			optPort: ptr(9999),
			want:    reflectionConfig{mode: reflectionV1, host: defaultReflectionHost, port: 4200, pinned: true},
		},
		{
			name:    "option is pinned when the env has no port",
			env:     map[string]string{"GENKIT_ENV": "dev"},
			optPort: ptr(9999),
			want:    reflectionConfig{mode: reflectionV1, host: defaultReflectionHost, port: 9999, pinned: true},
		},
		{
			name:    "option 0 is OS-assigned, same as env port 0",
			env:     map[string]string{"GENKIT_ENV": "dev"},
			optPort: ptr(0),
			want:    reflectionConfig{mode: reflectionV1, host: defaultReflectionHost, port: 0, pinned: true},
		},
		{
			name:    "option alone does not turn the server on",
			env:     map[string]string{},
			optPort: ptr(9999),
			want:    reflectionConfig{mode: reflectionOff},
		},
		{
			name: "port 0 is valid and pinned",
			env:  map[string]string{"GENKIT_ENV": "dev", "GENKIT_REFLECTION_PORT": "0"},
			want: reflectionConfig{mode: reflectionV1, host: defaultReflectionHost, port: 0, pinned: true},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := resolveReflectionConfig(envFunc(tt.env), tt.optPort)
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if got != tt.want {
				t.Errorf("got %+v, want %+v", got, tt.want)
			}
		})
	}
}

func TestResolveReflectionConfigInvalidPort(t *testing.T) {
	// An invalid port must fail startup rather than quietly fall back to
	// probing, which would hide a typo in a deployment config.
	for _, port := range []string{"abc", "-1", "70000", "3100.5", " ", "+7", "0x10", "1e3", " 7", "1_000"} {
		t.Run(port, func(t *testing.T) {
			_, err := resolveReflectionConfig(
				envFunc(map[string]string{"GENKIT_ENV": "dev", "GENKIT_REFLECTION_PORT": port}), nil)
			if err == nil {
				t.Fatalf("expected an error for %q", port)
			}
		})
	}
}

func TestResolveReflectionConfigInvalidEnabled(t *testing.T) {
	for _, v := range []string{"1", "0", "yes", "on", "TRUE", "False"} {
		t.Run(v, func(t *testing.T) {
			_, err := resolveReflectionConfig(
				envFunc(map[string]string{"GENKIT_REFLECTION_ENABLED": v}), nil)
			if err == nil {
				t.Fatalf("expected an error for %q", v)
			}
		})
	}
}

func TestResolveReflectionConfigInvalidOptionPort(t *testing.T) {
	// Validated even when the environment leaves the server off, so a bad
	// value fails at Init rather than when someone later sets GENKIT_ENV.
	for _, port := range []int{-1, 70000} {
		t.Run(strconv.Itoa(port), func(t *testing.T) {
			if _, err := resolveReflectionConfig(envFunc(map[string]string{}), &port); err == nil {
				t.Fatalf("expected an error for %d", port)
			}
		})
	}
}

func TestAdvertisedReflectionAddr(t *testing.T) {
	tests := map[string]string{
		"0.0.0.0:3100":     "127.0.0.1:3100",
		"[::]:3100":        "127.0.0.1:3100",
		"127.0.0.1:3100":   "127.0.0.1:3100",
		"192.168.1.5:3100": "192.168.1.5:3100",
		"[::1]:3100":       "[::1]:3100",
	}
	for in, want := range tests {
		if got := advertisedReflectionAddr(in); got != want {
			t.Errorf("advertisedReflectionAddr(%q) = %q, want %q", in, got, want)
		}
	}
}

type sameNameDynamicPlugin struct{}

func (sameNameDynamicPlugin) Name() string                               { return "same" }
func (sameNameDynamicPlugin) Init(context.Context) ([]action.Any, error) { return nil, nil }
func (sameNameDynamicPlugin) ListActions(context.Context) ([]action.Desc, error) {
	return []action.Desc{
		{Type: action.TypeModel, Name: "same/dual", Key: "/model/same/dual"},
		{Type: action.TypeBackgroundModel, Name: "same/dual", Key: "/background-model/same/dual"},
	}, nil
}
func (sameNameDynamicPlugin) ResolveAction(action.Type, string) action.Any { return nil }

func TestListResolvableActionsDeduplicatesByKey(t *testing.T) {
	g := MustInit(context.Background(), WithPlugins(sameNameDynamicPlugin{}))
	descs := listResolvableActions(context.Background(), g)
	found := map[string]bool{}
	for _, d := range descs {
		found[d.Key] = true
	}
	for _, wantKey := range []string{"/model/same/dual", "/background-model/same/dual"} {
		if !found[wantKey] {
			t.Errorf("listResolvableActions missing %q; got keys %v", wantKey, found)
		}
	}

	// Ordering for identical names must be deterministic (sorted by key).
	var dualKeys []string
	for _, d := range descs {
		if d.Name == "same/dual" {
			dualKeys = append(dualKeys, d.Key)
		}
	}
	wantOrder := []string{"/background-model/same/dual", "/model/same/dual"}
	if !slices.Equal(dualKeys, wantOrder) {
		t.Errorf("same/dual key order = %v, want %v", dualKeys, wantOrder)
	}
}

func TestIsLoopbackHost(t *testing.T) {
	for _, host := range []string{"127.0.0.1", "127.1.2.3", "localhost", "::1", "[::1]", "0:0:0:0:0:0:0:1"} {
		if !isLoopbackHost(host) {
			t.Errorf("%q should be loopback", host)
		}
	}
	// A hostname that merely starts with "127." may resolve anywhere.
	for _, host := range []string{"0.0.0.0", "::", "192.168.1.5", "10.0.0.1", "example.com", "127.internal.example", "127.0.0.1.nip.io"} {
		if isLoopbackHost(host) {
			t.Errorf("%q should not be loopback", host)
		}
	}
}

func TestSecretsEqual(t *testing.T) {
	if !secretsEqual("abc", "abc") {
		t.Error("equal secrets should compare equal")
	}
	if secretsEqual("abc", "abd") {
		t.Error("different secrets should not compare equal")
	}
	if secretsEqual("abc", "much-longer-secret") {
		t.Error("different-length secrets should not compare equal")
	}
}

func TestRequireReflectionSecret(t *testing.T) {
	ok := http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
	})

	tests := []struct {
		name     string
		secret   string
		path     string
		provided string
		want     int
	}{
		{name: "no secret configured", secret: "", path: "/api/actions", want: http.StatusOK},
		{name: "missing header", secret: "s3cret", path: "/api/actions", want: http.StatusUnauthorized},
		{name: "wrong secret", secret: "s3cret", path: "/api/actions", provided: "nope", want: http.StatusUnauthorized},
		{name: "right secret", secret: "s3cret", path: "/api/actions", provided: "s3cret", want: http.StatusOK},
		{name: "health is exempt", secret: "s3cret", path: "/api/__health", want: http.StatusOK},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			req := httptest.NewRequest(http.MethodGet, tt.path, nil)
			if tt.provided != "" {
				req.Header.Set(reflectionSecretHeader, tt.provided)
			}
			rec := httptest.NewRecorder()
			requireReflectionSecret(tt.secret, ok).ServeHTTP(rec, req)
			if rec.Code != tt.want {
				t.Errorf("got %d, want %d", rec.Code, tt.want)
			}
			if tt.want == http.StatusUnauthorized && rec.Body.Len() != 0 {
				t.Errorf("401 body should be empty, got %q", rec.Body.String())
			}
		})
	}
}
