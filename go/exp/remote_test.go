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

package genkitx

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"go.opentelemetry.io/otel/trace"

	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/action"
	"genkit.dev/genkit/v2/internal/wire"
	"genkit.dev/genkit/v2/status"
)

// The tests here pin the client's side of the wire contract against
// hand-written server responses. The genkitx package's tests run the client
// against the real handler.

// remoteTestServer serves routes under /agents/a and returns the agent URL.
func remoteTestServer(t *testing.T, routes map[string]http.HandlerFunc) string {
	t.Helper()
	mux := http.NewServeMux()
	for path, h := range routes {
		mux.HandleFunc("POST /agents/a"+path, h)
	}
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	return srv.URL + "/agents/a"
}

func writeResult(w http.ResponseWriter, v any) {
	raw, _ := json.Marshal(v)
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(wire.ResultResponse{Result: raw})
}

func writeWireError(w http.ResponseWriter, n status.Name, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(n.HTTPCode())
	json.NewEncoder(w).Encode(wire.Error{Status: n, Message: msg})
}

// decodeData decodes a request body's data into v.
func decodeData(t *testing.T, r *http.Request, v any) wire.Request {
	t.Helper()
	var req wire.Request
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		t.Errorf("decode request: %v", err)
	}
	if v != nil {
		if err := json.Unmarshal(req.Data, v); err != nil {
			t.Errorf("decode data: %v", err)
		}
	}
	return req
}

func statusOf(err error) status.Name {
	s, _ := status.Classified(err)
	return s
}

func TestNewRemoteAgent_RejectsBadInput(t *testing.T) {
	for _, tc := range []struct{ name, url string }{
		{"", "https://h/agents/a"},
		{"a", "ftp://h/agents/a"},
		{"a", "/agents/a"},
		{"a", "https://user:secret@h/agents/a"},
		{"a", "https://h/agents/a?x=1"},
		{"a", "https://h/agents/a#frag"},
	} {
		t.Run(tc.name+" "+tc.url, func(t *testing.T) {
			defer func() {
				if recover() == nil {
					t.Errorf("NewRemoteAgent(%q, %q) did not panic", tc.name, tc.url)
				}
			}()
			NewRemoteAgent(tc.name, tc.url)
		})
	}
	t.Run("a bad route URL", func(t *testing.T) {
		defer func() {
			if recover() == nil {
				t.Error("NewRemoteAgent with a relative route URL did not panic")
			}
		}()
		NewRemoteAgent("a", "https://h/agents/a", WithRouteURLs(AgentRouteURLs{Abort: "/agents/a-abort"}))
	})
}

func TestRemoteAgent_Errors(t *testing.T) {
	ctx := context.Background()
	var redirected atomic.Int32
	url := remoteTestServer(t, map[string]http.HandlerFunc{
		"/getSnapshot": func(w http.ResponseWriter, r *http.Request) {
			var req GetSnapshotRequest
			decodeData(t, r, &req)
			switch req.SnapshotID {
			case "missing":
				writeWireError(w, status.NotFound, `snapshot "missing" not found`)
			// The Next.js plugin wraps a JSON error, with HTTP codes that
			// alone would read UNIMPLEMENTED (404) and INVALID_ARGUMENT (400).
			case "next-missing", "next-refused":
				n, code := status.NotFound, http.StatusNotFound
				if req.SnapshotID == "next-refused" {
					n, code = status.FailedPrecondition, http.StatusBadRequest
				}
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(code)
				json.NewEncoder(w).Encode(map[string]any{"error": wire.Error{Status: n, Message: "no"}})
			case "down":
				http.Error(w, "upstream down", http.StatusServiceUnavailable)
			case "gone":
				// A Genkit server from before error bodies were JSON.
				http.Error(w, `snapshot "gone" not found`, http.StatusNotFound)
			case "moved":
				http.Redirect(w, r, "/agents/a/elsewhere", http.StatusTemporaryRedirect)
			}
		},
		// A JS server's abort: the status from before the abort, and none for
		// a snapshot it does not have.
		"/abort": func(w http.ResponseWriter, r *http.Request) {
			var req AgentAbortRequest
			decodeData(t, r, &req)
			st := SnapshotStatusPending
			if req.SnapshotID == "missing" {
				st = ""
			}
			writeResult(w, &AgentAbortResponse{SnapshotID: req.SnapshotID, Status: st})
		},
		// The redirect target must never be reached: following it would
		// replay the request, and its credentials, to whatever the server
		// named.
		"/elsewhere": func(http.ResponseWriter, *http.Request) { redirected.Add(1) },
	})
	h := NewRemoteAgent("a", url)

	t.Run("a status from the server survives", func(t *testing.T) {
		_, err := h.GetSnapshot(ctx, "missing")
		if statusOf(err) != status.NotFound || !strings.Contains(err.Error(), `"missing" not found`) {
			t.Errorf("error = %v, want NOT_FOUND with the server's message", err)
		}
	})
	t.Run("a wrapped JSON error keeps its status", func(t *testing.T) {
		for id, want := range map[string]status.Name{"next-missing": status.NotFound, "next-refused": status.FailedPrecondition} {
			if _, err := h.GetSnapshot(ctx, id); statusOf(err) != want {
				t.Errorf("%s: error = %v, want %s", id, err, want)
			}
		}
	})
	t.Run("a route the server does not publish is UNIMPLEMENTED", func(t *testing.T) {
		if _, err := NewRemoteAgent("a", url+"/nowhere").Abort(ctx, "s"); statusOf(err) != status.Unimplemented {
			t.Errorf("error = %v, want UNIMPLEMENTED", err)
		}
	})
	t.Run("an abort answered with the previous status reports aborting", func(t *testing.T) {
		if st, err := h.Abort(ctx, "s"); err != nil || st != SnapshotStatusAborting {
			t.Errorf("Abort = %q, %v; want aborting", st, err)
		}
	})
	t.Run("an abort answered with no status is NOT_FOUND", func(t *testing.T) {
		if _, err := h.Abort(ctx, "missing"); statusOf(err) != status.NotFound {
			t.Errorf("error = %v, want NOT_FOUND", err)
		}
	})
	t.Run("an older Genkit server's 404 is NOT_FOUND, not a missing route", func(t *testing.T) {
		if _, err := h.GetSnapshot(ctx, "gone"); statusOf(err) != status.NotFound {
			t.Errorf("error = %v, want NOT_FOUND", err)
		}
	})
	t.Run("a plain HTTP error maps by its code", func(t *testing.T) {
		if _, err := h.GetSnapshot(ctx, "down"); statusOf(err) != status.Unavailable {
			t.Errorf("error = %v, want UNAVAILABLE", err)
		}
	})
	t.Run("a redirect is refused", func(t *testing.T) {
		if _, err := h.GetSnapshot(ctx, "moved"); statusOf(err) != status.FailedPrecondition {
			t.Errorf("error = %v, want FAILED_PRECONDITION", err)
		}
		if n := redirected.Load(); n != 0 {
			t.Errorf("the redirect target was reached %d times", n)
		}
	})
}

func TestRemoteAgent_Run(t *testing.T) {
	ctx := context.Background()
	sse := func(w http.ResponseWriter, events ...any) {
		w.Header().Set("Content-Type", "text/event-stream")
		for _, e := range events {
			raw, _ := json.Marshal(e)
			fmt.Fprintf(w, "%s%s\n\n", wire.SSEDataPrefix, raw)
		}
	}
	chunk, _ := json.Marshal(&AgentStreamChunk{ModelChunk: &genkit.ModelResponseChunk{Content: []*genkit.Part{genkit.NewTextPart("he")}}})
	output := func(out *AgentOutput[json.RawMessage]) wire.ResultResponse {
		raw, _ := json.Marshal(out)
		return wire.ResultResponse{Result: raw}
	}

	var (
		mu      sync.Mutex
		lastReq *http.Request
		lastIn  wire.Request
	)
	url := remoteTestServer(t, map[string]http.HandlerFunc{
		"": func(w http.ResponseWriter, r *http.Request) {
			var in AgentInput
			req := decodeData(t, r, &in)
			mu.Lock()
			lastReq, lastIn = r, req
			mu.Unlock()
			switch in.Message.Text() {
			case "stream":
				sse(w, wire.MessageResponse{Message: chunk},
					output(&AgentOutput[json.RawMessage]{FinishReason: AgentFinishReasonStop, Message: genkit.NewModelTextMessage("hello")}))
			case "fail":
				sse(w, wire.ErrorResponse{Error: &wire.Error{Status: status.PermissionDenied, Message: "no"}})
			case "detach-without-id":
				sse(w, output(&AgentOutput[json.RawMessage]{FinishReason: AgentFinishReasonDetached}))
			case "cut":
				sse(w, wire.MessageResponse{Message: chunk})
			// The error frames JS servers end a failed stream with: Express
			// wraps the error, Next.js does not.
			case "express-error":
				sse(w, wire.MessageResponse{Message: chunk})
				fmt.Fprint(w, `error: {"error":{"status":"FAILED_PRECONDITION","message":"no"}}`+"\n\n")
			case "next-error":
				w.Header().Set("Content-Type", "text/event-stream")
				fmt.Fprint(w, `error: {"status":"FAILED_PRECONDITION","message":"no"}`+"\n\nEND")
			case "next-refused":
				// Next.js refuses before the stream starts, in plain text,
				// with an HTTP code that alone would read INVALID_ARGUMENT.
				w.Header().Set("Content-Type", "text/plain;charset=UTF-8")
				w.WriteHeader(http.StatusBadRequest)
				fmt.Fprint(w, `error: {"status":"FAILED_PRECONDITION","message":"no"}`+"\n\nEND")
			}
		},
	})
	h := NewRemoteAgent("a", url, WithHeaders(func(ctx context.Context) (http.Header, error) {
		return http.Header{"Authorization": {"Bearer t0k"}}, nil
	}))
	run := func(ctx context.Context, text string, cb func(context.Context, json.RawMessage) error) (*AgentOutput[json.RawMessage], error) {
		return h.transport.Run(ctx, &AgentInput{Message: genkit.NewUserTextMessage(text)},
			&AgentInit[json.RawMessage]{SessionID: "sess-1"}, cb)
	}

	t.Run("streams chunks, then the output", func(t *testing.T) {
		spanCtx := trace.ContextWithSpanContext(ctx, trace.NewSpanContext(trace.SpanContextConfig{
			TraceID: trace.TraceID{1}, SpanID: trace.SpanID{2}, TraceFlags: trace.FlagsSampled,
		}))
		var chunks []string
		out, err := run(spanCtx, "stream", func(_ context.Context, raw json.RawMessage) error {
			chunks = append(chunks, string(raw))
			return nil
		})
		if err != nil {
			t.Fatalf("Run: %v", err)
		}
		if out.Message.Text() != "hello" || len(chunks) != 1 || chunks[0] != string(chunk) {
			t.Errorf("output %q with chunks %v, want \"hello\" after one chunk", out.Message.Text(), chunks)
		}
		mu.Lock()
		defer mu.Unlock()
		if got := lastReq.Header.Get("Accept"); got != "text/event-stream" {
			t.Errorf("Accept = %q, want text/event-stream", got)
		}
		if got := lastReq.Header.Get("Authorization"); got != "Bearer t0k" {
			t.Errorf("Authorization = %q, want the WithHeaders value", got)
		}
		if got := lastReq.Header.Get("Traceparent"); !strings.HasPrefix(got, "00-01000000000000000000000000000000-0200000000000000-") {
			t.Errorf("traceparent = %q, want the caller's span", got)
		}
		if !strings.Contains(string(lastIn.Init), `"sessionId":"sess-1"`) {
			t.Errorf("init = %s, want the session source", lastIn.Init)
		}
	})
	t.Run("a stream error keeps its status", func(t *testing.T) {
		if _, err := run(ctx, "fail", nil); statusOf(err) != status.PermissionDenied {
			t.Errorf("error = %v, want PERMISSION_DENIED", err)
		}
	})
	t.Run("a JS error frame keeps its status", func(t *testing.T) {
		for text, want := range map[string]status.Name{
			"express-error": status.FailedPrecondition,
			"next-error":    status.FailedPrecondition,
			"next-refused":  status.FailedPrecondition,
		} {
			if _, err := run(ctx, text, nil); statusOf(err) != want || !strings.Contains(err.Error(), "no") {
				t.Errorf("%s: error = %v, want %s with the server's message", text, err, want)
			}
		}
	})
	t.Run("a detached output without a snapshot is rejected", func(t *testing.T) {
		if _, err := run(ctx, "detach-without-id", nil); statusOf(err) != status.Internal {
			t.Errorf("error = %v, want INTERNAL", err)
		}
	})
	t.Run("a stream that ends without an output is UNAVAILABLE", func(t *testing.T) {
		if _, err := run(ctx, "cut", nil); statusOf(err) != status.Unavailable {
			t.Errorf("error = %v, want UNAVAILABLE", err)
		}
	})
}

func TestRemoteAgent_WaitForSnapshot(t *testing.T) {
	ctx := context.Background()
	restore := waitReaskFloor
	waitReaskFloor = 10 * time.Millisecond
	t.Cleanup(func() { waitReaskFloor = restore })

	t.Run("asks again while the server answers in flight", func(t *testing.T) {
		// A server may cap how long one wait blocks and answer pending.
		var waits atomic.Int32
		url := remoteTestServer(t, map[string]http.HandlerFunc{
			"/waitForSnapshot": func(w http.ResponseWriter, r *http.Request) {
				st := SnapshotStatusPending
				if waits.Add(1) == 3 {
					st = SnapshotStatusCompleted
				}
				writeResult(w, &SessionSnapshot[json.RawMessage]{SnapshotID: "s", Status: st})
			},
		})
		snap, err := NewRemoteAgent("a", url).WaitForSnapshot(ctx, "s")
		if err != nil || snap.Status != SnapshotStatusCompleted || waits.Load() != 3 {
			t.Errorf("WaitForSnapshot = %+v, %v after %d waits; want completed after 3", snap, err, waits.Load())
		}
	})

	t.Run("asks again while the status is one it does not know", func(t *testing.T) {
		// A newer server may add a status; read as settled, it would be
		// taken as the task's final report.
		var waits atomic.Int32
		url := remoteTestServer(t, map[string]http.HandlerFunc{
			"/waitForSnapshot": func(w http.ResponseWriter, r *http.Request) {
				st := SnapshotStatus("paused")
				if waits.Add(1) == 2 {
					st = SnapshotStatusCompleted
				}
				writeResult(w, &SessionSnapshot[json.RawMessage]{SnapshotID: "s", Status: st})
			},
		})
		snap, err := NewRemoteAgent("a", url).WaitForSnapshot(ctx, "s")
		if err != nil || snap.Status != SnapshotStatusCompleted {
			t.Errorf("WaitForSnapshot = %+v, %v; want completed", snap, err)
		}
	})

	t.Run("a plain-text 404 wait is confirmed by a read", func(t *testing.T) {
		// Dart's router answers a route it does not serve like this.
		notFound := func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/plain")
			w.WriteHeader(http.StatusNotFound)
			fmt.Fprint(w, "Not found")
		}
		url := remoteTestServer(t, map[string]http.HandlerFunc{
			"/waitForSnapshot": notFound,
			"/getSnapshot": func(w http.ResponseWriter, r *http.Request) {
				var req GetSnapshotRequest
				decodeData(t, r, &req)
				if req.SnapshotID == "missing" {
					writeWireError(w, status.NotFound, `snapshot "missing" not found`)
					return
				}
				writeResult(w, &SessionSnapshot[json.RawMessage]{SnapshotID: req.SnapshotID, Status: SnapshotStatusCompleted})
			},
		})
		h := NewRemoteAgent("a", url)
		if snap, err := h.WaitForSnapshot(ctx, "s"); err != nil || snap.Status != SnapshotStatusCompleted {
			t.Errorf("WaitForSnapshot = %+v, %v; want completed", snap, err)
		}
		if _, err := h.WaitForSnapshot(ctx, "missing"); statusOf(err) != status.NotFound {
			t.Errorf("WaitForSnapshot(missing) error = %v, want NOT_FOUND", err)
		}
	})

	t.Run("a wait rides out a transient failure and not a final one", func(t *testing.T) {
		for _, tc := range []struct {
			name      string
			code      int
			wantWaits int32
			wantErr   status.Name
		}{
			{"502", http.StatusBadGateway, 2, status.OK},
			{"403", http.StatusForbidden, 1, status.PermissionDenied},
		} {
			t.Run(tc.name, func(t *testing.T) {
				var waits atomic.Int32
				url := remoteTestServer(t, map[string]http.HandlerFunc{
					"/waitForSnapshot": func(w http.ResponseWriter, r *http.Request) {
						if waits.Add(1) == 1 {
							http.Error(w, "first wait fails", tc.code)
							return
						}
						writeResult(w, &SessionSnapshot[json.RawMessage]{SnapshotID: "s", Status: SnapshotStatusCompleted})
					},
				})
				_, err := NewRemoteAgent("a", url).WaitForSnapshot(ctx, "s")
				if status.Of(err) != tc.wantErr {
					t.Errorf("WaitForSnapshot error = %v, want %s", err, tc.wantErr)
				}
				if got := waits.Load(); got != tc.wantWaits {
					t.Errorf("waits = %d, want %d", got, tc.wantWaits)
				}
			})
		}
	})

	t.Run("a client timeout under the server's wait limit is not a failure", func(t *testing.T) {
		var reads atomic.Int32
		url := remoteTestServer(t, map[string]http.HandlerFunc{
			// The server holds every wait past the client's timeout.
			"/waitForSnapshot": func(w http.ResponseWriter, r *http.Request) {
				// Reading the body lets the server notice the client hang up.
				io.Copy(io.Discard, r.Body)
				<-r.Context().Done()
			},
			"/getSnapshot": func(w http.ResponseWriter, r *http.Request) {
				st := SnapshotStatusPending
				if reads.Add(1) >= 2 {
					st = SnapshotStatusCompleted
				}
				writeResult(w, &SessionSnapshot[json.RawMessage]{SnapshotID: "s", Status: st})
			},
		})
		h := NewRemoteAgent("a", url, WithHTTPClient(&http.Client{Timeout: 50 * time.Millisecond}))
		snap, err := h.WaitForSnapshot(ctx, "s")
		if err != nil || snap.Status != SnapshotStatusCompleted {
			t.Errorf("WaitForSnapshot = %+v, %v; want completed", snap, err)
		}
	})

	t.Run("reads the snapshot where WithRouteURLs puts it", func(t *testing.T) {
		url := remoteTestServer(t, map[string]http.HandlerFunc{
			"Snapshot": func(w http.ResponseWriter, r *http.Request) {
				writeResult(w, &SessionSnapshot[json.RawMessage]{SnapshotID: "s", Status: SnapshotStatusCompleted})
			},
		})
		h := NewRemoteAgent("a", url, WithRouteURLs(AgentRouteURLs{GetSnapshot: url + "Snapshot"}))
		if snap, err := h.WaitForSnapshot(ctx, "s"); err != nil || snap.Status != SnapshotStatusCompleted {
			t.Errorf("WaitForSnapshot = %+v, %v; want completed", snap, err)
		}
	})

	t.Run("polls when the server publishes no wait route", func(t *testing.T) {
		var (
			mu    sync.Mutex
			reads []bool // MetadataOnly of each read
		)
		url := remoteTestServer(t, map[string]http.HandlerFunc{
			"/getSnapshot": func(w http.ResponseWriter, r *http.Request) {
				var req GetSnapshotRequest
				decodeData(t, r, &req)
				mu.Lock()
				reads = append(reads, req.MetadataOnly)
				n := len(reads)
				mu.Unlock()
				st := SnapshotStatusPending
				if n >= 2 {
					st = SnapshotStatusCompleted
				}
				writeResult(w, &SessionSnapshot[json.RawMessage]{SnapshotID: "s", Status: st})
			},
		})
		snap, err := NewRemoteAgent("a", url).WaitForSnapshot(ctx, "s")
		if err != nil || snap.Status != SnapshotStatusCompleted {
			t.Fatalf("WaitForSnapshot = %+v, %v; want completed", snap, err)
		}
		mu.Lock()
		defer mu.Unlock()
		// Metadata-only reads until it settles, then one full read for the
		// state.
		if want := []bool{true, true, false}; fmt.Sprint(reads) != fmt.Sprint(want) {
			t.Errorf("reads (metadataOnly) = %v, want %v", reads, want)
		}

		// A wait for metadata alone ends on the settled metadata read, with
		// no full read after it.
		reads = nil
		mu.Unlock()
		st := NewRemoteAgent("a", url).transport.(SnapshotTransport)
		_, err = st.WaitForSnapshot(ctx, &GetSnapshotRequest{SnapshotID: "s", MetadataOnly: true})
		mu.Lock()
		if want := []bool{true, true}; err != nil || fmt.Sprint(reads) != fmt.Sprint(want) {
			t.Errorf("metadata-only wait: reads (metadataOnly) = %v, %v; want %v", reads, err, want)
		}
	})

	t.Run("a poll rides out a transient read failure and not a final one", func(t *testing.T) {
		for _, tc := range []struct {
			name      string
			code      int
			wantReads int32
			wantErr   status.Name
		}{
			// The failed read, the settled metadata read, the full read.
			{"503", http.StatusServiceUnavailable, 3, status.OK},
			{"403", http.StatusForbidden, 1, status.PermissionDenied},
		} {
			t.Run(tc.name, func(t *testing.T) {
				var reads atomic.Int32
				url := remoteTestServer(t, map[string]http.HandlerFunc{
					"/getSnapshot": func(w http.ResponseWriter, r *http.Request) {
						if reads.Add(1) == 1 {
							http.Error(w, "first read fails", tc.code)
							return
						}
						writeResult(w, &SessionSnapshot[json.RawMessage]{SnapshotID: "s", Status: SnapshotStatusCompleted})
					},
				})
				_, err := NewRemoteAgent("a", url).WaitForSnapshot(ctx, "s")
				if status.Of(err) != tc.wantErr {
					t.Errorf("WaitForSnapshot error = %v, want %s", err, tc.wantErr)
				}
				if got := reads.Load(); got != tc.wantReads {
					t.Errorf("reads = %d, want %d", got, tc.wantReads)
				}
			})
		}
	})
}

func TestDefineRemoteAgent(t *testing.T) {
	key := func(atype action.Type) string { return action.KeyFromName(atype, "a") }

	for _, tc := range []struct {
		name      string
		meta      *AgentMetadata
		companion []action.Type
	}{
		{"unknown", nil, []action.Type{action.TypeAgentSnapshot, action.TypeAgentWait, action.TypeAgentAbort}},
		{"client-managed", &AgentMetadata{StateManagement: AgentStateManagementClient}, nil},
		{"server-managed", &AgentMetadata{StateManagement: AgentStateManagementServer}, []action.Type{action.TypeAgentSnapshot, action.TypeAgentWait}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var opts []RemoteAgentOption
			if tc.meta != nil {
				opts = append(opts, WithAgentMetadata(tc.meta))
			}
			r := newTestRegistry(t)
			DefineRemoteAgent(r, "a", "https://h/agents/a", opts...)
			run := r.LookupAction(key(action.TypeAgent))
			if run == nil || run.Desc().Metadata[wire.RemoteAgentMetadataKey] != true {
				t.Fatalf("agent action = %v, want one marked remote", run)
			}
			var got []action.Type
			for _, atype := range []action.Type{action.TypeAgentSnapshot, action.TypeAgentWait, action.TypeAgentAbort} {
				if r.LookupAction(key(atype)) != nil {
					got = append(got, atype)
				}
			}
			if fmt.Sprint(got) != fmt.Sprint(tc.companion) {
				t.Errorf("companions = %v, want %v", got, tc.companion)
			}
		})
	}

	t.Run("WithMetadata attaches metadata while keeping framework keys", func(t *testing.T) {
		r := newTestRegistry(t)
		meta := map[string]any{
			"owner":                     "billing",
			wire.RemoteAgentMetadataKey: false,
			"agent":                     "spoofed",
			"description":               "from-meta",
		}
		DefineRemoteAgent(r, "a", "https://h/agents/a",
			WithAgentMetadata(&AgentMetadata{StateManagement: AgentStateManagementServer}),
			WithDescription("Billing agent."),
			WithMetadata(meta),
		)
		meta["owner"] = "mutated"

		run := r.LookupAction(key(action.TypeAgent))
		if run == nil {
			t.Fatal("agent action = nil, want registered action")
		}
		desc := run.Desc()
		if desc.Description != "Billing agent." {
			t.Errorf("Description = %q, want %q", desc.Description, "Billing agent.")
		}
		if desc.Metadata["owner"] != "billing" {
			t.Errorf("Metadata[owner] = %v, want %q", desc.Metadata["owner"], "billing")
		}
		if desc.Metadata[wire.RemoteAgentMetadataKey] != true {
			t.Errorf("Metadata[remote] = %v, want true", desc.Metadata[wire.RemoteAgentMetadataKey])
		}
		if _, ok := desc.Metadata["agent"].(AgentMetadata); !ok {
			t.Errorf("Metadata[agent] = %T, want AgentMetadata", desc.Metadata["agent"])
		}
	})

	t.Run("WithMetadata cannot forge agent metadata or description when omitted", func(t *testing.T) {
		r := newTestRegistry(t)
		h := DefineRemoteAgent(r, "a", "https://h/agents/a",
			WithMetadata(map[string]any{
				"owner":       "billing",
				"agent":       map[string]any{"stateManagement": "client", "abortable": false},
				"description": "forged",
			}),
		)
		if h.Metadata() != nil || h.Description() != "" {
			t.Fatalf("handle = {Metadata:%+v Description:%q}, want nil and empty", h.Metadata(), h.Description())
		}
		lookedUp := LookupAgent(r, "a")
		if lookedUp == nil {
			t.Fatal("LookupAgent(a) = nil, want handle")
		}
		if lookedUp.Metadata() != nil {
			t.Errorf("LookupAgent(a).Metadata() = %+v, want nil", lookedUp.Metadata())
		}
		if lookedUp.Description() != "" {
			t.Errorf("LookupAgent(a).Description() = %q, want empty", lookedUp.Description())
		}
		if got := r.LookupAction(key(action.TypeAgent)).Desc().Metadata["owner"]; got != "billing" {
			t.Errorf("Metadata[owner] = %v, want %q", got, "billing")
		}
	})
}

func TestAgentHandle_ForwardTurnsUsage(t *testing.T) {
	// The second input's turn fails: the output counts both turns, as an
	// in-process agent's failed output does.
	tr := &scriptedRunTransport{outs: []*AgentOutput[json.RawMessage]{
		{FinishReason: AgentFinishReasonStop, Usage: &genkit.GenerationUsage{InputTokens: 10}},
		{FinishReason: AgentFinishReasonFailed, Usage: &genkit.GenerationUsage{InputTokens: 5}},
	}}
	h := NewAgentHandle("a", nil, tr)
	inCh := make(chan *AgentInput, 2)
	inCh <- &AgentInput{}
	inCh <- &AgentInput{}
	close(inCh)
	out, err := h.forwardTurns(context.Background(), nil, inCh, make(chan *AgentStreamChunk, 1))
	if err != nil {
		t.Fatal(err)
	}
	if out.FinishReason != AgentFinishReasonFailed || out.Usage == nil || out.Usage.InputTokens != 15 {
		t.Errorf("output = %s with usage %+v, want failed with 15 input tokens", out.FinishReason, out.Usage)
	}
}

func TestAgentHandle_ForwardTurnsCarriesTheSession(t *testing.T) {
	// The second turn resumes the first turn's snapshot and names its session,
	// so the server checks that the snapshot belongs to that session.
	tr := &scriptedRunTransport{outs: []*AgentOutput[json.RawMessage]{
		{FinishReason: AgentFinishReasonStop, SnapshotID: "snap-1", SessionID: "sess"},
		{FinishReason: AgentFinishReasonStop, SnapshotID: "snap-2", SessionID: "sess"},
	}}
	h := NewAgentHandle("a", nil, tr)
	inCh := make(chan *AgentInput, 2)
	inCh <- &AgentInput{}
	inCh <- &AgentInput{}
	close(inCh)
	if _, err := h.forwardTurns(context.Background(), nil, inCh, make(chan *AgentStreamChunk, 1)); err != nil {
		t.Fatal(err)
	}
	if got := tr.inits[1]; got == nil || got.SnapshotID != "snap-1" || got.SessionID != "sess" {
		t.Errorf("second turn init = %+v, want snapshot snap-1 in session sess", got)
	}
}

// scriptedRunTransport answers each Run with the next of outs and records the
// init each Run received.
type scriptedRunTransport struct {
	outs  []*AgentOutput[json.RawMessage]
	inits []*AgentInit[json.RawMessage]
}

func (t *scriptedRunTransport) Run(_ context.Context, _ *AgentInput, init *AgentInit[json.RawMessage], _ func(context.Context, json.RawMessage) error) (*AgentOutput[json.RawMessage], error) {
	t.inits = append(t.inits, init)
	out := t.outs[0]
	t.outs = t.outs[1:]
	return out, nil
}

// noopAgentFn is an agent that returns without running a turn.
func noopAgentFn(ctx context.Context, resp Responder, sess *SessionRunner[testState]) (*AgentResult, error) {
	return nil, nil
}
