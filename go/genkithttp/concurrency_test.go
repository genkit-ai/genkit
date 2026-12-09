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
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/genkithttp"
	"github.com/genkit-ai/genkit-go/v2/internal/genkittest"
)

// TestHandlerConcurrentUnaryStreamingAndCancel hits one shared HTTP handler
// concurrently with unary JSON requests, SSE streaming requests, and early
// client cancellations over a real httptest.Server.
func TestHandlerConcurrentUnaryStreamingAndCancel(t *testing.T) {
	t.Parallel()
	g := genkittest.MustInit(t)

	flow := genkit.DefineStreamingFlow(g, "concurrentHTTP",
		func(ctx context.Context, in string, cb genkit.StreamCallback[string]) (string, error) {
			if cb != nil {
				for _, part := range []string{"p1:" + in, "p2:" + in} {
					if err := cb(ctx, part); err != nil {
						return "", err
					}
				}
			}
			return "done:" + in, nil
		},
	)

	srv := httptest.NewServer(genkithttp.NewHandler(flow))
	t.Cleanup(srv.Close)

	const workers = 24
	genkittest.Parallel(t, workers, func(id int) error {
		tag := fmt.Sprintf("req-%d", id)
		body := fmt.Sprintf(`{"data":%q}`, tag)

		switch id % 3 {
		case 0: // Unary JSON request
			req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, srv.URL, strings.NewReader(body))
			if err != nil {
				return err
			}
			req.Header.Set("Content-Type", "application/json")
			resp, err := srv.Client().Do(req)
			if err != nil {
				return err
			}
			defer resp.Body.Close()
			if resp.StatusCode != http.StatusOK {
				raw, _ := io.ReadAll(resp.Body)
				return fmt.Errorf("status = %d, body = %s", resp.StatusCode, raw)
			}
			var out struct {
				Result string `json:"result"`
			}
			if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
				return err
			}
			if want := "done:" + tag; out.Result != want {
				return fmt.Errorf("unary result = %q, want %q", out.Result, want)
			}

		case 1: // SSE streaming request
			req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, srv.URL+"?stream=true", strings.NewReader(body))
			if err != nil {
				return err
			}
			req.Header.Set("Content-Type", "application/json")
			req.Header.Set("Accept", "text/event-stream")
			resp, err := srv.Client().Do(req)
			if err != nil {
				return err
			}
			defer resp.Body.Close()
			if resp.StatusCode != http.StatusOK {
				return fmt.Errorf("sse status = %d", resp.StatusCode)
			}
			var chunks []string
			var result string
			scanner := bufio.NewScanner(resp.Body)
			for scanner.Scan() {
				line := scanner.Text()
				if !strings.HasPrefix(line, "data: ") {
					continue
				}
				var frame struct {
					Message string `json:"message"`
					Result  string `json:"result"`
				}
				if err := json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &frame); err != nil {
					return err
				}
				if frame.Message != "" {
					chunks = append(chunks, frame.Message)
				}
				if frame.Result != "" {
					result = frame.Result
				}
			}
			if err := scanner.Err(); err != nil {
				return err
			}
			if len(chunks) != 2 || chunks[0] != "p1:"+tag || chunks[1] != "p2:"+tag {
				return fmt.Errorf("sse chunks = %v, want [p1:%s p2:%s]", chunks, tag, tag)
			}
			if result != "done:"+tag {
				return fmt.Errorf("sse result = %q, want %q", result, "done:"+tag)
			}

		case 2: // Client cancels mid-stream
			ctx, cancel := context.WithCancel(t.Context())
			req, err := http.NewRequestWithContext(ctx, http.MethodPost, srv.URL+"?stream=true", strings.NewReader(body))
			if err != nil {
				cancel()
				return err
			}
			req.Header.Set("Content-Type", "application/json")
			resp, err := srv.Client().Do(req)
			if err == nil {
				_, _ = io.ReadAll(io.LimitReader(resp.Body, 16))
				cancel()
				_ = resp.Body.Close()
			} else {
				cancel()
			}
		}
		return nil
	})
}
