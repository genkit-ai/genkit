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

package responses

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	oa "github.com/openai/openai-go"

	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/status"
	"github.com/openai/openai-go/option"
	"github.com/openai/openai-go/responses"
)

func TestGenerateClassifiesErrors(t *testing.T) {
	tests := []struct {
		name   string
		stream bool
		code   int
		body   string
		want   *status.Sentinel
	}{
		{"http 401", false, http.StatusUnauthorized, `{"error":{"message":"bad key"}}`, status.ErrUnauthenticated},
		{"http 429 streaming", true, http.StatusTooManyRequests, `{"error":{"message":"slow down"}}`, status.ErrResourceExhausted},
		{"stream failed event", true, http.StatusOK,
			"event: response.failed\ndata: {\"type\":\"response.failed\",\"response\":{\"status\":\"failed\",\"error\":{\"code\":\"rate_limit_exceeded\",\"message\":\"later\"}}}\n\n",
			status.ErrResourceExhausted},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				io.Copy(io.Discard, r.Body)
				if tt.code == http.StatusOK {
					w.Header().Set("Content-Type", "text/event-stream")
				} else {
					w.Header().Set("Content-Type", "application/json")
				}
				w.WriteHeader(tt.code)
				io.WriteString(w, tt.body)
			}))
			defer srv.Close()
			client := oa.NewClient(option.WithBaseURL(srv.URL), option.WithAPIKey("k"), option.WithMaxRetries(0))
			var cb func(context.Context, *genkit.ModelResponseChunk) error
			if tt.stream {
				cb = func(context.Context, *genkit.ModelResponseChunk) error { return nil }
			}
			_, err := Generate(context.Background(), client, "gpt-test", &genkit.ModelRequest{
				Messages: []*genkit.Message{genkit.NewUserTextMessage("hi")},
			}, cb)
			if !errors.Is(err, tt.want) {
				t.Fatalf("err = %v, want %v", err, tt.want)
			}
		})
	}
}

func TestFailedResponseIsAnErrorWithoutStreaming(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"id":"resp_1","status":"failed","error":{"code":"server_error","message":"boom"},"output":[]}`)
	}))
	defer srv.Close()
	client := oa.NewClient(option.WithBaseURL(srv.URL), option.WithAPIKey("k"), option.WithMaxRetries(0))
	_, err := Generate(context.Background(), client, "m", &genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserTextMessage("hi")}}, nil)
	if !errors.Is(err, status.ErrUnavailable) || !strings.Contains(err.Error(), "boom") {
		t.Fatalf("err = %v, want UNAVAILABLE with the message", err)
	}
}

func TestFailedResponseWithoutDetailsHasAMessage(t *testing.T) {
	err := failedResponseError(&responses.Response{ID: "resp_9"})
	if !strings.Contains(err.Error(), "resp_9 failed without error details") {
		t.Fatalf("err = %v", err)
	}
	if err := responseError("", ""); !strings.Contains(err.Error(), "without error details") {
		t.Fatalf("err = %v", err)
	}
}
