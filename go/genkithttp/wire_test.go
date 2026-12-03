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
	"bytes"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestWantsStream(t *testing.T) {
	cases := []struct {
		name    string
		query   string
		accept  []string
		want    bool
		wantErr bool
	}{
		{name: "no hint", want: false},
		{name: "json accept", accept: []string{"application/json"}, want: false},
		{name: "stream query", query: "?stream=true", want: true},
		{name: "sse accept", accept: []string{"text/event-stream"}, want: true},
		{name: "sse accept with params", accept: []string{"application/json, Text/Event-Stream; charset=utf-8"}, want: true},
		{name: "sse accept in second header", accept: []string{"application/json", "text/event-stream"}, want: true},
		// An explicit query beats the Accept header in both directions.
		{name: "stream=false overrides sse accept", query: "?stream=false", accept: []string{"text/event-stream"}, want: false},
		// q=0 means "not acceptable" (RFC 9110).
		{name: "sse accept with q=0", accept: []string{"text/event-stream;q=0, application/json"}, want: false},
		{name: "sse accept with q=0.5", accept: []string{"text/event-stream; q=0.5"}, want: true},
		{name: "invalid stream query", query: "?stream=maybe", wantErr: true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := httptest.NewRequest(http.MethodPost, "/flow"+tc.query, nil)
			for _, a := range tc.accept {
				req.Header.Add("Accept", a)
			}
			got, err := wantsStream(req)
			if (err != nil) != tc.wantErr {
				t.Fatalf("wantsStream() error = %v, wantErr %v", err, tc.wantErr)
			}
			if got != tc.want {
				t.Errorf("wantsStream() = %v, want %v", got, tc.want)
			}
		})
	}
}

// A chunked or HTTP/2 request has ContentLength -1 and must still be read.
func TestDecodeRequest_UnknownContentLength(t *testing.T) {
	req := httptest.NewRequest(http.MethodPost, "/", io.NopCloser(bytes.NewBufferString(`{"data":[1,2]}`)))
	req.ContentLength = -1
	got, err := decodeRequest(httptest.NewRecorder(), req, 1024)
	if err != nil {
		t.Fatalf("decodeRequest() error = %v", err)
	}
	if string(got.Data) != `[1,2]` {
		t.Errorf("decodeRequest() Data = %s, want [1,2]", got.Data)
	}
}
