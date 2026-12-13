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

package modelgarden

import (
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"testing"
)

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestMistralTransport_ConcurrentRoundTrip(t *testing.T) {
	t.Parallel()

	rt := &mistralVertexTransport{
		inner: roundTripFunc(func(req *http.Request) (*http.Response, error) {
			raw, err := io.ReadAll(req.Body)
			if err != nil {
				return nil, err
			}
			_ = req.Body.Close()
			return &http.Response{
				StatusCode: http.StatusOK,
				Body:       io.NopCloser(strings.NewReader(req.URL.String() + "|" + string(raw))),
				Header:     make(http.Header),
				Request:    req,
			}, nil
		}),
		project:  "test-proj",
		location: "us-central1",
	}

	const workers = 16
	start := make(chan struct{})
	errCh := make(chan error, workers)
	var wg sync.WaitGroup
	wg.Add(workers)
	for i := range workers {
		go func(id int) {
			defer wg.Done()
			<-start
			stream := id%2 == 1
			model := fmt.Sprintf("mistral-model-%d", id)
			body := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"hi-%d"}],"stream":%t}`, model, id, stream)
			req := newChatRequest(t, body)

			resp, err := rt.RoundTrip(req)
			if err != nil {
				errCh <- fmt.Errorf("worker %d: RoundTrip: %w", id, err)
				return
			}
			gotBytes, err := io.ReadAll(resp.Body)
			_ = resp.Body.Close()
			if err != nil {
				errCh <- fmt.Errorf("worker %d: ReadAll: %w", id, err)
				return
			}
			suffix := "rawPredict"
			if stream {
				suffix = "streamRawPredict"
			}
			wantPrefix := fmt.Sprintf("https://us-central1-aiplatform.googleapis.com/v1/projects/test-proj/locations/us-central1/publishers/mistralai/models/%s:%s|", model, suffix)
			if got, want := string(gotBytes), wantPrefix+body; got != want {
				errCh <- fmt.Errorf("worker %d: got %q, want %q", id, got, want)
			}
		}(i)
	}
	close(start)
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Error(err)
	}
}
