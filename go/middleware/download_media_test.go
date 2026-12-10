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

package middleware

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/status"
)

func TestDownloadMedia(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/missing" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "image/png")
		w.Write([]byte("png bytes"))
	}))
	defer srv.Close()

	request := func(url, contentType string) *genkit.ModelRequest {
		return &genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserMessage(genkit.NewMediaPart(contentType, url))}}
	}
	partURL := func(req *genkit.ModelRequest) string { return req.Messages[0].Content[0].Media.DataURL() }

	t.Run("inlines the body with the server's content type", func(t *testing.T) {
		req := request(srv.URL+"/img", "")
		if err := downloadMedia(context.Background(), req, 0, nil); err != nil {
			t.Fatal(err)
		}
		if got, want := partURL(req), "data:image/png;base64,cG5nIGJ5dGVz"; got != want {
			t.Errorf("URL = %q, want %q", got, want)
		}
	})

	t.Run("caps the body at maxBytes", func(t *testing.T) {
		req := request(srv.URL+"/img", "image/png")
		if err := downloadMedia(context.Background(), req, 3, nil); err != nil {
			t.Fatal(err)
		}
		if got, want := partURL(req), "data:image/png;base64,cG5n"; got != want {
			t.Errorf("URL = %q, want %q", got, want)
		}
	})

	t.Run("leaves parts the filter rejects", func(t *testing.T) {
		req := request(srv.URL+"/img", "image/png")
		if err := downloadMedia(context.Background(), req, 0, func(*genkit.Part) bool { return false }); err != nil {
			t.Fatal(err)
		}
		if got, want := partURL(req), srv.URL+"/img"; got != want {
			t.Errorf("URL = %q, want %q", got, want)
		}
	})

	t.Run("reports a failed download", func(t *testing.T) {
		err := downloadMedia(context.Background(), request(srv.URL+"/missing", "image/png"), 0, nil)
		if !errors.Is(err, status.ErrUnknown) {
			t.Errorf("err = %v, want UNKNOWN", err)
		}
	})
}
