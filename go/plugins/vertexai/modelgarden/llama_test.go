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
	"context"
	"net/http"
	"strings"
	"testing"

	"github.com/firebase/genkit/go/plugins/internal"
	"github.com/openai/openai-go"
)

// TestOpenAIClientOptionsAttributionHeader covers both compat_oai-backed
// plugins that share openAIClientOptions: Llama sends straight to the OpenAPI
// endpoint, Mistral goes through mistralVertexTransport, which rewrites the
// URL and must keep the header.
func TestOpenAIClientOptionsAttributionHeader(t *testing.T) {
	want := internal.GoogleAPIClientHeader()

	t.Run("Llama", func(t *testing.T) {
		inner := &captureRoundTripper{}
		httpClient := &http.Client{Transport: inner}
		baseURL := "https://us-central1-aiplatform.googleapis.com/v1/projects/test-proj/locations/us-central1/endpoints/openapi"
		client := openai.NewClient(openAIClientOptions(baseURL, httpClient)...)
		_, _ = client.Chat.Completions.New(context.Background(), openai.ChatCompletionNewParams{
			Model:    "meta/llama-3.3-70b-instruct-maas",
			Messages: []openai.ChatCompletionMessageParamUnion{openai.UserMessage("hi")},
		})
		if inner.last == nil {
			t.Fatal("no outbound HTTP request captured")
		}
		if got := inner.last.Header.Get(internal.XGoogAPIClientHeader); got != want {
			t.Errorf("%s = %q, want %q", internal.XGoogAPIClientHeader, got, want)
		}
	})

	t.Run("Mistral", func(t *testing.T) {
		inner := &captureRoundTripper{}
		httpClient := &http.Client{
			Transport: &mistralVertexTransport{
				inner:    inner,
				project:  "test-proj",
				location: "us-central1",
			},
		}
		baseURL := "https://us-central1-aiplatform.googleapis.com/v1"
		client := openai.NewClient(openAIClientOptions(baseURL, httpClient)...)
		_, _ = client.Chat.Completions.New(context.Background(), openai.ChatCompletionNewParams{
			Model:    "mistral-small-2503",
			Messages: []openai.ChatCompletionMessageParamUnion{openai.UserMessage("hi")},
		})
		if inner.last == nil {
			t.Fatal("no outbound HTTP request captured")
		}
		if got := inner.last.Header.Get(internal.XGoogAPIClientHeader); got != want {
			t.Errorf("%s = %q, want %q", internal.XGoogAPIClientHeader, got, want)
		}
		wantSuffix := "/publishers/mistralai/models/mistral-small-2503:rawPredict"
		if !strings.HasSuffix(inner.last.URL.Path, wantSuffix) {
			t.Errorf("URL path = %q, want suffix %q", inner.last.URL.Path, wantSuffix)
		}
	})
}
