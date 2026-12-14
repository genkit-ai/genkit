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
	"testing"

	"github.com/anthropics/anthropic-sdk-go"
	anthropicoption "github.com/anthropics/anthropic-sdk-go/option"
	"github.com/firebase/genkit/go/plugins/internal"
)

func TestAnthropicClientOptionsAttributionHeader(t *testing.T) {
	inner := &captureRoundTripper{}
	authStub := anthropicoption.WithHTTPClient(&http.Client{Transport: inner})
	opts := append(
		anthropicClientOptions(authStub),
		anthropicoption.WithBaseURL("https://aiplatform.googleapis.com/"),
		anthropicoption.WithMaxRetries(0),
	)
	client := anthropic.NewClient(opts...)
	_, _ = client.Messages.New(context.Background(), anthropic.MessageNewParams{
		Model:     anthropic.Model("claude-haiku-4-5"),
		MaxTokens: 16,
		Messages:  []anthropic.MessageParam{anthropic.NewUserMessage(anthropic.NewTextBlock("hi"))},
	})
	if inner.last == nil {
		t.Fatal("no outbound HTTP request captured")
	}
	if got, want := inner.last.Header.Get(internal.XGoogAPIClientHeader), internal.GoogleAPIClientHeader(); got != want {
		t.Errorf("%s = %q, want %q", internal.XGoogAPIClientHeader, got, want)
	}
}
