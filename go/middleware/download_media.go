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
	"encoding/base64"
	"fmt"
	"io"
	"net/http"
	"strings"

	"github.com/genkit-ai/genkit-go/v2/ai"
	"github.com/genkit-ai/genkit-go/v2/core/status"
)

// DownloadRequestMedia is a middleware that downloads the media a request
// refers to by HTTP(S) URL and inlines it as a base64 data URL, for models
// whose APIs cannot fetch a URL themselves. It runs before each model call.
//
// Usage:
//
//	resp, err := genkit.Generate(ctx, g,
//	    ai.WithMessages(ai.NewUserMessage(ai.NewMediaPart("image/png", "https://example.com/cat.png"))),
//	    ai.WithUse(&middleware.DownloadRequestMedia{MaxBytes: 20 << 20}),
//	)
type DownloadRequestMedia struct {
	// MaxBytes caps the bytes read per URL. Zero reads all of it.
	MaxBytes int64 `json:"maxBytes,omitempty" jsonschema_description:"Maximum bytes to read per media URL. Zero reads all of it."`
	// Filter, when set, decides whether a media part is downloaded. Parts it
	// returns false for are left as they are. It cannot be set from JSON.
	Filter func(part *ai.Part) bool `json:"-"`
}

// Name implements [ai.Middleware].
func (d DownloadRequestMedia) Name() string { return provider + "/downloadRequestMedia" }

// New implements [ai.Middleware], hooking each model call.
func (d DownloadRequestMedia) New(ctx context.Context) (*ai.Hooks, error) {
	return &ai.Hooks{
		WrapModel: func(ctx context.Context, params *ai.ModelParams, next ai.ModelNext) (*ai.ModelResponse, error) {
			if err := downloadMedia(ctx, params.Request, d.MaxBytes, d.Filter); err != nil {
				return nil, err
			}
			return next(ctx, params)
		},
	}, nil
}

// downloadMedia replaces each media part in req whose URL is HTTP(S) with an
// inline base64 data URL, changing req in place. maxBytes caps the bytes read
// per URL; zero reads all of it. A non-nil filter skips each part it returns
// false for.
func downloadMedia(ctx context.Context, req *ai.ModelRequest, maxBytes int64, filter func(*ai.Part) bool) error {
	for _, msg := range req.Messages {
		if msg == nil {
			continue
		}
		for i, part := range msg.Content {
			if part == nil || !part.IsMedia() || !strings.HasPrefix(part.Text, "http") || (filter != nil && !filter(part)) {
				continue
			}
			inlined, err := fetch(ctx, part, maxBytes)
			if err != nil {
				return err
			}
			msg.Content[i] = inlined
		}
	}
	return nil
}

func fetch(ctx context.Context, part *ai.Part, maxBytes int64) (*ai.Part, error) {
	url := part.Text
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, status.Errorf(status.ErrInvalidArgument, "invalid media URL %q: %w", url, err)
	}
	resp, err := http.DefaultClient.Do(httpReq)
	if err != nil {
		return nil, status.Errorf(status.ErrInvalidArgument, "HTTP error downloading media %q: %w", url, err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 1024))
		return nil, status.Errorf(status.ErrUnknown, "HTTP error downloading media %q: %s: %s", url, resp.Status, body)
	}

	contentType := part.ContentType
	if contentType == "" {
		contentType = resp.Header.Get("Content-Type")
	}

	var body io.Reader = resp.Body
	if maxBytes > 0 {
		body = io.LimitReader(resp.Body, maxBytes)
	}
	data, err := io.ReadAll(body)
	if err != nil {
		return nil, status.Errorf(status.ErrUnknown, "error reading media %q: %w", url, err)
	}

	return ai.NewMediaPart(contentType, fmt.Sprintf("data:%s;base64,%s", contentType, base64.StdEncoding.EncodeToString(data))), nil
}
