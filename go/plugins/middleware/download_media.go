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

	"github.com/firebase/genkit/go/v2/ai"
	"github.com/firebase/genkit/go/v2/plugins/internal/media"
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
			if err := media.Download(ctx, params.Request, d.MaxBytes, d.Filter); err != nil {
				return nil, err
			}
			return next(ctx, params)
		},
	}, nil
}
