// Copyright 2025 Google LLC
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

package googlegenai

import (
	"context"
	"encoding/base64"

	"google.golang.org/genai"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/status"
)

// translateImagenCandidates translates the image generation response to [*genkit.ModelResponse]
func translateImagenCandidates(images []*genai.GeneratedImage) *genkit.ModelResponse {
	m := &genkit.ModelResponse{}
	m.FinishReason = genkit.FinishReasonStop

	msg := &genkit.Message{}
	msg.Role = genkit.RoleModel

	for _, img := range images {
		msg.Content = append(msg.Content, genkit.NewMediaPart(img.Image.MIMEType, "data:"+img.Image.MIMEType+";base64,"+base64.StdEncoding.EncodeToString(img.Image.ImageBytes)))
	}

	m.Message = msg
	return m
}

// translateImagenResponse translates [*genai.GenerateImagesResponse] to an [*genkit.ModelResponse]
func translateImagenResponse(resp *genai.GenerateImagesResponse) *genkit.ModelResponse {
	return translateImagenCandidates(resp.GeneratedImages)
}

// generateImage requests a generate call to the specified imagen model with the
// provided configuration
func generateImage(
	ctx context.Context,
	client *genai.Client,
	model string,
	input *genkit.ModelRequest,
	gic *genai.GenerateImagesConfig,
	cb func(context.Context, *genkit.ModelResponseChunk) error,
) (*genkit.ModelResponse, error) {
	var userPrompt string
	for _, m := range input.Messages {
		if m.Role == genkit.RoleUser {
			userPrompt += m.Text()
		}
	}
	if userPrompt == "" {
		return nil, status.Errorf(status.ErrInvalidArgument, "empty prompt detected")
	}

	if cb != nil {
		return nil, status.Errorf(status.ErrUnimplemented, "streaming mode not supported for image generation")
	}

	resp, err := client.Models.GenerateImages(ctx, model, userPrompt, gic)
	if err != nil {
		return nil, wrapAPIError(err)
	}

	r := translateImagenResponse(resp)
	r.Request = input
	return r, nil
}
