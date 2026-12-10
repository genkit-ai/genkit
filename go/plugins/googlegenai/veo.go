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
	"fmt"
	"strings"
	"time"

	"google.golang.org/genai"

	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/action"
	"genkit.dev/genkit/v2/status"
)

// newVeoModel creates a new Veo background model for video generation using
// Google's Veo API through the genai client. The framework validates and
// deserializes the request's config into [genai.GenerateVideosConfig] before
// the start function runs.
func newVeoModel(
	client *genai.Client,
	name string,
	info genkit.ModelOptions,
) *genkit.BackgroundModel {
	provider := googleAIProvider
	if client.ClientConfig().Backend == genai.BackendVertexAI {
		provider = vertexAIProvider
	}

	startFunc := func(ctx context.Context, req *genkit.ModelRequest, videoConfig genai.GenerateVideosConfig) (*genkit.ModelOperation, error) {
		if provider == googleAIProvider {
			return nil, errVeoRetired(name)
		}
		// Extract text prompt from the request
		prompt := extractTextFromRequest(req)
		if prompt == "" {
			return nil, status.Errorf(status.ErrInvalidArgument, "no text prompt found in request")
		}

		video := extractVeoVideoFromRequest(req)
		image := extractVeoImageFromRequest(req)

		// prevent SDK to pick a default number of video generation (usually 2)
		// if users do not provide this setting
		if videoConfig.NumberOfVideos == 0 {
			videoConfig.NumberOfVideos = 1
		}

		sourceConfig := &genai.GenerateVideosSource{
			Prompt: prompt,
			Image:  image,
			Video:  video,
		}

		operation, err := client.Models.GenerateVideosFromSource(
			ctx,
			name,
			sourceConfig,
			&videoConfig,
		)
		if err != nil {
			return nil, fmt.Errorf("veo video generation failed: %w", wrapAPIError(err))
		}

		op := fromVeoOperation(operation)

		if op.Metadata == nil {
			op.Metadata = make(map[string]any)
		}
		op.Metadata["inputRequest"] = req
		op.Metadata["startTime"] = time.Now()

		return op, nil
	}

	checkFunc := func(ctx context.Context, op *genkit.ModelOperation) (*genkit.ModelOperation, error) {
		if provider == googleAIProvider {
			return nil, errVeoRetired(name)
		}
		veoOp, err := checkVeoOperation(ctx, client, op)
		if err != nil {
			return nil, fmt.Errorf("veo operation status check failed: %w", wrapAPIError(err))
		}

		updatedOp := fromVeoOperation(veoOp)

		// Restore metadata from the original operation
		if op.Metadata != nil {
			if updatedOp.Metadata == nil {
				updatedOp.Metadata = make(map[string]any)
			}
			for k, v := range op.Metadata {
				updatedOp.Metadata[k] = v
			}
		}

		// Add telemetry metrics when operation completes
		if updatedOp.Done && updatedOp.Output != nil {
			if req, ok := updatedOp.Metadata["inputRequest"].(*genkit.ModelRequest); ok {
				genkit.CalculateInputOutputUsage(req, updatedOp.Output)
			} else {
				genkit.CalculateInputOutputUsage(nil, updatedOp.Output)
			}

			// Calculate latency if startTime is available
			if startTime, ok := updatedOp.Metadata["startTime"].(time.Time); ok {
				latencyMs := float64(time.Since(startTime).Nanoseconds()) / 1e6
				if updatedOp.Output.LatencyMs == 0 {
					updatedOp.Output.LatencyMs = latencyMs
				}
			}
		}

		return updatedOp, nil
	}

	return genkit.NewBackgroundModel(action.NewName(provider, name), &genkit.BackgroundModelOptions{
		ConfigSchema: info.ConfigSchema,
		Label:        info.Label,
		Stage:        info.Stage,
		Supports:     info.Supports,
		Versions:     info.Versions,
		Metadata:     info.Metadata,
	}, startFunc, checkFunc)
}

// errVeoRetired refuses a Veo model on the Gemini API before any request.
// Google retired every Veo model there by 2026-10-22
// (https://aistudio.google.com/docs/deprecations), and later genai SDKs refuse
// video generation on that backend with an unclassified error.
func errVeoRetired(name string) error {
	return status.Errorf(status.ErrUnimplemented,
		"%s/%s: the Gemini API no longer serves Veo; generate video with a Veo model on Vertex AI, such as %s/%s",
		googleAIProvider, name, vertexAIProvider, veo31Generate001)
}

// extractTextFromRequest extracts the text prompt from a model request.
func extractTextFromRequest(request *genkit.ModelRequest) string {
	if len(request.Messages) == 0 {
		return ""
	}
	for _, message := range request.Messages {
		for _, part := range message.Content {
			if part.Text != "" {
				return part.Text
			}
		}
	}
	return ""
}

// extractVeoImageFromRequest extracts image content from a model request for Veo.
func extractVeoImageFromRequest(request *genkit.ModelRequest) *genai.Image {
	if len(request.Messages) == 0 {
		return nil
	}

	for _, message := range request.Messages {
		for _, part := range message.Content {
			if part.IsMedia() && !part.IsVideo() {
				_, data, err := part.InlineData()
				if err != nil {
					return nil
				}
				return &genai.Image{
					ImageBytes: data,
					MIMEType:   part.ContentType,
				}
			}
		}
	}

	return nil
}

// extractVeoVideoFromRequest extracts video content from a model request for Veo.
func extractVeoVideoFromRequest(request *genkit.ModelRequest) *genai.Video {
	if len(request.Messages) == 0 {
		return nil
	}

	for _, message := range request.Messages {
		for _, part := range message.Content {
			if !part.IsVideo() {
				continue
			}
			if strings.HasPrefix(part.Text, "data:") {
				contentType, data, err := part.InlineData()
				if err != nil {
					return nil
				}
				return &genai.Video{
					VideoBytes: data,
					MIMEType:   contentType,
				}
			}
			return &genai.Video{
				URI: part.Text,
			}
		}
	}

	return nil
}

// fromVeoOperation converts a Veo API operation to a Genkit core operation.
func fromVeoOperation(veoOp *genai.GenerateVideosOperation) *genkit.ModelOperation {
	operation := &genkit.ModelOperation{
		ID:       veoOp.Name,
		Done:     veoOp.Done,
		Metadata: make(map[string]any),
	}

	// Copy any API-provided metadata (e.g. progress percentage, queue status)
	// so developers can use it for debugging or UI updates.
	if veoOp.Metadata != nil {
		for k, v := range veoOp.Metadata {
			operation.Metadata[k] = v
		}
	}

	// Handle error cases. veoOp.Error is a google.rpc.Status, so it carries the
	// canonical code alongside the message; classifying with it is what lets a
	// caller tell a rejected prompt from a transient backend failure.
	if veoOp.Error != nil {
		sentinel := status.Base(veoOperationStatus(veoOp.Error))
		if errorMsg, ok := veoOp.Error["message"].(string); ok {
			operation.Error = status.Errorf(sentinel, "%s", errorMsg)
		} else {
			operation.Error = status.Errorf(sentinel, "operation error: %v", veoOp.Error)
		}
		return operation
	}

	// Handle in-progress operations
	if !veoOp.Done {
		operation.Output = &genkit.ModelResponse{
			Message: &genkit.Message{
				Role:    genkit.RoleModel,
				Content: []*genkit.Part{genkit.NewTextPart("Video generation in progress...")},
			},
		}
		return operation
	}

	// Handle completed operations with response
	if veoOp.Done && veoOp.Response != nil && veoOp.Response.GeneratedVideos != nil && len(veoOp.Response.GeneratedVideos) > 0 {
		content := make([]*genkit.Part, 0, len(veoOp.Response.GeneratedVideos))
		for _, sample := range veoOp.Response.GeneratedVideos {
			if sample.Video != nil {
				if sample.Video.URI != "" {
					content = append(content, genkit.NewMediaPart("video/mp4", sample.Video.URI))
				} else if len(sample.Video.VideoBytes) > 0 {
					importBase64 := "data:video/mp4;base64," + base64.StdEncoding.EncodeToString(sample.Video.VideoBytes)
					content = append(content, genkit.NewMediaPart("video/mp4", importBase64))
				}
			}
		}

		if len(content) > 0 {
			operation.Output = &genkit.ModelResponse{
				Message: &genkit.Message{
					Role:    genkit.RoleModel,
					Content: content,
				},
				FinishReason: genkit.FinishReasonStop,
				Raw:          veoOp.Response,
			}
			return operation
		}
	}

	// Handle Responsible AI (Safety) filtering
	if veoOp.Done && veoOp.Response != nil && veoOp.Response.RAIMediaFilteredCount > 0 {
		reasons := strings.Join(veoOp.Response.RAIMediaFilteredReasons, ", ")
		operation.Output = &genkit.ModelResponse{
			Message: &genkit.Message{
				Role:    genkit.RoleModel,
				Content: []*genkit.Part{genkit.NewTextPart(fmt.Sprintf("Video generation blocked by safety filters. Reasons: %s", reasons))},
			},
			FinishReason:  genkit.FinishReasonBlocked,
			FinishMessage: fmt.Sprintf("%d videos filtered due to RAI policies", veoOp.Response.RAIMediaFilteredCount),
			Raw:           veoOp.Response,
		}
		return operation
	}

	// Handle completed operations without valid response
	operation.Output = &genkit.ModelResponse{
		Message: &genkit.Message{
			Role:    genkit.RoleModel,
			Content: []*genkit.Part{genkit.NewTextPart("Video generation completed but no videos were generated")},
		},
		FinishReason: genkit.FinishReasonStop,
		Raw:          veoOp.Response,
	}

	return operation
}

// checkVeoOperation checks the status of a long-running Veo video generation operation.
func checkVeoOperation(ctx context.Context, client *genai.Client, ops *action.Operation[*genkit.ModelResponse]) (*genai.GenerateVideosOperation, error) {
	genaiOps := &genai.GenerateVideosOperation{
		Name: ops.ID,
	}
	return client.Operations.GetVideosOperation(ctx, genaiOps, nil)
}

// veoOperationStatus reads the canonical status out of the google.rpc.Status
// map a failed Veo operation carries. The code field is a gRPC status code,
// numeric over the wire but a float64 (or json.Number) once decoded into a
// map. An absent or unrecognized code answers Internal, which is what an
// unexplained backend failure is.
func veoOperationStatus(opErr map[string]any) status.Name {
	code, ok := castToInt64(opErr["code"])
	if !ok {
		return status.Internal
	}
	if n := status.FromCode(int(code)); n != status.Unknown {
		return n
	}
	return status.Internal
}
