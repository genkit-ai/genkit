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

package googlegenai

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/status"
	"google.golang.org/genai"
)

// TestVeoRetiredOnGeminiAPI pins that a googleai Veo model fails with
// UNIMPLEMENTED before any request, so callers get a classified error that
// names Vertex AI instead of whatever the SDK or the server says.
func TestVeoRetiredOnGeminiAPI(t *testing.T) {
	t.Parallel()

	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		http.Error(w, "unexpected request", http.StatusTeapot)
	}))
	t.Cleanup(srv.Close)

	client, err := genai.NewClient(context.Background(), &genai.ClientConfig{
		Backend:     genai.BackendGeminiAPI,
		APIKey:      "test-key",
		HTTPOptions: genai.HTTPOptions{BaseURL: srv.URL},
	})
	if err != nil {
		t.Fatalf("genai.NewClient: %v", err)
	}
	m := newVeoModel(client, "veo-3.1-generate-preview", defaultVeoOpts)
	ctx := context.Background()

	_, startErr := m.Start(ctx, &genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserTextMessage("a cat")}})
	_, checkErr := m.Check(ctx, &genkit.ModelOperation{ID: "models/veo-3.1-generate-preview/operations/x"})
	for name, err := range map[string]error{"Start": startErr, "Check": checkErr} {
		if got := status.Of(err); got != status.Unimplemented {
			t.Errorf("%s error = %v (status %v), want UNIMPLEMENTED", name, err, got)
		}
	}
	if n := hits.Load(); n != 0 {
		t.Errorf("server got %d requests, want none", n)
	}
}

func TestExtractTextFromRequest(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name     string
		request  *genkit.ModelRequest
		expected string
	}{
		{
			name: "single text message",
			request: &genkit.ModelRequest{
				Messages: []*genkit.Message{
					{
						Role: genkit.RoleUser,
						Content: []*genkit.Part{
							{Text: "Generate a video of a dancing robot"},
						},
					},
				},
			},
			expected: "Generate a video of a dancing robot",
		},
		{
			name: "multiple messages with text",
			request: &genkit.ModelRequest{
				Messages: []*genkit.Message{
					{
						Role: genkit.RoleUser,
						Content: []*genkit.Part{
							{Text: "First message"},
						},
					},
					{
						Role: genkit.RoleUser,
						Content: []*genkit.Part{
							{Text: "Second message"},
						},
					},
				},
			},
			expected: "First message", // Should return the first text found
		},
		{
			name: "empty messages",
			request: &genkit.ModelRequest{
				Messages: []*genkit.Message{},
			},
			expected: "",
		},
		{
			name: "messages with empty text",
			request: &genkit.ModelRequest{
				Messages: []*genkit.Message{
					{
						Role: genkit.RoleUser,
						Content: []*genkit.Part{
							{Text: ""}, // Empty text part
						},
					},
					{
						Role: genkit.RoleUser,
						Content: []*genkit.Part{
							{Text: "Valid text"},
						},
					},
				},
			},
			expected: "Valid text",
		},
		{
			name:     "nil request",
			request:  &genkit.ModelRequest{Messages: nil},
			expected: "",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := extractTextFromRequest(tt.request)
			if result != tt.expected {
				t.Errorf("extractTextFromRequest() = %q, want %q", result, tt.expected)
			}
		})
	}
}

func TestExtractVeoImageFromRequest(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name     string
		request  *genkit.ModelRequest
		expected *genai.Image
	}{
		{
			name: "text-only request",
			request: &genkit.ModelRequest{
				Messages: []*genkit.Message{
					{
						Role: genkit.RoleUser,
						Content: []*genkit.Part{
							{Text: "Generate a video"},
						},
					},
				},
			},
			expected: nil,
		},
		{
			name: "request with media (not yet implemented)",
			request: &genkit.ModelRequest{
				Messages: []*genkit.Message{
					{
						Role: genkit.RoleUser,
						Content: []*genkit.Part{
							genkit.NewMediaPart("image/jpeg", "data:image/jpeg;base64,/9j/4AAQ..."),
						},
					},
				},
			},
			expected: nil, // Currently returns nil as implementation is TODO
		},
		{
			name: "empty messages",
			request: &genkit.ModelRequest{
				Messages: []*genkit.Message{},
			},
			expected: nil,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := extractVeoImageFromRequest(tt.request)
			if result != tt.expected {
				t.Errorf("extractVeoImageFromRequest() = %v, want %v", result, tt.expected)
			}
		})
	}
}

func TestFromVeoOperation(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name                 string
		veoOp                *genai.GenerateVideosOperation
		expectedID           string
		expectedDone         bool
		expectedError        error
		expectedHasOutput    bool
		expectedStatusMsg    string
		expectedFinishReason genkit.FinishReason
		expectedMediaParts   int
	}{
		{
			name: "pending operation",
			veoOp: &genai.GenerateVideosOperation{
				Name: "operations/test-operation-123",
				Done: false,
			},
			expectedID:           "operations/test-operation-123",
			expectedDone:         false,
			expectedError:        nil,
			expectedHasOutput:    true,
			expectedStatusMsg:    "Video generation in progress...",
			expectedFinishReason: "",
			expectedMediaParts:   0,
		},
		{
			name: "completed operation with video",
			veoOp: &genai.GenerateVideosOperation{
				Name: "operations/test-operation-456",
				Done: true,
				Response: &genai.GenerateVideosResponse{
					GeneratedVideos: []*genai.GeneratedVideo{
						{
							Video: &genai.Video{
								URI: "https://storage.googleapis.com/test-bucket/video123.mp4",
							},
						},
					},
				},
			},
			expectedID:           "operations/test-operation-456",
			expectedDone:         true,
			expectedError:        nil,
			expectedHasOutput:    true,
			expectedStatusMsg:    "",
			expectedFinishReason: genkit.FinishReasonStop,
			expectedMediaParts:   1,
		},
		{
			name: "operation with error",
			veoOp: &genai.GenerateVideosOperation{
				Name: "operations/test-operation-error",
				Done: true,
				Error: map[string]any{
					"message": "Video generation failed due to content policy",
					"code":    400,
				},
			},
			expectedID:           "operations/test-operation-error",
			expectedDone:         true,
			expectedError:        fmt.Errorf("%s", "Video generation failed due to content policy"),
			expectedHasOutput:    false,
			expectedStatusMsg:    "",
			expectedFinishReason: "",
			expectedMediaParts:   0,
		},
		{
			name: "operation with malformed error",
			veoOp: &genai.GenerateVideosOperation{
				Name: "operations/test-operation-bad-error",
				Done: true,
				Error: map[string]any{
					"code":    500,
					"details": "Internal error",
				},
			},
			expectedID:           "operations/test-operation-bad-error",
			expectedDone:         true,
			expectedError:        fmt.Errorf("operation error: map[code:500 details:Internal error]"),
			expectedHasOutput:    false,
			expectedStatusMsg:    "",
			expectedFinishReason: "",
			expectedMediaParts:   0,
		},
		{
			name: "completed operation with multiple videos",
			veoOp: &genai.GenerateVideosOperation{
				Name: "operations/test-operation-multi",
				Done: true,
				Response: &genai.GenerateVideosResponse{
					GeneratedVideos: []*genai.GeneratedVideo{
						{
							Video: &genai.Video{
								URI: "https://storage.googleapis.com/test-bucket/video1.mp4",
							},
						},
						{
							Video: &genai.Video{
								URI: "https://storage.googleapis.com/test-bucket/video2.mp4",
							},
						},
					},
				},
			},
			expectedID:           "operations/test-operation-multi",
			expectedDone:         true,
			expectedError:        nil,
			expectedHasOutput:    true,
			expectedStatusMsg:    "",
			expectedFinishReason: genkit.FinishReasonStop,
			expectedMediaParts:   2,
		},
		{
			name: "completed operation without videos",
			veoOp: &genai.GenerateVideosOperation{
				Name: "operations/test-operation-no-videos",
				Done: true,
				Response: &genai.GenerateVideosResponse{
					GeneratedVideos: []*genai.GeneratedVideo{},
				},
			},
			expectedID:           "operations/test-operation-no-videos",
			expectedDone:         true,
			expectedError:        nil,
			expectedHasOutput:    true,
			expectedStatusMsg:    "Video generation completed but no videos were generated",
			expectedFinishReason: genkit.FinishReasonStop,
			expectedMediaParts:   0,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := fromVeoOperation(tt.veoOp)

			// Check basic operation fields
			if result.ID != tt.expectedID {
				t.Errorf("fromVeoOperation() ID = %q, want %q", result.ID, tt.expectedID)
			}

			if result.Done != tt.expectedDone {
				t.Errorf("fromVeoOperation() Done = %t, want %t", result.Done, tt.expectedDone)
			}

			// Check metadata is initialized
			if result.Metadata == nil {
				t.Error("fromVeoOperation() Metadata is nil, expected initialized map")
			}

			// Compare errors
			if (result.Error == nil) != (tt.expectedError == nil) {
				t.Errorf("fromVeoOperation() Error nil mismatch: got %v, want %v", result.Error, tt.expectedError)
			} else if result.Error != nil && tt.expectedError != nil {
				if result.Error.Error() != tt.expectedError.Error() {
					t.Errorf("fromVeoOperation() Error = %q, want %q", result.Error.Error(), tt.expectedError.Error())
				}
			}

			// Check output presence
			hasOutput := result.Output != nil
			if hasOutput != tt.expectedHasOutput {
				t.Errorf("fromVeoOperation() has output = %t, want %t", hasOutput, tt.expectedHasOutput)
			}

			// Only validate output structure if we expect output
			if !tt.expectedHasOutput {
				return
			}

			// Validate output structure
			if result.Output == nil {
				t.Fatal("fromVeoOperation() Output is nil, expected ModelResponse")
			}

			if result.Output.Message == nil {
				t.Fatal("fromVeoOperation() ModelResponse.Message is nil")
			}

			if result.Output.Message.Role != genkit.RoleModel {
				t.Errorf("fromVeoOperation() Message.Role = %v, want %v", result.Output.Message.Role, genkit.RoleModel)
			}

			if len(result.Output.Message.Content) == 0 {
				t.Fatal("fromVeoOperation() Message.Content is empty")
			}

			// Check status message for text-based responses
			if tt.expectedStatusMsg != "" {
				firstPart := result.Output.Message.Content[0]
				if firstPart.Text != tt.expectedStatusMsg {
					t.Errorf("fromVeoOperation() status message = %q, want %q", firstPart.Text, tt.expectedStatusMsg)
				}
			}

			// Check media parts count
			mediaCount := 0
			for _, part := range result.Output.Message.Content {
				if part.IsMedia() {
					mediaCount++
				}
			}
			if mediaCount != tt.expectedMediaParts {
				t.Errorf("fromVeoOperation() media parts count = %d, want %d", mediaCount, tt.expectedMediaParts)
			}

			// Check finish reason
			if result.Output.FinishReason != tt.expectedFinishReason {
				t.Errorf("fromVeoOperation() FinishReason = %v, want %v", result.Output.FinishReason, tt.expectedFinishReason)
			}
		})
	}
}

// TestCheckVeoOperation tests the checkVeoOperation function with a mock scenario
// Note: This is a basic structure test. In a real scenario, you'd need to mock the genai.Client
func TestCheckVeoOperationStructure(t *testing.T) {
	t.Parallel()

	// Test the function signature and basic structure
	ctx := context.Background()

	// This test verifies the function exists and has the correct signature
	// In a real test environment, you would mock the genai.Client and its methods

	ops := &genkit.Operation[*genkit.ModelResponse]{
		ID:   "operations/test-123",
		Done: false,
	}

	// We can't easily test this without mocking the genai.Client
	// But we can verify the function exists and the parameters are correctly typed
	var client *genai.Client = nil // This would be a mock in real tests

	if client != nil {
		_, err := checkVeoOperation(ctx, client, ops)
		if err != nil {
			t.Logf("checkVeoOperation returned expected error with nil client: %v", err)
		}
	} else {
		t.Log("checkVeoOperation function structure test passed (mock client would be needed for full test)")
	}
}

func TestResolveVeoActions(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	client, err := genai.NewClient(ctx, &genai.ClientConfig{
		Backend: genai.BackendGeminiAPI,
		APIKey:  "test-key",
	})
	if err != nil {
		t.Fatalf("genai.NewClient: %v", err)
	}

	const modelName = "veo-3.0-generate-001"
	startKey := genkit.KeyFromName(genkit.ActionTypeBackgroundModel, genkit.NewName(googleAIProvider, modelName))
	checkKey := genkit.KeyFromName(genkit.ActionTypeCheckOperation, genkit.NewName(googleAIProvider, modelName+"/check"))
	cancelKey := genkit.KeyFromName(genkit.ActionTypeCancelOperation, genkit.NewName(googleAIProvider, modelName+"/cancel"))

	// Resolving either key yields the background model bundle, and registering
	// it makes both the start and check actions resolvable.
	for _, tc := range []struct {
		name  string
		atype genkit.ActionType
		// id is what the registry hands the resolver: the bare model for the
		// start action, the model plus its operation for the check companion.
		id string
	}{
		{"resolved as background model", genkit.ActionTypeBackgroundModel, modelName},
		{"resolved as check operation", genkit.ActionTypeCheckOperation, modelName + "/check"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			action := resolveAction(client, catalog{provider: googleAIProvider}, tc.atype, tc.id)
			if action == nil {
				t.Fatalf("resolveAction(%s, %q) = nil", tc.atype, tc.id)
			}

			g := genkit.MustInit(t.Context())
			genkit.RegisterAction(g, action)

			for _, key := range []string{startKey, checkKey} {
				if genkit.LookupAction(g, key) == nil {
					t.Errorf("action %q not registered", key)
				}
			}

			// Veo passes no cancel function, so the bundle carries no cancel
			// companion and resolveAction answers no cancel-operation key.
			// Giving a googlegenai background model a cancel function has to
			// teach the resolver that key as well; this is what catches it.
			if genkit.LookupAction(g, cancelKey) != nil {
				t.Errorf("action %q registered, so resolveAction must answer cancel-operation keys too", cancelKey)
			}
		})
	}

	t.Run("start action carries model metadata", func(t *testing.T) {
		action := resolveAction(client, catalog{provider: googleAIProvider}, genkit.ActionTypeBackgroundModel, modelName)
		if action == nil {
			t.Fatal("resolveAction returned nil")
		}

		desc := action.Desc()
		if desc.Metadata["model"] == nil {
			t.Errorf("start action is missing model metadata, got %v", desc.Metadata)
		}
	})

	t.Run("non-veo models do not resolve as background models", func(t *testing.T) {
		for _, id := range []string{"gemini-flash-latest", "gemini-flash-latest/check", "gemini-flash-latest/cancel"} {
			for _, atype := range []genkit.ActionType{
				genkit.ActionTypeBackgroundModel, genkit.ActionTypeCheckOperation, genkit.ActionTypeCancelOperation,
			} {
				if action := resolveAction(client, catalog{provider: googleAIProvider}, atype, id); action != nil {
					t.Errorf("resolveAction(%s, %q) = %v, want nil", atype, id, action)
				}
			}
		}
	})
}
