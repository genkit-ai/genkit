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

// This sample demonstrates a background model: it turns a picture into a video
// with Veo on Vertex AI.
//
//   - animateFlow sends a picture and gets a video back, a while later.
//
// Video generation is too slow to answer in one request, so Veo is a
// background model: the request starts an operation, and the flow polls it
// until it finishes, streaming a chunk on every check. The same loop serves
// any long-running model.
//
// Only Vertex AI serves Veo, so this sample needs a Google Cloud project with
// the Vertex AI API enabled and Application Default Credentials:
//
//	gcloud auth application-default login
//	export GOOGLE_CLOUD_PROJECT=<your-project>
//	export GOOGLE_CLOUD_LOCATION=us-central1
//
// Run it:
//
//	go run .
//
// Or with the Dev UI, which plays the video and keeps a trace of every run at
// http://localhost:4000/traces:
//
//	curl -sL cli.genkit.dev | bash    # install the Genkit CLI, once
//	genkit start -- go run .
//
// Or over HTTP, and watch the operation report in while it runs. The video
// comes back inline, so ask jq for the path it was also written to and open
// that instead:
//
//	curl -N -X POST 'http://localhost:8080/animateFlow?stream=true' \
//	  -H "Content-Type: application/json" \
//	  -d '{"data": {"motion": "a slow drone push toward the ridge as clouds drift past"}}' \
//	  | grep '"result"' | sed 's/^data: //' | jq -r '.result.path'
package main

import (
	"context"
	"encoding/base64"
	"fmt"
	"log"
	"net/http"
	"os"
	"strings"
	"time"

	"genkit.dev/genkit/plugins/googlegenai"
	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/genkithttp"
	"genkit.dev/genkit/v2/status"
	"google.golang.org/genai"
)

// The picture the flow animates, and where the video lands. A real app would
// take the bytes from a request.
const (
	imagePath = "mountain.jpg"
	imageType = "image/jpeg"
	videoPath = "mountain.mp4"
	videoType = "video/mp4"
)

// videoModel answers over minutes rather than in one response, so it is a
// background model: the request starts an operation and the flow polls it.
// VideoModelRef is the constructor carrying Veo's config type, as ModelRef
// carries a Gemini model's.
//
// With no OutputGCSURI in the config, Vertex AI returns the video's bytes in
// the operation itself, so there is nothing to download afterwards.
var videoModel = googlegenai.VideoModelRef("veo-3.1-fast-generate-001", &genai.GenerateVideosConfig{
	NumberOfVideos:  1,
	AspectRatio:     "16:9",
	DurationSeconds: genai.Ptr(int32(4)),
})

// pollInterval is how often the flow asks whether the operation is done.
const pollInterval = 5 * time.Second

// AnimateRequest says how the picture should move. A struct rather than a bare
// string lets the field carry a jsonschema default, so the Dev UI pre-fills its
// form and the flow runs without typing anything.
type AnimateRequest struct {
	Motion string `json:"motion" jsonschema:"default=a slow drone push toward the ridge as clouds drift past" jsonschema_description:"How the picture should move"`
}

// Progress is one polling update, streamed while the video is generated so a
// caller sees the wait rather than a silent connection.
type Progress struct {
	Elapsed string `json:"elapsed"`
	Done    bool   `json:"done"`
}

// Video is what the flow returns once the operation finishes. The video
// travels inline as a data: URI, which is what gives the Dev UI a player, and is
// written to disk as well since that copy is the usable one from a terminal.
type Video struct {
	Video string `json:"video"`
	Path  string `json:"path"`
}

func main() {
	ctx := context.Background()

	// The Vertex AI plugin reads the project and location from
	// GOOGLE_CLOUD_PROJECT and GOOGLE_CLOUD_LOCATION, and authenticates with
	// Application Default Credentials.
	g, err := genkit.Init(ctx, genkit.WithPlugins(&googlegenai.GoogleGenAI{
		ClientConfig: &genai.ClientConfig{Backend: genai.BackendEnterprise},
	}))
	if err != nil {
		log.Fatal(err)
	}

	DefineAnimate(g)

	// Serve every flow over HTTP.
	mux := http.NewServeMux()
	for _, a := range g.ListFlows() {
		mux.Handle("POST /"+a.Name(), genkithttp.NewHandler(a))
	}
	if err := http.ListenAndServe("127.0.0.1:8080", mux); err != nil {
		log.Fatal(err)
	}
}

// DefineAnimate turns the picture into a video. Video generation runs far longer
// than a request should wait, so the model is a background one: Generate with
// WithBackground starts the work and returns an operation, and CheckOperation
// asks whether it has finished.
//
// Polling in a streaming flow is what makes the wait visible: each check sends a
// chunk, so a caller watching the stream sees progress instead of a stalled
// request.
func DefineAnimate(g *genkit.Genkit) {
	g.DefineStreamingFlow("animateFlow",
		func(ctx context.Context, input AnimateRequest, sendChunk genkit.StreamCallback[Progress]) (*Video, error) {
			// Veo reads the first frame from the bytes it is given, so the
			// picture is inlined as a data: URI.
			image, err := readImage(ctx)
			if err != nil {
				return nil, err
			}

			resp, err := g.Generate(ctx,
				genkit.WithModel(videoModel),
				genkit.WithBackground(),
				genkit.WithPromptParts(
					genkit.NewTextPart(input.Motion),
					genkit.NewMediaPart(imageType, image),
				),
			)
			if err != nil {
				return nil, fmt.Errorf("could not start the video: %w", err)
			}

			op, err := awaitVideo(ctx, g, resp.Operation, sendChunk)
			if err != nil {
				return nil, err
			}
			// A finished operation still reports how it finished.
			if op.Error != nil {
				return nil, fmt.Errorf("could not generate the video: %w", op.Error)
			}

			uri := op.Output.Media()
			data, err := decodeVideo(uri)
			if err != nil {
				return nil, err
			}
			if err := os.WriteFile(videoPath, data, 0o644); err != nil {
				return nil, status.Errorf(status.ErrInternal, "could not write %s: %w", videoPath, err)
			}
			return &Video{Video: uri, Path: videoPath}, nil
		},
	)
}

// awaitVideo polls until the operation finishes, streaming a chunk on every
// check. The wait is one span with the checks nested inside it, so a trace shows
// how long the model took and how many times it was asked.
func awaitVideo(ctx context.Context, g *genkit.Genkit, op *genkit.ModelOperation, sendChunk genkit.StreamCallback[Progress]) (*genkit.ModelOperation, error) {
	return genkit.Run(ctx, "await-video", func(ctx context.Context) (*genkit.ModelOperation, error) {
		start := time.Now()
		for !op.Done {
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			case <-time.After(pollInterval):
			}
			var err error
			if op, err = g.CheckOperation(ctx, op); err != nil {
				return nil, fmt.Errorf("could not check the video: %w", err)
			}
			sendChunk(ctx, Progress{
				Elapsed: time.Since(start).Round(time.Second).String(),
				Done:    op.Done,
			})
		}
		return op, nil
	})
}

// readImage reads the sample picture and inlines it as a data: URI.
func readImage(ctx context.Context) (string, error) {
	return genkit.Run(ctx, "read-image", func(context.Context) (string, error) {
		data, err := os.ReadFile(imagePath)
		if err != nil {
			return "", status.Errorf(status.ErrInternal, "could not read %s: %w", imagePath, err)
		}
		return fmt.Sprintf("data:%s;base64,%s", imageType, base64.StdEncoding.EncodeToString(data)), nil
	})
}

// decodeVideo reads the bytes out of the data: URI the plugin builds from the
// video Vertex AI returns inline. A config with OutputGCSURI gets a gs:// URI
// instead, which a Cloud Storage client would read.
func decodeVideo(uri string) ([]byte, error) {
	encoded, ok := strings.CutPrefix(uri, "data:"+videoType+";base64,")
	if !ok {
		return nil, status.Errorf(status.ErrInternal, "the operation finished with no inline video (got %.40q)", uri)
	}
	data, err := base64.StdEncoding.DecodeString(encoded)
	if err != nil {
		return nil, status.Errorf(status.ErrInternal, "could not decode the video: %w", err)
	}
	return data, nil
}
