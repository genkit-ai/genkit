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

// This sample demonstrates a tool whose answer is more than one value: a slow
// deployment that streams progress while it runs and attaches a chart to what
// it returns. The runtime helpers in ai/tool do the work through the tool's
// context, without changing its signature:
//
//   - tool.AttachParts attaches the chart, so the tool returns a plain *Rollout
//     instead of an *[genkit.MultipartToolResponse]. The signature stops having to
//     announce that the tool sometimes has more to say.
//   - tool.SendChunk streams progress while the rollout runs, so a slow tool
//     does not look like a hang.
//   - Returning a plain error from a tool sends it back to the model instead of
//     failing the flow. Ask for a service that does not exist ("Ship checkout
//     to production.") and the model reads the names of the real ones and calls
//     the tool again. Wrap an error with tool.Fail to stop the loop instead.
//
// Streaming is best-effort: with a caller that is not streaming, SendChunk is a
// no-op, so the tool still works when nobody is listening, and the returned
// *Rollout is always the authoritative answer. Streamed chunks are not written
// to history, since progress is for showing, not for the model to read.
//
// Run it:
//
//	go run .
//
// Or with the Dev UI, which renders the attached chart and keeps a trace of the
// whole rollout at http://localhost:4000/traces:
//
//	curl -sL cli.genkit.dev | bash    # install the Genkit CLI, once
//	genkit start -- go run .
//
// Or over HTTP. Streaming needs ?stream=true, otherwise the progress goes
// nowhere and only the final report comes back:
//
//	curl -N -X POST 'http://localhost:8080/deployFlow?stream=true' \
//	  -H "Content-Type: application/json" \
//	  -d '{"data": {"request": "Ship checkout-api to production."}}'
package main

import (
	"bytes"
	"context"
	"encoding/base64"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"image/png"
	"log"
	"net/http"
	"slices"
	"strings"
	"time"

	"github.com/genkit-ai/genkit-go/plugins/googlegenai"
	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/genkithttp"
	"github.com/genkit-ai/genkit-go/v2/status"
	"github.com/genkit-ai/genkit-go/v2/tool"
	"google.golang.org/genai"
)

type (
	// Deploy is what the model fills in to call the tool. The schema comes
	// from this type, so a field's jsonschema tag is how the model learns
	// what may go in it.
	Deploy struct {
		Service     string `json:"service" jsonschema_description:"The service to deploy"`
		Environment string `json:"environment" jsonschema:"enum=staging,enum=production" jsonschema_description:"Where to deploy it"`
	}

	// Rollout is the tool's answer, and the whole of its return type: the
	// chart it attaches does not appear here.
	Rollout struct {
		Service  string  `json:"service"`
		Revision string  `json:"revision"`
		Healthy  bool    `json:"healthy"`
		P95Ms    float64 `json:"p95Ms" jsonschema_description:"The p95 latency after the rollout, in milliseconds"`
	}

	// DeployRequest is what the flow takes.
	DeployRequest struct {
		Request string `json:"request" jsonschema:"default=Ship checkout-api to production." jsonschema_description:"What to deploy and where"`
	}
)

// rolloutStages are the steps the tool walks, with the p95 latency it records
// at each one. Latency falls as the new revision takes over, which is what the
// attached chart ends up showing. Fixed numbers keep the sample repeatable.
var rolloutStages = []struct {
	Name string
	P95  float64
}{
	{"building image", 154},
	{"pushing image", 151},
	{"shifting 10% of traffic", 148},
	{"shifting 50% of traffic", 121},
	{"shifting 100% of traffic", 96},
	{"checking health", 92},
}

// services are the names the tool can deploy.
var services = []string{"checkout-api", "payments-api", "search-api"}

// stageDuration stands in for work that really takes time. It is what makes
// the streamed progress worth watching.
const stageDuration = 250 * time.Millisecond

// model is shared by every flow below, so switching models or thinking levels
// for the whole sample is a one-line change.
var model = googlegenai.ModelRef("googleai/gemini-flash-latest", &genai.GenerateContentConfig{
	ThinkingConfig: &genai.ThinkingConfig{
		ThinkingLevel: genai.ThinkingLevelMedium,
	},
})

func main() {
	ctx := context.Background()

	// The Google AI plugin reads the API key from GEMINI_API_KEY or
	// GOOGLE_API_KEY, which is the recommended practice.
	g, err := genkit.Init(ctx,
		genkit.WithPlugins(&googlegenai.GoogleAI{}),
	)
	if err != nil {
		log.Fatal(err)
	}

	// The name and description are all the model knows about a tool, beside
	// the schemas inferred from the types. They are prompt, so they are worth
	// writing as carefully as one.
	deployService := genkit.DefineTool(g, "deployService",
		"Deploys a service to an environment and reports how the rollout went.",
		func(ctx context.Context, input Deploy) (*Rollout, error) {
			// A wrong name is a mistake the model can fix: returning a plain
			// error answers the call so the model can retry with a valid name.
			// Use tool.Fail(ctx, err) for unrecoverable failures that must stop
			// the loop.
			if !slices.Contains(services, input.Service) {
				return nil, fmt.Errorf("no service named %q; the services are %s",
					input.Service, strings.Join(services, ", "))
			}

			latencies := make([]float64, 0, len(rolloutStages))
			for i, stage := range rolloutStages {
				// Sent before the work, so the client sees the step it is
				// waiting on rather than the one already done.
				sendProgress(ctx, fmt.Sprintf("[%3d%%] %s", (i+1)*100/len(rolloutStages), stage.Name))
				time.Sleep(stageDuration)
				latencies = append(latencies, stage.P95)
			}

			revision := fmt.Sprintf("%s-00042", input.Service)

			sendProgress(ctx, fmt.Sprintf("%s is live in %s", revision, input.Environment))

			// The model receives this as a picture, so it can describe the
			// shape of the rollout rather than only its last number.
			tool.AttachParts(ctx, genkit.NewMediaPart("image/png", barChartPNG(latencies)))

			return &Rollout{
				Service:  input.Service,
				Revision: revision,
				Healthy:  true,
				P95Ms:    latencies[len(latencies)-1],
			}, nil
		})

	genkit.DefineStreamingFlow(g, "deployFlow",
		func(ctx context.Context, input DeployRequest, sendChunk genkit.StreamCallback[string]) (string, error) {
			for val, err := range genkit.GenerateStream(ctx, g,
				genkit.WithModel(model),
				genkit.WithSystem("You are a release assistant. Deploy what the user asks for, then report the outcome and what the latency chart shows, in two sentences."),
				genkit.WithPrompt(input.Request),
				genkit.WithTools(deployService),
			) {
				if err != nil {
					return "", fmt.Errorf("could not deploy: %w", err)
				}
				if val.Done {
					return val.Response.Text(), nil
				}
				// A tool call is several turns, so the stream carries the
				// tool's traffic as well as the model's. The tool's progress
				// carries RoleTool, which is what separates it from the
				// model's own text.
				for _, part := range val.Chunk.Content {
					switch {
					case part.IsText() && val.Chunk.Role == genkit.RoleTool:
						sendChunk(ctx, "deploy: "+part.Text) // From sendProgress.
					case part.IsText():
						sendChunk(ctx, part.Text) // The model writing its report.
					}
				}
			}
			return "", status.Errorf(status.ErrInternal, "the stream ended without a final result")
		})

	// Serve every flow over HTTP.
	mux := http.NewServeMux()
	for _, a := range genkit.ListFlows(g) {
		mux.Handle("POST /"+a.Name(), genkithttp.NewHandler(a))
	}
	if err := http.ListenAndServe("127.0.0.1:8080", mux); err != nil {
		log.Fatal(err)
	}
}

// sendProgress streams one line of progress from inside the tool. RoleTool
// marks the chunk as the tool's, which is how deployFlow tells it from the
// model's own text.
func sendProgress(ctx context.Context, line string) {
	tool.SendChunk(ctx, &genkit.ModelResponseChunk{
		Role:    genkit.RoleTool,
		Content: []*genkit.Part{genkit.NewTextPart(line)},
	})
}

// barChartPNG draws the values as a bar chart and returns it as a data: URI.
// The drawing is incidental: a tool's attachments are ordinary media parts,
// whatever produced them.
func barChartPNG(values []float64) string {
	const width, height, pad, floor = 224, 96, 8, 8
	img := image.NewRGBA(image.Rect(0, 0, width, height))
	draw.Draw(img, img.Bounds(), image.NewUniform(color.White), image.Point{}, draw.Src)

	low, high := slices.Min(values), slices.Max(values)
	bar := image.NewUniform(color.RGBA{R: 0x1a, G: 0x73, B: 0xe8, A: 0xff})
	slot := (width - 2*pad) / len(values)
	for i, v := range values {
		tall := floor + int((v-low)/max(high-low, 1)*float64(height-2*pad-floor))
		left := pad + i*slot
		draw.Draw(img, image.Rect(left, height-pad-tall, left+slot-3, height-pad), bar, image.Point{}, draw.Src)
	}

	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		return ""
	}
	return "data:image/png;base64," + base64.StdEncoding.EncodeToString(buf.Bytes())
}
