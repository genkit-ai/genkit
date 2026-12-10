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
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"reflect"
	"slices"
	"strings"

	"github.com/invopop/jsonschema"
	"google.golang.org/genai"

	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/action"
	"genkit.dev/genkit/v2/status"
)

var (
	// Attribution header. The genai SDK appends its own gl-go token, so only
	// the genkit-go token is set here.
	xGoogApiClientHeader = http.CanonicalHeaderKey("x-goog-api-client")
	genkitClientHeader   = http.Header{
		xGoogApiClientHeader: {fmt.Sprintf("genkit-go/%s", genkit.Version())},
	}
)

// configToMap converts a config struct to a map[string]any.
func configToMap(config any) map[string]any {
	r := jsonschema.Reflector{
		DoNotReference: true, // Prevent $ref usage
		ExpandedStruct: true, // Include all fields directly
		// NOTE: keep track of updated fields in [genai.GenerateContentConfig] since
		// they could create runtime panics when parsing fields with type recursion
		IgnoredTypes: []any{
			genai.Schema{},
		},
	}

	b, err := json.Marshal(r.Reflect(config))
	if err != nil {
		panic(fmt.Sprintf("marshaling a reflected schema: %v", err))
	}
	var s map[string]any
	if err := json.Unmarshal(b, &s); err != nil {
		panic(fmt.Sprintf("unmarshaling a reflected schema: %v", err))
	}
	overridesFor(config).Apply(s)
	return s
}

// newModel creates a model without registering it. The model's config type
// follows its modality: image models take a [genai.GenerateImagesConfig],
// everything else takes a [genai.GenerateContentConfig], and is served
// through the Interactions API when interactions is set and through
// generateContent otherwise. The framework validates and deserializes the
// request's config into that type before the model function runs, which
// yields the request's own copy; the plugin passes that copy by pointer from
// here down rather than copying the struct again at every hop.
func newModel(client *genai.Client, id string, opts genkit.ModelOptions, interactions bool) *genkit.Model {
	backend := client.ClientConfig().Backend

	mt := ClassifyModel(id)
	if opts.ConfigSchema == nil {
		opts.ConfigSchema = mt.configSchema()
	}
	// The Interactions schema hides the fields that API cannot express. A
	// schema the caller supplied through Models is kept as given.
	if interactions && sameMap(opts.ConfigSchema, geminiConfigSchema) {
		opts.ConfigSchema = interactionsConfigSchema
	}

	// Image generation reads only the request's text prompt, so imagen models
	// skip the media download the generateContent path does.
	if mt == ModelTypeImagen {
		return genkit.NewModel(action.NewName(provider, id), &opts,
			func(ctx context.Context, input *genkit.ModelRequest, config genai.GenerateImagesConfig, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
				if err := checkModelBackend(id, backend); err != nil {
					return nil, err
				}
				return generateImage(ctx, client, id, input, &config, cb)
			})
	}

	// On the Interactions API, a JSON response format alongside function
	// tools makes the model call the tools again rather than answer, and
	// slows each turn by tens of seconds (seen live, Dec 2026). With tools
	// present, Genkit then asks for the format in the prompt instead.
	if interactions && opts.Supports != nil && opts.Supports.Constrained == genkit.ConstrainedSupportAll {
		s := *opts.Supports
		s.Constrained = genkit.ConstrainedSupportNoTools
		opts.Supports = &s
	}

	// The Gemini API cannot download media from most HTTP(S) URLs.
	download := opts.Supports != nil && opts.Supports.Media

	return genkit.NewModel(action.NewName(provider, id), &opts,
		func(ctx context.Context, input *genkit.ModelRequest, config genai.GenerateContentConfig, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			if err := checkModelBackend(id, backend); err != nil {
				return nil, err
			}
			// A decision model fails before the media is downloaded. Only
			// the Gemini API serves decisions, so only its models are
			// pointed at the plugin that reaches them.
			if name := modelID(id); isDecisionModel(name) {
				if backend == genai.BackendGeminiAPI {
					return nil, status.Errorf(status.ErrInvalidArgument,
						"%s is a decision model, which generateContent does not serve; register systemonex.GoogleAI() from genkit.dev/genkit/plugins/systemone/exp and use googleai-decisions/%s", id, name)
				}
				return nil, status.Errorf(status.ErrInvalidArgument, "%s is a decision model, which generateContent does not serve", id)
			}
			if download {
				if err := downloadMedia(ctx, input, maxDownloadBytes, needsDownload); err != nil {
					return nil, err
				}
			}
			if interactions {
				return generateInteraction(ctx, client, id, input, &config, cb)
			}
			return generate(ctx, client, id, input, &config, cb)
		})
}

// sameMap reports whether a and b are the same map, not merely equal ones.
func sameMap(a, b map[string]any) bool {
	return reflect.ValueOf(a).UnsafePointer() == reflect.ValueOf(b).UnsafePointer()
}

// resolveVertexModelName prepares a model name for the google.golang.org/genai
// SDK. The SDK transforms most names into `publishers/google/models/NAME`,
// which is wrong for tuned endpoints. For a short-form tuned endpoint name
// (`endpoints/ID`), this expands it to the full resource path
// `projects/PROJECT/locations/LOCATION/endpoints/ID` using the client's
// configured project and location. Other names are returned unchanged.
func resolveVertexModelName(client *genai.Client, name string) string {
	if !isTunedGeminiName(name) {
		return name
	}
	if strings.HasPrefix(name, "projects/") {
		return name
	}
	cc := client.ClientConfig()
	if cc.Backend != genai.BackendVertexAI || cc.Project == "" || cc.Location == "" {
		return name
	}
	return fmt.Sprintf("projects/%s/locations/%s/%s", cc.Project, cc.Location, name)
}

// generate requests generate call to the specified model with the provided
// configuration.
func generate(
	ctx context.Context,
	client *genai.Client,
	model string,
	input *genkit.ModelRequest,
	config *genai.GenerateContentConfig,
	cb func(context.Context, *genkit.ModelResponseChunk) error,
) (*genkit.ModelResponse, error) {
	if model == "" {
		return nil, status.Errorf(status.ErrInvalidArgument, "model not provided")
	}
	model = resolveVertexModelName(client, model)

	gcc, err := toGeminiRequest(input, config, model)
	if err != nil {
		return nil, err
	}

	contents, err := toGeminiContentsForProvider(input.Messages, provider)
	if err != nil {
		return nil, err
	}
	if len(contents) == 0 {
		return nil, status.Errorf(status.ErrInvalidArgument, "at least one message is required in generate request")
	}

	// Send out the actual request.
	if cb == nil {
		resp, err := client.Models.GenerateContent(ctx, model, contents, gcc)
		if err != nil {
			return nil, wrapAPIError(err)
		}
		r, err := translateResponse(resp)
		if err != nil {
			return nil, err
		}

		r.Request = input
		return r, nil
	}

	// Streaming version.
	iter := client.Models.GenerateContentStream(ctx, model, contents, gcc)

	var (
		sawChunk   bool
		usage      *genai.GenerateContentResponseUsageMetadata
		feedback   *genai.GenerateContentResponsePromptFeedback
		merged     *genai.Candidate // candidate metadata merged across chunks
		genaiParts []*genai.Part
		chunks     []*genkit.Part
	)
	for chunk, err := range iter {
		// abort stream if error found in the iterator items
		if err != nil {
			return nil, wrapAPIError(err)
		}
		if ctx.Err() != nil {
			break
		}
		sawChunk = true
		for _, c := range chunk.Candidates {
			if merged == nil {
				merged = &genai.Candidate{}
			}
			mergeCandidateMetadata(merged, c)
			// Metadata-only candidates (safety ratings, citations, or a
			// terminal finish reason without content) carry nothing to
			// stream; their metadata is merged above.
			if c.Content == nil {
				continue
			}
			tc, err := translateCandidate(c)
			if err != nil {
				return nil, err
			}
			if len(tc.Message.Content) > 0 {
				err = cb(ctx, &genkit.ModelResponseChunk{
					Content: tc.Message.Content,
					Role:    genkit.RoleModel,
				})
				if err != nil {
					return nil, err
				}
			}
			// preserve original parts since they will be included in the
			// "custom" response field
			genaiParts = append(genaiParts, c.Content.Parts...)
			chunks = append(chunks, tc.Message.Content...)
		}
		if chunk.UsageMetadata != nil {
			usage = chunk.UsageMetadata
		}
		if chunk.PromptFeedback != nil {
			feedback = chunk.PromptFeedback
		}
	}
	// The SDK only logs a failed read rather than yielding it, so a stream
	// whose context ends mid-read stops with no error. Report the cause, as
	// the read error would.
	if err := ctx.Err(); err != nil {
		return nil, fmt.Errorf("model stream: %w", err)
	}
	if !sawChunk {
		// A stream can end without yielding a chunk: the SDK only logs a
		// scanner failure rather than surfacing it, so an empty or truncated
		// 2xx body reaches here with no error to report.
		return nil, status.Errorf(status.ErrUnavailable, "model stream returned no responses")
	}

	// Fold the stream back into a single response: one candidate carrying the
	// accumulated parts plus the metadata merged across chunks, and the last
	// usage metadata and prompt feedback seen (neither arrives on every
	// chunk). The message merges the text the stream split across chunks, so
	// a reply is not stored as one part per delta.
	resp := &genai.GenerateContentResponse{
		UsageMetadata:  usage,
		PromptFeedback: feedback,
	}
	if merged != nil {
		merged.Content = &genai.Content{
			Role:  string(genkit.RoleModel),
			Parts: genaiParts,
		}
		resp.Candidates = []*genai.Candidate{merged}
	}

	r, err := translateResponse(resp)
	if err != nil {
		return nil, err
	}
	r.Message.Content = genkit.MergeAdjacentText(chunks)
	r.Request = input

	return r, nil
}

// mergeCandidateMetadata folds the metadata of a streamed candidate into dst.
// Content is accumulated separately by the caller. Citations and URL context
// metadata accumulate across chunks; every other field describes the response
// as a whole, so the latest chunk that carries a value wins.
func mergeCandidateMetadata(dst, src *genai.Candidate) {
	if src.FinishReason != "" {
		dst.FinishReason = src.FinishReason
	}
	if src.FinishMessage != "" {
		dst.FinishMessage = src.FinishMessage
	}
	if src.TokenCount != 0 {
		dst.TokenCount = src.TokenCount
	}
	if src.AvgLogprobs != 0 {
		dst.AvgLogprobs = src.AvgLogprobs
	}
	if src.LogprobsResult != nil {
		dst.LogprobsResult = src.LogprobsResult
	}
	if hasGroundingMetadata(src.GroundingMetadata) {
		dst.GroundingMetadata = src.GroundingMetadata
	}
	if src.URLContextMetadata != nil && len(src.URLContextMetadata.URLMetadata) > 0 {
		if dst.URLContextMetadata == nil {
			dst.URLContextMetadata = &genai.URLContextMetadata{}
		}
		dst.URLContextMetadata.URLMetadata = append(dst.URLContextMetadata.URLMetadata, src.URLContextMetadata.URLMetadata...)
	}
	if len(src.SafetyRatings) > 0 {
		dst.SafetyRatings = src.SafetyRatings
	}
	if src.CitationMetadata != nil {
		if dst.CitationMetadata == nil {
			dst.CitationMetadata = &genai.CitationMetadata{}
		}
		dst.CitationMetadata.Citations = append(dst.CitationMetadata.Citations, src.CitationMetadata.Citations...)
	}
}

// hasGroundingMetadata reports whether g carries any populated field. The API
// sometimes sends an empty {} when a grounding tool was enabled but unused.
func hasGroundingMetadata(g *genai.GroundingMetadata) bool {
	if g == nil {
		return false
	}
	return len(g.ImageSearchQueries) > 0 ||
		len(g.GroundingChunks) > 0 ||
		len(g.GroundingSupports) > 0 ||
		g.RetrievalMetadata != nil ||
		g.SearchEntryPoint != nil ||
		len(g.WebSearchQueries) > 0 ||
		g.GoogleMapsWidgetContextToken != "" ||
		len(g.RetrievalQueries) > 0 ||
		len(g.SourceFlaggingUris) > 0
}

// candidateMetadata promotes non-empty grounding, URL context, citation, and
// safety data from cand onto Message.Metadata so callers do not have to unpack
// Response.Raw. Returns nil when cand carries none of those fields.
func candidateMetadata(cand *genai.Candidate) map[string]any {
	var md map[string]any
	set := func(key string, val any) {
		if md == nil {
			md = make(map[string]any)
		}
		md[key] = val
	}
	if hasGroundingMetadata(cand.GroundingMetadata) {
		set("grounding", cand.GroundingMetadata)
	}
	if cand.URLContextMetadata != nil && len(cand.URLContextMetadata.URLMetadata) > 0 {
		set("urlContext", cand.URLContextMetadata)
	}
	if cand.CitationMetadata != nil && len(cand.CitationMetadata.Citations) > 0 {
		set("citations", cand.CitationMetadata.Citations)
	}
	if len(cand.SafetyRatings) > 0 {
		set("safetyRatings", cand.SafetyRatings)
	}
	return md
}

// skipThoughtSignatureValidator is the dummy thought signature documented by
// Google for transferring a current-turn function call from another provider
// into Gemini 3/4 without failing thought-signature validation.
var skipThoughtSignatureValidator = []byte("skip_thought_signature_validator")

// toGeminiContents converts non-system messages to a slice of
// [*genai.Content]. System messages are handled separately via the request's
// system instruction.
func toGeminiContents(msgs []*genkit.Message) ([]*genai.Content, error) {
	return toGeminiContentsForProvider(msgs, "")
}

// toGeminiContentsForProvider converts non-system messages for target provider
// ("googleai" or "vertexai"). Messages produced by a different provider drop
// foreign signatures and provider-executed steps, and current-turn foreign
// function calls carry Google's documented skip-validator sentinel.
func toGeminiContentsForProvider(msgs []*genkit.Message, provider string) ([]*genai.Content, error) {
	turnStart := -1
	for i, m := range msgs {
		if m != nil && m.Role == genkit.RoleUser {
			turnStart = i
		}
	}

	contents := make([]*genai.Content, 0, len(msgs))
	for i, m := range msgs {
		// system parts are handled separately
		if m == nil || m.Role == genkit.RoleSystem {
			continue
		}

		sameProvider := sameGeminiProvider(m.Model, provider)
		opts := geminiPartOptions{
			sameProvider:   sameProvider,
			skipSigOnCalls: !sameProvider && m.Role == genkit.RoleModel && i > turnStart,
		}
		parts, err := toGeminiPartsWithOptions(m.Content, opts)
		if err != nil {
			return nil, err
		}
		// The API rejects contents with zero parts. History can legitimately
		// carry a contentless message (e.g. a blocked model turn replayed
		// via resp.History()), so skip it rather than fail the request.
		if len(parts) == 0 {
			continue
		}

		contents = append(contents, &genai.Content{
			Parts: parts,
			Role:  toGeminiRole(m.Role),
		})
	}
	return contents, nil
}

// sameGeminiProvider reports whether msgModel was produced by targetProvider
// (or has no recorded model provenance). Vertex AI shares the "vertexai"
// namespace with Model Garden third-party models (Claude, Llama, Mistral), so
// on vertexai we also verify the model ID belongs to the Gemini family.
func sameGeminiProvider(msgModel, targetProvider string) bool {
	if msgModel == "" || targetProvider == "" {
		return true
	}
	p, id := action.ParseName(msgModel)
	if p != targetProvider {
		return false
	}
	if targetProvider == "vertexai" {
		return ClassifyModel(strings.TrimPrefix(id, "models/")) == ModelTypeGemini
	}
	return true
}

type geminiPartOptions struct {
	sameProvider   bool
	skipSigOnCalls bool
}

// toGeminiRole maps a Genkit [genkit.Role] to a Gemini content role. The Gemini
// Content API only accepts "user" or "model"; tool responses are sent under
// the "user" role.
func toGeminiRole(role genkit.Role) string {
	switch role {
	case genkit.RoleModel:
		return string(genkit.RoleModel)
	case genkit.RoleTool:
		return string(genkit.RoleUser)
	default:
		return string(genkit.RoleUser)
	}
}

// toGeminiRequest folds an [*genkit.ModelRequest] into the config the framework
// deserialized for the request, and returns the result to send to the API.
// The Genkit primitives (system prompt, tools, output schema) own the
// equivalent config fields, so setting those directly is rejected. config is
// the request's own copy and is amended in place; that copy is shallow, so
// nested pointers and slices are still shared with the caller and must be
// cloned before being amended.
func toGeminiRequest(input *genkit.ModelRequest, config *genai.GenerateContentConfig, modelName ...string) (*genai.GenerateContentConfig, error) {
	gcc := config

	var name string
	if len(modelName) > 0 {
		name = modelName[0]
	}
	isTTS := isTTSModelName(name)

	// candidate count might not be set to 1 and will keep its zero value if not set
	// e.g. default value from reflection server is 0. TTS models leave it unset.
	if gcc.CandidateCount == 0 && !isTTS {
		gcc.CandidateCount = 1
	}
	if isTTS && len(gcc.ResponseModalities) == 0 {
		gcc.ResponseModalities = []string{string(genai.ModalityAudio)}
	}
	// Image-output models answer a bare prompt (e.g. from the dev UI) with
	// text only unless asked for an image. Callers can still override the
	// modalities via genkit.WithConfig.
	if isImageModelName(name) && len(gcc.ResponseModalities) == 0 {
		gcc.ResponseModalities = []string{string(genai.ModalityText), string(genai.ModalityImage)}
	}
	// TTS generateContent requires a speechConfig with a voice; the API rejects
	// audio requests without one. Supply a default voice so the dedicated TTS
	// models are runnable from a bare prompt (e.g. the dev UI), while still
	// letting callers override it via genkit.WithConfig.
	if isTTS && !hasSpeechVoiceConfig(gcc.SpeechConfig) {
		// Clone before amending: the caller's own SpeechConfig rides the
		// shallow config copy, and the default voice must not be written
		// into it.
		sc := genai.SpeechConfig{}
		if gcc.SpeechConfig != nil {
			sc = *gcc.SpeechConfig
		}
		sc.VoiceConfig = &genai.VoiceConfig{
			PrebuiltVoiceConfig: &genai.PrebuiltVoiceConfig{VoiceName: defaultTTSVoice},
		}
		gcc.SpeechConfig = &sc
	}

	if !isTTS && gcc.CandidateCount != 1 {
		return nil, status.Errorf(status.ErrInvalidArgument, "multiple candidates is not supported")
	}
	if isTTS && gcc.CandidateCount > 1 {
		return nil, status.Errorf(status.ErrInvalidArgument, "multiple candidates is not supported")
	}
	if err := checkGenkitOwnedConfig(gcc); err != nil {
		return nil, err
	}

	// Set response MIME type and schema based on output format.
	// Gemini supports constrained output with application/json and text/x.enum.
	hasOutput := input.Output != nil
	if hasOutput {
		switch {
		case input.Output.ContentType == "application/json" || input.Output.Format == "json":
			gcc.ResponseMIMEType = "application/json"
		case input.Output.ContentType == "text/enum" || input.Output.Format == "enum":
			gcc.ResponseMIMEType = "text/x.enum"
		}
	}

	if input.Output != nil && input.Output.Constrained && gcc.ResponseMIMEType != "" {
		schema, err := toGeminiSchema(input.Output.Schema, input.Output.Schema)
		if err != nil {
			return nil, err
		}
		gcc.ResponseSchema = schema
	}

	// Add tool configuration from input.Tools and input.ToolChoice directly
	// Merge with existing tools to preserve Gemini-specific tools (Retrieval, GoogleSearch, CodeExecution)
	if len(input.Tools) > 0 {
		// First convert the tools
		tools, err := toGeminiTools(input.Tools)
		if err != nil {
			return nil, err
		}
		// Clip so the append cannot write into the caller's backing array
		// through the shallow config copy.
		gcc.Tools = mergeTools(append(slices.Clip(gcc.Tools), tools...))

		// Then set up the tool configuration based on ToolChoice
		tc, err := toGeminiToolChoice(gcc.ToolConfig, input.ToolChoice, input.Tools)
		if err != nil {
			return nil, err
		}
		gcc.ToolConfig = tc
	}

	var systemParts []*genai.Part
	for _, m := range input.Messages {
		if m.Role == genkit.RoleSystem {
			parts, err := toGeminiParts(m.Content)
			if err != nil {
				return nil, err
			}
			systemParts = append(systemParts, parts...)
		}
	}

	if len(systemParts) > 0 {
		gcc.SystemInstruction = &genai.Content{
			Parts: systemParts,
			Role:  string(genkit.RoleSystem),
		}
	}

	return gcc, nil
}

// checkGenkitOwnedConfig rejects config fields that a Genkit primitive owns
// (the system prompt, tools, and output schema), whichever API serves the
// model.
//
// Classified ErrInvalidArgument: the request is the caller's to fix, so these
// reach the dev UI and any HTTP transport as a 400 rather than a 500. Not
// ErrInvalidInput, which means a value failed the action's input schema; these
// pass the schema and are refused on what they mean.
func checkGenkitOwnedConfig(gcc *genai.GenerateContentConfig) error {
	if gcc.SystemInstruction != nil {
		return status.Errorf(status.ErrInvalidArgument, "system instruction must be set using Genkit feature: genkit.WithSystem()")
	}
	if gcc.CachedContent != "" {
		return status.Errorf(status.ErrInvalidArgument, "cached content is not supported; Gemini caches repeated prompt prefixes implicitly")
	}
	if gcc.ResponseSchema != nil {
		return status.Errorf(status.ErrInvalidArgument, "response schema must be set using Genkit feature: genkit.WithOutputType() or genkit.WithOutputSchema()")
	}
	if gcc.ResponseMIMEType != "" {
		return status.Errorf(status.ErrInvalidArgument, "response MIME type must be set using Genkit feature: genkit.WithOutputFormat(), genkit.WithOutputType(), genkit.WithOutputSchema(), or genkit.WithOutputSchemaName()")
	}
	if gcc.ResponseJsonSchema != nil {
		return status.Errorf(status.ErrInvalidArgument, "response JSON schema must be set using Genkit feature: genkit.WithOutputType() or genkit.WithOutputSchema()")
	}
	for _, t := range gcc.Tools {
		if t != nil && len(t.FunctionDeclarations) > 0 {
			return status.Errorf(status.ErrInvalidArgument, "custom function tools must be set using Genkit feature: genkit.WithTools(); the config-level tools field is reserved for built-in API tools (GoogleSearch, Retrieval, CodeExecution, etc.)")
		}
	}
	return nil
}

// defaultTTSVoice is the prebuilt voice used for TTS requests that don't
// specify one. It must be a valid Gemini TTS voice name.
const defaultTTSVoice = "Algenib"

func hasSpeechVoiceConfig(sc *genai.SpeechConfig) bool {
	if sc == nil {
		return false
	}
	if sc.MultiSpeakerVoiceConfig != nil {
		return true
	}
	if sc.VoiceConfig == nil {
		return false
	}
	return sc.VoiceConfig.PrebuiltVoiceConfig != nil || sc.VoiceConfig.ReplicatedVoiceConfig != nil
}

// modelID returns the bare model ID of name, which is either an ID or a
// resource path such as projects/p/locations/l/gemini-3-pro-image. Matching
// on the full path would let a project ID like "my-tts-app" classify every
// model.
func modelID(name string) string {
	return name[strings.LastIndex(name, "/")+1:]
}

// isTTSModelName reports whether name is a Gemini text-to-speech model.
func isTTSModelName(name string) bool {
	return strings.Contains(modelID(name), "-tts")
}

// isImageModelName reports whether name is a Gemini model that generates
// images (e.g. gemini-3.1-flash-image or gemini-nano-banana-2.1), as opposed
// to Imagen.
func isImageModelName(name string) bool {
	id := modelID(name)
	return strings.HasPrefix(id, "gemini-nano-banana-") ||
		strings.HasPrefix(id, "gemini-") && strings.Contains(id, "-image")
}

// translateCandidate translates from a genai.GenerateContentResponse to an genkit.ModelResponse.
func translateCandidate(cand *genai.Candidate) (*genkit.ModelResponse, error) {
	m := &genkit.ModelResponse{}
	switch cand.FinishReason {
	case genai.FinishReasonStop:
		m.FinishReason = genkit.FinishReasonStop
	case genai.FinishReasonMaxTokens:
		m.FinishReason = genkit.FinishReasonLength
	case genai.FinishReasonSafety,
		genai.FinishReasonRecitation,
		genai.FinishReasonLanguage,
		genai.FinishReasonBlocklist,
		genai.FinishReasonProhibitedContent,
		genai.FinishReasonSPII,
		genai.FinishReasonImageSafety,
		genai.FinishReasonImageProhibitedContent,
		genai.FinishReasonImageRecitation:
		m.FinishReason = genkit.FinishReasonBlocked
	case genai.FinishReasonMalformedFunctionCall,
		genai.FinishReasonUnexpectedToolCall,
		genai.FinishReasonNoImage,
		genai.FinishReasonImageOther,
		genai.FinishReasonOther:
		m.FinishReason = genkit.FinishReasonOther
	case "MISSING_THOUGHT_SIGNATURE":
		// Gemini 3 returns this when thought signatures are missing from the request.
		// The SDK may not have this constant yet, so we match on the string value.
		m.FinishReason = genkit.FinishReasonOther
	default:
		if cand.FinishReason != "" && cand.FinishReason != genai.FinishReasonUnspecified {
			m.FinishReason = genkit.FinishReasonUnknown
		}
	}

	m.FinishMessage = cand.FinishMessage
	msg := &genkit.Message{Metadata: candidateMetadata(cand)}
	if cand.Content == nil {
		// Candidates terminated before producing content (safety blocks and
		// other early terminations) arrive without Content. Return them as a
		// contentless response with the mapped finish reason rather than
		// failing the request; a candidate with neither content nor a finish
		// reason is malformed.
		if m.FinishReason == "" {
			return nil, status.Errorf(status.ErrInternal, "no valid candidates were found in the generate response")
		}
		msg.Role = genkit.RoleModel
		m.Message = msg
		return m, nil
	}
	msg.Role = genkit.Role(cand.Content.Role)
	// A single genai.Part may have several fields populated at once (e.g.
	// image-generation models can return text alongside InlineData). Emit a
	// separate genkit.Part for each populated field rather than failing.
	for _, part := range cand.Content.Parts {
		var emitted []*genkit.Part

		if part.Thought {
			emitted = append(emitted, genkit.NewReasoningPart(part.Text, encodeThoughtSignature(part.ThoughtSignature)))
		} else if part.Text != "" {
			emitted = append(emitted, genkit.NewTextPart(part.Text))
		}
		if part.InlineData != nil {
			emitted = append(emitted, genkit.NewMediaBytesPart(part.InlineData.MIMEType, part.InlineData.Data))
		}
		if part.FileData != nil {
			emitted = append(emitted, genkit.NewMediaPart(part.FileData.MIMEType, part.FileData.FileURI))
		}
		if part.FunctionCall != nil {
			emitted = append(emitted, genkit.NewToolRequestPart(&genkit.ToolRequest{
				Name:  part.FunctionCall.Name,
				Ref:   part.FunctionCall.ID,
				Input: part.FunctionCall.Args,
			}))
		}
		if part.ToolCall != nil {
			emitted = append(emitted, genkit.NewToolRequestPart(&genkit.ToolRequest{
				Name:             string(part.ToolCall.ToolType),
				Ref:              part.ToolCall.ID,
				Input:            part.ToolCall.Args,
				ProviderExecuted: true,
			}))
		}
		if part.ToolResponse != nil {
			emitted = append(emitted, genkit.NewToolResponsePart(&genkit.ToolResponse{
				Name:             string(part.ToolResponse.ToolType),
				Ref:              part.ToolResponse.ID,
				Output:           part.ToolResponse.Response,
				ProviderExecuted: true,
			}))
		}
		if part.CodeExecutionResult != nil {
			emitted = append(emitted, newCodeExecutionResultPart(
				string(part.CodeExecutionResult.Outcome),
				part.CodeExecutionResult.Output,
			))
		}
		if part.ExecutableCode != nil {
			emitted = append(emitted, newExecutableCodePart(
				string(part.ExecutableCode.Language),
				part.ExecutableCode.Code,
			))
		}

		if len(emitted) == 0 {
			// A stream ends a text reply with an empty text part that carries
			// the reply's thought signature. Keep it so the signature goes
			// back to the model.
			if len(part.ThoughtSignature) == 0 {
				continue
			}
			emitted = append(emitted, genkit.NewTextPart(""))
		}

		// Attach the thought signature to the first emitted part so that a
		// subsequent request round-trips a single signature per genai.Part.
		if len(part.ThoughtSignature) > 0 {
			emitted[0].Signature = encodeThoughtSignature(part.ThoughtSignature)
		}

		msg.Content = append(msg.Content, emitted...)
	}
	m.Message = msg
	return m, nil
}

// promptBlocked reports whether the service refused the prompt outright: no
// candidates come back and the reason is reported through PromptFeedback.
// Serving this as a blocked response is a deliberate divergence from the JS
// plugin, which throws FAILED_PRECONDITION on every zero-candidate response:
// the finish reason and message carry why the prompt was refused, where the
// error names only the absence of candidates.
func promptBlocked(resp *genai.GenerateContentResponse) bool {
	fb := resp.PromptFeedback
	return fb != nil && fb.BlockReason != "" && fb.BlockReason != genai.BlockedReasonUnspecified
}

// translateResponse translates from a genai.GenerateContentResponse to a genkit.ModelResponse.
func translateResponse(resp *genai.GenerateContentResponse) (*genkit.ModelResponse, error) {
	var r *genkit.ModelResponse
	var err error

	switch {
	case len(resp.Candidates) > 0:
		r, err = translateCandidate(resp.Candidates[0])
		if err != nil {
			return nil, err
		}
	case promptBlocked(resp):
		msg := resp.PromptFeedback.BlockReasonMessage
		if msg == "" {
			msg = fmt.Sprintf("prompt blocked: %s", resp.PromptFeedback.BlockReason)
		}
		r = &genkit.ModelResponse{
			FinishReason:  genkit.FinishReasonBlocked,
			FinishMessage: msg,
			Message:       &genkit.Message{Role: genkit.RoleModel},
		}
	default:
		return nil, status.Errorf(status.ErrInternal, "model returned no candidates")
	}

	if r.Usage == nil {
		r.Usage = &genkit.GenerationUsage{}
	}

	// populate "custom" with plugin custom information
	custom := make(map[string]any)
	custom["candidates"] = resp.Candidates
	if resp.PromptFeedback != nil {
		custom["promptFeedback"] = resp.PromptFeedback
	}

	if u := resp.UsageMetadata; u != nil {
		// Tool results fed back to the model, as code execution and search
		// do, are input that Gemini counts apart from the prompt and bills
		// as input. Its total adds them in, and so does InputTokens.
		r.Usage.InputTokens = int(u.PromptTokenCount) + int(u.ToolUsePromptTokenCount)
		r.Usage.OutputTokens = int(u.CandidatesTokenCount)
		r.Usage.ThoughtsTokens = int(u.ThoughtsTokenCount)
		r.Usage.CachedContentTokens = int(u.CachedContentTokenCount)
		r.Usage.TotalTokens = int(u.TotalTokenCount)
		if r.Usage.TotalTokens == 0 {
			r.Usage.TotalTokens = r.Usage.InputTokens + r.Usage.OutputTokens + r.Usage.ThoughtsTokens
		}
		custom["usageMetadata"] = resp.UsageMetadata
	}

	r.Raw = custom
	return r, nil
}

// toGeminiParts converts a slice of [genkit.Part] to a slice of [genai.Part].
func toGeminiParts(parts []*genkit.Part) ([]*genai.Part, error) {
	return toGeminiPartsWithOptions(parts, geminiPartOptions{sameProvider: true})
}

func toGeminiPartsWithOptions(parts []*genkit.Part, opts geminiPartOptions) ([]*genai.Part, error) {
	res := make([]*genai.Part, 0, len(parts))
	addedSkipSig := false
	for _, p := range parts {
		if p == nil {
			continue
		}
		// A step an Interactions model's server ran itself (a search, a
		// Maps lookup, an MCP call) has no generateContent form: that API
		// keeps its own server-side tool use out of the history. Code
		// execution steps also carry their generateContent fields and are
		// sent as those.
		if isInteractionOnlyStep(p) {
			continue
		}
		// Foreign provider-executed steps, custom blocks (e.g. Anthropic
		// redactedThinking), and signature-only foreign reasoning parts have no
		// valid representation on this backend.
		if !opts.sameProvider {
			if p.ToolRequest.IsProviderExecuted() || p.ToolResponse.IsProviderExecuted() || p.IsCustom() {
				continue
			}
			if p.IsReasoning() && p.Reasoning == "" {
				continue
			}
		}
		part, err := toGeminiPartWithOptions(p, opts.sameProvider)
		if err != nil {
			return nil, err
		}
		if opts.skipSigOnCalls && !addedSkipSig && part.FunctionCall != nil && len(part.ThoughtSignature) == 0 {
			part.ThoughtSignature = skipThoughtSignatureValidator
			addedSkipSig = true
		}
		res = append(res, part)
	}
	return res, nil
}

// isInteractionOnlyStep reports whether p is a server-side Interactions step
// with no generateContent equivalent.
func isInteractionOnlyStep(p *genkit.Part) bool {
	if ToExecutableCode(p) != nil || ToCodeExecutionResult(p) != nil {
		return false
	}
	if (p.ToolRequest.IsProviderExecuted() || p.ToolResponse.IsProviderExecuted()) && p.Metadata != nil {
		if _, ok := p.Metadata[interactionStepKey]; ok {
			return true
		}
	}
	if p.IsCustom() && p.Custom != nil {
		if _, ok := p.Custom[interactionStepKey]; ok {
			return true
		}
	}
	return false
}

// toGeminiPart converts a [genkit.Part] to a [genai.Part].
func toGeminiPart(p *genkit.Part) (*genai.Part, error) {
	return toGeminiPartWithOptions(p, true)
}

func toGeminiPartWithOptions(p *genkit.Part, sameProvider bool) (*genai.Part, error) {
	var gp *genai.Part
	switch {
	case p.IsReasoning():
		gp = genai.NewPartFromText(p.Reasoning)
		gp.Thought = true
	case p.IsText():
		gp = genai.NewPartFromText(p.Text)
	case p.IsMedia():
		if p.Media == nil {
			return nil, status.Errorf(status.ErrInvalidArgument, "media part has no media")
		}
		if p.Media.IsInline() {
			contentType, data, err := p.Media.Bytes()
			if err != nil {
				return nil, err
			}
			gp = genai.NewPartFromBytes(data, contentType)
		} else {
			gp = genai.NewPartFromURI(p.Media.URL, p.Media.ContentType)
		}
	case p.IsData():
		contentType, data, err := p.InlineData()
		if err != nil {
			return nil, err
		}
		gp = genai.NewPartFromBytes(data, contentType)
	case p.IsToolResponse():
		if cr := ToCodeExecutionResult(p); cr != nil {
			gp = genai.NewPartFromCodeExecutionResult(genai.Outcome(cr.Outcome), cr.Output)
		} else if p.ToolResponse.IsProviderExecuted() {
			respMap, ok := p.ToolResponse.Output.(map[string]any)
			if !ok && p.ToolResponse.Output != nil {
				respMap = map[string]any{"result": p.ToolResponse.Output}
			}
			gp = &genai.Part{
				ToolResponse: &genai.ToolResponse{
					ID:       p.ToolResponse.Ref,
					ToolType: genai.ToolType(p.ToolResponse.Name),
					Response: respMap,
				},
			}
		} else {
			var err error
			if gp, err = toGeminiFunctionResponse(p.ToolResponse); err != nil {
				return nil, err
			}
		}
	case p.IsToolRequest():
		if ec := ToExecutableCode(p); ec != nil {
			gp = genai.NewPartFromExecutableCode(ec.Code, genai.Language(ec.Language))
		} else if p.ToolRequest.IsProviderExecuted() {
			args, ok := p.ToolRequest.Input.(map[string]any)
			if !ok && p.ToolRequest.Input != nil {
				args = map[string]any{"input": p.ToolRequest.Input}
			}
			gp = &genai.Part{
				ToolCall: &genai.ToolCall{
					ID:       p.ToolRequest.Ref,
					ToolType: genai.ToolType(p.ToolRequest.Name),
					Args:     args,
				},
			}
		} else {
			toolReq := p.ToolRequest
			var input map[string]any
			if m, ok := toolReq.Input.(map[string]any); ok {
				input = m
			} else {
				input = map[string]any{
					"input": toolReq.Input,
				}
			}
			gp = genai.NewPartFromFunctionCall(toolReq.Name, input)
			if toolReq.Ref != "" {
				gp.FunctionCall.ID = toolReq.Ref
			}
		}
	case p.IsCustom():
		// Legacy custom code execution parts from persisted sessions.
		if ec := ToExecutableCode(p); ec != nil {
			gp = genai.NewPartFromExecutableCode(ec.Code, genai.Language(ec.Language))
		} else if cr := ToCodeExecutionResult(p); cr != nil {
			gp = genai.NewPartFromCodeExecutionResult(genai.Outcome(cr.Outcome), cr.Output)
		} else {
			return nil, status.Errorf(status.ErrInvalidArgument, "unknown custom part in the request: %v", p.Custom)
		}
	default:
		return nil, status.Errorf(status.ErrInvalidArgument, "unknown part kind %d in the request", p.Kind)
	}

	if sameProvider {
		if sig := partSignatureBytes(p); len(sig) > 0 {
			gp.ThoughtSignature = sig
		}
	}

	return gp, nil
}

// encodeThoughtSignature encodes raw Gemini thought signature bytes as base64.
func encodeThoughtSignature(sig []byte) string {
	if len(sig) == 0 {
		return ""
	}
	return base64.StdEncoding.EncodeToString(sig)
}

// partSignatureBytes extracts Gemini thought signature bytes from p.Signature,
// falling back to legacy Metadata["signature"] for hand-assembled parts.
func partSignatureBytes(p *genkit.Part) []byte {
	if p.Signature != "" {
		decoded, err := base64.StdEncoding.DecodeString(p.Signature)
		if err != nil {
			return nil
		}
		return decoded
	}
	if p.Metadata == nil {
		return nil
	}
	switch sig := p.Metadata["signature"].(type) {
	case []byte:
		return sig
	case string:
		decoded, err := base64.StdEncoding.DecodeString(sig)
		if err != nil {
			return nil
		}
		return decoded
	}
	return nil
}

// maxDownloadBytes caps the media Gemini models download for a request.
const maxDownloadBytes = 20 << 20

// geminiFetchedHosts are the hosts whose media URLs Gemini fetches itself.
var geminiFetchedHosts = []string{
	"generativelanguage.googleapis.com",
	"www.youtube.com", "youtube.com", "youtu.be",
}

// needsDownload reports whether Gemini needs part's media downloaded for it.
func needsDownload(part *genkit.Part) bool {
	if part == nil || part.Media == nil {
		return false
	}
	u, err := url.Parse(part.Media.URL)
	if err != nil {
		return true
	}
	return !slices.Contains(geminiFetchedHosts, u.Hostname())
}
