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

package googlegenai

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/url"
	"reflect"
	"slices"
	"strings"

	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/status"
	"google.golang.org/genai"
	gi "google.golang.org/genai/interactions/models/interactions"
	"google.golang.org/genai/interactions/models/operations"
)

const (
	// interactionIDKey is the model message metadata key that carries the ID
	// of the stored interaction the message came from. The next request with
	// Store set continues that interaction. The JS plugin uses the same key,
	// so a history serialized by either SDK continues in the other.
	interactionIDKey = "interactionId"

	// interactionStepKey is the custom part key that holds an Interactions
	// step the server ran itself (Google Search, code execution, URL context,
	// MCP and the like). The step is sent back as it came, so the model sees
	// its own tool use when the history is resent.
	interactionStepKey = "interactionStep"
)

// unsupportedInteractionsField returns the name of the first field in c that
// the Interactions API has no equivalent for, or "" when there is none.
func unsupportedInteractionsField(c *genai.GenerateContentConfig) string {
	switch {
	case c.TopK != nil:
		return "TopK"
	case c.CandidateCount > 1:
		return "CandidateCount"
	case c.ResponseLogprobs:
		return "ResponseLogprobs"
	case c.Logprobs != nil:
		return "Logprobs"
	case c.PresencePenalty != nil:
		return "PresencePenalty"
	case c.FrequencyPenalty != nil:
		return "FrequencyPenalty"
	case c.RoutingConfig != nil:
		return "RoutingConfig"
	case c.ModelSelectionConfig != nil:
		return "ModelSelectionConfig"
	case c.MediaResolution != "":
		return "MediaResolution"
	case c.AudioTimestamp:
		return "AudioTimestamp"
	case c.EnableEnhancedCivicAnswers != nil:
		return "EnableEnhancedCivicAnswers"
	case c.ModelArmorConfig != nil:
		return "ModelArmorConfig"
	case c.GenerationOutputConfig != nil:
		return "GenerationOutputConfig"
	case c.AudioTranscriptionConfig != nil:
		return "AudioTranscriptionConfig"
	case len(c.ContinuationToken) > 0:
		return "ContinuationToken"
	case c.AutomaticContinuation != nil:
		return "AutomaticContinuation"
	}
	if tc := c.ThinkingConfig; tc != nil && tc.ThinkingBudget != nil {
		return "ThinkingConfig.ThinkingBudget"
	}
	if ic := c.ImageConfig; ic != nil {
		switch {
		case ic.PersonGeneration != "":
			return "ImageConfig.PersonGeneration"
		case ic.ProminentPeople != "":
			return "ImageConfig.ProminentPeople"
		case ic.OutputCompressionQuality != nil:
			return "ImageConfig.OutputCompressionQuality"
		case ic.ImageOutputOptions != nil:
			return "ImageConfig.ImageOutputOptions"
		}
	}
	if sc := c.SpeechConfig; sc != nil {
		if sc.VoiceConfig != nil && sc.VoiceConfig.ReplicatedVoiceConfig != nil {
			return "SpeechConfig.VoiceConfig.ReplicatedVoiceConfig"
		}
		if m := sc.MultiSpeakerVoiceConfig; m != nil {
			for _, s := range m.SpeakerVoiceConfigs {
				if s != nil && s.VoiceConfig != nil && s.VoiceConfig.ReplicatedVoiceConfig != nil {
					return "SpeechConfig.MultiSpeakerVoiceConfig.SpeakerVoiceConfigs.VoiceConfig.ReplicatedVoiceConfig"
				}
			}
		}
	}
	if tc := c.ToolConfig; tc != nil && tc.RetrievalConfig != nil && tc.RetrievalConfig.LanguageCode != "" {
		return "ToolConfig.RetrievalConfig.LanguageCode"
	}
	if h := c.HTTPOptions; h != nil {
		// The Interactions client is built once, from the plugin's client
		// config; a request can only bound its own duration.
		switch {
		case h.BaseURL != "":
			return "HTTPOptions.BaseURL"
		case h.BaseURLResourceScope != "":
			return "HTTPOptions.BaseURLResourceScope"
		case h.APIVersion != "":
			return "HTTPOptions.APIVersion"
		case len(h.Headers) > 0:
			return "HTTPOptions.Headers"
		case len(h.ExtraBody) > 0:
			return "HTTPOptions.ExtraBody"
		case h.ExtrasRequestProvider != nil:
			return "HTTPOptions.ExtrasRequestProvider"
		case h.RetryOptions != nil:
			return "HTTPOptions.RetryOptions"
		}
	}
	return ""
}

// errUnsupportedInteractionsField reports a config field the Interactions API
// cannot express. Dropping it would change the output without a word, so the
// request fails and names the way out.
func errUnsupportedInteractionsField(field string) error {
	return status.Errorf(status.ErrInvalidArgument,
		"config field %s is not supported by the Interactions API; remove it, or set UseGenerateContent on the plugin to serve Gemini models through generateContent", field)
}

// toInteractionRequest builds the Interactions API request body for a Genkit
// model request, along with the per-request SDK options. cfg is the request's
// own copy of its config and is read, never amended.
func toInteractionRequest(model string, input *genkit.ModelRequest, cfg *genai.GenerateContentConfig) (*gi.CreateModelInteraction, []operations.Option, error) {
	return toInteractionRequestForProvider("", model, input, cfg)
}

func toInteractionRequestForProvider(provider, model string, input *genkit.ModelRequest, cfg *genai.GenerateContentConfig) (*gi.CreateModelInteraction, []operations.Option, error) {
	if field := unsupportedInteractionsField(cfg); field != "" {
		return nil, nil, errUnsupportedInteractionsField(field)
	}
	if err := checkGenkitOwnedConfig(cfg); err != nil {
		return nil, nil, err
	}

	// The server stores interactions unless told otherwise. Genkit sends the
	// whole history with every request, so storing is opt-in.
	store := cfg.Store != nil && *cfg.Store
	req := &gi.CreateModelInteraction{
		Model:  gi.Model(model),
		Store:  &store,
		Labels: cfg.Labels,
	}

	msgs := input.Messages
	if store {
		var prev string
		msgs, prev = continuedMessages(msgs)
		if prev != "" {
			req.PreviousInteractionID = &prev
		}
	}

	system, err := interactionSystemInstruction(input.Messages)
	if err != nil {
		return nil, nil, err
	}
	if system != "" {
		req.SystemInstruction = &system
	}

	steps, err := toInteractionStepsForProvider(msgs, provider)
	if err != nil {
		return nil, nil, err
	}
	if len(steps) == 0 {
		return nil, nil, status.Errorf(status.ErrInvalidArgument, "at least one message is required in generate request")
	}
	in := gi.NewInteractionsInput(steps)
	req.Input = &in

	gc, err := toInteractionGenerationConfig(cfg, input)
	if err != nil {
		return nil, nil, err
	}
	req.GenerationConfig = gc

	tools, err := toInteractionTools(input.Tools, cfg)
	if err != nil {
		return nil, nil, err
	}
	req.Tools = tools

	if rf := toInteractionResponseFormat(model, cfg, input.Output); rf != nil {
		req.ResponseFormat = rf
	}

	for _, s := range cfg.SafetySettings {
		if s == nil {
			continue
		}
		setting := gi.SafetySetting{
			Type:      gi.HarmCategory(enumValue(string(s.Category), "HARM_CATEGORY_")),
			Threshold: gi.Threshold(enumValue(string(s.Threshold), "")),
		}
		if m := enumValue(string(s.Method), "HARM_BLOCK_METHOD_"); m != "" && m != "unspecified" {
			method := gi.Method(m)
			setting.Method = &method
		}
		req.SafetySettings = append(req.SafetySettings, setting)
	}

	if t := string(cfg.ServiceTier); t != "" && t != string(genai.ServiceTierUnspecified) {
		tier := gi.ServiceTier(strings.ToLower(t))
		req.ServiceTier = &tier
	}

	var opts []operations.Option
	if h := cfg.HTTPOptions; h != nil && h.Timeout != nil {
		opts = append(opts, operations.WithOperationTimeout(*h.Timeout))
	}
	return req, opts, nil
}

// enumValue converts a generateContent enum value such as
// "HARM_CATEGORY_HATE_SPEECH" into its Interactions spelling ("hate_speech").
func enumValue(v, prefix string) string {
	return strings.ToLower(strings.TrimPrefix(v, prefix))
}

// continuedMessages returns the messages to send when continuing a stored
// interaction, and the interaction to continue. The last model message that
// carries an interaction ID marks what the server already holds, so only the
// messages after it are sent. With no such message, every message is sent and
// a new interaction starts.
func continuedMessages(msgs []*genkit.Message) ([]*genkit.Message, string) {
	for i, m := range slices.Backward(msgs) {
		if m == nil || m.Role != genkit.RoleModel {
			continue
		}
		if id, _ := m.Metadata[interactionIDKey].(string); id != "" {
			return msgs[i+1:], id
		}
	}
	return msgs, ""
}

// interactionSystemInstruction joins the text of the request's system
// messages. The Interactions API takes the system instruction as plain text.
func interactionSystemInstruction(msgs []*genkit.Message) (string, error) {
	var texts []string
	for _, m := range msgs {
		if m == nil || m.Role != genkit.RoleSystem {
			continue
		}
		for _, p := range m.Content {
			if p == nil {
				continue
			}
			if !p.IsText() {
				return "", status.Errorf(status.ErrInvalidArgument, "the Interactions API accepts only text in a system message")
			}
			texts = append(texts, p.Text)
		}
	}
	return strings.Join(texts, "\n"), nil
}

// toInteractionSteps converts the non-system messages of a request into
// Interactions input steps, in order. A message's content parts become one
// user_input or model_output step; tool calls, tool results, thoughts and
// server-side tool steps each become a step of their own, at the position
// they hold in the message.
func toInteractionSteps(msgs []*genkit.Message) ([]gi.Step, error) {
	return toInteractionStepsForProvider(msgs, "")
}

func toInteractionStepsForProvider(msgs []*genkit.Message, provider string) ([]gi.Step, error) {
	var steps []gi.Step
	var execIDs codeExecutionIDs
	for _, m := range msgs {
		if m == nil || m.Role == genkit.RoleSystem {
			continue
		}
		sameProvider := sameGeminiProvider(m.Model, provider)
		var content []gi.Content
		flush := func() {
			if len(content) == 0 {
				return
			}
			if m.Role == genkit.RoleModel {
				steps = append(steps, gi.NewStep(gi.ModelOutputStep{Content: content}))
			} else {
				steps = append(steps, gi.NewStep(gi.UserInputStep{Content: content}))
			}
			content = nil
		}
		for _, p := range m.Content {
			if p == nil {
				continue
			}
			step, ok, err := toInteractionStep(p, &execIDs, sameProvider)
			if err != nil {
				return nil, err
			}
			if ok {
				flush()
				steps = append(steps, step)
				continue
			}
			c, ok, err := toInteractionContent(p)
			if err != nil {
				return nil, err
			}
			if ok {
				content = append(content, c)
			}
		}
		flush()
	}
	return steps, nil
}

// codeExecutionIDs numbers the code execution steps rebuilt from
// generateContent parts, which carry no IDs, and pairs each result with the
// call before it.
type codeExecutionIDs struct {
	n    int
	open string
}

func (c *codeExecutionIDs) call() string {
	c.n++
	c.open = fmt.Sprintf("genkit_code_execution_%d", c.n)
	return c.open
}

func (c *codeExecutionIDs) result() string {
	if c.open == "" {
		return c.call()
	}
	id := c.open
	c.open = ""
	return id
}

// toInteractionStep converts a part that stands as a step of its own. It
// reports false for parts that are content within a user or model step.
func toInteractionStep(p *genkit.Part, execIDs *codeExecutionIDs, sameProvider bool) (gi.Step, bool, error) {
	switch {
	case p.IsReasoning():
		ts := gi.ThoughtStep{}
		if p.Reasoning != "" {
			ts.Summary = []gi.ThoughtSummaryContent{gi.NewThoughtSummaryContent(gi.TextContent{Text: p.Reasoning})}
		}
		if sameProvider {
			if sig := interactionSignature(p); sig != "" {
				ts.Signature = &sig
			}
		}
		if ts.Summary == nil && ts.Signature == nil {
			return gi.Step{}, false, nil
		}
		return gi.NewStep(ts), true, nil

	case p.ToolRequest.IsProviderExecuted() || p.ToolResponse.IsProviderExecuted():
		if !sameProvider {
			return gi.Step{}, false, nil
		}
		if p.Metadata != nil {
			if raw, ok := p.Metadata[interactionStepKey]; ok {
				b, err := json.Marshal(raw)
				if err != nil {
					return gi.Step{}, false, status.Errorf(status.ErrInvalidArgument, "encoding an interaction step: %v", err)
				}
				return gi.NewStepUnknown(b), true, nil
			}
		}
		if ec := ToExecutableCode(p); ec != nil {
			args := gi.CodeExecutionCallArguments{Code: &ec.Code}
			if ec.Language != "" {
				lang := gi.Language(strings.ToLower(ec.Language))
				args.Language = &lang
			}
			return gi.NewStep(gi.CodeExecutionCallStep{ID: execIDs.call(), Arguments: args}), true, nil
		}
		if cr := ToCodeExecutionResult(p); cr != nil {
			r := gi.CodeExecutionResultStep{CallID: execIDs.result(), Result: gi.NewCodeExecutionResultStepResult(cr.Output)}
			if cr.Outcome != "" && cr.Outcome != string(genai.OutcomeOK) {
				isErr := true
				r.IsError = &isErr
			}
			return gi.NewStep(r), true, nil
		}
		return gi.Step{}, false, nil

	case p.IsToolRequest():
		tr := p.ToolRequest
		args, ok := tr.Input.(map[string]any)
		if !ok && tr.Input != nil {
			args = map[string]any{"input": tr.Input}
		}
		if args == nil {
			args = map[string]any{}
		}
		return gi.NewStep(gi.FunctionCallStep{ID: tr.Ref, Name: tr.Name, Arguments: args}), true, nil

	case p.IsToolResponse():
		result, err := toInteractionFunctionResult(p.ToolResponse)
		if err != nil {
			return gi.Step{}, false, err
		}
		name := p.ToolResponse.Name
		step := gi.FunctionResultStep{CallID: p.ToolResponse.Ref, Name: &name, Result: result}
		if p.ToolResponse.IsError() {
			isErr := true
			step.IsError = &isErr
		}
		return gi.NewStep(step), true, nil

	case p.IsCustom():
		if !sameProvider {
			return gi.Step{}, false, nil
		}
		raw, ok := p.Custom[interactionStepKey]
		if !ok {
			// Legacy custom code execution parts from persisted sessions.
			if ec := ToExecutableCode(p); ec != nil {
				args := gi.CodeExecutionCallArguments{Code: &ec.Code}
				if ec.Language != "" {
					lang := gi.Language(strings.ToLower(ec.Language))
					args.Language = &lang
				}
				return gi.NewStep(gi.CodeExecutionCallStep{ID: execIDs.call(), Arguments: args}), true, nil
			}
			if cr := ToCodeExecutionResult(p); cr != nil {
				r := gi.CodeExecutionResultStep{CallID: execIDs.result(), Result: gi.NewCodeExecutionResultStepResult(cr.Output)}
				if cr.Outcome != "" && cr.Outcome != string(genai.OutcomeOK) {
					isErr := true
					r.IsError = &isErr
				}
				return gi.NewStep(r), true, nil
			}
			return gi.Step{}, false, status.Errorf(status.ErrInvalidArgument, "the Interactions API cannot take this custom part: %v", p.Custom)
		}
		b, err := json.Marshal(raw)
		if err != nil {
			return gi.Step{}, false, status.Errorf(status.ErrInvalidArgument, "encoding an interaction step: %v", err)
		}
		// The step is sent as it came from the server: decoding it into the
		// SDK types would drop the fields they do not model.
		return gi.NewStepUnknown(b), true, nil
	}
	return gi.Step{}, false, nil
}

// toInteractionFunctionResult converts a tool's output into a function result.
// Multipart output becomes a list of content blocks, its text joined into one
// leading block: Vertex AI reads a JSON-shaped text block as the whole result
// and drops the text blocks after it.
func toInteractionFunctionResult(tr *genkit.ToolResponse) (gi.FunctionResultStepResultUnion, error) {
	if len(tr.Content) > 0 {
		var texts []string
		if tr.Output != nil {
			s, ok := tr.Output.(string)
			if !ok {
				b, err := json.Marshal(tr.Output)
				if err != nil {
					return gi.FunctionResultStepResultUnion{}, status.Errorf(status.ErrInvalidArgument, "encoding the output of tool %q: %v", tr.Name, err)
				}
				s = string(b)
			}
			texts = append(texts, s)
		}
		var media []gi.FunctionResultSubcontent
		for _, p := range tr.Content {
			if p.IsText() {
				texts = append(texts, p.Text)
				continue
			}
			c, ok, err := toInteractionContent(p)
			if err != nil {
				return gi.FunctionResultStepResultUnion{}, err
			}
			if !ok {
				continue
			}
			sub, err := toFunctionResultSubcontent(c)
			if err != nil {
				return gi.FunctionResultStepResultUnion{}, err
			}
			media = append(media, sub)
		}
		var subs []gi.FunctionResultSubcontent
		if len(texts) > 0 {
			subs = append(subs, gi.NewFunctionResultSubcontent(gi.TextContent{Text: strings.Join(texts, "\n\n")}))
		}
		return gi.NewFunctionResultStepResultUnion(append(subs, media...)), nil
	}

	switch out := tr.Output.(type) {
	case string:
		return gi.NewFunctionResultStepResultUnion(out), nil
	case map[string]any:
		return rawFunctionResult(tr.Name, out)
	default:
		// The API takes an object, a string or content blocks; wrap anything
		// else, as the generateContent path does.
		return rawFunctionResult(tr.Name, map[string]any{"result": out})
	}
}

// rawFunctionResult sends an object result. The SDK models an object result
// as a struct with no fields, so it is sent as raw JSON.
func rawFunctionResult(name string, v map[string]any) (gi.FunctionResultStepResultUnion, error) {
	b, err := json.Marshal(v)
	if err != nil {
		return gi.FunctionResultStepResultUnion{}, status.Errorf(status.ErrInvalidArgument, "encoding the output of tool %q: %v", name, err)
	}
	return gi.NewFunctionResultStepResultUnionUnknown(b), nil
}

// toFunctionResultSubcontent narrows a content block to the kinds a function
// result accepts.
func toFunctionResultSubcontent(c gi.Content) (gi.FunctionResultSubcontent, error) {
	switch {
	case c.ImageContent != nil:
		return gi.NewFunctionResultSubcontent(*c.ImageContent), nil
	case c.AudioContent != nil:
		return gi.NewFunctionResultSubcontent(*c.AudioContent), nil
	case c.VideoContent != nil:
		return gi.NewFunctionResultSubcontent(*c.VideoContent), nil
	case c.DocumentContent != nil:
		return gi.NewFunctionResultSubcontent(*c.DocumentContent), nil
	case c.TextContent != nil:
		return gi.NewFunctionResultSubcontent(*c.TextContent), nil
	}
	return gi.FunctionResultSubcontent{}, status.Errorf(status.ErrInvalidArgument, "unsupported content in a tool response")
}

// toInteractionContent converts a text or media part into a content block. It
// reports false for parts that carry nothing to send, such as the empty text
// part that ends a streamed generateContent reply.
func toInteractionContent(p *genkit.Part) (gi.Content, bool, error) {
	switch {
	case p.IsText():
		if p.Text == "" {
			return gi.Content{}, false, nil
		}
		return gi.NewContent(gi.TextContent{Text: p.Text}), true, nil
	case p.IsMedia(), p.IsData():
		c, err := toInteractionMedia(p)
		return c, err == nil, err
	case p.IsReasoning(), p.ToolRequest.IsProviderExecuted(), p.ToolResponse.IsProviderExecuted(), p.IsCustom():
		// Reasoning parts with neither text nor signature and skipped
		// provider-executed/foreign custom parts carry no content block.
		return gi.Content{}, false, nil
	}
	return gi.Content{}, false, status.Errorf(status.ErrInvalidArgument, "unknown part kind %d in the request", p.Kind)
}

// youTubeHosts are the hosts whose URLs Gemini reads as video.
var youTubeHosts = []string{"www.youtube.com", "youtube.com", "youtu.be"}

// toInteractionMedia converts a media part into the content block for its
// media type: inline data for inline bytes or a data URL, a URI otherwise.
func toInteractionMedia(p *genkit.Part) (gi.Content, error) {
	var contentType string
	var data, uri *string
	if p.IsData() || (p.IsMedia() && p.Media != nil && p.Media.IsInline()) {
		ct, b, err := p.InlineData()
		if err != nil {
			return gi.Content{}, err
		}
		contentType = ct
		s := base64.StdEncoding.EncodeToString(b)
		data = &s
	} else {
		if p.Media == nil {
			return gi.Content{}, status.Errorf(status.ErrInvalidArgument, "media part has no media")
		}
		contentType = p.Media.ContentType
		u := p.Media.URL
		uri = &u
		if contentType == "" {
			if pu, err := url.Parse(u); err == nil && slices.Contains(youTubeHosts, pu.Hostname()) {
				contentType = "video/*"
			}
		}
	}
	if contentType == "" {
		var label string
		if p.Media != nil {
			label = p.Media.URL
		}
		return gi.Content{}, status.Errorf(status.ErrInvalidArgument, "media part %q has no content type", truncate(label, 64))
	}

	switch {
	case strings.HasPrefix(contentType, "image/"):
		mt := gi.ImageContentMimeType(contentType)
		return gi.NewContent(gi.ImageContent{Data: data, URI: uri, MimeType: &mt}), nil
	case strings.HasPrefix(contentType, "audio/"):
		mt := gi.AudioContentMimeType(contentType)
		return gi.NewContent(gi.AudioContent{Data: data, URI: uri, MimeType: &mt}), nil
	case contentType == "video/*":
		// A YouTube URL names no file type; the server reads the video
		// from the page.
		return gi.NewContent(gi.VideoContent{URI: uri}), nil
	case strings.HasPrefix(contentType, "video/"):
		mt := gi.VideoContentMimeType(contentType)
		return gi.NewContent(gi.VideoContent{Data: data, URI: uri, MimeType: &mt}), nil
	default:
		mt := gi.DocumentContentMimeType(contentType)
		return gi.NewContent(gi.DocumentContent{Data: data, URI: uri, MimeType: &mt}), nil
	}
}

// truncate shortens s to at most n bytes for an error message, so a data URL
// does not fill the error.
func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "..."
}

// interactionSignature returns the thought signature of p as the string the
// Interactions API takes, falling back to legacy Metadata["signature"].
func interactionSignature(p *genkit.Part) string {
	if p.Signature != "" {
		return p.Signature
	}
	if p.Metadata == nil {
		return ""
	}
	switch sig := p.Metadata["signature"].(type) {
	case string:
		return sig
	case []byte:
		return base64.StdEncoding.EncodeToString(sig)
	}
	return ""
}

// toInteractionGenerationConfig converts the sampling, thinking, speech and
// tool-choice settings of a request.
func toInteractionGenerationConfig(c *genai.GenerateContentConfig, input *genkit.ModelRequest) (*gi.GenerationConfig, error) {
	gc := gi.GenerationConfig{
		Temperature:   c.Temperature,
		TopP:          c.TopP,
		StopSequences: c.StopSequences,
	}
	if c.MaxOutputTokens > 0 {
		n := int(c.MaxOutputTokens)
		gc.MaxOutputTokens = &n
	}
	if c.Seed != nil {
		n := int(*c.Seed)
		gc.Seed = &n
	}
	if tc := c.ThinkingConfig; tc != nil {
		if l := tc.ThinkingLevel; l != "" && l != genai.ThinkingLevelUnspecified {
			level := gi.ThinkingLevel(strings.ToLower(string(l)))
			gc.ThinkingLevel = &level
		}
		if tc.IncludeThoughts {
			s := gi.ThinkingSummariesAuto
			gc.ThinkingSummaries = &s
		}
	}
	if sc := toInteractionSpeechConfig(c.SpeechConfig); sc != nil {
		gc.SpeechConfig = sc
	}

	choice, err := toInteractionToolChoice(c.ToolConfig, input)
	if err != nil {
		return nil, err
	}
	gc.ToolChoice = choice

	if reflect.ValueOf(gc).IsZero() {
		return nil, nil
	}
	return &gc, nil
}

// toInteractionSpeechConfig converts the voices of a speech config: one voice,
// or one per speaker.
func toInteractionSpeechConfig(sc *genai.SpeechConfig) *gi.SpeechConfigUnion {
	if sc == nil {
		return nil
	}
	voiceName := func(vc *genai.VoiceConfig) *string {
		if vc == nil {
			return nil
		}
		if vc.PrebuiltVoiceConfig != nil && vc.PrebuiltVoiceConfig.VoiceName != "" {
			return &vc.PrebuiltVoiceConfig.VoiceName
		}
		if vc.Voice != "" {
			return &vc.Voice
		}
		return nil
	}
	var lang *string
	if sc.LanguageCode != "" {
		lang = &sc.LanguageCode
	}
	var speakers []gi.SpeechConfig
	if m := sc.MultiSpeakerVoiceConfig; m != nil {
		for _, s := range m.SpeakerVoiceConfigs {
			if s == nil {
				continue
			}
			speakers = append(speakers, gi.SpeechConfig{Speaker: &s.Speaker, Voice: voiceName(s.VoiceConfig), Language: lang})
		}
	} else if v := voiceName(sc.VoiceConfig); v != nil || lang != nil {
		speakers = append(speakers, gi.SpeechConfig{Voice: v, Language: lang})
	}
	if len(speakers) == 0 {
		return nil
	}
	u := gi.NewSpeechConfigUnion(speakers)
	return &u
}

// toInteractionToolChoice converts the function-calling mode. The config's
// FunctionCallingConfig wins over the request's tool choice, as it does on
// the generateContent path.
func toInteractionToolChoice(tc *genai.ToolConfig, input *genkit.ModelRequest) (*gi.ToolChoice, error) {
	if tc != nil && tc.FunctionCallingConfig != nil {
		fc := tc.FunctionCallingConfig
		mode := enumValue(string(fc.Mode), "")
		if mode == "mode_unspecified" {
			mode = ""
		}
		if len(fc.AllowedFunctionNames) > 0 {
			if mode != "any" && mode != "validated" {
				return nil, status.Errorf(status.ErrInvalidArgument, "ToolConfig.FunctionCallingConfig.AllowedFunctionNames needs Mode ANY or VALIDATED on the Interactions API")
			}
			m := gi.ToolChoiceType(mode)
			choice := gi.NewToolChoice(gi.ToolChoiceConfig{AllowedTools: &gi.AllowedTools{Mode: &m, Tools: fc.AllowedFunctionNames}})
			return &choice, nil
		}
		if mode != "" {
			choice := gi.NewToolChoice(gi.ToolChoiceType(mode))
			return &choice, nil
		}
		return nil, nil
	}
	if len(input.Tools) == 0 {
		return nil, nil
	}
	var t gi.ToolChoiceType
	switch input.ToolChoice {
	case "":
		return nil, nil
	case genkit.ToolChoiceAuto:
		t = gi.ToolChoiceTypeAuto
	case genkit.ToolChoiceRequired:
		t = gi.ToolChoiceTypeAny
	case genkit.ToolChoiceNone:
		t = gi.ToolChoiceTypeNone
	default:
		return nil, status.Errorf(status.ErrInvalidArgument, "tool choice mode %q not supported", input.ToolChoice)
	}
	choice := gi.NewToolChoice(t)
	return &choice, nil
}

// toInteractionTools converts the request's function tools and the config's
// built-in tools.
func toInteractionTools(defs []*genkit.ToolDefinition, c *genai.GenerateContentConfig) ([]gi.Tool, error) {
	var tools []gi.Tool
	for _, d := range defs {
		if !validToolName(d.Name) {
			return nil, status.Errorf(status.ErrInvalidArgument, `invalid tool name: %q, must start with a letter or an underscore, must be alphanumeric, underscores, dots or dashes with a max length of 64 chars`, d.Name)
		}
		name, desc := d.Name, d.Description
		fn := gi.Function{Name: &name, Description: &desc}
		if d.InputSchema != nil {
			fn.Parameters = cleanInteractionSchema(d.InputSchema)
		}
		tools = append(tools, gi.NewTool(fn))
	}

	var latLng *genai.LatLng
	if tc := c.ToolConfig; tc != nil && tc.RetrievalConfig != nil {
		latLng = tc.RetrievalConfig.LatLng
	}
	usedLatLng := false
	for _, t := range c.Tools {
		if t == nil {
			continue
		}
		converted, usesLatLng, err := toInteractionBuiltInTools(t, latLng)
		if err != nil {
			return nil, err
		}
		usedLatLng = usedLatLng || usesLatLng
		tools = append(tools, converted...)
	}
	if latLng != nil && !usedLatLng {
		return nil, status.Errorf(status.ErrInvalidArgument, "ToolConfig.RetrievalConfig.LatLng needs a GoogleMaps tool on the Interactions API")
	}
	return tools, nil
}

// toInteractionBuiltInTools converts one config tool, which may enable several
// built-in tools at once. It reports whether a Google Maps tool took latLng.
func toInteractionBuiltInTools(t *genai.Tool, latLng *genai.LatLng) ([]gi.Tool, bool, error) {
	switch {
	case t.Retrieval != nil:
		return nil, false, errUnsupportedInteractionsField("Tools.Retrieval")
	case t.EnterpriseWebSearch != nil:
		return nil, false, errUnsupportedInteractionsField("Tools.EnterpriseWebSearch")
	case t.ExaAISearch != nil:
		return nil, false, errUnsupportedInteractionsField("Tools.ExaAISearch")
	case t.ParallelAISearch != nil:
		return nil, false, errUnsupportedInteractionsField("Tools.ParallelAISearch")
	}

	var tools []gi.Tool
	usedLatLng := false
	if gs := t.GoogleSearch; gs != nil {
		switch {
		case len(gs.ExcludeDomains) > 0:
			return nil, false, errUnsupportedInteractionsField("Tools.GoogleSearch.ExcludeDomains")
		case gs.TimeRangeFilter != nil:
			return nil, false, errUnsupportedInteractionsField("Tools.GoogleSearch.TimeRangeFilter")
		case gs.BlockingConfidence != "":
			return nil, false, errUnsupportedInteractionsField("Tools.GoogleSearch.BlockingConfidence")
		}
		var g gi.GoogleSearch
		if st := gs.SearchTypes; st != nil {
			if st.WebSearch != nil {
				g.SearchTypes = append(g.SearchTypes, gi.GoogleSearchSearchTypeWebSearch)
			}
			if st.ImageSearch != nil {
				g.SearchTypes = append(g.SearchTypes, gi.GoogleSearchSearchTypeImageSearch)
			}
		}
		tools = append(tools, gi.NewTool(g))
	}
	if gsr := t.GoogleSearchRetrieval; gsr != nil {
		// The legacy grounding tool is Google Search on the Interactions
		// API, which has no dynamic retrieval threshold.
		if gsr.DynamicRetrievalConfig != nil {
			return nil, false, errUnsupportedInteractionsField("Tools.GoogleSearchRetrieval.DynamicRetrievalConfig")
		}
		tools = append(tools, gi.NewTool(gi.GoogleSearch{}))
	}
	if t.CodeExecution != nil {
		tools = append(tools, gi.NewTool(gi.CodeExecution{}))
	}
	if t.URLContext != nil {
		tools = append(tools, gi.NewTool(gi.URLContext{}))
	}
	if fs := t.FileSearch; fs != nil {
		f := gi.FileSearch{FileSearchStoreNames: fs.FileSearchStoreNames}
		if fs.TopK != nil {
			k := int(*fs.TopK)
			f.TopK = &k
		}
		if fs.MetadataFilter != "" {
			f.MetadataFilter = &fs.MetadataFilter
		}
		tools = append(tools, gi.NewTool(f))
	}
	if gm := t.GoogleMaps; gm != nil {
		switch {
		case gm.AuthConfig != nil:
			return nil, false, errUnsupportedInteractionsField("Tools.GoogleMaps.AuthConfig")
		case gm.GroundingTypes != nil:
			return nil, false, errUnsupportedInteractionsField("Tools.GoogleMaps.GroundingTypes")
		}
		m := gi.GoogleMaps{EnableWidget: gm.EnableWidget}
		if latLng != nil {
			// The Interactions API takes the user's location on the Maps
			// tool rather than in a retrieval config.
			m.Latitude, m.Longitude = latLng.Latitude, latLng.Longitude
			usedLatLng = true
		}
		tools = append(tools, gi.NewTool(m))
	}
	if cu := t.ComputerUse; cu != nil {
		c := gi.ComputerUse{
			ExcludedPredefinedFunctions:    cu.ExcludedPredefinedFunctions,
			EnablePromptInjectionDetection: cu.EnablePromptInjectionDetection,
		}
		if e := enumValue(string(cu.Environment), "ENVIRONMENT_"); e != "" && e != "unspecified" {
			env := gi.EnvironmentEnum(e)
			c.Environment = &env
		}
		for _, p := range cu.DisabledSafetyPolicies {
			c.DisabledSafetyPolicies = append(c.DisabledSafetyPolicies, gi.DisabledSafetyPolicy(enumValue(string(p), "")))
		}
		tools = append(tools, gi.NewTool(c))
	}
	for _, s := range t.MCPServers {
		if s == nil {
			continue
		}
		m := gi.MCPServer{Name: &s.Name}
		if tr := s.StreamableHTTPTransport; tr != nil {
			if tr.Timeout != 0 || tr.SseReadTimeout != 0 || tr.TerminateOnClose != nil {
				return nil, false, errUnsupportedInteractionsField("Tools.MCPServers.StreamableHTTPTransport timeouts")
			}
			m.URL = &tr.URL
			m.Headers = tr.Headers
		}
		tools = append(tools, gi.NewTool(m))
	}
	return tools, usedLatLng, nil
}

// cleanInteractionSchema prepares a Genkit JSON schema for the Interactions
// API: it drops the keywords the API rejects and narrows a nullable type
// (["string", "null"]) to the type it allows.
func cleanInteractionSchema(schema map[string]any) map[string]any {
	out := make(map[string]any, len(schema))
	for k, v := range schema {
		switch k {
		case "$schema", "additionalProperties":
			continue
		case "type":
			// JSON decoding gives []any; a schema built in Go can hold []string.
			if types := castToStringArray(v); len(types) > 0 {
				for _, t := range types {
					if t != "null" {
						v = t
						break
					}
				}
			}
		}
		out[k] = cleanSchemaValue(v)
	}
	return out
}

func cleanSchemaValue(v any) any {
	switch v := v.(type) {
	case map[string]any:
		return cleanInteractionSchema(v)
	case []any:
		out := make([]any, len(v))
		for i, e := range v {
			out[i] = cleanSchemaValue(e)
		}
		return out
	case []map[string]any:
		// A schema built in Go can hold subschema lists (anyOf) of this type.
		out := make([]any, len(v))
		for i, e := range v {
			out[i] = cleanInteractionSchema(e)
		}
		return out
	}
	return v
}

// toInteractionResponseFormat converts the requested output: the response
// modalities, the image settings, and the JSON schema of a structured
// output. Gemini image models default to text and image output, as on
// generateContent. Enum output is asked for as a JSON string limited to the
// enum's values; Genkit's enum parser strips the quotes.
func toInteractionResponseFormat(model string, c *genai.GenerateContentConfig, out *genkit.ModelOutputConfig) *gi.CreateModelInteractionResponseFormat {
	var formats []gi.ResponseFormat
	seen := map[string]int{}
	add := func(kind string, f gi.ResponseFormat) {
		if i, ok := seen[kind]; ok {
			formats[i] = f
			return
		}
		seen[kind] = len(formats)
		formats = append(formats, f)
	}
	modalities := c.ResponseModalities
	if len(modalities) == 0 && isImageModelName(model) {
		modalities = []string{string(genai.ModalityText), string(genai.ModalityImage)}
	}
	for _, m := range modalities {
		switch kind := strings.ToLower(m); kind {
		case "text":
			add(kind, gi.NewResponseFormat(gi.TextResponseFormat{}))
		case "image":
			add(kind, gi.NewResponseFormat(gi.ImageResponseFormat{}))
		case "audio":
			add(kind, gi.NewResponseFormat(gi.AudioResponseFormat{}))
		}
	}
	if ic := c.ImageConfig; ic != nil && (ic.AspectRatio != "" || ic.ImageSize != "" || ic.OutputMIMEType != "") {
		f := gi.ImageResponseFormat{}
		if ic.AspectRatio != "" {
			v := gi.ImageResponseFormatAspectRatio(ic.AspectRatio)
			f.AspectRatio = &v
		}
		if ic.ImageSize != "" {
			v := gi.ImageResponseFormatImageSize(ic.ImageSize)
			f.ImageSize = &v
		}
		if ic.OutputMIMEType != "" {
			v := gi.ImageResponseFormatMimeType(ic.OutputMIMEType)
			f.MimeType = &v
		}
		add("image", gi.NewResponseFormat(f))
	}
	if out != nil && out.Constrained && out.Schema != nil &&
		(out.Format == genkit.OutputFormatJSON || out.ContentType == "application/json" || isEnumOutput(out)) {
		mt := gi.TextResponseFormatMimeTypeApplicationJSON
		add("text", gi.NewResponseFormat(gi.TextResponseFormat{MimeType: &mt, Schema: out.Schema}))
	}

	switch len(formats) {
	case 0:
		return nil
	case 1:
		f := gi.NewCreateModelInteractionResponseFormat(formats[0])
		return &f
	default:
		f := gi.NewCreateModelInteractionResponseFormat(formats)
		return &f
	}
}
