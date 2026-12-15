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
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"strings"

	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/status"
	"google.golang.org/genai"
	"google.golang.org/genai/interactions/models/apierrors"
	gi "google.golang.org/genai/interactions/models/interactions"
	"google.golang.org/genai/interactions/models/operations"
)

// generateInteraction serves a Gemini model request through the Interactions
// API (https://ai.google.dev/gemini-api/docs/interactions).
func generateInteraction(
	ctx context.Context,
	client *genai.Client,
	model string,
	input *genkit.ModelRequest,
	config *genai.GenerateContentConfig,
	cb genkit.ModelStreamCallback,
) (*genkit.ModelResponse, error) {
	body, opts, err := toInteractionRequest(model, input, config)
	if err != nil {
		return nil, err
	}
	cc := client.ClientConfig()
	// Labels are a Vertex AI feature. Google AI rejects them with an error
	// that asks for another API version, which does not help.
	if len(body.Labels) > 0 && cc.Backend != genai.BackendVertexAI {
		return nil, status.Errorf(status.ErrInvalidArgument, "config field Labels is supported only on Vertex AI")
	}
	stream := cb != nil
	body.Stream = &stream

	baseURL := cc.HTTPOptions.BaseURL
	res, err := client.Interactions.Create(ctx, operations.CreateInteractionRequest{
		Body: operations.NewCreateInteractionRequestBody(*body),
	}, opts...)
	if err != nil {
		return nil, wrapInteractionsError(err, baseURL)
	}

	var r *genkit.ModelResponse
	if stream {
		if res.InteractionSSEStreamEvent == nil {
			return nil, status.Errorf(status.ErrInternal, "the Interactions API answered a streaming request without a stream")
		}
		r, err = readInteractionStream(ctx, res.InteractionSSEStreamEvent, cb)
	} else {
		if res.Interaction == nil {
			return nil, status.Errorf(status.ErrInternal, "the Interactions API returned no interaction")
		}
		r, err = fromInteraction(res.Interaction, typedSteps(res.Interaction.Steps))
	}
	if err != nil {
		return nil, wrapInteractionsError(err, baseURL)
	}
	if isEnumOutput(input.Output) {
		unquoteEnumReply(r.Message)
	}
	r.Request = input
	return r, nil
}

// isEnumOutput reports whether the request asks for constrained enum output,
// which the Interactions API produces as a JSON string.
func isEnumOutput(out *genkit.ModelOutputConfig) bool {
	return out != nil && out.Constrained && out.Schema != nil &&
		(out.Format == genkit.OutputFormatEnum || out.ContentType == "text/enum")
}

// unquoteEnumReply turns a reply of one JSON string into the bare value, as
// generateContent returns it for enum output.
func unquoteEnumReply(msg *genkit.Message) {
	var text *genkit.Part
	for _, p := range msg.Content {
		if !p.IsText() {
			continue
		}
		if text != nil {
			return
		}
		text = p
	}
	var v string
	if text != nil && json.Unmarshal([]byte(strings.TrimSpace(text.Text)), &v) == nil {
		text.Text = v
	}
}

// step is one step of an interaction: the typed view the plugin reads, and
// the JSON it arrived as. A step the plugin does not interpret goes back to
// the server from raw, which keeps fields the SDK types do not model.
type step struct {
	typed gi.Step
	raw   map[string]any
}

// typedSteps pairs steps the SDK already decoded with their JSON.
func typedSteps(steps []gi.Step) []step {
	out := make([]step, 0, len(steps))
	for _, s := range steps {
		var raw map[string]any
		if b, err := json.Marshal(s); err == nil {
			_ = json.Unmarshal(b, &raw)
		}
		out = append(out, step{typed: s, raw: raw})
	}
	return out
}

// interactionBlockedCodes are the error codes of a failed interaction that
// mean the content was blocked. They come back as a blocked response, as a
// blocked generateContent candidate does, rather than as an error.
var interactionBlockedCodes = map[string]bool{
	"safety": true, "recitation": true, "language": true,
	"prohibited_content": true, "spii": true, "blocklist": true,
	"image_safety": true, "image_prohibited_content": true,
	"image_recitation": true, "image_other": true,
	"content_blocked": true, "jailbreak": true, "model_armor": true,
}

// interactionErrorStatus maps the error codes of the Interactions API to
// Genkit statuses. Generation failures the server reports after its own
// retries map to ABORTED, which retry middleware retries by default.
var interactionErrorStatus = map[string]status.Name{
	"malformed_function_call": status.Aborted,
	"unexpected_tool_call":    status.Aborted,
	"no_image":                status.Aborted,
	"service_unavailable":     status.Unavailable,
	"rate_limit_exceeded":     status.ResourceExhausted,
	"quota_exceeded":          status.ResourceExhausted,
	"invalid_request":         status.InvalidArgument,
	"parameter_unknown":       status.InvalidArgument,
	"failed_precondition":     status.FailedPrecondition,
	"out_of_range":            status.OutOfRange,
	"model_not_found":         status.NotFound,
	"not_found":               status.NotFound,
	"authentication":          status.Unauthenticated,
	"permission_denied":       status.PermissionDenied,
	"already_exists":          status.AlreadyExists,
	"aborted":                 status.Aborted,
	"cancelled":               status.Cancelled,
	"deadline_exceeded":       status.DeadlineExceeded,
	"api_error":               status.Internal,
	"unimplemented":           status.Unimplemented,
}

// normalizeInteractionCode spells an Interactions error code the way the
// code tables key it.
func normalizeInteractionCode(code string) string {
	return strings.ToLower(strings.TrimSpace(code))
}

// statusForInteractionCode returns the Genkit status for an Interactions
// error code, or "" when the code is not known.
func statusForInteractionCode(code string) status.Name {
	code = normalizeInteractionCode(code)
	if interactionBlockedCodes[code] {
		return status.FailedPrecondition
	}
	return interactionErrorStatus[code]
}

// fromInteraction converts a finished interaction into a model response.
func fromInteraction(in *gi.Interaction, steps []step) (*genkit.ModelResponse, error) {
	msg := &genkit.Message{Role: genkit.RoleModel}
	if id := deref(in.ID); id != "" {
		msg.Metadata = map[string]any{interactionIDKey: id}
	}
	r := &genkit.ModelResponse{
		Message: msg,
		Usage:   fromInteractionUsage(in.Usage),
		Raw:     in,
	}

	switch in.Status {
	case gi.InteractionStatusCompleted, gi.InteractionStatusRequiresAction:
		r.FinishReason = genkit.FinishReasonStop
	case gi.InteractionStatusIncomplete:
		r.FinishReason = genkit.FinishReasonLength
		r.FinishMessage = "interaction incomplete: the output reached its token limit"
	case gi.InteractionStatusBudgetExceeded:
		r.FinishReason = genkit.FinishReasonLength
		r.FinishMessage = "interaction stopped: its budget was exceeded"
	case gi.InteractionStatusCancelled:
		r.FinishReason = genkit.FinishReasonAborted
		r.FinishMessage = "interaction cancelled"
	case gi.InteractionStatusFailed:
		return fromFailedInteraction(r, in.Errors)
	default:
		return nil, status.Errorf(status.ErrInternal, "the interaction ended with unexpected status %q", in.Status)
	}

	pending := pendingFunctionCalls(steps, in.Status)
	for _, s := range steps {
		parts, err := stepParts(s, pending)
		if err != nil {
			return nil, err
		}
		msg.Content = append(msg.Content, parts...)
	}
	// Continuation hops end one model output step and start another, so a
	// reply can arrive split across steps.
	msg.Content = genkit.MergeAdjacentText(msg.Content)
	return r, nil
}

// fromFailedInteraction reports a failed interaction: a blocked response when
// the content was blocked, an error otherwise.
func fromFailedInteraction(r *genkit.ModelResponse, errs []gi.Error) (*genkit.ModelResponse, error) {
	var details []string
	for _, e := range errs {
		code, msg := deref(e.Code), deref(e.Message)
		if code != "" || msg != "" {
			details = append(details, strings.TrimSpace(fmt.Sprintf("[%s] %s", code, msg)))
		}
	}
	msg := "interaction failed"
	if len(details) > 0 {
		msg += ": " + strings.Join(details, "; ")
	}
	var code string
	if len(errs) > 0 {
		code = deref(errs[0].Code)
	}
	if interactionBlockedCodes[normalizeInteractionCode(code)] {
		r.FinishReason = genkit.FinishReasonBlocked
		r.FinishMessage = msg
		if len(errs) > 0 && deref(errs[0].Message) != "" {
			r.FinishMessage = deref(errs[0].Message)
		}
		return r, nil
	}
	name := statusForInteractionCode(code)
	if name == "" {
		name = status.Unknown
	}
	return nil, status.Errorf(status.Base(name), "%s", msg)
}

// pendingFunctionCalls returns the IDs of the function calls Genkit has to
// run: the calls of an interaction that requires action and that the server
// did not answer itself.
func pendingFunctionCalls(steps []step, st gi.InteractionStatus) map[string]bool {
	if st != gi.InteractionStatusRequiresAction {
		return nil
	}
	answered := map[string]bool{}
	for _, s := range steps {
		if fr := s.typed.FunctionResultStep; fr != nil {
			answered[fr.CallID] = true
		}
	}
	pending := map[string]bool{}
	for _, s := range steps {
		if fc := s.typed.FunctionCallStep; fc != nil && !answered[fc.ID] {
			pending[fc.ID] = true
		}
	}
	return pending
}

// stepParts converts one output step into message parts. Steps the server ran
// itself become custom parts that keep the step, so the next request sends
// them back as they came.
func stepParts(s step, pending map[string]bool) ([]*genkit.Part, error) {
	t := s.typed
	switch {
	case t.ModelOutputStep != nil:
		var parts []*genkit.Part
		for _, c := range t.ModelOutputStep.Content {
			if p := fromInteractionContent(c); p != nil {
				parts = append(parts, p)
			}
		}
		return parts, nil

	case t.UserInputStep != nil:
		return nil, nil

	case t.ThoughtStep != nil:
		return thoughtParts(t.ThoughtStep), nil

	case t.FunctionCallStep != nil && pending[t.FunctionCallStep.ID]:
		fc := t.FunctionCallStep
		return []*genkit.Part{genkit.NewToolRequestPart(&genkit.ToolRequest{Name: fc.Name, Ref: fc.ID, Input: fc.Arguments})}, nil

	case t.CodeExecutionCallStep != nil:
		args := t.CodeExecutionCallStep.Arguments
		var lang string
		if args.Language != nil {
			lang = string(*args.Language)
		}
		p := newExecutableCodePart(lang, deref(args.Code))
		p.Custom[interactionStepKey] = s.raw
		return []*genkit.Part{p}, nil

	case t.CodeExecutionResultStep != nil:
		cr := t.CodeExecutionResultStep
		outcome := string(genai.OutcomeOK)
		if cr.IsError != nil && *cr.IsError {
			outcome = string(genai.OutcomeFailed)
		}
		p := newCodeExecutionResultPart(outcome, deref(cr.Result.Str))
		p.Custom[interactionStepKey] = s.raw
		return []*genkit.Part{p}, nil
	}

	if s.raw == nil {
		return nil, status.Errorf(status.ErrInternal, "the Interactions API returned a %s step that cannot be kept", t.Type)
	}
	return []*genkit.Part{genkit.NewCustomPart(map[string]any{interactionStepKey: s.raw})}, nil
}

// thoughtParts converts a thought step into a reasoning part that carries the
// step's signature. A thought with neither summary nor signature is dropped.
func thoughtParts(ts *gi.ThoughtStep) []*genkit.Part {
	var texts []string
	for _, c := range ts.Summary {
		if c.TextContent != nil {
			texts = append(texts, c.TextContent.Text)
		}
	}
	text := strings.Join(texts, "")
	sig := deref(ts.Signature)
	if text == "" && sig == "" {
		return nil
	}
	p := genkit.NewReasoningPart(text, nil)
	if sig != "" {
		p.Metadata = map[string]any{"signature": sig}
	}
	return []*genkit.Part{p}
}

// fromInteractionContent converts an output content block into a part, or nil
// for a block with nothing in it.
func fromInteractionContent(c gi.Content) *genkit.Part {
	media := func(mimeType, data, uri *string) *genkit.Part {
		mt := deref(mimeType)
		switch {
		case data != nil:
			if mt == "" {
				mt = "application/octet-stream"
			}
			return genkit.NewMediaPart(mt, "data:"+mt+";base64,"+*data)
		case uri != nil:
			return genkit.NewMediaPart(mt, *uri)
		}
		return nil
	}
	switch {
	case c.TextContent != nil:
		if c.TextContent.Text == "" {
			return nil
		}
		p := genkit.NewTextPart(c.TextContent.Text)
		if len(c.TextContent.Annotations) > 0 {
			p.Metadata = map[string]any{"annotations": c.TextContent.Annotations}
		}
		return p
	case c.ImageContent != nil:
		return media((*string)(c.ImageContent.MimeType), c.ImageContent.Data, c.ImageContent.URI)
	case c.AudioContent != nil:
		return media((*string)(c.AudioContent.MimeType), c.AudioContent.Data, c.AudioContent.URI)
	case c.VideoContent != nil:
		return media((*string)(c.VideoContent.MimeType), c.VideoContent.Data, c.VideoContent.URI)
	case c.DocumentContent != nil:
		return media((*string)(c.DocumentContent.MimeType), c.DocumentContent.Data, c.DocumentContent.URI)
	}
	return nil
}

// fromInteractionUsage converts token usage, following the convention of the
// generateContent path: input includes cached tokens and the tool results
// fed back to the model, output and thoughts are counted apart.
func fromInteractionUsage(u *gi.Usage) *genkit.GenerationUsage {
	if u == nil {
		return &genkit.GenerationUsage{}
	}
	usage := &genkit.GenerationUsage{
		InputTokens:         derefInt(u.TotalInputTokens) + derefInt(u.TotalToolUseTokens),
		OutputTokens:        derefInt(u.TotalOutputTokens),
		ThoughtsTokens:      derefInt(u.TotalThoughtTokens),
		CachedContentTokens: derefInt(u.TotalCachedTokens),
		TotalTokens:         derefInt(u.TotalTokens),
	}
	if usage.TotalTokens == 0 {
		usage.TotalTokens = usage.InputTokens + usage.OutputTokens + usage.ThoughtsTokens
	}
	return usage
}

// wrapInteractionsError classifies an error from the Interactions client by
// the API's error code, or by the HTTP status when the code is not known.
// When a custom base URL answers that the endpoint does not exist, it is most
// likely a server without the Interactions API, so the error names the way
// out.
func wrapInteractionsError(err error, baseURL string) error {
	if err == nil {
		return nil
	}
	var serr *status.Error
	if errors.As(err, &serr) {
		return err
	}

	var (
		code     string
		httpCode int
	)
	var name status.Name
	var clientErr *apierrors.CreateInteractionClientError
	var serverErr *apierrors.CreateInteractionServerError
	var validationErr *apierrors.ResponseValidationError
	var apiErr *apierrors.APIError
	switch {
	case errors.As(err, &clientErr):
		code = deref(clientErr.Error_.Code)
		httpCode = responseCode(clientErr.HTTPMeta.Response)
		// Vertex AI answers a model it does not serve through the
		// Interactions API, an unknown one included, with invalid_request.
		if strings.Contains(deref(clientErr.Error_.Message), "not supported by the Interactions API") {
			return status.Errorf(status.ErrNotFound, "%w (if the model is served only through generateContent, set UseGenerateContent on the plugin)", err)
		}
	case errors.As(err, &serverErr):
		code = deref(serverErr.Error_.Code)
		httpCode = responseCode(serverErr.HTTPMeta.Response)
	case errors.As(err, &validationErr):
		// Errors raised before the request reaches the Interactions
		// service, a rejected API key among them, come in the Google API
		// error format, which the SDK does not parse.
		httpCode = validationErr.StatusCode
		name = statusForGoogleErrorBody(validationErr.Body, httpCode)
	case errors.As(err, &apiErr):
		httpCode = apiErr.StatusCode
	default:
		return err
	}

	if name == "" {
		name = statusForInteractionCode(code)
	}
	if name == "" {
		name = status.FromHTTPCode(httpCode)
	}
	if isCustomBaseURL(baseURL) && (httpCode == http.StatusNotFound || httpCode == http.StatusMethodNotAllowed) {
		return status.Errorf(status.Base(name), "%w (if %s does not serve the Interactions API, set UseGenerateContent on the plugin)", err, baseURL)
	}
	return status.Errorf(status.Base(name), "%w", err)
}

// isCustomBaseURL reports whether baseURL points somewhere other than a
// Google API endpoint. The client config always holds a base URL, the
// backend's default when the plugin sets none.
func isCustomBaseURL(baseURL string) bool {
	if baseURL == "" {
		return false
	}
	u, err := url.Parse(baseURL)
	if err != nil {
		return true
	}
	return !strings.HasSuffix(u.Hostname(), ".googleapis.com")
}

// statusForGoogleErrorBody classifies an error body in the Google API error
// format, a bare error object or a one-element array of one, the way the
// generateContent path classifies its errors. It returns "" for a body in
// another format.
func statusForGoogleErrorBody(body string, httpCode int) status.Name {
	type googleError struct {
		Error *struct {
			Code    int              `json:"code"`
			Message string           `json:"message"`
			Status  string           `json:"status"`
			Details []map[string]any `json:"details"`
		} `json:"error"`
	}
	var e googleError
	if err := json.Unmarshal([]byte(body), &e); err != nil || e.Error == nil {
		var list []googleError
		if err := json.Unmarshal([]byte(body), &list); err != nil || len(list) == 0 || list[0].Error == nil {
			return ""
		}
		e = list[0]
	}
	code := e.Error.Code
	if code == 0 {
		code = httpCode
	}
	return statusForAPIError(genai.APIError{Code: code, Message: e.Error.Message, Status: e.Error.Status, Details: e.Error.Details})
}

func responseCode(r *http.Response) int {
	if r == nil {
		return 0
	}
	return r.StatusCode
}

func deref[T any](p *T) T {
	var zero T
	if p == nil {
		return zero
	}
	return *p
}

func derefInt(p *int) int {
	return deref(p)
}
