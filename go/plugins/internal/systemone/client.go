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

package systemone

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"math/rand/v2"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/firebase/genkit/go/core/status"
)

// Endpoint is how a server takes System One requests: the paths, and the
// hooks for a server whose wire is not the native one.
type Endpoint struct {
	// Name names the endpoint in errors.
	Name string
	// Path is the request path under the base URL.
	Path string
	// ModelsPath is the path of the model listing under the base URL,
	// empty when the endpoint has none.
	ModelsPath string
	// Route builds one model's request when it is not the native one. It
	// gets the model ID and the native body, which it may change, and
	// returns a suffix to the path, which is joined with a slash when it
	// does not start with one, and the body to send. It is per model
	// because one host can serve models on different routes, as Workers AI
	// does. When nil, the native body goes to Path with the model ID as
	// given.
	Route func(model string, body map[string]any) (suffix string, out any, err error)
	// Unwrap extracts the native response from the endpoint's envelope.
	// When nil, the response is the native body. An error it returns is
	// reported under Name, with its status kept, or as UNKNOWN when it has
	// none: the server answered with a success code, so neither the request
	// nor the server is known to be at fault.
	Unwrap func(body []byte) ([]byte, error)
	// Transport, when set, sends every request in place of the native
	// HTTP wire, such as on a vendor's SDK; the paths, Route, and Unwrap do
	// not apply.
	Transport Transport
}

// Transport sends one request on a server's own client and reads its
// answers. A response that names a block is returned with Blocked set and
// no answers: a refused input is a response, not an error, so the caller
// can tell it from a broken request.
type Transport interface {
	Decide(ctx context.Context, model string, r *Request) (*Response, error)
	// Capabilities is what the transport carries.
	Capabilities() Capabilities
}

// Capabilities says what a transport carries beside the state, the
// questions, and images, audio, and video given inline, so a request it
// cannot carry is refused before it is sent.
type Capabilities struct {
	// Documents is PDF files, and URLs media given as an HTTPS URL that
	// the server fetches.
	Documents, URLs bool
	// MediaResolution is the resolution images and video are read at.
	MediaResolution bool
	// Extra is extra top-level request fields.
	Extra bool
}

// Capabilities is what the endpoint carries: the transport's, or the
// native wire's, which takes extra fields and nothing else.
func (e *Endpoint) Capabilities() Capabilities {
	if e.Transport != nil {
		return e.Transport.Capabilities()
	}
	return Capabilities{Extra: true}
}

// Block is why a server refused to answer for the input: a reason code,
// such as safety, and the server's message, when it sent one.
type Block struct {
	Reason  string
	Message string
}

// Request is the native request body, before the endpoint's envelope.
type Request struct {
	State any
	// Media is sent in the images, audio, and videos fields as data URLs,
	// which the servers place before the state. Each field is sent only
	// when it has media, since a server that does not read a kind can
	// refuse its field.
	Media     Media
	Questions map[string]Question
	// Extra is merged into the top-level fields, which is the escape hatch
	// to a field this package does not model. It cannot replace a field
	// the request builds itself: model, state, questions, images, audio, or
	// videos.
	Extra map[string]any
	// MediaResolution is the resolution images and video are read at, for
	// a server that takes one.
	MediaResolution string
}

// Body builds the native JSON body.
func (r *Request) Body(model string) map[string]any {
	body := maps.Clone(r.Extra)
	if body == nil {
		body = make(map[string]any, 4)
	}
	for _, field := range reservedFields {
		delete(body, field)
	}
	body["model"], body["state"], body["questions"] = model, r.State, r.Questions
	fields := map[string]string{MediaImage: "images", MediaAudio: "audio", MediaVideo: "videos"}
	for _, part := range r.Media {
		if field := fields[part.Kind]; field != "" && part.Data != "" {
			urls, _ := body[field].([]string)
			body[field] = append(urls, "data:"+part.ContentType+";base64,"+part.Data)
		}
	}
	return body
}

// Response is the native response body. Provider, ID, and the cost are
// gateway additions, absent from a model vendor's own responses.
type Response struct {
	Info
	Usage Usage `json:"usage"`
	// Blocked is set, and the answers absent, when the server refused to
	// answer for the input.
	Blocked *Block `json:"-"`
}

// Usage is what a response reports it used.
type Usage struct {
	InputTokens  int      `json:"input_tokens"`
	OutputTokens int      `json:"output_tokens"`
	Cost         *float64 `json:"cost,omitempty"`
	// InputByModality is the input tokens per modality, such as image,
	// for a server that reports them.
	InputByModality map[string]int `json:"-"`
}

// ModelInfo is one entry of the models listing. A listing names a model
// by its name, or, as OpenRouter's does, by its ID with a display name
// beside it; [ModelInfo.Model] is whichever names the model.
type ModelInfo struct {
	ID          string `json:"id,omitempty"`
	Name        string `json:"name"`
	Description string `json:"description,omitempty"`
	ReleaseDate string `json:"release_date,omitempty"`
}

// Model is the ID a request names the model by.
func (m ModelInfo) Model() string {
	return cmp.Or(m.ID, m.Name)
}

// Client posts questions to one endpoint.
type Client struct {
	// HTTP sends the requests. It is unused, and may be nil, when the
	// endpoint has a Transport.
	HTTP *http.Client
	// BaseURL is the origin the endpoint's paths are joined to.
	BaseURL string
	// APIKey is sent as a bearer token. A local server, such as Ollama,
	// takes none, and no authorization header is sent without one.
	APIKey string
	// Headers are sent on every request, after the authorization header.
	Headers  http.Header
	Endpoint *Endpoint
}

// Retry policy, matching the vendor SDK's defaults: two retries after the
// first attempt, half a second doubling to five, a quarter of jitter, and
// the server's Retry-After honored when it sends one.
const (
	maxRetries    = 2
	retryBase     = 500 * time.Millisecond
	retryCap      = 5 * time.Second
	retryAfterCap = 30 * time.Second
	maxBodyBytes  = 8 << 20
)

// RequestTimeout bounds one attempt when the plugin builds the HTTP client.
const RequestTimeout = 30 * time.Second

// Decide posts one request and decodes the answers.
func (c *Client) Decide(ctx context.Context, model string, req *Request) (*Response, error) {
	if t := c.Endpoint.Transport; t != nil {
		return t.Decide(ctx, model, req)
	}
	var suffix string
	native := req.Body(model)
	var body any = native
	if c.Endpoint.Route != nil {
		var err error
		if suffix, body, err = c.Endpoint.Route(model, native); err != nil {
			return nil, err
		}
		if suffix != "" && !strings.HasPrefix(suffix, "/") {
			suffix = "/" + suffix
		}
	}
	raw, err := c.do(ctx, http.MethodPost, c.BaseURL+c.Endpoint.Path+suffix, body)
	if err != nil {
		return nil, err
	}
	if c.Endpoint.Unwrap != nil {
		if raw, err = c.Endpoint.Unwrap(raw); err != nil {
			sentinel := status.ErrUnknown
			if name, ok := status.Classified(err); ok {
				sentinel = status.Base(name)
			}
			return nil, status.Errorf(sentinel, "%s: %w", c.Endpoint.Name, err)
		}
	}
	var resp Response
	if err := json.Unmarshal(raw, &resp); err != nil {
		return nil, status.Errorf(status.ErrInternal, "%s: response is not a System One answer: %w", c.Endpoint.Name, err)
	}
	if resp.Answers == nil {
		return nil, status.Errorf(status.ErrInternal, "%s: response carries no answers", c.Endpoint.Name)
	}
	return &resp, nil
}

// ListModels fetches the endpoint's model listing. It is sent once, with
// no retries: the listing serves the Dev UI, and the caller falls back to
// the known models when it fails. The listing's envelope is not pinned
// down by the API reference, so a bare array and the usual wrapping keys
// are all accepted.
func (c *Client) ListModels(ctx context.Context) ([]ModelInfo, error) {
	if c.Endpoint.ModelsPath == "" {
		return nil, status.Errorf(status.ErrUnimplemented, "%s: no model listing", c.Endpoint.Name)
	}
	raw, _, _, err := c.once(ctx, http.MethodGet, c.BaseURL+c.Endpoint.ModelsPath, nil)
	if err != nil {
		return nil, err
	}
	var models []ModelInfo
	if err := json.Unmarshal(raw, &models); err == nil {
		return models, nil
	}
	var envelope map[string]json.RawMessage
	if err := json.Unmarshal(raw, &envelope); err != nil {
		return nil, status.Errorf(status.ErrInternal, "%s: model listing is not JSON: %w", c.Endpoint.Name, err)
	}
	for _, key := range []string{"models", "data"} {
		if list, ok := envelope[key]; ok {
			if err := json.Unmarshal(list, &models); err == nil {
				return models, nil
			}
		}
	}
	return nil, status.Errorf(status.ErrInternal, "%s: model listing has no models array", c.Endpoint.Name)
}

// do sends one request with retries and returns the response body. A
// request that fails to connect, times out, is rate limited, or hits a
// server error other than 501 and 505 is retried; anything else is the
// caller's problem.
func (c *Client) do(ctx context.Context, method, url string, body any) ([]byte, error) {
	var payload []byte
	if body != nil {
		var err error
		if payload, err = json.Marshal(body); err != nil {
			return nil, status.Errorf(status.ErrInvalidArgument, "%s: request is not JSON: %w", c.Endpoint.Name, err)
		}
	}
	for attempt := 0; ; attempt++ {
		data, retry, retryAfter, err := c.once(ctx, method, url, payload)
		if err == nil {
			return data, nil
		}
		if ctx.Err() != nil {
			return nil, stopped(ctx, err)
		}
		if attempt >= maxRetries || !retry {
			return nil, err
		}
		delay := backoff(attempt)
		if retryAfter >= 0 {
			delay = min(retryAfter, retryAfterCap)
		}
		select {
		case <-ctx.Done():
			return nil, stopped(ctx, err)
		case <-time.After(delay):
		}
	}
}

// stopped is the error for a request whose context ended: the context's
// cause, so the caller sees a cancellation or a deadline rather than the
// retryable failure it interrupted. The last attempt's failure is kept as
// text only, since wrapping its status would make the call read as worth
// retrying.
func stopped(ctx context.Context, last error) error {
	return fmt.Errorf("%w (last attempt: %v)", context.Cause(ctx), last)
}

// once sends one attempt. It reports whether a failure is worth a retry,
// which is a failure to reach the endpoint, a timeout, a rate limit, or a
// server error, and the Retry-After the server asked for; that is negative
// when the server did not send one, since zero is a request to retry at
// once.
func (c *Client) once(ctx context.Context, method, url string, payload []byte) (data []byte, retry bool, retryAfter time.Duration, err error) {
	retryAfter = -1
	var reader io.Reader
	if payload != nil {
		reader = bytes.NewReader(payload)
	}
	req, err := http.NewRequestWithContext(ctx, method, url, reader)
	if err != nil {
		return nil, false, retryAfter, status.Errorf(status.ErrInvalidArgument, "%s: %w", c.Endpoint.Name, err)
	}
	maps.Copy(req.Header, c.Headers)
	if c.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.APIKey)
	}
	req.Header.Set("Accept", "application/json")
	if payload != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return nil, true, retryAfter, status.Errorf(status.ErrUnavailable, "%s: %w", c.Endpoint.Name, err)
	}
	defer resp.Body.Close()
	data, err = io.ReadAll(io.LimitReader(resp.Body, maxBodyBytes))
	if err != nil {
		return nil, true, retryAfter, status.Errorf(status.ErrUnavailable, "%s: reading response: %w", c.Endpoint.Name, err)
	}
	if resp.StatusCode/100 == 2 {
		return data, false, retryAfter, nil
	}
	code := resp.StatusCode
	retry = code == http.StatusRequestTimeout || code == http.StatusTooManyRequests ||
		code >= 500 && code != http.StatusNotImplemented && code != http.StatusHTTPVersionNotSupported
	return nil, retry, parseRetryAfter(resp.Header.Get("Retry-After")), httpError(c.Endpoint.Name, code, data)
}

// httpError maps an error response onto a Genkit status: the canonical
// HTTP mapping, with the codes the endpoints give their own meaning to
// handled first. The body is searched for the message under the shapes the
// three endpoints use.
func httpError(endpoint string, code int, body []byte) error {
	var sentinel *status.Sentinel
	switch {
	case code == http.StatusPaymentRequired:
		// Out of credit at a gateway: a quota, not a bad request.
		sentinel = status.ErrResourceExhausted
	case code == http.StatusRequestTimeout, code == http.StatusGatewayTimeout, code == 524:
		// 524 is Cloudflare's origin timeout.
		sentinel = status.ErrDeadlineExceeded
	case code == http.StatusNotImplemented, code == http.StatusHTTPVersionNotSupported:
		// A server without the path or the protocol: a setup to fix, not
		// a failure to wait out.
		sentinel = status.ErrUnimplemented
	case code > http.StatusInternalServerError:
		// Every other server-side failure reads as transient.
		sentinel = status.ErrUnavailable
	default:
		sentinel = status.Base(status.FromHTTPCode(code))
		if sentinel == status.ErrUnknown {
			// A client error the mapping does not name, such as 422, is
			// the request's fault.
			sentinel = status.ErrInvalidArgument
		}
	}
	return status.Errorf(sentinel, "%s: HTTP %d: %s", endpoint, code, cmp.Or(ErrorMessage(body), http.StatusText(code), "empty response"))
}

// ErrorMessage reads the message out of an error body. The endpoints use
// four shapes: {error: {message}} or {error: "..."}, a {message}, a
// Cloudflare {errors: [{code, message}]} envelope, and a validation list,
// which TypeSafe's API sends under detail as {loc, msg} records and
// OpenRouter sends as the bare array of {path, message} records. A body in
// none of these shapes is quoted as it came, and an empty one gives "".
func ErrorMessage(body []byte) string {
	if msg := validationErrors(body); msg != "" {
		return msg
	}
	var envelope struct {
		Error   json.RawMessage `json:"error"`
		Message string          `json:"message"`
		Detail  json.RawMessage `json:"detail"`
		Errors  json.RawMessage `json:"errors"`
	}
	if err := json.Unmarshal(body, &envelope); err == nil {
		if len(envelope.Error) > 0 {
			var nested struct {
				Message string `json:"message"`
			}
			if json.Unmarshal(envelope.Error, &nested) == nil && nested.Message != "" {
				return nested.Message
			}
			var flat string
			if json.Unmarshal(envelope.Error, &flat) == nil && flat != "" {
				return flat
			}
		}
		if envelope.Message != "" {
			return envelope.Message
		}
		if msg := validationErrors(envelope.Errors); msg != "" {
			return msg
		}
		if len(envelope.Detail) > 0 {
			if msg := validationErrors(envelope.Detail); msg != "" {
				return msg
			}
			var flat string
			if json.Unmarshal(envelope.Detail, &flat) == nil && flat != "" {
				return flat
			}
			return string(envelope.Detail)
		}
	}
	msg := strings.TrimSpace(string(body))
	if len(msg) > 200 {
		msg = msg[:200] + "..."
	}
	return msg
}

// validationErrors joins a list of validation records into one line, each
// as its path and message, or returns "" when the body is not such a list.
func validationErrors(body []byte) string {
	var records []struct {
		Message string `json:"message"`
		Msg     string `json:"msg"`
		Path    []any  `json:"path"`
		Loc     []any  `json:"loc"`
	}
	if json.Unmarshal(body, &records) != nil || len(records) == 0 {
		return ""
	}
	var msgs []string
	for _, r := range records {
		msg := cmp.Or(r.Message, r.Msg)
		if msg == "" {
			continue
		}
		var path []string
		for _, p := range append(r.Path, r.Loc...) {
			path = append(path, fmt.Sprint(p))
		}
		if len(path) > 0 {
			msg = strings.Join(path, ".") + ": " + msg
		}
		msgs = append(msgs, msg)
	}
	return strings.Join(msgs, "; ")
}

func backoff(attempt int) time.Duration {
	delay := min(retryBase<<attempt, retryCap)
	jitter := time.Duration(rand.Float64() * 0.25 * float64(delay))
	return delay - jitter
}

// parseRetryAfter reads a Retry-After header, given either as seconds or as
// an HTTP date. It is negative when there is no usable header, and zero
// when the server asks for an immediate retry.
func parseRetryAfter(header string) time.Duration {
	if header == "" {
		return -1
	}
	if seconds, err := strconv.Atoi(header); err == nil {
		return max(time.Duration(seconds)*time.Second, 0)
	}
	if at, err := http.ParseTime(header); err == nil {
		return max(time.Until(at), 0)
	}
	return -1
}
