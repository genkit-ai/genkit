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

package genkithttp

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/genkit-ai/genkit-go/v2/core/status"
	"github.com/genkit-ai/genkit-go/v2/internal/wire"
)

// Headers of the Genkit HTTP wire protocol.
const (
	// HeaderTraceID carries the trace ID of the action run on every response.
	HeaderTraceID = "X-Genkit-Trace-Id"
	// HeaderSpanID carries the root span ID of the action run on every response.
	HeaderSpanID = "X-Genkit-Span-Id"
)

// DefaultAllowedHeaders returns the request headers that Genkit clients and
// distributed trace propagators send, for the allowed-headers list of a CORS
// middleware: Content-Type, Accept, Authorization, traceparent, and tracestate.
// Each call returns a new slice. If you enable experimental durable streaming,
// also allow genkithttp/exp.HeaderStreamID and genkithttp/exp.HeaderLastEventID.
func DefaultAllowedHeaders() []string {
	return []string{"Content-Type", "Accept", "Authorization", "traceparent", "tracestate"}
}

// DefaultExposedHeaders returns the response headers that Genkit clients read,
// for the exposed-headers list of a CORS middleware: [HeaderTraceID] and
// [HeaderSpanID]. Each call returns a new slice. If you enable experimental
// durable streaming, also expose genkithttp/exp.HeaderStreamID.
func DefaultExposedHeaders() []string {
	return []string{HeaderTraceID, HeaderSpanID}
}

// httpStatusError overrides the HTTP status code written by [WriteError] while
// keeping the wrapped error's canonical Genkit status name and message.
type httpStatusError struct {
	httpCode int
	err      error
}

func (e *httpStatusError) Error() string { return e.err.Error() }
func (e *httpStatusError) Unwrap() error { return e.err }

// decodeRequest decodes a Genkit wire request body with an optional byte size
// limit. Passing maxBytes <= 0 disables the size limit. Handles chunked and
// HTTP/2 requests (where r.ContentLength == -1) as well as empty bodies.
//
// Non-empty bodies must declare Content-Type application/json; otherwise an
// HTTP 415 Unsupported Media Type error is returned. Exceeding maxBytes
// returns an error wrapping [*http.MaxBytesError], which [WriteError] maps to
// HTTP 413 Payload Too Large. Malformed JSON, unknown top-level envelope
// fields, or trailing tokens return a public INVALID_ARGUMENT error (HTTP 400).
func decodeRequest(w http.ResponseWriter, r *http.Request, maxBytes int64) (*wire.Request, error) {
	if r.Body == nil || r.Body == http.NoBody {
		return &wire.Request{}, nil
	}
	body := r.Body
	defer body.Close()
	if maxBytes > 0 {
		body = http.MaxBytesReader(w, body, maxBytes)
	}

	br := bufio.NewReader(body)
	if _, err := br.Peek(1); err != nil {
		if errors.Is(err, io.EOF) {
			return &wire.Request{}, nil
		}
		var maxErr *http.MaxBytesError
		if errors.As(err, &maxErr) {
			return nil, status.PublicErrorf(status.ErrInvalidArgument, "request body too large").WithCause(maxErr)
		}
		return nil, status.PublicErrorf(status.ErrInvalidArgument, "%w", err)
	}

	if err := checkJSONContentType(r.Header.Get("Content-Type")); err != nil {
		return nil, err
	}

	dec := json.NewDecoder(br)
	dec.DisallowUnknownFields()

	var req wire.Request
	if err := dec.Decode(&req); err != nil {
		if errors.Is(err, io.EOF) {
			return &wire.Request{}, nil
		}
		var maxErr *http.MaxBytesError
		if errors.As(err, &maxErr) {
			return nil, status.PublicErrorf(status.ErrInvalidArgument, "request body too large").WithCause(maxErr)
		}
		return nil, status.PublicErrorf(status.ErrInvalidArgument, "%w", err)
	}

	var trailing any
	if err := dec.Decode(&trailing); !errors.Is(err, io.EOF) {
		if err != nil {
			var maxErr *http.MaxBytesError
			if errors.As(err, &maxErr) {
				return nil, status.PublicErrorf(status.ErrInvalidArgument, "request body too large").WithCause(maxErr)
			}
			return nil, status.PublicErrorf(status.ErrInvalidArgument, "%w", err)
		}
		return nil, status.PublicErrorf(status.ErrInvalidArgument, "request body must contain a single JSON object")
	}

	return &req, nil
}

func checkJSONContentType(ct string) error {
	mediaType, _, err := mime.ParseMediaType(ct)
	if err != nil || !strings.EqualFold(mediaType, "application/json") {
		return &httpStatusError{
			httpCode: http.StatusUnsupportedMediaType,
			err:      status.PublicErrorf(status.ErrInvalidArgument, "Content-Type must be application/json"),
		}
	}
	return nil
}

// wantsStream reports whether the client asked for an SSE stream. An explicit
// "?stream=<bool>" decides; without it, an Accept header that lists
// text/event-stream with a nonzero quality does. An invalid "?stream" value
// is an INVALID_ARGUMENT error.
func wantsStream(r *http.Request) (bool, error) {
	if s := r.URL.Query().Get("stream"); s != "" {
		b, err := strconv.ParseBool(s)
		if err != nil {
			return false, status.PublicErrorf(status.ErrInvalidArgument, "invalid stream query parameter: %w", err)
		}
		return b, nil
	}
	for _, headerVal := range r.Header.Values("Accept") {
		for part := range strings.SplitSeq(headerVal, ",") {
			mediaType, params, _ := strings.Cut(part, ";")
			if !strings.EqualFold(strings.TrimSpace(mediaType), "text/event-stream") {
				continue
			}
			if !acceptQualityIsZero(params) {
				return true, nil
			}
		}
	}
	return false, nil
}

// acceptQualityIsZero reports whether the media-range parameters of an Accept
// header entry set q=0, which RFC 9110 defines as "not acceptable".
func acceptQualityIsZero(params string) bool {
	for p := range strings.SplitSeq(params, ";") {
		k, v, ok := strings.Cut(strings.TrimSpace(p), "=")
		if !ok || !strings.EqualFold(strings.TrimSpace(k), "q") {
			continue
		}
		q, err := strconv.ParseFloat(strings.TrimSpace(v), 64)
		return err == nil && q == 0
	}
	return false
}

// writeResult writes a 200 OK JSON response: {"result": result}.
func writeResult(w http.ResponseWriter, result any) error {
	data, err := json.Marshal(struct {
		Result any `json:"result"`
	}{Result: normalizeRawMessage(result)})
	if err != nil {
		return err
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	if _, err := w.Write(data); err != nil {
		return err
	}
	_, err = w.Write([]byte("\n"))
	return err
}

// WriteError writes err as a Genkit wire error response: a JSON body
// {"status": "<STATUS>", "message": "<MSG>", "details": ...} with the HTTP
// status of status.Of(err), or 413 for an [*http.MaxBytesError]. Outside
// GENKIT_ENV=dev, the message and details of an error not made with
// [status.PublicErrorf] are redacted to a generic label. Use it in HTTP
// middleware, such as an auth check, that rejects a request before it reaches
// a [NewHandler] handler, so clients get the same error shape.
func WriteError(w http.ResponseWriter, err error) {
	if err == nil {
		writeWireError(w, http.StatusInternalServerError, wire.Error{
			Status:  status.Internal,
			Message: "internal",
		})
		return
	}
	var maxErr *http.MaxBytesError
	if errors.As(err, &maxErr) {
		writeWireError(w, http.StatusRequestEntityTooLarge, wire.Error{
			Status:  status.InvalidArgument,
			Message: "request body too large",
		})
		return
	}
	we := wire.ClientError(err)
	writeWireError(w, httpCodeOf(err, we.Status), we)
}

// httpCodeOf returns the HTTP status for err, whose canonical status is code.
func httpCodeOf(err error, code status.Name) int {
	var statusErr *httpStatusError
	if errors.As(err, &statusErr) && statusErr.httpCode != 0 {
		return statusErr.httpCode
	}
	return code.HTTPCode()
}

// clientCaused reports whether err rejects the request on purpose: a 4xx
// error made with [status.PublicErrorf], such as malformed JSON or an unknown
// snapshot. A 4xx error that is not public is the server's problem; a model
// provider reports a revoked server API key as UNAUTHENTICATED, for example.
func clientCaused(err error) bool {
	if _, public := status.PublicMessage(err); !public {
		return false
	}
	return httpCodeOf(err, status.Of(err)) < http.StatusInternalServerError
}

func writeWireError(w http.ResponseWriter, httpCode int, we wire.Error) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.WriteHeader(httpCode)
	_ = json.NewEncoder(w).Encode(we)
}

// clientDisconnected reports whether err is the cancellation caused by the HTTP
// client closing the connection.
func clientDisconnected(ctx context.Context, err error) bool {
	return errors.Is(err, context.Canceled) && errors.Is(ctx.Err(), context.Canceled)
}

// normalizeRawMessage turns a non-nil empty json.RawMessage into nil so
// encoding/json marshals it as null instead of failing with unexpected EOF.
func normalizeRawMessage(v any) any {
	if raw, ok := v.(json.RawMessage); ok && len(raw) == 0 {
		return nil
	}
	return v
}

// sseWriter writes Genkit Server-Sent Events frames to an [http.ResponseWriter]
// using [http.ResponseController] for flushing and write-deadline clearing.
// All methods are safe for concurrent use.
type sseWriter struct {
	w        http.ResponseWriter
	rc       *http.ResponseController
	mu       sync.Mutex
	started  bool
	detached bool
	traceID  string
	spanID   string

	hbMu   sync.Mutex
	stopHB chan struct{}
	hbDone chan struct{}
}

// newSSEWriter returns an sseWriter for w. It writes no headers until start
// or the first write, so callers can set response headers or return a
// non-200 HTTP error if the action fails before emitting anything.
func newSSEWriter(w http.ResponseWriter) *sseWriter {
	return &sseWriter{
		w:  w,
		rc: http.NewResponseController(w),
	}
}

// isStarted reports whether the SSE response headers are written.
func (s *sseWriter) isStarted() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.started
}

// setTraceHeaders records the trace and span IDs to emit when SSE headers are
// committed. It does not commit headers itself, so pre-stream failures still
// return their HTTP status code.
func (s *sseWriter) setTraceHeaders(traceID, spanID string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.started || s.detached {
		return
	}
	if traceID != "" {
		s.traceID = traceID
	}
	if spanID != "" {
		s.spanID = spanID
	}
}

// start writes the HTTP 200 SSE headers, clears the response write deadline if
// supported, and flushes. Later calls do nothing.
func (s *sseWriter) start() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.startLocked()
}

func (s *sseWriter) startLocked() error {
	if s.detached || s.started {
		return nil
	}
	if s.traceID != "" {
		s.w.Header().Set(HeaderTraceID, s.traceID)
	}
	if s.spanID != "" {
		s.w.Header().Set(HeaderSpanID, s.spanID)
	}
	s.w.Header().Set("Content-Type", "text/event-stream")
	s.w.Header().Set("Cache-Control", "no-cache, no-transform")
	s.w.Header().Set("X-Accel-Buffering", "no")
	// Clear any server WriteTimeout so long-running SSE streams are not killed.
	_ = s.rc.SetWriteDeadline(time.Time{})
	s.w.WriteHeader(http.StatusOK)
	s.started = true
	return ignoreUnsupported(s.rc.Flush())
}

// writeMessage writes a streaming chunk frame: `data: {"message": <msg>}\n\n`
// and flushes.
func (s *sseWriter) writeMessage(msg any) error {
	return s.writeEvent("", struct {
		Message any `json:"message"`
	}{Message: normalizeRawMessage(msg)})
}

// writeMessageWithID writes a streaming chunk frame with an SSE event ID:
// `id: <id>\ndata: {"message": <msg>}\n\n` and flushes.
func (s *sseWriter) writeMessageWithID(id string, msg any) error {
	return s.writeEvent(id, struct {
		Message any `json:"message"`
	}{Message: normalizeRawMessage(msg)})
}

// writeResult writes the final result frame: `data: {"result": <result>}\n\n`
// and flushes.
func (s *sseWriter) writeResult(result any) error {
	return s.writeEvent("", struct {
		Result any `json:"result"`
	}{Result: normalizeRawMessage(result)})
}

// writeError writes a redacted error frame:
// `data: {"error": {"status": "<STATUS>", "message": "<MSG>", ...}}\n\n`
// and flushes.
func (s *sseWriter) writeError(err error) error {
	we := wire.ClientError(err)
	return s.writeEvent("", wire.ErrorResponse{Error: &we})
}

// writeKeepalive writes the SSE comment frame `: keepalive\n\n` and flushes.
func (s *sseWriter) writeKeepalive() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.detached {
		return nil
	}
	if err := s.startLocked(); err != nil {
		return err
	}
	if _, err := io.WriteString(s.w, ": keepalive\n\n"); err != nil {
		return err
	}
	return ignoreUnsupported(s.rc.Flush())
}

func (s *sseWriter) writeEvent(id string, v any) error {
	data, err := json.Marshal(v)
	if err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.detached {
		return nil
	}
	if err := s.startLocked(); err != nil {
		return err
	}
	if id != "" {
		if _, err := fmt.Fprintf(s.w, "id: %s\n%s%s\n\n", id, wire.SSEDataPrefix, data); err != nil {
			return err
		}
	} else {
		if _, err := fmt.Fprintf(s.w, "%s%s\n\n", wire.SSEDataPrefix, data); err != nil {
			return err
		}
	}
	return ignoreUnsupported(s.rc.Flush())
}

// startHeartbeat sends a keepalive frame every interval until stopHeartbeat
// or detach. An interval <= 0 does nothing.
func (s *sseWriter) startHeartbeat(interval time.Duration) {
	if interval <= 0 {
		return
	}
	s.hbMu.Lock()
	defer s.hbMu.Unlock()

	s.mu.Lock()
	detached := s.detached
	s.mu.Unlock()
	if detached || s.stopHB != nil {
		return
	}

	stopCh := make(chan struct{})
	doneCh := make(chan struct{})
	s.stopHB = stopCh
	s.hbDone = doneCh

	go func() {
		defer close(doneCh)
		ticker := time.NewTicker(interval)
		defer ticker.Stop()
		for {
			select {
			case <-ticker.C:
				if err := s.writeKeepalive(); err != nil {
					return
				}
			case <-stopCh:
				return
			}
		}
	}()
}

// stopHeartbeat stops the keepalive goroutine, if any, and waits for it to
// exit. It is safe to call more than once.
func (s *sseWriter) stopHeartbeat() {
	s.hbMu.Lock()
	stopCh := s.stopHB
	doneCh := s.hbDone
	s.stopHB = nil
	s.hbDone = nil
	s.hbMu.Unlock()

	if stopCh != nil {
		close(stopCh)
		<-doneCh
	}
}

// detach permanently silences all writes to the underlying ResponseWriter and
// stops any active heartbeat goroutine. Used when a durable stream's HTTP
// client disconnects so the detached action goroutine never touches w after
// ServeHTTP returns.
func (s *sseWriter) detach() {
	s.mu.Lock()
	s.detached = true
	s.mu.Unlock()
	s.stopHeartbeat()
}

func ignoreUnsupported(err error) error {
	if errors.Is(err, errors.ErrUnsupported) {
		return nil
	}
	return err
}
