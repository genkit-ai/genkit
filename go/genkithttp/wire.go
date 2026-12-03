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
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/genkit-ai/genkit-go/v2/core/status"
	"github.com/genkit-ai/genkit-go/v2/internal/wire"
)

// Standard Genkit HTTP headers.
const (
	HeaderTraceID  = "X-Genkit-Trace-Id"
	HeaderSpanID   = "X-Genkit-Span-Id"
	HeaderStreamID = "X-Genkit-Stream-Id"
)

// DefaultAllowedHeaders returns a fresh slice of request headers required by
// Genkit clients: Content-Type, Accept, Authorization, X-Genkit-Stream-Id.
func DefaultAllowedHeaders() []string {
	return []string{"Content-Type", "Accept", "Authorization", HeaderStreamID}
}

// DefaultExposedHeaders returns a fresh slice of response headers exposed to
// browser clients: X-Genkit-Trace-Id, X-Genkit-Span-Id, X-Genkit-Stream-Id.
func DefaultExposedHeaders() []string {
	return []string{HeaderTraceID, HeaderSpanID, HeaderStreamID}
}

// Request represents the Genkit HTTP wire request body.
type Request struct {
	Data json.RawMessage `json:"data"`
	Init json.RawMessage `json:"init,omitempty"`
}

// httpStatusError overrides the HTTP status code written by [WriteError] while
// keeping the wrapped error's canonical Genkit status name and message.
type httpStatusError struct {
	httpCode int
	err      error
}

func (e *httpStatusError) Error() string { return e.err.Error() }
func (e *httpStatusError) Unwrap() error { return e.err }

// DecodeRequest decodes a Genkit wire request body with an optional byte size
// limit. Passing maxBytes <= 0 disables the size limit. Handles chunked and
// HTTP/2 requests (where r.ContentLength == -1) as well as empty bodies.
//
// Exceeding maxBytes returns an error wrapping [*http.MaxBytesError], which
// [WriteError] maps to HTTP 413 Payload Too Large. Malformed JSON returns a
// public INVALID_ARGUMENT error (HTTP 400).
func DecodeRequest(w http.ResponseWriter, r *http.Request, maxBytes int64) (*Request, error) {
	if r.Body == nil || r.Body == http.NoBody {
		return &Request{}, nil
	}
	body := r.Body
	defer body.Close()
	if maxBytes > 0 {
		body = http.MaxBytesReader(w, body, maxBytes)
	}

	var req Request
	if err := json.NewDecoder(body).Decode(&req); err != nil {
		if errors.Is(err, io.EOF) {
			return &Request{}, nil
		}
		var maxErr *http.MaxBytesError
		if errors.As(err, &maxErr) {
			return nil, status.PublicErrorf(status.ErrInvalidArgument, "request body too large").WithCause(maxErr)
		}
		return nil, status.PublicErrorf(status.ErrInvalidArgument, "%w", err)
	}
	return &req, nil
}

// WantsStream reports whether the client requested SSE streaming via
// "?stream=true" or an Accept header containing media type "text/event-stream".
// Returns an INVALID_ARGUMENT error if "?stream" has an invalid boolean value.
func WantsStream(r *http.Request) (bool, error) {
	if s := r.URL.Query().Get("stream"); s != "" {
		b, err := strconv.ParseBool(s)
		if err != nil {
			return false, status.PublicErrorf(status.ErrInvalidArgument, "invalid stream query parameter: %w", err)
		}
		if b {
			return true, nil
		}
	}
	for _, headerVal := range r.Header.Values("Accept") {
		for part := range strings.SplitSeq(headerVal, ",") {
			mediaType, _, _ := strings.Cut(part, ";")
			if strings.EqualFold(strings.TrimSpace(mediaType), "text/event-stream") {
				return true, nil
			}
		}
	}
	return false, nil
}

// WriteResult writes a 200 OK JSON response: {"result": result}.
func WriteResult(w http.ResponseWriter, result any) error {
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

// WriteError writes a redacted Genkit wire error JSON response with the HTTP
// status derived from status.Of(err).HTTPCode() (or 413 for
// [*http.MaxBytesError]). Safe for direct use inside standard HTTP auth
// middleware.
func WriteError(w http.ResponseWriter, err error) {
	var maxErr *http.MaxBytesError
	if errors.As(err, &maxErr) {
		writeWireError(w, http.StatusRequestEntityTooLarge, status.InvalidArgument, "request body too large")
		return
	}
	msg, code := clientError(err)
	httpCode := code.HTTPCode()
	var statusErr *httpStatusError
	if errors.As(err, &statusErr) && statusErr.httpCode != 0 {
		httpCode = statusErr.httpCode
	}
	writeWireError(w, httpCode, code, msg)
}

func writeWireError(w http.ResponseWriter, httpCode int, code status.Name, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.WriteHeader(httpCode)
	_ = json.NewEncoder(w).Encode(wire.Error{Status: code, Message: msg})
}

// clientError returns the message and canonical status to send a client for
// err. Outside GENKIT_ENV=dev, non-public errors are redacted to generic
// status labels via [wire.ClientMessage].
func clientError(err error) (string, status.Name) {
	code := status.Of(err)
	if code == status.OK {
		code = status.Internal
	}
	msg, _ := wire.ClientMessage(err)
	return msg, code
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

// SSEWriter writes Genkit Server-Sent Events frames to an [http.ResponseWriter]
// using [http.ResponseController] for flushing and write-deadline clearing.
// All methods are safe for concurrent use.
type SSEWriter struct {
	w        http.ResponseWriter
	rc       *http.ResponseController
	mu       sync.Mutex
	started  bool
	detached bool

	hbMu   sync.Mutex
	stopHB chan struct{}
	hbDone chan struct{}
}

// NewSSEWriter returns a new [SSEWriter] targeting w. Headers are not written
// until [SSEWriter.Start] or the first write method is called, allowing callers
// to set response headers (such as [HeaderTraceID], [HeaderSpanID], or
// [HeaderStreamID]) beforehand.
func NewSSEWriter(w http.ResponseWriter) *SSEWriter {
	return &SSEWriter{
		w:  w,
		rc: http.NewResponseController(w),
	}
}

// Started reports whether SSE response headers have been committed.
func (s *SSEWriter) Started() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.started
}

// Start commits the HTTP 200 SSE headers, clears the response write deadline if
// supported, and flushes. Calling Start more than once is a no-op.
func (s *SSEWriter) Start() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.startLocked()
}

func (s *SSEWriter) startWithTraceHeaders(traceID, spanID string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.detached || s.started {
		return nil
	}
	if traceID != "" {
		s.w.Header().Set(HeaderTraceID, traceID)
	}
	if spanID != "" {
		s.w.Header().Set(HeaderSpanID, spanID)
	}
	return s.startLocked()
}

func (s *SSEWriter) startLocked() error {
	if s.detached || s.started {
		return nil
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

// WriteMessage writes a streaming chunk frame: `data: {"message": <msg>}\n\n`
// and flushes.
func (s *SSEWriter) WriteMessage(msg any) error {
	return s.writeEvent(struct {
		Message any `json:"message"`
	}{Message: normalizeRawMessage(msg)})
}

// WriteResult writes the final result frame: `data: {"result": <result>}\n\n`
// and flushes.
func (s *SSEWriter) WriteResult(result any) error {
	return s.writeEvent(struct {
		Result any `json:"result"`
	}{Result: normalizeRawMessage(result)})
}

// WriteError writes a redacted error frame:
// `data: {"error": {"status": "<STATUS>", "message": "<MSG>"}}\n\n` and flushes.
func (s *SSEWriter) WriteError(err error) error {
	msg, code := clientError(err)
	return s.writeEvent(wire.ErrorResponse{
		Error: &wire.Error{Status: code, Message: msg},
	})
}

// WriteComment writes an SSE comment line (`: <comment>\n\n`) and flushes.
func (s *SSEWriter) WriteComment(comment string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.detached {
		return nil
	}
	if err := s.startLocked(); err != nil {
		return err
	}
	if _, err := fmt.Fprintf(s.w, ": %s\n\n", comment); err != nil {
		return err
	}
	return ignoreUnsupported(s.rc.Flush())
}

func (s *SSEWriter) writeEvent(v any) error {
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
	if _, err := fmt.Fprintf(s.w, "%s%s\n\n", wire.SSEDataPrefix, data); err != nil {
		return err
	}
	return ignoreUnsupported(s.rc.Flush())
}

// StartHeartbeat begins sending `: keepalive\n\n` comment frames every interval
// until [SSEWriter.Close] is called. Values <= 0 are a no-op.
func (s *SSEWriter) StartHeartbeat(interval time.Duration) {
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
				if err := s.WriteComment("keepalive"); err != nil {
					return
				}
			case <-stopCh:
				return
			}
		}
	}()
}

// Close stops any active heartbeat goroutine and waits for it to exit.
// It is safe to call multiple times.
func (s *SSEWriter) Close() {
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
func (s *SSEWriter) detach() {
	s.mu.Lock()
	s.detached = true
	s.mu.Unlock()
	s.Close()
}

func ignoreUnsupported(err error) error {
	if errors.Is(err, errors.ErrUnsupported) {
		return nil
	}
	return err
}
