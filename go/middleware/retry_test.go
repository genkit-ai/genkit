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

package middleware

import (
	"context"
	"fmt"
	"testing"
	"time"

	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/status"
)

func newTestRegistry(t *testing.T) *genkit.Genkit {
	t.Helper()
	r := genkit.MustInit(context.Background())
	return r
}

func defineModel(t *testing.T, r *genkit.Genkit, name string, fn untypedModelFunc) *genkit.Model {
	t.Helper()
	return registerTestModel(r, name, &genkit.ModelOptions{
		Supports: &genkit.ModelSupports{Multiturn: true, SystemRole: true},
	}, fn)
}

func init() {
	// Disable real sleeping in tests.
	sleepFunc = func(context.Context, time.Duration) error { return nil }
}

func TestRetrySucceedsOnFirstAttempt(t *testing.T) {
	r := newTestRegistry(t)
	calls := 0
	m := defineModel(t, r, "test/ok", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		calls++
		return &genkit.ModelResponse{Message: genkit.NewModelTextMessage("ok")}, nil
	})

	retry := &Retry{}
	registerTestMiddleware(r, "retry", retry)

	resp, err := r.Generate(ctx, genkit.WithModel(m), genkit.WithPrompt("hello"), genkit.WithUse(retry))
	if err != nil {
		t.Fatal(err)
	}
	if resp.Text() != "ok" {
		t.Errorf("got %q, want %q", resp.Text(), "ok")
	}
	if calls != 1 {
		t.Errorf("got %d calls, want 1", calls)
	}
}

func TestRetryRecoversAfterTransientError(t *testing.T) {
	r := newTestRegistry(t)
	calls := 0
	m := defineModel(t, r, "test/transient", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		calls++
		if calls <= 2 {
			return nil, status.Errorf(status.ErrUnavailable, "service down")
		}
		return &genkit.ModelResponse{Message: genkit.NewModelTextMessage("recovered")}, nil
	})

	retry := &Retry{}
	registerTestMiddleware(r, "retry", retry)

	resp, err := r.Generate(ctx, genkit.WithModel(m), genkit.WithPrompt("hello"), genkit.WithUse(retry))
	if err != nil {
		t.Fatal(err)
	}
	if resp.Text() != "recovered" {
		t.Errorf("got %q, want %q", resp.Text(), "recovered")
	}
	if calls != 3 {
		t.Errorf("got %d calls, want 3", calls)
	}
}

func TestRetryExhaustsMaxRetries(t *testing.T) {
	r := newTestRegistry(t)
	calls := 0
	m := defineModel(t, r, "test/alwaysfail", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		calls++
		return nil, status.Errorf(status.ErrUnavailable, "always failing")
	})

	retry := &Retry{MaxRetries: 2}
	registerTestMiddleware(r, "retry", retry)

	_, err := r.Generate(ctx, genkit.WithModel(m), genkit.WithPrompt("hello"), genkit.WithUse(retry))
	if err == nil {
		t.Fatal("expected error, got nil")
	}
	// 1 initial + 2 retries = 3 calls
	if calls != 3 {
		t.Errorf("got %d calls, want 3", calls)
	}
}

func TestRetryDoesNotRetryNonMatchingStatus(t *testing.T) {
	r := newTestRegistry(t)
	calls := 0
	m := defineModel(t, r, "test/badarg", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		calls++
		return nil, status.Errorf(status.ErrInvalidArgument, "bad input")
	})

	retry := &Retry{}
	registerTestMiddleware(r, "retry", retry)

	_, err := r.Generate(ctx, genkit.WithModel(m), genkit.WithPrompt("hello"), genkit.WithUse(retry))
	if err == nil {
		t.Fatal("expected error, got nil")
	}
	if calls != 1 {
		t.Errorf("got %d calls, want 1 (no retries for INVALID_ARGUMENT)", calls)
	}
}

func TestRetryRetriesUnclassifiedErrors(t *testing.T) {
	r := newTestRegistry(t)
	calls := 0
	m := defineModel(t, r, "test/plainerr", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		calls++
		if calls == 1 {
			return nil, fmt.Errorf("network timeout")
		}
		return &genkit.ModelResponse{Message: genkit.NewModelTextMessage("ok")}, nil
	})

	retry := &Retry{}
	registerTestMiddleware(r, "retry", retry)

	resp, err := r.Generate(ctx, genkit.WithModel(m), genkit.WithPrompt("hello"), genkit.WithUse(retry))
	if err != nil {
		t.Fatal(err)
	}
	if resp.Text() != "ok" {
		t.Errorf("got %q, want %q", resp.Text(), "ok")
	}
	if calls != 2 {
		t.Errorf("got %d calls, want 2", calls)
	}
}

// Unclassified errors are retried regardless of Statuses, so
// narrowing the list must not silently stop retrying transient network errors.
func TestRetryRetriesUnclassifiedErrorWithNarrowedStatuses(t *testing.T) {
	r := newTestRegistry(t)
	calls := 0
	m := defineModel(t, r, "test/narrowed", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		calls++
		if calls == 1 {
			return nil, fmt.Errorf("connection reset")
		}
		return &genkit.ModelResponse{Message: genkit.NewModelTextMessage("ok")}, nil
	})

	retry := &Retry{Statuses: []status.Name{status.Unavailable}}
	registerTestMiddleware(r, "retry", retry)

	resp, err := r.Generate(ctx, genkit.WithModel(m), genkit.WithPrompt("hello"), genkit.WithUse(retry))
	if err != nil {
		t.Fatal(err)
	}
	if resp.Text() != "ok" {
		t.Errorf("got %q, want %q", resp.Text(), "ok")
	}
	if calls != 2 {
		t.Errorf("got %d calls, want 2 (unclassified errors retry regardless of Statuses)", calls)
	}
}

func TestRetryCustomStatuses(t *testing.T) {
	r := newTestRegistry(t)
	calls := 0
	m := defineModel(t, r, "test/forbidden", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		calls++
		return nil, status.Errorf(status.ErrPermissionDenied, "forbidden")
	})

	retry := &Retry{
		Statuses:   []status.Name{status.PermissionDenied},
		MaxRetries: 1,
	}
	registerTestMiddleware(r, "retry", retry)

	_, err := r.Generate(ctx, genkit.WithModel(m), genkit.WithPrompt("hello"), genkit.WithUse(retry))
	if err == nil {
		t.Fatal("expected error, got nil")
	}
	// 1 initial + 1 retry = 2 calls
	if calls != 2 {
		t.Errorf("got %d calls, want 2", calls)
	}
}

func TestRetryBackoffDelays(t *testing.T) {
	r := newTestRegistry(t)
	m := defineModel(t, r, "test/delays", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		return nil, status.Errorf(status.ErrUnavailable, "down")
	})

	var delays []time.Duration
	origSleep := sleepFunc
	sleepFunc = func(_ context.Context, d time.Duration) error { delays = append(delays, d); return nil }
	defer func() { sleepFunc = origSleep }()

	retry := &Retry{
		MaxRetries:     3,
		InitialDelayMs: 100,
		BackoffFactor:  2,
		NoJitter:       true,
	}
	registerTestMiddleware(r, "retry", retry)

	_, _ = r.Generate(ctx, genkit.WithModel(m), genkit.WithPrompt("hello"), genkit.WithUse(retry))

	if len(delays) != 3 {
		t.Fatalf("got %d delays, want 3", len(delays))
	}
	// With no jitter and factor 2: 100ms, 200ms, 400ms
	want := []time.Duration{100 * time.Millisecond, 200 * time.Millisecond, 400 * time.Millisecond}
	for i, got := range delays {
		if got != want[i] {
			t.Errorf("delay[%d] = %v, want %v", i, got, want[i])
		}
	}
}

func TestRetryMaxDelayClamp(t *testing.T) {
	r := newTestRegistry(t)
	m := defineModel(t, r, "test/clamp", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		return nil, status.Errorf(status.ErrUnavailable, "down")
	})

	var delays []time.Duration
	origSleep := sleepFunc
	sleepFunc = func(_ context.Context, d time.Duration) error { delays = append(delays, d); return nil }
	defer func() { sleepFunc = origSleep }()

	retry := &Retry{
		MaxRetries:     3,
		InitialDelayMs: 500,
		MaxDelayMs:     600,
		BackoffFactor:  2,
		NoJitter:       true,
	}
	registerTestMiddleware(r, "retry", retry)

	_, _ = r.Generate(ctx, genkit.WithModel(m), genkit.WithPrompt("hello"), genkit.WithUse(retry))

	if len(delays) != 3 {
		t.Fatalf("got %d delays, want 3", len(delays))
	}
	// 500ms, then 1000ms clamped to 600ms, then still 600ms (clamped again)
	want := []time.Duration{500 * time.Millisecond, 600 * time.Millisecond, 600 * time.Millisecond}
	for i, got := range delays {
		if got != want[i] {
			t.Errorf("delay[%d] = %v, want %v", i, got, want[i])
		}
	}
}

// If the caller cancels while we are sleeping between attempts, the retry
// loop should bail out immediately rather than running more attempts.
func TestRetryStopsWhenContextCanceledDuringBackoff(t *testing.T) {
	r := newTestRegistry(t)
	calls := 0
	m := defineModel(t, r, "test/ctxcancel", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		calls++
		return nil, status.Errorf(status.ErrUnavailable, "down")
	})

	reqCtx, cancel := context.WithCancel(context.Background())
	origSleep := sleepFunc
	sleepFunc = func(c context.Context, _ time.Duration) error {
		cancel() // simulate caller disconnecting mid-backoff
		return c.Err()
	}
	defer func() { sleepFunc = origSleep }()

	retry := &Retry{MaxRetries: 5}
	registerTestMiddleware(r, "retry", retry)

	_, err := r.Generate(reqCtx, genkit.WithModel(m), genkit.WithPrompt("hello"), genkit.WithUse(retry))
	if err == nil {
		t.Fatal("expected error, got nil")
	}
	// Only the initial attempt should have run; the backoff was aborted.
	if calls != 1 {
		t.Errorf("got %d calls, want 1 (aborted after first attempt)", calls)
	}
}

var ctx = context.Background()

// TestUnclassifiedErrorsKeepTheirContract pins the distinction Classified
// draws. An error chain can carry a typed-nil *status.Error without anything
// having classified it, and reading that as a deliberate INTERNAL would retry
// it here and fail over to a different billed model in the fallback middleware.
func TestUnclassifiedErrorsKeepTheirContract(t *testing.T) {
	var typedNil *status.Error
	unclassified := fmt.Errorf("provider blew up: %w", typedNil)

	// Retry's contract: an unclassified error is always retried, whatever the
	// status list says.
	if !isRetryable(unclassified, []status.Name{status.Unavailable}) {
		t.Error("isRetryable = false for an unclassified error, want true regardless of the list")
	}
	// Fallback's contract: an unclassified error propagates instead.
	if isFallbackRetryable(unclassified, defaultFallbackStatuses) {
		t.Error("isFallbackRetryable = true for an unclassified error, want false")
	}
	// A deliberate INTERNAL is still honored on both sides.
	classified := status.Errorf(status.ErrInternal, "the plugin said so")
	if !isRetryable(classified, defaultRetryStatuses) {
		t.Error("isRetryable = false for a deliberate INTERNAL")
	}
	if !isFallbackRetryable(classified, defaultFallbackStatuses) {
		t.Error("isFallbackRetryable = false for a deliberate INTERNAL")
	}
}

func TestRetryJitterRespectsMaxDelay(t *testing.T) {
	r := newTestRegistry(t)
	m := defineModel(t, r, "test/jittercap", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		return nil, status.Errorf(status.ErrUnavailable, "down")
	})

	var delays []time.Duration
	origSleep := sleepFunc
	sleepFunc = func(_ context.Context, d time.Duration) error { delays = append(delays, d); return nil }
	defer func() { sleepFunc = origSleep }()

	retry := &Retry{
		MaxRetries:     8,
		InitialDelayMs: 100,
		MaxDelayMs:     500,
		BackoffFactor:  2,
		NoJitter:       false,
	}
	_, _ = r.Generate(ctx, genkit.WithModel(m), genkit.WithPrompt("hello"), genkit.WithUse(retry))

	if len(delays) != 8 {
		t.Fatalf("got %d delays, want 8", len(delays))
	}
	for i, d := range delays {
		if d < 0 || d > 500*time.Millisecond {
			t.Errorf("delay[%d] = %v, want in [0, 500ms]", i, d)
		}
	}
}

func TestRetryHonorsRetryAfter(t *testing.T) {
	r := newTestRegistry(t)
	calls := 0
	m := defineModel(t, r, "test/retryafter", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		calls++
		if calls == 1 {
			return nil, status.Errorf(status.ErrResourceExhausted, "rate limited").
				WithDetails(map[string]any{"retryAfterMs": int64(5000)})
		}
		if calls == 2 {
			return nil, status.Errorf(status.ErrResourceExhausted, "rate limited again").
				WithDetails(map[string]any{"retryAfterMs": float64(75000)})
		}
		return &genkit.ModelResponse{Message: genkit.NewModelTextMessage("ok")}, nil
	})

	var delays []time.Duration
	origSleep := sleepFunc
	sleepFunc = func(_ context.Context, d time.Duration) error { delays = append(delays, d); return nil }
	defer func() { sleepFunc = origSleep }()

	retry := &Retry{
		MaxRetries:     3,
		InitialDelayMs: 100,
		MaxDelayMs:     60000,
		NoJitter:       true,
	}
	resp, err := r.Generate(ctx, genkit.WithModel(m), genkit.WithPrompt("hello"), genkit.WithUse(retry))
	if err != nil {
		t.Fatal(err)
	}
	if resp.Text() != "ok" {
		t.Errorf("got %q, want %q", resp.Text(), "ok")
	}
	if len(delays) != 2 {
		t.Fatalf("got %d delays, want 2", len(delays))
	}
	if delays[0] != 5*time.Second {
		t.Errorf("delay[0] = %v, want 5s", delays[0])
	}
	if delays[1] != 75*time.Second {
		t.Errorf("delay[1] = %v, want 75s", delays[1])
	}
}

func TestRetryStreamBoundary(t *testing.T) {
	t.Run("does not retry after a chunk has been emitted", func(t *testing.T) {
		r := newTestRegistry(t)
		calls := 0
		m := defineModel(t, r, "test/midstream", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			calls++
			if cb != nil {
				_ = cb(ctx, &genkit.ModelResponseChunk{Content: []*genkit.Part{genkit.NewTextPart("partial")}})
			}
			return nil, status.Errorf(status.ErrUnavailable, "stream dropped")
		})

		var streamed []string
		_, err := r.Generate(ctx, genkit.WithModel(m), genkit.WithPrompt("hello"),
			genkit.WithStreaming(func(_ context.Context, c *genkit.ModelResponseChunk) error {
				streamed = append(streamed, c.Text())
				return nil
			}),
			genkit.WithUse(&Retry{MaxRetries: 3}),
		)
		if err == nil {
			t.Fatal("expected error, got nil")
		}
		if calls != 1 {
			t.Errorf("calls = %d, want 1 (must not retry after emitting chunks)", calls)
		}
		if len(streamed) != 1 || streamed[0] != "partial" {
			t.Errorf("streamed = %v, want [partial]", streamed)
		}
	})

	t.Run("retries when failure happens before any chunk is emitted", func(t *testing.T) {
		r := newTestRegistry(t)
		calls := 0
		m := defineModel(t, r, "test/prestream", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			calls++
			if calls == 1 {
				return nil, status.Errorf(status.ErrUnavailable, "connect failed")
			}
			if cb != nil {
				_ = cb(ctx, &genkit.ModelResponseChunk{Content: []*genkit.Part{genkit.NewTextPart("clean")}})
			}
			return &genkit.ModelResponse{Message: genkit.NewModelTextMessage("clean")}, nil
		})

		var streamed []string
		resp, err := r.Generate(ctx, genkit.WithModel(m), genkit.WithPrompt("hello"),
			genkit.WithStreaming(func(_ context.Context, c *genkit.ModelResponseChunk) error {
				streamed = append(streamed, c.Text())
				return nil
			}),
			genkit.WithUse(&Retry{MaxRetries: 2}),
		)
		if err != nil {
			t.Fatal(err)
		}
		if calls != 2 || resp.Text() != "clean" || len(streamed) != 1 || streamed[0] != "clean" {
			t.Errorf("calls=%d text=%q streamed=%v", calls, resp.Text(), streamed)
		}
	})
}

func TestRetryLargeBackoffFactorDoesNotOverflow(t *testing.T) {
	r := newTestRegistry(t)
	m := defineModel(t, r, "test/overflow", func(ctx context.Context, req *genkit.ModelRequest, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		return nil, status.Errorf(status.ErrUnavailable, "down")
	})

	var delays []time.Duration
	origSleep := sleepFunc
	sleepFunc = func(_ context.Context, d time.Duration) error { delays = append(delays, d); return nil }
	defer func() { sleepFunc = origSleep }()

	retry := &Retry{
		MaxRetries:     3,
		InitialDelayMs: 1000,
		MaxDelayMs:     60000,
		BackoffFactor:  1e18,
		NoJitter:       true,
	}
	_, _ = r.Generate(ctx, genkit.WithModel(m), genkit.WithPrompt("hello"), genkit.WithUse(retry))

	want := []time.Duration{time.Second, 60 * time.Second, 60 * time.Second}
	if len(delays) != len(want) {
		t.Fatalf("got %d delays (%v), want %v", len(delays), delays, want)
	}
	for i, d := range delays {
		if d != want[i] {
			t.Errorf("delay[%d] = %v, want %v", i, d, want[i])
		}
	}
}
