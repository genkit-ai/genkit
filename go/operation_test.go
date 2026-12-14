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

package genkit

import (
	"context"
	"errors"
	"math"
	"testing"
	"time"

	"genkit.dev/genkit/v2/action"
	"genkit.dev/genkit/v2/status"
)

// fakeWaitClock replaces waitNow and waitSleep for the duration of t so
// WaitOperation tests run without real wall-clock waits and can inspect every
// sleep duration.
type fakeWaitClock struct {
	now    time.Time
	sleeps []time.Duration
	onStep func(d time.Duration)
}

func installFakeWaitClock(t *testing.T) *fakeWaitClock {
	t.Helper()
	c := &fakeWaitClock{now: time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)}
	origNow, origSleep := waitNow, waitSleep
	waitNow = func() time.Time { return c.now }
	waitSleep = func(ctx context.Context, d time.Duration) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		c.sleeps = append(c.sleeps, d)
		c.now = c.now.Add(d)
		if c.onStep != nil {
			c.onStep(d)
		}
		return ctx.Err()
	}
	t.Cleanup(func() {
		waitNow = origNow
		waitSleep = origSleep
	})
	return c
}

func TestWaitOperation(t *testing.T) {
	ctx := context.Background()

	t.Run("already done returns immediately without polling", func(t *testing.T) {
		clock := installFakeWaitClock(t)
		g := MustInit(ctx)
		var checks int
		g.DefineBackgroundModel("test/done", nil,
			func(ctx context.Context, req *ModelRequest, _ any) (*ModelOperation, error) {
				return &ModelOperation{
					ID:     "op-done",
					Done:   true,
					Output: &ModelResponse{Message: NewModelTextMessage("ready")},
				}, nil
			},
			func(ctx context.Context, op *ModelOperation) (*ModelOperation, error) {
				checks++
				return op, nil
			},
		)

		op, err := g.GenerateOperation(ctx, WithModelName("test/done"), WithPrompt("go"))
		if err != nil {
			t.Fatalf("GenerateOperation() error = %v", err)
		}
		got, err := g.WaitOperation(ctx, op, WithWaitTimeout(0))
		if err != nil {
			t.Fatalf("WaitOperation() error = %v", err)
		}
		if checks != 0 || len(clock.sleeps) != 0 {
			t.Errorf("checks=%d sleeps=%v, want none", checks, clock.sleeps)
		}
		if got.Output.Text() != "ready" {
			t.Errorf("Output.Text() = %q, want ready", got.Output.Text())
		}
	})

	t.Run("polls at configured interval until done", func(t *testing.T) {
		clock := installFakeWaitClock(t)
		g := MustInit(ctx)
		var checks int
		g.DefineBackgroundModel("test/poll", nil,
			func(ctx context.Context, req *ModelRequest, _ any) (*ModelOperation, error) {
				return &ModelOperation{ID: "op-poll", Done: false}, nil
			},
			func(ctx context.Context, op *ModelOperation) (*ModelOperation, error) {
				checks++
				if checks < 3 {
					return &ModelOperation{ID: op.ID, Done: false, Metadata: map[string]any{"step": checks}}, nil
				}
				return &ModelOperation{
					ID:     op.ID,
					Done:   true,
					Output: &ModelResponse{Message: NewModelTextMessage("finished")},
				}, nil
			},
		)

		op, err := g.GenerateOperation(ctx, WithModelName("test/poll"), WithPrompt("go"))
		if err != nil {
			t.Fatalf("GenerateOperation() error = %v", err)
		}
		got, err := g.WaitOperation(ctx, op, WithPollInterval(2*time.Second))
		if err != nil {
			t.Fatalf("WaitOperation() error = %v", err)
		}
		if checks != 3 || len(clock.sleeps) != 3 {
			t.Fatalf("checks=%d sleeps=%v, want 3 polls", checks, clock.sleeps)
		}
		for i, d := range clock.sleeps {
			if d != 2*time.Second {
				t.Errorf("sleep[%d] = %v, want 2s", i, d)
			}
		}
		if got.Output.Text() != "finished" {
			t.Errorf("Output.Text() = %q, want finished", got.Output.Text())
		}
	})

	t.Run("operation finishing with error returns final snapshot and error", func(t *testing.T) {
		installFakeWaitClock(t)
		g := MustInit(ctx)
		g.DefineBackgroundModel("test/op-err", nil,
			func(ctx context.Context, req *ModelRequest, _ any) (*ModelOperation, error) {
				return &ModelOperation{ID: "op-err", Done: false}, nil
			},
			func(ctx context.Context, op *ModelOperation) (*ModelOperation, error) {
				return &ModelOperation{
					ID:       op.ID,
					Done:     true,
					Error:    status.Errorf(status.ErrInvalidArgument, "bad video prompt"),
					Metadata: map[string]any{"reason": "policy"},
				}, nil
			},
		)

		op, err := g.GenerateOperation(ctx, WithModelName("test/op-err"), WithPrompt("go"))
		if err != nil {
			t.Fatalf("GenerateOperation() error = %v", err)
		}
		got, err := g.WaitOperation(ctx, op)
		if !errors.Is(err, status.ErrInvalidArgument) {
			t.Fatalf("WaitOperation() error = %v, want ErrInvalidArgument", err)
		}
		if got == nil || !got.Done || got.Metadata["reason"] != "policy" {
			t.Errorf("final snapshot = %+v, want done snapshot with metadata", got)
		}
	})

	t.Run("operation error with OK or invalid status normalizes to UNKNOWN", func(t *testing.T) {
		g := MustInit(ctx)
		for _, tc := range []struct {
			name   string
			status status.Name
		}{
			{"OK status", status.OK},
			{"empty status", ""},
			{"bogus status", status.Name("BOGUS")},
		} {
			t.Run(tc.name, func(t *testing.T) {
				op := &ModelOperation{
					Action: "/background-model/test/x",
					ID:     "op-1",
					Done:   true,
					Error:  &status.Error{Status: tc.status, Message: "boom"},
				}
				got, err := g.WaitOperation(ctx, op)
				if !errors.Is(err, status.ErrUnknown) {
					t.Errorf("error = %v, want ErrUnknown", err)
				}
				if got != op {
					t.Errorf("snapshot = %v, want original op", got)
				}
			})
		}
	})

	t.Run("timeout caps final sleep at deadline and returns latest snapshot", func(t *testing.T) {
		clock := installFakeWaitClock(t)
		g := MustInit(ctx)
		var checks int
		g.DefineBackgroundModel("test/slow", nil,
			func(ctx context.Context, req *ModelRequest, _ any) (*ModelOperation, error) {
				return &ModelOperation{ID: "op-slow", Done: false, Metadata: map[string]any{"step": 0}}, nil
			},
			func(ctx context.Context, op *ModelOperation) (*ModelOperation, error) {
				checks++
				return &ModelOperation{ID: op.ID, Done: false, Metadata: map[string]any{"step": checks}}, nil
			},
		)

		op, err := g.GenerateOperation(ctx, WithModelName("test/slow"), WithPrompt("go"))
		if err != nil {
			t.Fatalf("GenerateOperation() error = %v", err)
		}
		got, err := g.WaitOperation(ctx, op, WithPollInterval(5*time.Second), WithWaitTimeout(7*time.Second))
		if !errors.Is(err, status.ErrDeadlineExceeded) {
			t.Fatalf("WaitOperation() error = %v, want ErrDeadlineExceeded", err)
		}
		if len(clock.sleeps) != 2 || clock.sleeps[0] != 5*time.Second || clock.sleeps[1] != 2*time.Second {
			t.Errorf("sleeps = %v, want [5s 2s]", clock.sleeps)
		}
		if got == nil || got.Metadata["step"] != 2 {
			t.Errorf("latest snapshot = %+v, want step=2", got)
		}
	})

	t.Run("zero timeout fails immediately when not done", func(t *testing.T) {
		clock := installFakeWaitClock(t)
		g := MustInit(ctx)
		var checks int
		g.DefineBackgroundModel("test/zero-timeout", nil,
			func(ctx context.Context, req *ModelRequest, _ any) (*ModelOperation, error) {
				return &ModelOperation{ID: "op-0", Done: false}, nil
			},
			func(ctx context.Context, op *ModelOperation) (*ModelOperation, error) {
				checks++
				return op, nil
			},
		)

		op, _ := g.GenerateOperation(ctx, WithModelName("test/zero-timeout"), WithPrompt("go"))
		got, err := g.WaitOperation(ctx, op, WithWaitTimeout(0))
		if !errors.Is(err, status.ErrDeadlineExceeded) {
			t.Fatalf("WaitOperation(timeout=0) error = %v, want ErrDeadlineExceeded", err)
		}
		if checks != 0 || len(clock.sleeps) != 0 {
			t.Errorf("checks=%d sleeps=%v, want none", checks, clock.sleeps)
		}
		if got.ID != "op-0" {
			t.Errorf("snapshot ID = %q, want op-0", got.ID)
		}
	})

	t.Run("context cancellation stops polling and returns latest snapshot", func(t *testing.T) {
		clock := installFakeWaitClock(t)
		g := MustInit(ctx)
		cancelCtx, cancel := context.WithCancel(ctx)
		var checks int
		g.DefineBackgroundModel("test/cancel-wait", nil,
			func(ctx context.Context, req *ModelRequest, _ any) (*ModelOperation, error) {
				return &ModelOperation{ID: "op-c", Done: false, Metadata: map[string]any{"step": 0}}, nil
			},
			func(ctx context.Context, op *ModelOperation) (*ModelOperation, error) {
				checks++
				if checks == 1 {
					return &ModelOperation{ID: op.ID, Done: false, Metadata: map[string]any{"step": 1}}, nil
				}
				return op, nil
			},
		)

		op, _ := g.GenerateOperation(ctx, WithModelName("test/cancel-wait"), WithPrompt("go"))
		clock.onStep = func(time.Duration) {
			if checks == 1 {
				cancel()
			}
		}
		got, err := g.WaitOperation(cancelCtx, op, WithPollInterval(time.Second))
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("WaitOperation() error = %v, want context.Canceled", err)
		}
		if got == nil || got.Metadata["step"] != 1 {
			t.Errorf("latest snapshot = %+v, want step=1", got)
		}
	})

	t.Run("pre-cancelled context fails immediately even when op is done", func(t *testing.T) {
		g := MustInit(ctx)
		cancelCtx, cancel := context.WithCancel(ctx)
		cancel()
		op := &ModelOperation{Action: "/background-model/test/x", ID: "op-1", Done: true}
		got, err := g.WaitOperation(cancelCtx, op)
		if !errors.Is(err, context.Canceled) {
			t.Errorf("error = %v, want context.Canceled", err)
		}
		if got != op {
			t.Errorf("snapshot = %v, want original op", got)
		}
	})

	t.Run("retries transient check errors with exponential backoff and resets after success", func(t *testing.T) {
		clock := installFakeWaitClock(t)
		g := MustInit(ctx)
		var checks int
		g.DefineBackgroundModel("test/flaky", nil,
			func(ctx context.Context, req *ModelRequest, _ any) (*ModelOperation, error) {
				return &ModelOperation{ID: "op-flaky", Done: false}, nil
			},
			func(ctx context.Context, op *ModelOperation) (*ModelOperation, error) {
				checks++
				switch checks {
				case 1, 2:
					return nil, status.Errorf(status.ErrUnavailable, "blip %d", checks)
				case 3:
					// Success resets consecutive failure count and delay.
					return &ModelOperation{ID: op.ID, Done: false, Metadata: map[string]any{"ok": true}}, nil
				case 4:
					// Unclassified network error is also retried.
					return nil, errors.New("connection reset")
				default:
					return &ModelOperation{ID: op.ID, Done: true, Output: &ModelResponse{Message: NewModelTextMessage("ok")}}, nil
				}
			},
		)

		op, _ := g.GenerateOperation(ctx, WithModelName("test/flaky"), WithPrompt("go"))
		got, err := g.WaitOperation(ctx, op,
			WithPollInterval(time.Second),
			WithWaitRetry(WaitRetryOptions{
				MaxRetries:    2,
				InitialDelay:  2 * time.Second,
				MaxDelay:      5 * time.Second,
				BackoffFactor: 2,
				NoJitter:      true,
			}),
		)
		if err != nil {
			t.Fatalf("WaitOperation() error = %v", err)
		}
		if got.Output.Text() != "ok" {
			t.Errorf("Output.Text() = %q, want ok", got.Output.Text())
		}
		// Sleeps:
		// 1: initial poll (1s) -> fail #1 -> next delay 2s
		// 2: retry #1 (2s) -> fail #2 -> next delay 4s
		// 3: retry #2 (4s) -> success (not done) -> reset delay to 1s, failures=0
		// 4: poll (1s) -> fail #1 -> next delay 2s
		// 5: retry #1 (2s) -> done
		wantSleeps := []time.Duration{
			1 * time.Second,
			2 * time.Second,
			4 * time.Second,
			1 * time.Second,
			2 * time.Second,
		}
		if len(clock.sleeps) != len(wantSleeps) {
			t.Fatalf("sleeps = %v, want %v", clock.sleeps, wantSleeps)
		}
		for i, want := range wantSleeps {
			if clock.sleeps[i] != want {
				t.Errorf("sleep[%d] = %v, want %v", i, clock.sleeps[i], want)
			}
		}
	})

	t.Run("exhausted retries returns last check error and latest snapshot", func(t *testing.T) {
		installFakeWaitClock(t)
		g := MustInit(ctx)
		var checks int
		g.DefineBackgroundModel("test/down", nil,
			func(ctx context.Context, req *ModelRequest, _ any) (*ModelOperation, error) {
				return &ModelOperation{ID: "op-down", Done: false}, nil
			},
			func(ctx context.Context, op *ModelOperation) (*ModelOperation, error) {
				checks++
				return nil, status.Errorf(status.ErrUnavailable, "down %d", checks)
			},
		)

		op, _ := g.GenerateOperation(ctx, WithModelName("test/down"), WithPrompt("go"))
		got, err := g.WaitOperation(ctx, op,
			WithPollInterval(time.Second),
			WithWaitRetry(WaitRetryOptions{MaxRetries: 2, NoJitter: true}),
		)
		if !errors.Is(err, status.ErrUnavailable) {
			t.Fatalf("error = %v, want ErrUnavailable", err)
		}
		if checks != 3 {
			t.Errorf("checks = %d, want 3 (1 initial + 2 retries)", checks)
		}
		if got == nil || got.ID != "op-down" {
			t.Errorf("snapshot = %+v, want op-down", got)
		}
	})

	t.Run("non-retryable check error fails immediately without retry", func(t *testing.T) {
		installFakeWaitClock(t)
		g := MustInit(ctx)
		var checks int
		g.DefineBackgroundModel("test/notfound", nil,
			func(ctx context.Context, req *ModelRequest, _ any) (*ModelOperation, error) {
				return &ModelOperation{ID: "op-nf", Done: false}, nil
			},
			func(ctx context.Context, op *ModelOperation) (*ModelOperation, error) {
				checks++
				return nil, status.Errorf(status.ErrNotFound, "missing")
			},
		)

		op, _ := g.GenerateOperation(ctx, WithModelName("test/notfound"), WithPrompt("go"))
		_, err := g.WaitOperation(ctx, op, WithPollInterval(time.Second))
		if !errors.Is(err, status.ErrNotFound) {
			t.Fatalf("error = %v, want ErrNotFound", err)
		}
		if checks != 1 {
			t.Errorf("checks = %d, want 1", checks)
		}
	})

	t.Run("WithoutWaitRetry disables retries and last-wins applies", func(t *testing.T) {
		installFakeWaitClock(t)
		g := MustInit(ctx)
		var checks int
		g.DefineBackgroundModel("test/noretry", nil,
			func(ctx context.Context, req *ModelRequest, _ any) (*ModelOperation, error) {
				return &ModelOperation{ID: "op-nr", Done: false}, nil
			},
			func(ctx context.Context, op *ModelOperation) (*ModelOperation, error) {
				checks++
				return nil, status.Errorf(status.ErrUnavailable, "blip")
			},
		)

		op, _ := g.GenerateOperation(ctx, WithModelName("test/noretry"), WithPrompt("go"))
		_, err := g.WaitOperation(ctx, op, WithPollInterval(time.Second), WithWaitRetry(WaitRetryOptions{MaxRetries: 5}), WithoutWaitRetry())
		if !errors.Is(err, status.ErrUnavailable) {
			t.Fatalf("error = %v, want ErrUnavailable", err)
		}
		if checks != 1 {
			t.Errorf("checks = %d, want 1 when WithoutWaitRetry wins", checks)
		}

		checks = 0
		_, err = g.WaitOperation(ctx, op, WithPollInterval(time.Second), WithoutWaitRetry(), WithWaitRetry(WaitRetryOptions{MaxRetries: 1, NoJitter: true}))
		if !errors.Is(err, status.ErrUnavailable) {
			t.Fatalf("error = %v, want ErrUnavailable", err)
		}
		if checks != 2 {
			t.Errorf("checks = %d, want 2 when WithWaitRetry overrides WithoutWaitRetry", checks)
		}
	})

	t.Run("timeout during retry preserves last check error as cause", func(t *testing.T) {
		installFakeWaitClock(t)
		g := MustInit(ctx)
		g.DefineBackgroundModel("test/timeout-retry", nil,
			func(ctx context.Context, req *ModelRequest, _ any) (*ModelOperation, error) {
				return &ModelOperation{ID: "op-tr", Done: false}, nil
			},
			func(ctx context.Context, op *ModelOperation) (*ModelOperation, error) {
				return nil, status.Errorf(status.ErrUnavailable, "still down")
			},
		)

		op, _ := g.GenerateOperation(ctx, WithModelName("test/timeout-retry"), WithPrompt("go"))
		_, err := g.WaitOperation(ctx, op,
			WithPollInterval(5*time.Second),
			WithWaitTimeout(5*time.Second),
			WithWaitRetry(WaitRetryOptions{MaxRetries: 3, NoJitter: true}),
		)
		if !errors.Is(err, status.ErrDeadlineExceeded) {
			t.Fatalf("error = %v, want ErrDeadlineExceeded", err)
		}
		if !errors.Is(err, status.ErrUnavailable) {
			t.Errorf("error = %v, want underlying ErrUnavailable cause preserved", err)
		}
	})

	t.Run("works with generic non-model background action", func(t *testing.T) {
		installFakeWaitClock(t)
		g := MustInit(ctx)
		ba := defineBackgroundAction(g, "test/custom-bg", action.TypeCustom, nil,
			func(ctx context.Context, in string) (*action.Operation[string], error) {
				return &action.Operation[string]{ID: "custom-1", Done: false}, nil
			},
			func(ctx context.Context, op *action.Operation[string]) (*action.Operation[string], error) {
				return &action.Operation[string]{ID: op.ID, Done: true, Output: "done-value"}, nil
			},
			nil,
		)

		op, err := ba.Start(ctx, "in")
		if err != nil {
			t.Fatalf("Start() error = %v", err)
		}
		got, err := g.WaitOperation(ctx, op, WithPollInterval(time.Second))
		if err != nil {
			t.Fatalf("WaitOperation() error = %v", err)
		}
		if !got.Done || got.Output != "done-value" {
			t.Errorf("got = %+v, want done-value", got)
		}
	})

	t.Run("validation rejects bad operation and bad options", func(t *testing.T) {
		g := MustInit(ctx)
		validOp := &ModelOperation{Action: "/background-model/test/x", ID: "op-1"}

		if _, err := g.WaitOperation[*ModelResponse](ctx, nil); !errors.Is(err, status.ErrInvalidArgument) {
			t.Errorf("nil op error = %v, want ErrInvalidArgument", err)
		}
		if _, err := g.WaitOperation(ctx, &ModelOperation{ID: "op-1"}); !errors.Is(err, status.ErrInvalidArgument) {
			t.Errorf("empty action error = %v, want ErrInvalidArgument", err)
		}

		for _, tc := range []struct {
			name string
			opt  WaitOption
		}{
			{"zero poll interval", WithPollInterval(0)},
			{"negative poll interval", WithPollInterval(-time.Second)},
			{"negative timeout", WithWaitTimeout(-time.Second)},
			{"negative maxRetries", WithWaitRetry(WaitRetryOptions{MaxRetries: -1})},
			{"negative initialDelay", WithWaitRetry(WaitRetryOptions{InitialDelay: -time.Second})},
			{"negative maxDelay", WithWaitRetry(WaitRetryOptions{MaxDelay: -time.Second})},
			{"negative backoff", WithWaitRetry(WaitRetryOptions{BackoffFactor: -1})},
			{"NaN backoff", WithWaitRetry(WaitRetryOptions{BackoffFactor: math.NaN()})},
			{"Inf backoff", WithWaitRetry(WaitRetryOptions{BackoffFactor: math.Inf(1)})},
		} {
			t.Run(tc.name, func(t *testing.T) {
				if _, err := g.WaitOperation(ctx, validOp, tc.opt); !errors.Is(err, status.ErrInvalidArgument) {
					t.Errorf("WaitOperation(%s) error = %v, want ErrInvalidArgument", tc.name, err)
				}
			})
		}
	})
}
