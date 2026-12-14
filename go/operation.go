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
	"math"
	"math/rand/v2"
	"slices"
	"time"

	"genkit.dev/genkit/v2/action"
	"genkit.dev/genkit/v2/internal/base"
	"genkit.dev/genkit/v2/logger"
	"genkit.dev/genkit/v2/status"
)

const (
	defaultPollInterval      = 5 * time.Second
	defaultWaitMaxRetries    = 3
	defaultWaitMaxDelay      = time.Minute
	defaultWaitBackoffFactor = 2.0
)

var defaultWaitRetryStatuses = []status.Name{
	status.Unavailable,
	status.DeadlineExceeded,
	status.ResourceExhausted,
	status.Aborted,
	status.Internal,
}

// Package-level timeout and sleep hooks, overridable in tests.
var (
	waitDeadline = func(ctx context.Context, d time.Duration) (context.Context, context.CancelFunc) {
		return context.WithTimeout(ctx, d)
	}
	waitSleep = func(ctx context.Context, d time.Duration) error {
		t := time.NewTimer(d)
		defer t.Stop()
		select {
		case <-t.C:
			return nil
		case <-ctx.Done():
			return ctx.Err()
		}
	}
)

// WaitOption configures [Genkit.WaitOperation].
type WaitOption interface {
	applyWait(*waitOptions)
}

type waitOptions struct {
	interval      time.Duration
	intervalSet   bool
	timeout       time.Duration
	timeoutSet    bool
	retry         *WaitRetryOptions
	retryDisabled bool
}

type waitOptionFunc func(*waitOptions)

func (f waitOptionFunc) applyWait(o *waitOptions) { f(o) }

// WithPollInterval sets the delay between status checks in
// [Genkit.WaitOperation]. Defaults to 5 seconds. Must be positive.
func WithPollInterval(d time.Duration) WaitOption {
	return waitOptionFunc(func(o *waitOptions) {
		o.interval = d
		o.intervalSet = true
	})
}

// WithWaitTimeout bounds how long [Genkit.WaitOperation] polls before returning
// [status.ErrDeadlineExceeded] alongside the latest operation snapshot. The
// remote operation keeps running: wait again, check it later, or call
// [Genkit.CancelOperation]. Unbounded by default (subject to ctx). Must be
// non-negative.
func WithWaitTimeout(d time.Duration) WaitOption {
	return waitOptionFunc(func(o *waitOptions) {
		o.timeout = d
		o.timeoutSet = true
	})
}

// WaitRetryOptions configures how [Genkit.WaitOperation] retries failed status
// checks. Zero values use the defaults; use [WithoutWaitRetry] to disable
// retries.
type WaitRetryOptions struct {
	// MaxRetries is the number of consecutive failed checks to retry before
	// returning the last error. A successful check resets the count.
	// Defaults to 3.
	MaxRetries int
	// Statuses are the classified error statuses that trigger a retry.
	// Unclassified errors (such as network failures) are always retried.
	// Defaults to UNAVAILABLE, DEADLINE_EXCEEDED, RESOURCE_EXHAUSTED, ABORTED,
	// and INTERNAL.
	Statuses []status.Name
	// InitialDelay is the delay before the first retry. Defaults to the poll
	// interval.
	InitialDelay time.Duration
	// MaxDelay is the upper bound for retry delays. Defaults to 1 minute.
	MaxDelay time.Duration
	// BackoffFactor multiplies the delay after each consecutive retry.
	// Defaults to 2.
	BackoffFactor float64
	// NoJitter disables the random extra delay (up to the delay itself) added
	// to each retry backoff.
	NoJitter bool
}

// WithWaitRetry customizes transient-error retries for status checks in
// [Genkit.WaitOperation]. Repeating this option or combining it with
// [WithoutWaitRetry] takes the last value set.
func WithWaitRetry(cfg WaitRetryOptions) WaitOption {
	// Clone Statuses so caller mutations after construction cannot affect the policy.
	cfg.Statuses = slices.Clone(cfg.Statuses)
	return waitOptionFunc(func(o *waitOptions) {
		c := cfg
		o.retry = &c
		o.retryDisabled = false
	})
}

// WithoutWaitRetry disables retries for failed status checks in
// [Genkit.WaitOperation], returning on the first check error.
func WithoutWaitRetry() WaitOption {
	return waitOptionFunc(func(o *waitOptions) {
		o.retry = nil
		o.retryDisabled = true
	})
}

type waitRetryPolicy struct {
	maxRetries    int
	statuses      []status.Name
	initialDelay  time.Duration
	maxDelay      time.Duration
	backoffFactor float64
	noJitter      bool
}

func resolveWaitOptions(opts []WaitOption) (interval time.Duration, timeout time.Duration, hasTimeout bool, policy waitRetryPolicy, err error) {
	var o waitOptions
	for _, opt := range opts {
		if base.IsNil(opt) {
			continue
		}
		opt.applyWait(&o)
	}

	interval = defaultPollInterval
	if o.intervalSet {
		if o.interval <= 0 {
			return 0, 0, false, waitRetryPolicy{}, status.Errorf(status.ErrInvalidArgument, "WaitOperation: poll interval must be positive, got %v", o.interval)
		}
		interval = o.interval
	}

	if o.timeoutSet {
		if o.timeout < 0 {
			return 0, 0, false, waitRetryPolicy{}, status.Errorf(status.ErrInvalidArgument, "WaitOperation: timeout must be non-negative, got %v", o.timeout)
		}
		timeout = o.timeout
		hasTimeout = true
	}

	policy = waitRetryPolicy{
		maxRetries:    defaultWaitMaxRetries,
		statuses:      defaultWaitRetryStatuses,
		initialDelay:  interval,
		maxDelay:      defaultWaitMaxDelay,
		backoffFactor: defaultWaitBackoffFactor,
	}
	if o.retryDisabled {
		policy.maxRetries = 0
		return interval, timeout, hasTimeout, policy, nil
	}
	if o.retry != nil {
		r := o.retry
		if r.MaxRetries < 0 {
			return 0, 0, false, waitRetryPolicy{}, status.Errorf(status.ErrInvalidArgument, "WaitOperation: retry MaxRetries must be non-negative, got %d", r.MaxRetries)
		}
		if r.MaxRetries > 0 {
			policy.maxRetries = r.MaxRetries
		}
		if len(r.Statuses) > 0 {
			policy.statuses = r.Statuses
		}
		if r.InitialDelay < 0 {
			return 0, 0, false, waitRetryPolicy{}, status.Errorf(status.ErrInvalidArgument, "WaitOperation: retry InitialDelay must be non-negative, got %v", r.InitialDelay)
		}
		if r.InitialDelay > 0 {
			policy.initialDelay = r.InitialDelay
		}
		if r.MaxDelay < 0 {
			return 0, 0, false, waitRetryPolicy{}, status.Errorf(status.ErrInvalidArgument, "WaitOperation: retry MaxDelay must be non-negative, got %v", r.MaxDelay)
		}
		if r.MaxDelay > 0 {
			policy.maxDelay = r.MaxDelay
		}
		if r.BackoffFactor < 0 || math.IsNaN(r.BackoffFactor) || math.IsInf(r.BackoffFactor, 0) {
			return 0, 0, false, waitRetryPolicy{}, status.Errorf(status.ErrInvalidArgument, "WaitOperation: retry BackoffFactor must be non-negative and finite, got %v", r.BackoffFactor)
		}
		if r.BackoffFactor > 0 {
			policy.backoffFactor = r.BackoffFactor
		}
		policy.noJitter = r.NoJitter
	}
	return interval, timeout, hasTimeout, policy, nil
}

// WaitOperation polls a background operation with [Genkit.CheckOperation] until
// it finishes and returns the final operation snapshot.
//
// If the operation finishes with a non-nil [action.Operation.Error],
// WaitOperation returns the final snapshot alongside that error (normalizing an
// invalid or OK status to [status.ErrUnknown]).
//
// Status checks that fail with a transient error (unclassified errors such as
// network failures, or classified errors with a transient status) are retried
// with exponential backoff; configure retries with [WithWaitRetry] or disable
// them with [WithoutWaitRetry]. This applies only to the status check itself:
// an operation that finished with an error is never retried.
//
// If ctx is cancelled or expires, or [WithWaitTimeout] elapses before the
// operation finishes, WaitOperation stops polling and returns the latest
// snapshot alongside the error. The remote operation keeps running: call
// [Genkit.CancelOperation] to cancel it.
func (g *Genkit) WaitOperation[Out any](ctx context.Context, op *action.Operation[Out], opts ...WaitOption) (*action.Operation[Out], error) {
	if op == nil {
		return nil, status.Errorf(status.ErrInvalidArgument, "WaitOperation: operation is nil")
	}
	if op.Action == "" {
		return nil, status.Errorf(status.ErrInvalidArgument, "WaitOperation: operation is missing original request information")
	}

	interval, timeout, hasTimeout, policy, err := resolveWaitOptions(opts)
	if err != nil {
		return nil, err
	}

	if err := ctx.Err(); err != nil {
		return op, err
	}

	if op.Done {
		if op.Error != nil {
			return op, settleOperationError(op.Error)
		}
		return op, nil
	}

	// Resolve once before the first sleep so an unregistered action, a
	// non-background action, or a mismatched Out type fails fast instead of
	// waiting out a full poll interval.
	checker, ok := g.resolveAction(op.Action).(opChecker[Out])
	if !ok {
		return nil, status.Errorf(status.ErrInvalidArgument, "WaitOperation: failed to resolve background action %q from original request", op.Action)
	}

	waitCtx := ctx
	if hasTimeout {
		var cancel context.CancelFunc
		waitCtx, cancel = waitDeadline(ctx, timeout)
		defer cancel()
	}

	failures := 0
	var lastErr error
	delay := interval

	for !op.Done {
		if err := ctx.Err(); err != nil {
			return op, err
		}
		if hasTimeout && waitCtx.Err() != nil {
			return op, waitDeadlineExceeded(op.ID, timeout, lastErr)
		}

		if err := waitSleep(waitCtx, delay); err != nil {
			if ctx.Err() != nil {
				return op, ctx.Err()
			}
			return op, waitDeadlineExceeded(op.ID, timeout, lastErr)
		}

		next, err := checker.Check(waitCtx, op)
		if err != nil {
			if ctx.Err() != nil {
				return op, ctx.Err()
			}
			if hasTimeout && waitCtx.Err() != nil {
				return op, waitDeadlineExceeded(op.ID, timeout, lastErr)
			}
			if failures >= policy.maxRetries || !isRetryableWaitError(err, policy.statuses) {
				return op, err
			}
			delay = waitRetryDelay(policy, failures)
			failures++
			lastErr = err
			logger.Warn(ctx, "checking operation failed, retrying",
				"operation", op.ID,
				"attempt", failures,
				"maxRetries", policy.maxRetries,
				"delay", delay.Round(time.Millisecond),
				"error", err)
			continue
		}
		if next == nil {
			return op, status.Errorf(status.ErrInvalidOutput, "WaitOperation: check returned nil operation")
		}
		op = next
		failures = 0
		lastErr = nil
		delay = interval
		if err := ctx.Err(); err != nil {
			return op, err
		}
	}

	if op.Error != nil {
		return op, settleOperationError(op.Error)
	}
	return op, nil
}

func settleOperationError(err *status.Error) error {
	// An operation error never has status OK or a non-canonical status.
	if err.Status == status.OK || !err.Status.IsValid() {
		return status.Errorf(status.ErrUnknown, "%s", err.Message)
	}
	return err
}

func waitDeadlineExceeded(id string, timeout time.Duration, lastErr error) error {
	err := status.Errorf(status.ErrDeadlineExceeded,
		"operation %q did not finish within %v; it is still running: wait again, check it later, or cancel it",
		id, timeout)
	if lastErr != nil {
		err.WithCause(lastErr)
	}
	return err
}

func isRetryableWaitError(err error, statuses []status.Name) bool {
	if s, ok := status.Classified(err); ok {
		return slices.Contains(statuses, s)
	}
	return true
}

func waitRetryDelay(policy waitRetryPolicy, attempt int) time.Duration {
	scaled := float64(policy.initialDelay) * math.Pow(policy.backoffFactor, float64(attempt))
	maxF := float64(policy.maxDelay)
	if math.IsNaN(scaled) || math.IsInf(scaled, 0) || scaled > maxF {
		scaled = maxF
	}
	delay := time.Duration(scaled)
	if !policy.noJitter {
		jittered := float64(delay) + float64(delay)*rand.Float64()
		if jittered > maxF {
			jittered = maxF
		}
		delay = time.Duration(jittered)
	}
	return min(delay, policy.maxDelay)
}
