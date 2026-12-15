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
	"slices"

	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/logger"
	"genkit.dev/genkit/v2/status"
)

// defaultFallbackStatuses are the status codes that trigger a fallback by default.
var defaultFallbackStatuses = []status.Name{
	status.Unavailable,
	status.DeadlineExceeded,
	status.ResourceExhausted,
	status.Aborted,
	status.Internal,
	status.NotFound,
	status.Unimplemented,
}

// Fallback is a middleware that tries alternative models when the primary model
// fails with a retryable error status.
//
// It only hooks the Model stage -- when a model API call fails with a matching
// status, the request is forwarded to the next model in the list.
//
// Models are specified as [genkit.ModelRef] values (created via [genkit.NewModelRef])
// and resolved via the [genkit.Genkit] instance at call time.
//
// A model that fails with a status that does not clear up between calls
// (NOT_FOUND, PERMISSION_DENIED, UNAUTHENTICATED, INVALID_ARGUMENT or
// UNIMPLEMENTED) is skipped for the rest of the generate call, so each turn of
// a tool loop starts at the next model instead of repeating the failure. The
// next generate call tries every model again.
//
// Provider SDKs can retry on their own before an error reaches this
// middleware (anthropic-sdk-go retries twice by default). Those retries
// multiply with [Retry] and delay the fallback; disable one layer, for example
// with the plugin's SDK options, when combining them.
//
// Usage:
//
//	resp, err := g.Generate(ctx,
//	    genkit.WithModel(primary),
//	    genkit.WithPrompt("hello"),
//	    genkit.WithUse(&middleware.Fallback{Models: []genkit.ModelRef{
//	        googlegenai.ModelRef("gemini-flash-latest", ...),
//	        anthropic.ModelRef("claude-sonnet-5", ...),
//	    }}),
//	)
type Fallback struct {
	// Models is the ordered list of fallback models to try.
	// These are tried in order after the primary model fails. Each ref's
	// Config is used verbatim for that model -- the original request's
	// Config is not inherited. Use [genkit.NewModelRef] to attach config.
	Models []genkit.ModelRef `json:"models,omitempty" jsonschema_description:"Ordered list of fallback models to try after the primary model fails. Each ref's config is used verbatim for that model, and the original request's config is not inherited."`
	// Statuses is the set of status codes that trigger a fallback for
	// classified errors; unclassified errors propagate immediately and never
	// trigger one. Defaults to [defaultFallbackStatuses].
	Statuses []status.Name `json:"statuses,omitempty" jsonschema_description:"Status codes that trigger a fallback for classified errors. Unclassified errors propagate immediately and never trigger one. Defaults to UNAVAILABLE, DEADLINE_EXCEEDED, RESOURCE_EXHAUSTED, ABORTED, INTERNAL, NOT_FOUND and UNIMPLEMENTED." jsonschema:"enum=OK,enum=CANCELLED,enum=UNKNOWN,enum=INVALID_ARGUMENT,enum=DEADLINE_EXCEEDED,enum=NOT_FOUND,enum=ALREADY_EXISTS,enum=PERMISSION_DENIED,enum=UNAUTHENTICATED,enum=RESOURCE_EXHAUSTED,enum=FAILED_PRECONDITION,enum=ABORTED,enum=OUT_OF_RANGE,enum=UNIMPLEMENTED,enum=INTERNAL,enum=UNAVAILABLE,enum=DATA_LOSS"`
}

// Name implements [genkit.Middleware].
func (f Fallback) Name() string { return provider + "/fallback" }

// New implements [genkit.Middleware], hooking the model stage.
func (f Fallback) New(ctx context.Context) (*genkit.Hooks, error) {
	run := &fallbackRun{f: &f, failed: map[string]error{}}
	return &genkit.Hooks{
		WrapModel: run.wrapModel,
	}, nil
}

func (f *Fallback) statuses() []status.Name {
	if len(f.Statuses) > 0 {
		return f.Statuses
	}
	return defaultFallbackStatuses
}

// stickyFallbackStatuses are the statuses that describe the model, its
// credentials or the request rather than the provider's load, so a later turn
// of the same generate call would fail the same way.
var stickyFallbackStatuses = []status.Name{
	status.NotFound,
	status.PermissionDenied,
	status.Unauthenticated,
	status.InvalidArgument,
	status.Unimplemented,
}

// fallbackRun is the state of [Fallback] for one generate call. The tool loop
// calls the model one turn at a time, so it needs no synchronization.
type fallbackRun struct {
	f *Fallback
	// failed maps the name of each model skipped for the rest of the call to
	// the error that put it there.
	failed map[string]error
}

func (r *fallbackRun) wrapModel(ctx context.Context, params *genkit.ModelParams, next genkit.ModelNext) (*genkit.ModelResponse, error) {
	if params == nil {
		return nil, status.Errorf(status.ErrInvalidArgument, "fallback: params is nil")
	}
	statuses := r.f.statuses()
	var primary string
	if params.Model != nil {
		primary = params.Model.Name()
	}

	callNext := func(p *genkit.ModelParams) (*genkit.ModelResponse, bool, error) {
		var streamed bool
		callParams := p
		if p.Callback != nil {
			origCb := p.Callback
			cp := *p
			cp.Callback = func(ctx context.Context, chunk *genkit.ModelResponseChunk) error {
				streamed = true
				return origCb(ctx, chunk)
			}
			callParams = &cp
		}
		resp, err := next(ctx, callParams)
		return resp, streamed, err
	}

	// failedModel names the last model called in this turn that failed, and
	// lastErr holds its error, or the first skipped model's error when no
	// call has failed yet. A skip leaves failedModel empty, so the reroute
	// warning fires only on the turn that recorded the failure.
	var failedModel string
	var lastErr error
	if err, ok := r.failed[primary]; ok {
		logger.Debug(ctx, "skipping model that failed earlier in this generate call", "model", primary, "error", err)
		lastErr = err
	} else {
		resp, streamed, err := callNext(params)
		if err == nil {
			return resp, nil
		}
		if streamed || !isFallbackRetryable(err, statuses) {
			return nil, err
		}
		r.recordFailure(primary, err)
		failedModel, lastErr = primary, err
	}

	g := genkit.FromContext(ctx)
	if g == nil && len(r.f.Models) > 0 {
		return nil, status.Errorf(status.ErrFailedPrecondition, "fallback: no Genkit instance on the context to resolve fallback models (primary model error: %w)", lastErr)
	}
	for _, ref := range r.f.Models {
		name := ref.Name()
		if err, ok := r.failed[name]; ok {
			logger.Debug(ctx, "skipping model that failed earlier in this generate call", "model", name, "error", err)
			if lastErr == nil {
				lastErr = err
			}
			continue
		}
		if failedModel != "" {
			// A fallback reroutes the request to a different (billed) model,
			// so it warrants more than debug visibility.
			logger.Warn(ctx, "model call failed, falling back", "model", failedModel, "fallbackModel", name, "error", lastErr)
		}
		var target genkit.ModelArg
		if _, isBg := params.Model.(*genkit.BackgroundModel); isBg {
			bm := g.LookupBackgroundModel(name)
			if bm == nil {
				return nil, status.Errorf(genkit.ErrModelNotFound, "fallback: background model %q not found", name)
			}
			target = bm
		} else {
			m := g.LookupModel(name)
			if m == nil {
				return nil, status.Errorf(genkit.ErrModelNotFound, "fallback: model %q not found", name)
			}
			target = m
		}
		var req genkit.ModelRequest
		if params.Request != nil {
			req = *params.Request
		}
		req.Config = ref.Config()
		nextParams := *params
		nextParams.Model = target
		nextParams.Request = &req
		resp, streamed, err := callNext(&nextParams)
		if err == nil {
			return resp, nil
		}
		if streamed || !isFallbackRetryable(err, statuses) {
			return nil, err
		}
		r.recordFailure(name, err)
		failedModel, lastErr = name, err
	}
	return nil, lastErr
}

// recordFailure marks the model to be skipped for the rest of the generate
// call when err has a sticky status.
func (r *fallbackRun) recordFailure(name string, err error) {
	if s, ok := status.Classified(err); ok && slices.Contains(stickyFallbackStatuses, s) {
		r.failed[name] = err
	}
}

// isFallbackRetryable reports whether err should trigger trying the next model:
// a classified error's status must be in statuses, and an unclassified error
// propagates immediately. Failing over to a
// different billed model is a bigger action than retrying the same one, so it
// requires an explicit classification; without this, a deterministic bug in a
// model plugin would silently reroute every request to the fallback.
func isFallbackRetryable(err error, statuses []status.Name) bool {
	if s, ok := status.Classified(err); ok {
		return slices.Contains(statuses, s)
	}
	return false
}
