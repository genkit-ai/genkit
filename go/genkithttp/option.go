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
	"fmt"
	"net/http"
	"time"

	"github.com/genkit-ai/genkit-go/v2/core/x/streaming"
	"github.com/genkit-ai/genkit-go/v2/internal/httpbridge"
)

const (
	defaultMaxBodyBytes  int64 = 10 << 20 // 10 MiB
	defaultHeartbeat           = 15 * time.Second
	defaultStreamTimeout       = 10 * time.Minute

	// streamFinishTimeout bounds the write that records how a durable run
	// ended, which happens after the run's own deadline may have passed.
	streamFinishTimeout = 10 * time.Second
)

// HandlerOption configures a handler created by [NewHandler].
type HandlerOption interface {
	applyHandler(*handlerConfig) error
}

type handlerConfig struct {
	streamManager streaming.StreamManager
	maxBodyBytes  int64
	heartbeat     time.Duration
	streamTimeout time.Duration
	onError       func(r *http.Request, err error)
}

func defaultHandlerConfig() handlerConfig {
	return handlerConfig{
		maxBodyBytes:  defaultMaxBodyBytes,
		heartbeat:     defaultHeartbeat,
		streamTimeout: defaultStreamTimeout,
	}
}

type handlerOptionFunc func(*handlerConfig) error

func (f handlerOptionFunc) applyHandler(c *handlerConfig) error { return f(c) }

func init() {
	// The experimental genkithttp/exp package builds its durable-streaming
	// options from these, so the experimental streaming.StreamManager type
	// stays out of this package's exported API.
	httpbridge.StreamManagerOption = func(sm streaming.StreamManager) any { return withStreamManager(sm) }
	httpbridge.StreamTimeoutOption = func(d time.Duration) any { return withStreamTimeout(d) }
}

// WithMaxBodyBytes limits the size of the request body (default: 10 MiB).
// Values <= 0 remove the limit. A larger body gets HTTP 413.
func WithMaxBodyBytes(n int64) HandlerOption {
	return handlerOptionFunc(func(c *handlerConfig) error {
		c.maxBodyBytes = n
		return nil
	})
}

// WithOnError registers a callback that receives every error the handler
// reports to the client, unredacted, including errors sent as SSE frames
// after a stream has started, which HTTP middleware cannot observe. r carries
// the request context. The callback does not change what the client receives.
func WithOnError(fn func(r *http.Request, err error)) HandlerOption {
	return handlerOptionFunc(func(c *handlerConfig) error {
		c.onError = fn
		return nil
	})
}

// withStreamManager enables durable, resumable streaming through
// [HeaderStreamID]. nil disables it. Exported as
// genkithttp/exp.WithStreamManager.
func withStreamManager(sm streaming.StreamManager) HandlerOption {
	return handlerOptionFunc(func(c *handlerConfig) error {
		c.streamManager = sm
		return nil
	})
}

// withStreamTimeout bounds a durable run, which keeps going after its client
// disconnects. 0 means no bound. Exported as genkithttp/exp.WithStreamTimeout.
func withStreamTimeout(d time.Duration) HandlerOption {
	return handlerOptionFunc(func(c *handlerConfig) error {
		if d < 0 {
			return fmt.Errorf("stream timeout must be >= 0, got %v", d)
		}
		c.streamTimeout = d
		return nil
	})
}

// withHeartbeat sets the SSE keepalive interval. 0 disables keepalives.
func withHeartbeat(d time.Duration) HandlerOption {
	return handlerOptionFunc(func(c *handlerConfig) error {
		if d < 0 {
			return fmt.Errorf("heartbeat duration must be >= 0, got %v", d)
		}
		c.heartbeat = d
		return nil
	})
}
