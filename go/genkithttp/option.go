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
	"errors"
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/genkit-ai/genkit-go/v2/core/x/streaming"
)

const (
	defaultMaxBodyBytes      int64 = 10 << 20 // 10 MiB
	defaultHeartbeat               = 15 * time.Second
	defaultStreamTimeout           = 10 * time.Minute
	defaultShutdownTimeout         = 30 * time.Second
	defaultReadHeaderTimeout       = 10 * time.Second
)

// HandlerOption configures a single-action handler created by [NewHandler].
type HandlerOption interface {
	applyHandler(*handlerConfig) error
}

// MuxOption configures a [Mux] created by [NewMux].
type MuxOption interface {
	applyMux(*muxConfig) error
}

// RouteOption configures a route registered with [HandleAction].
type RouteOption interface {
	applyRoute(*routeConfig) error
}

// SharedOption satisfies [HandlerOption], [MuxOption], and [RouteOption] so
// common options work uniformly on [NewHandler], [NewMux] (as defaults), and
// [HandleAction] (as per-route overrides).
type SharedOption interface {
	HandlerOption
	MuxOption
	RouteOption
}

// ServerOption configures [ListenAndServe].
type ServerOption interface {
	applyServer(*serverConfig) error
}

type handlerConfig struct {
	streamManager streaming.StreamManager
	maxBodyBytes  int64
	heartbeat     time.Duration
	streamTimeout time.Duration
	onError       func(ctx context.Context, r *http.Request, err error)
	errorEncoder  func(w http.ResponseWriter, r *http.Request, err error)
}

func defaultHandlerConfig() handlerConfig {
	return handlerConfig{
		maxBodyBytes:  defaultMaxBodyBytes,
		heartbeat:     defaultHeartbeat,
		streamTimeout: defaultStreamTimeout,
		errorEncoder:  defaultErrorEncoder,
	}
}

func defaultErrorEncoder(w http.ResponseWriter, _ *http.Request, err error) {
	WriteError(w, err)
}

func (c *handlerConfig) encodeError(w http.ResponseWriter, r *http.Request, err error) {
	if c.errorEncoder != nil {
		c.errorEncoder(w, r, err)
		return
	}
	WriteError(w, err)
}

type muxConfig struct {
	handlerConfig
	basePath string
}

func defaultMuxConfig() muxConfig {
	return muxConfig{
		handlerConfig: defaultHandlerConfig(),
	}
}

type routeConfig struct {
	handlerConfig
	path    string
	pathSet bool
}

type serverConfig struct {
	shutdownTimeout   time.Duration
	readHeaderTimeout time.Duration
}

func defaultServerConfig() serverConfig {
	return serverConfig{
		shutdownTimeout:   defaultShutdownTimeout,
		readHeaderTimeout: defaultReadHeaderTimeout,
	}
}

type sharedOptionFunc func(*handlerConfig) error

func (f sharedOptionFunc) applyHandler(c *handlerConfig) error { return f(c) }
func (f sharedOptionFunc) applyMux(c *muxConfig) error         { return f(&c.handlerConfig) }
func (f sharedOptionFunc) applyRoute(c *routeConfig) error     { return f(&c.handlerConfig) }

type muxOptionFunc func(*muxConfig) error

func (f muxOptionFunc) applyMux(c *muxConfig) error { return f(c) }

type routeOptionFunc func(*routeConfig) error

func (f routeOptionFunc) applyRoute(c *routeConfig) error { return f(c) }

type serverOptionFunc func(*serverConfig) error

func (f serverOptionFunc) applyServer(c *serverConfig) error { return f(c) }

// WithStreamManager enables durable/resumable streaming via
// [HeaderStreamID] (X-Genkit-Stream-Id). Passing nil disables durable streaming
// on a route even when the parent [Mux] sets a default manager.
func WithStreamManager(sm streaming.StreamManager) SharedOption {
	return sharedOptionFunc(func(c *handlerConfig) error {
		c.streamManager = sm
		return nil
	})
}

// WithMaxBodyBytes limits the decoded request body size (default: 10 MiB).
// Values <= 0 disable the limit. Exceeding the limit returns HTTP 413.
func WithMaxBodyBytes(n int64) SharedOption {
	return sharedOptionFunc(func(c *handlerConfig) error {
		c.maxBodyBytes = n
		return nil
	})
}

// WithHeartbeat sets the interval for SSE keepalive comment frames
// (": keepalive\n\n"). Default: 15s. Pass 0 to disable heartbeats.
func WithHeartbeat(d time.Duration) SharedOption {
	return sharedOptionFunc(func(c *handlerConfig) error {
		if d < 0 {
			return fmt.Errorf("heartbeat duration must be >= 0, got %v", d)
		}
		c.heartbeat = d
		return nil
	})
}

// WithStreamTimeout bounds detached execution duration when using a
// [streaming.StreamManager] (where [context.WithoutCancel] detaches from client
// disconnect). Default: 10m. Pass 0 for no timeout.
func WithStreamTimeout(d time.Duration) SharedOption {
	return sharedOptionFunc(func(c *handlerConfig) error {
		if d < 0 {
			return fmt.Errorf("stream timeout must be >= 0, got %v", d)
		}
		c.streamTimeout = d
		return nil
	})
}

// WithOnError registers an observability callback invoked on every error (both
// pre-stream and mid-stream) with the original, unredacted error. It does not
// alter wire serialization.
func WithOnError(fn func(ctx context.Context, r *http.Request, err error)) SharedOption {
	return sharedOptionFunc(func(c *handlerConfig) error {
		c.onError = fn
		return nil
	})
}

// WithErrorEncoder overrides how pre-stream HTTP errors are written.
// Default: [WriteError]. Mid-stream errors after SSE headers are committed are
// always serialized as SSE `data: {"error": ...}` frames.
func WithErrorEncoder(fn func(w http.ResponseWriter, r *http.Request, err error)) SharedOption {
	return sharedOptionFunc(func(c *handlerConfig) error {
		if fn == nil {
			c.errorEncoder = defaultErrorEncoder
		} else {
			c.errorEncoder = fn
		}
		return nil
	})
}

// WithBasePath sets a path prefix stripped by [Mux] before route matching
// (e.g. "/api"). Omit when the outer router already strips the prefix
// (e.g. chi.Mount or http.StripPrefix). Must start with "/" and not end with
// "/".
func WithBasePath(prefix string) MuxOption {
	return muxOptionFunc(func(c *muxConfig) error {
		if err := validateBasePath(prefix); err != nil {
			return err
		}
		c.basePath = prefix
		return nil
	})
}

// WithPath overrides the route path for [HandleAction] (default: "/" +
// a.Name()). Must start with "/" and not end with "/" unless "/".
func WithPath(path string) RouteOption {
	return routeOptionFunc(func(c *routeConfig) error {
		if err := validateRoutePath(path); err != nil {
			return err
		}
		c.path = path
		c.pathSet = true
		return nil
	})
}

// WithShutdownTimeout sets the maximum duration [ListenAndServe] waits for
// in-flight requests to drain on shutdown. Default: 30s. Pass 0 for no timeout.
func WithShutdownTimeout(d time.Duration) ServerOption {
	return serverOptionFunc(func(c *serverConfig) error {
		if d < 0 {
			return fmt.Errorf("shutdown timeout must be >= 0, got %v", d)
		}
		c.shutdownTimeout = d
		return nil
	})
}

// WithReadHeaderTimeout sets [http.Server.ReadHeaderTimeout] for
// [ListenAndServe] (Slowloris defense). Default: 10s. Pass 0 to disable.
func WithReadHeaderTimeout(d time.Duration) ServerOption {
	return serverOptionFunc(func(c *serverConfig) error {
		if d < 0 {
			return fmt.Errorf("read header timeout must be >= 0, got %v", d)
		}
		c.readHeaderTimeout = d
		return nil
	})
}

func validateBasePath(prefix string) error {
	if prefix == "" {
		return errors.New("base path must not be empty")
	}
	if !strings.HasPrefix(prefix, "/") {
		return fmt.Errorf("base path %q must start with \"/\"", prefix)
	}
	if strings.HasSuffix(prefix, "/") {
		return fmt.Errorf("base path %q must not end with \"/\"", prefix)
	}
	return nil
}

func validateRoutePath(path string) error {
	if path == "" {
		return errors.New("route path must not be empty")
	}
	if !strings.HasPrefix(path, "/") {
		return fmt.Errorf("route path %q must start with \"/\"", path)
	}
	if len(path) > 1 && strings.HasSuffix(path, "/") {
		return fmt.Errorf("route path %q must not end with \"/\"", path)
	}
	return nil
}
