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
	"net"
	"net/http"
	"os"
	"os/signal"
	"syscall"

	"github.com/genkit-ai/genkit-go/v2/core/logger"
)

func resolveListenAddr(addr string) string {
	if addr != "" {
		return addr
	}
	port := os.Getenv("PORT")
	if port == "" {
		port = "3400"
	}
	return "0.0.0.0:" + port
}

func newHTTPServer(addr string, h http.Handler, cfg serverConfig) *http.Server {
	return &http.Server{
		Addr:              resolveListenAddr(addr),
		Handler:           h,
		ReadHeaderTimeout: cfg.readHeaderTimeout,
		// WriteTimeout is intentionally 0 so long-running SSE streams are not
		// terminated mid-response.
	}
}

// ListenAndServe runs h until ctx is canceled or SIGINT/SIGTERM is received,
// then gracefully drains in-flight requests.
//
// If addr is "", it defaults to "0.0.0.0:$PORT" (or "0.0.0.0:3400" if PORT is
// unset). Sets [http.Server.ReadHeaderTimeout] (Slowloris defense) and leaves
// [http.Server.WriteTimeout] unset (0) so long-running SSE streams are not
// terminated.
func ListenAndServe(ctx context.Context, addr string, h http.Handler, opts ...ServerOption) error {
	if h == nil {
		return errors.New("genkithttp.ListenAndServe: handler is nil")
	}
	cfg := defaultServerConfig()
	for _, opt := range opts {
		if opt == nil {
			continue
		}
		if err := opt.applyServer(&cfg); err != nil {
			return fmt.Errorf("genkithttp.ListenAndServe: %w", err)
		}
	}

	srv := newHTTPServer(addr, h, cfg)
	ln, err := net.Listen("tcp", srv.Addr)
	if err != nil {
		return fmt.Errorf("genkithttp.ListenAndServe: listen %q: %w", srv.Addr, err)
	}

	return serve(ctx, srv, ln, cfg)
}

func serve(ctx context.Context, srv *http.Server, ln net.Listener, cfg serverConfig) error {
	sigCtx, stop := signal.NotifyContext(ctx, os.Interrupt, syscall.SIGTERM)
	defer stop()

	errCh := make(chan error, 1)
	go func() {
		logger.Info(ctx, "server listening", "addr", ln.Addr().String())
		if err := srv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
			errCh <- fmt.Errorf("genkithttp.ListenAndServe: %w", err)
			return
		}
		errCh <- nil
	}()

	select {
	case err := <-errCh:
		return err
	case <-sigCtx.Done():
		logger.Info(ctx, "server shutting down", "addr", ln.Addr().String())
		// Stop intercepting signals so a second interrupt kills the process
		// immediately instead of being swallowed while requests drain.
		stop()

		shutdownCtx := context.Background()
		var cancel context.CancelFunc
		if cfg.shutdownTimeout > 0 {
			shutdownCtx, cancel = context.WithTimeout(shutdownCtx, cfg.shutdownTimeout)
			defer cancel()
		}
		if err := srv.Shutdown(shutdownCtx); err != nil {
			return fmt.Errorf("genkithttp.ListenAndServe: shutdown: %w", err)
		}
		return <-errCh
	}
}
