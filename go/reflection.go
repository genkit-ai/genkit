// Copyright 2025 Google LLC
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
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/firebase/genkit/go/v2/core"
	"github.com/firebase/genkit/go/v2/core/api"
	"github.com/firebase/genkit/go/v2/core/logger"
	"github.com/firebase/genkit/go/v2/core/status"
	"github.com/firebase/genkit/go/v2/core/tracing"
	"github.com/firebase/genkit/go/v2/internal"
	"github.com/firebase/genkit/go/v2/internal/base"
	"github.com/firebase/genkit/go/v2/internal/tracingbridge"
)

type streamingCallback[Stream any] = func(context.Context, Stream) error

// runtimeFileData is the data written to the file describing this runtime.
type runtimeFileData struct {
	ID                       string `json:"id"`
	PID                      int    `json:"pid"`
	ReflectionServerURL      string `json:"reflectionServerUrl"`
	Timestamp                string `json:"timestamp"`
	GenkitVersion            string `json:"genkitVersion"`
	ReflectionApiSpecVersion int    `json:"reflectionApiSpecVersion"`
	// ReflectionSecret lets a CLI process that did not spawn this runtime
	// still authenticate to it. Dev only, and the file is mode 0600.
	ReflectionSecret string `json:"reflectionSecret,omitempty"`
}

// reflectionServer encapsulates everything needed to serve the Reflection API.
type reflectionServer struct {
	*http.Server
	RuntimeFilePath string            // Path to the runtime file that was written at startup.
	activeActions   *activeActionsMap // Tracks active actions for cancellation support.
}

// activeAction represents an in-flight action that can be cancelled.
type activeAction struct {
	cancel    context.CancelFunc
	startTime time.Time
	traceID   string
}

// activeActionsMap safely manages active actions.
type activeActionsMap struct {
	mu      sync.RWMutex
	actions map[string]*activeAction
}

func newActiveActionsMap() *activeActionsMap {
	return &activeActionsMap{
		actions: make(map[string]*activeAction),
	}
}

func (m *activeActionsMap) Set(traceID string, action *activeAction) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.actions[traceID] = action
}

func (m *activeActionsMap) Get(traceID string) (*activeAction, bool) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	action, ok := m.actions[traceID]
	return action, ok
}

func (m *activeActionsMap) Delete(traceID string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	delete(m.actions, traceID)
}

func (s *reflectionServer) runtimeID() string {
	_, port, err := net.SplitHostPort(s.Addr)
	if err != nil {
		// This should not happen with a valid address.
		return strconv.Itoa(os.Getpid())
	}
	return fmt.Sprintf("%d-%s", os.Getpid(), port)
}

// listenReflection opens the v1 listener. A pinned port is bound exactly
// (0 lets the OS pick); otherwise the next free port at or above cfg.port is
// used. The listener is returned rather than closed and re-bound, so there is
// no window for another process to take the port.
func listenReflection(cfg reflectionConfig) (net.Listener, error) {
	if cfg.pinned {
		// A chosen port is a contract with whoever chose it: bind exactly that
		// port or fail. Shifting to the next free one would leave them talking
		// to a dead port.
		return net.Listen("tcp", net.JoinHostPort(cfg.host, strconv.Itoa(cfg.port)))
	}
	end := min(cfg.port+99, 65535)
	for port := cfg.port; port <= end; port++ {
		if l, err := net.Listen("tcp", net.JoinHostPort(cfg.host, strconv.Itoa(port))); err == nil {
			return l, nil
		}
	}
	return nil, fmt.Errorf("no available port found in range %d-%d", cfg.port, end)
}

// startReflectionServer starts the Reflection API server using cfg, which the
// caller resolved from the environment. A pinned port is bound exactly; when
// it is not pinned the next available port starting at cfg.port is used.
func startReflectionServer(ctx context.Context, g *Genkit, cfg reflectionConfig, errCh chan<- error, serverStartCh chan<- struct{}) *reflectionServer {
	if g == nil {
		errCh <- fmt.Errorf("nil Genkit provided")
		return nil
	}

	// Listen before anything records the address: with port 0 only the
	// listener knows the real port, and the runtime file must point at it.
	listener, err := listenReflection(cfg)
	if err != nil {
		errCh <- fmt.Errorf("failed to create listener: %w", err)
		return nil
	}

	s := &reflectionServer{
		Server: &http.Server{
			Addr: listener.Addr().String(),
		},
		activeActions: newActiveActionsMap(),
	}
	s.Handler = requireReflectionSecret(cfg.secret, serveMux(g, s))
	if cfg.secret == "" && !isLoopbackHost(cfg.host) {
		slog.Warn("reflection API is listening without authentication; anyone who can reach this port can run any registered action. Set GENKIT_REFLECTION_SECRET_TOKEN, or front it with your own auth",
			"host", cfg.host)
	}

	slog.Debug("starting reflection server", "addr", s.Addr)

	// Dev only: the file exists so a local CLI watching the same filesystem can
	// discover this runtime. Nothing is watching in a container, the working
	// directory is frequently read-only, and the failure here is fatal.
	if api.CurrentEnvironment() == api.EnvironmentDev {
		if err := s.writeRuntimeFile(advertisedReflectionAddr(s.Addr), cfg.secret); err != nil {
			listener.Close()
			errCh <- fmt.Errorf("failed to write runtime file: %w", err)
			return nil
		}
	}

	serverCtx, cancel := context.WithCancel(context.Background())

	go func() {
		slog.Info("reflection server listening", "addr", s.Addr)
		close(serverStartCh)

		if err := s.Serve(listener); err != nil && err != http.ErrServerClosed {
			errCh <- err
		}
		// If the server shuts down unexpectedly, this will trigger the cleanup.
		cancel()
	}()

	go func() {
		// Blocks here until the context is done or the server crashes.
		select {
		case <-ctx.Done():
		case <-serverCtx.Done():
			return
		}

		shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()

		if err := s.Shutdown(shutdownCtx); err != nil {
			slog.Error("reflection server shutdown error", "error", err)
		}

		if err := s.cleanupRuntimeFile(); err != nil {
			slog.Error("failed to cleanup runtime file", "error", err)
		}
	}()

	return s
}

// writeRuntimeFile writes a file describing the runtime to the project root.
// The secret, when set, is advertised so any local CLI process can reach this
// runtime, not just the one that spawned it.
func (s *reflectionServer) writeRuntimeFile(url, secret string) error {
	projectRoot, err := findProjectRoot()
	if err != nil {
		return fmt.Errorf("failed to find project root: %w", err)
	}

	runtimesDir := filepath.Join(projectRoot, ".genkit", "runtimes")
	if err := os.MkdirAll(runtimesDir, 0755); err != nil {
		return fmt.Errorf("failed to create runtimes directory: %w", err)
	}

	runtimeID := os.Getenv("GENKIT_RUNTIME_ID")
	if runtimeID == "" {
		runtimeID = s.runtimeID()
	}

	timestamp := time.Now().UTC().Format(time.RFC3339)
	// remove colons to avoid problems with different OS file name restrictions
	timestamp = strings.ReplaceAll(timestamp, ":", "_")

	// Extract port from the URL string.
	_, port, _ := net.SplitHostPort(url)

	s.RuntimeFilePath = filepath.Join(runtimesDir, fmt.Sprintf("%d-%s-%s.json", os.Getpid(), port, timestamp))
	data := runtimeFileData{
		ID:                       runtimeID,
		PID:                      os.Getpid(),
		ReflectionServerURL:      fmt.Sprintf("http://%s", url),
		Timestamp:                timestamp,
		GenkitVersion:            "go/" + internal.Version,
		ReflectionApiSpecVersion: internal.GENKIT_REFLECTION_API_SPEC_VERSION,
		ReflectionSecret:         secret,
	}

	fileContent, err := json.MarshalIndent(data, "", "  ")
	if err != nil {
		return fmt.Errorf("failed to marshal runtime data: %w", err)
	}

	// 0600: the file carries the reflection secret.
	if err := os.WriteFile(s.RuntimeFilePath, fileContent, 0600); err != nil {
		return fmt.Errorf("failed to write runtime file: %w", err)
	}

	slog.Debug("runtime file written", "path", s.RuntimeFilePath)
	return nil
}

// cleanupRuntimeFile removes the runtime file associated with the dev server.
func (s *reflectionServer) cleanupRuntimeFile() error {
	if s.RuntimeFilePath == "" {
		return nil
	}

	content, err := os.ReadFile(s.RuntimeFilePath)
	if err != nil {
		return fmt.Errorf("failed to read runtime file: %w", err)
	}

	var data runtimeFileData
	if err := json.Unmarshal(content, &data); err != nil {
		return fmt.Errorf("failed to unmarshal runtime data: %w", err)
	}

	if data.PID == os.Getpid() {
		if err := os.Remove(s.RuntimeFilePath); err != nil {
			return fmt.Errorf("failed to remove runtime file: %w", err)
		}
		slog.Debug("runtime file cleaned up", "path", s.RuntimeFilePath)
	}

	return nil
}

// findProjectRoot finds the project root by looking for a go.mod file.
func findProjectRoot() (string, error) {
	dir, err := os.Getwd()
	if err != nil {
		return "", err
	}

	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir, nil
		}

		parent := filepath.Dir(dir)
		if parent == dir {
			slog.Warn("could not find project root (go.mod not found)")
			return os.Getwd()
		}
		dir = parent
	}
}

// serveMux returns a new ServeMux configured for the required Reflection API endpoints.
func serveMux(g *Genkit, s *reflectionServer) *http.ServeMux {
	mux := http.NewServeMux()
	// Skip wrapHandler here to avoid logging constant polling requests.
	mux.HandleFunc("GET /api/__health", func(w http.ResponseWriter, r *http.Request) {
		if id := r.URL.Query().Get("id"); id != "" && id != s.runtimeID() {
			http.Error(w, "Invalid runtime ID", http.StatusServiceUnavailable)
			return
		}
		w.WriteHeader(http.StatusOK)
	})
	mux.HandleFunc("GET /api/actions", wrapReflectionHandler(handleListActions(g)))
	mux.HandleFunc("POST /api/runAction", wrapReflectionHandler(handleRunAction(g, s.activeActions)))
	mux.HandleFunc("POST /api/notify", wrapReflectionHandler(handleNotify()))
	mux.HandleFunc("POST /api/cancelAction", wrapReflectionHandler(handleCancelAction(s.activeActions)))
	mux.HandleFunc("GET /api/values", wrapReflectionHandler(handleListValues(g)))
	return mux
}

// wrapReflectionHandler wraps an HTTP handler function with common logging and error handling.
func wrapReflectionHandler(h func(w http.ResponseWriter, r *http.Request) error) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		ctx := r.Context()
		logger.Debug(ctx, "reflection request started", "method", r.Method, "path", r.URL.Path)

		var err error
		defer func() {
			if err != nil {
				logger.Error(ctx, "reflection request failed", "method", r.Method, "path", r.URL.Path, "error", err)
			} else {
				logger.Debug(ctx, "reflection request finished", "method", r.Method, "path", r.URL.Path)
			}
		}()

		w.Header().Set("x-genkit-version", "go/"+internal.Version)

		if err = h(w, r); err != nil {
			errorResponse := toReflectionError(err)
			// The body's code is a canonical status code, not an HTTP one, so
			// the transport status is derived from it rather than reused. Going
			// through the code keeps the two from ever disagreeing.
			w.WriteHeader(status.FromCode(errorResponse.Code).HTTPCode())
			writeJSON(ctx, w, errorResponse)
		}
	}
}

// reflectionErrorDetails is the details field of a [reflectionError].
type reflectionErrorDetails struct {
	Stack   *string `json:"stack,omitempty"`
	TraceID *string `json:"traceId,omitempty"`
}

// reflectionError is the wire format for an error in a reflection API
// response. It belongs to this boundary alone: the reflection API is how the
// dev UI talks to a running app, so nothing outside this package constructs or
// reads one.
type reflectionError struct {
	Details *reflectionErrorDetails `json:"details,omitempty"`
	Message string                  `json:"message"`
	// Code is the canonical status code, the same numbering gRPC uses and the
	// dev UI's Status schema validates against (INVALID_ARGUMENT is 3, not
	// 400). It is not an HTTP status: callers needing one derive it with
	// [status.FromCode] and [status.Name.HTTPCode].
	Code int `json:"code"`
}

// setTraceID records traceID, allocating the details envelope when the error
// arrived without one.
//
// [toReflectionError] fills in details only from a stack or trace the error
// itself carried, and leaves the pointer nil otherwise. Every error that was
// never classified reaches that case, which is any plain error returned by a
// plugin or a user's own function, so the envelope cannot be assumed to exist
// just because a trace ID is on hand to write into it.
func (re *reflectionError) setTraceID(traceID string) {
	if traceID == "" {
		return
	}
	if re.Details == nil {
		re.Details = &reflectionErrorDetails{}
	}
	re.Details.TraceID = &traceID
}

// toReflectionError renders err as the reflection API's wire envelope, mapping
// its status to an HTTP code and carrying the stack through to the dev UI.
func toReflectionError(err error) reflectionError {
	e := status.Convert(err)
	if e == nil {
		return reflectionError{Code: status.Internal.Code(), Details: &reflectionErrorDetails{}}
	}
	// status.Errorf keeps the stack off the details map and formats it on
	// demand. An error decoded from another runtime can carry its stack in
	// Details["stack"] instead, so read that first.
	stack, stackOK := e.Details["stack"].(string)
	if !stackOK {
		stack = e.Stack()
		stackOK = stack != ""
	}
	traceID, traceOK := e.Details["traceId"].(string)
	var details *reflectionErrorDetails
	if stackOK || traceOK {
		details = &reflectionErrorDetails{}
		if stackOK {
			details.Stack = &stack
		}
		if traceOK {
			details.TraceID = &traceID
		}
	}
	return reflectionError{
		Details: details,
		Code:    e.Status.Code(),
		Message: e.Message,
	}
}

// handleRunAction looks up an action by name in the registry, runs it with the
// provided JSON input, and writes back the JSON-marshaled request.
func handleRunAction(g *Genkit, activeActions *activeActionsMap) func(w http.ResponseWriter, r *http.Request) error {
	return func(w http.ResponseWriter, r *http.Request) error {
		ctx := r.Context()

		var body struct {
			Key             string          `json:"key"`
			Input           json.RawMessage `json:"input"`
			Init            json.RawMessage `json:"init"`
			Context         json.RawMessage `json:"context"`
			TelemetryLabels json.RawMessage `json:"telemetryLabels"`
		}
		defer r.Body.Close()
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			return status.Errorf(status.ErrInvalidArgument, "%w", err)
		}

		stream, err := parseBoolQueryParam(r, "stream")
		if err != nil {
			return err
		}

		logger.Debug(ctx, "running action from the Dev UI", "key", body.Key, "stream", stream)

		// Create cancellable context for this action
		actionCtx, cancel := context.WithCancel(ctx)
		defer cancel()

		// Track whether headers have been sent
		headersSent := false
		var callbackTraceID string // Trace ID captured from telemetry callback for early header sending
		var mu sync.Mutex

		// Set up telemetry callback to capture and send trace ID early
		// This is used for BOTH streaming and non-streaming to match JS behavior
		telemetryCb := func(tid string, sid string) {
			mu.Lock()
			defer mu.Unlock()

			if !headersSent {
				callbackTraceID = tid

				// Track active action for cancellation
				activeActions.Set(callbackTraceID, &activeAction{
					cancel:    cancel,
					startTime: time.Now(),
					traceID:   callbackTraceID,
				})

				// Send headers immediately with trace ID
				w.Header().Set("X-Genkit-Trace-Id", callbackTraceID)
				w.Header().Set("X-Genkit-Span-Id", sid)
				w.Header().Set("X-Genkit-Version", "go/"+internal.Version)

				if stream {
					w.Header().Set("Content-Type", "text/plain")
					w.Header().Set("Transfer-Encoding", "chunked")
				} else {
					w.Header().Set("Content-Type", "application/json")
				}

				w.WriteHeader(http.StatusOK)
				if f, ok := w.(http.Flusher); ok {
					f.Flush()
				}
				headersSent = true
			}
		}

		// Set up streaming callback if needed
		var cb streamingCallback[json.RawMessage]
		if stream {
			cb = func(ctx context.Context, msg json.RawMessage) error {
				_, err := fmt.Fprintf(w, "%s\n", msg)
				if err != nil {
					return err
				}
				if f, ok := w.(http.Flusher); ok {
					f.Flush()
				}
				return nil
			}
		}

		contextMap := core.ActionContext{}
		if body.Context != nil {
			json.Unmarshal(body.Context, &contextMap)
		}

		// Attach telemetry callback to context so action can invoke it when span is created
		actionCtx = tracing.WithTelemetryCallback(actionCtx, telemetryCb)
		resp, err := runAction(actionCtx, g, body.Key, body.Input, body.Init, body.TelemetryLabels, cb, contextMap)

		// Clean up active action using the trace ID from response
		if resp != nil && resp.Telemetry.TraceID != "" {
			activeActions.Delete(resp.Telemetry.TraceID)
		}

		if err != nil {
			// Check if context was cancelled
			if errors.Is(err, context.Canceled) {
				// Use gRPC CANCELLED code (1) in JSON body to match TypeScript behavior
				var traceIDPtr *string
				if resp != nil && resp.Telemetry.TraceID != "" {
					traceIDPtr = &resp.Telemetry.TraceID
				}
				errResp := errorResponse{
					Error: reflectionError{
						Code:    status.Cancelled.Code(), // gRPC CANCELLED = 1
						Message: "Action was cancelled",
						Details: &reflectionErrorDetails{
							TraceID: traceIDPtr,
						},
					},
				}

				if stream {
					// For streaming, write error as final chunk
					json.NewEncoder(w).Encode(errResp)
				} else {
					// For non-streaming, return error response
					if !headersSent {
						w.WriteHeader(http.StatusOK) // Match TS: response.status(200).json(...)
					}
					json.NewEncoder(w).Encode(errResp)
				}
				return nil
			}

			// Handle other errors
			if stream {
				refErr := toReflectionError(err)
				if resp != nil {
					refErr.setTraceID(resp.Telemetry.TraceID)
				}

				reflectErr, err := json.Marshal(refErr)
				if err != nil {
					logger.Error(ctx, "failed to write reflection response", "error", err)
					return nil
				}
				_, err = fmt.Fprintf(w, "{\"error\": %s }", reflectErr)
				if err != nil {
					return err
				}
				return nil
			}

			// Non-streaming error
			errorResponse := toReflectionError(err)
			if resp != nil {
				errorResponse.setTraceID(resp.Telemetry.TraceID)
			}

			reflectErr, err := json.Marshal(errorResponse)
			if err != nil {
				logger.Error(ctx, "failed to write reflection response", "error", err)
				return nil
			}

			_, err = fmt.Fprintf(w, "{\"error\": %s }", reflectErr)
			if err != nil {
				return err
			}
			return nil
		}

		// Success case
		if stream {
			// For streaming, write the final chunk with result and telemetry
			// This matches JS: response.write(JSON.stringify({result, telemetry}))
			finalResponse := runActionResponse{
				Result:    resp.Result,
				Telemetry: telemetry{TraceID: resp.Telemetry.TraceID},
			}
			data, err := json.Marshal(finalResponse)
			if err != nil {
				logger.Error(ctx, "failed to write reflection response", "error", err)
				return nil
			}

			w.Write(data)
		} else {
			// For non-streaming, headers were already sent via telemetry callback
			// Response already includes telemetry.traceId in body
			return writeJSON(ctx, w, resp)
		}

		return nil
	}
}

// handleCancelAction cancels an in-flight action by trace ID.
func handleCancelAction(activeActions *activeActionsMap) func(w http.ResponseWriter, r *http.Request) error {
	return func(w http.ResponseWriter, r *http.Request) error {
		var body struct {
			TraceID string `json:"traceId"`
		}

		defer r.Body.Close()
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			return status.Errorf(status.ErrInvalidArgument, "%w", err)
		}

		if body.TraceID == "" {
			return status.Errorf(status.ErrInvalidArgument, "traceId is required")
		}

		action, exists := activeActions.Get(body.TraceID)
		if !exists {
			w.WriteHeader(http.StatusNotFound)
			return writeJSON(r.Context(), w, map[string]string{
				"error": "Action not found or already completed",
			})
		}

		// Cancel the action's context
		action.cancel()
		activeActions.Delete(body.TraceID)

		return writeJSON(r.Context(), w, map[string]string{
			"message": "Action cancelled",
		})
	}
}

// configureTelemetry sets up the telemetry client if not already configured via env var.
// Shared between V1 and V2 reflection servers.
func configureTelemetry(url string) {
	if os.Getenv("GENKIT_TELEMETRY_SERVER") == "" && url != "" {
		// Traces reach the Dev UI through the Direct instrumentation, which
		// needs no OpenTelemetry SDK.
		tracingbridge.SetDevTelemetryServer(url)
		tracing.EnableLogExport(url)
		slog.Debug("connected to telemetry server", "url", url)
	}
}

// handleNotify configures the telemetry server URL from the request.
func handleNotify() func(w http.ResponseWriter, r *http.Request) error {
	return func(w http.ResponseWriter, r *http.Request) error {
		var body struct {
			TelemetryServerURL       string `json:"telemetryServerUrl"`
			ReflectionApiSpecVersion int    `json:"reflectionApiSpecVersion"`
		}

		defer r.Body.Close()
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			return status.Errorf(status.ErrInvalidArgument, "%w", err)
		}

		configureTelemetry(body.TelemetryServerURL)

		if body.ReflectionApiSpecVersion != internal.GENKIT_REFLECTION_API_SPEC_VERSION {
			slog.Warn("Genkit CLI version is not compatible with the runtime library, update genkit-cli to a compatible version",
				"expectedSpecVersion", internal.GENKIT_REFLECTION_API_SPEC_VERSION,
				"gotSpecVersion", body.ReflectionApiSpecVersion)
		}

		w.WriteHeader(http.StatusOK)
		_, err := w.Write([]byte("OK"))
		return err
	}
}

// handleListActions lists all the registered actions.
// The list is sorted by action name and contains unique action names.
func handleListActions(g *Genkit) func(w http.ResponseWriter, r *http.Request) error {
	return func(w http.ResponseWriter, r *http.Request) error {
		ads := listResolvableActions(r.Context(), g)
		descMap := map[string]api.ActionDesc{}
		for _, d := range ads {
			descMap[d.Key] = d
		}
		return writeJSON(r.Context(), w, descMap)
	}
}

// handleListValues returns registered values filtered by type query parameter.
// Matches JS: GET /api/values?type=middleware
func handleListValues(g *Genkit) func(w http.ResponseWriter, r *http.Request) error {
	return func(w http.ResponseWriter, r *http.Request) error {
		valueType := r.URL.Query().Get("type")
		if valueType == "" {
			return status.Errorf(status.ErrInvalidArgument, `query parameter "type" is required`)
		}
		prefix := "/" + valueType + "/"
		result := map[string]any{}
		for key, val := range g.reg.ListValues() {
			if strings.HasPrefix(key, prefix) {
				name := strings.TrimPrefix(key, prefix)
				result[name] = val
			}
		}
		return writeJSON(r.Context(), w, result)
	}
}

// listActions lists all the registered actions.
func listActions(g *Genkit) []api.ActionDesc {
	ads := []api.ActionDesc{}

	actions := g.reg.ListActions()
	for _, a := range actions {
		ads = append(ads, a.Desc())
	}

	sort.Slice(ads, func(i, j int) bool {
		return ads[i].Name < ads[j].Name
	})

	return ads
}

// listResolvableActions lists all the registered and resolvable actions.
// Schema references in the descriptors are resolved to their concrete schemas
// so that consumers (e.g., the Dev UI) don't have to perform secondary lookups.
func listResolvableActions(ctx context.Context, g *Genkit) []api.ActionDesc {
	ads := listActions(g)
	keys := make(map[string]struct{}, len(ads))
	for _, d := range ads {
		keys[d.Name] = struct{}{}
	}

	plugins := g.reg.ListPlugins()
	for _, p := range plugins {
		dp, ok := p.(api.DynamicPlugin)
		if !ok {
			// Not all plugins are DynamicPlugins; skip if not.
			continue
		}

		descs, err := dp.ListActions(ctx)
		logListFailure(ctx, g, dp.Name(), err)
		for _, desc := range descs {
			if _, exists := keys[desc.Name]; !exists {
				resolveDescSchemas(g.reg, &desc)
				ads = append(ads, desc)
				keys[desc.Name] = struct{}{}
			}
		}
	}

	sort.Slice(ads, func(i, j int) bool {
		return ads[i].Name < ads[j].Name
	})

	return ads
}

// logListFailure logs a failed ListActions of the named plugin. The reflection
// server lists on every Dev UI poll, so a failure is logged at warning level
// once per run of failures and at debug level after that. A listing cancelled
// by its caller is logged at debug level only and does not end the run; one
// that passed its deadline counts as a failure, so a hung endpoint is not
// silent.
func logListFailure(ctx context.Context, g *Genkit, plugin string, err error) {
	if err == nil {
		g.listFailing.Delete(plugin)
		return
	}
	if errors.Is(ctx.Err(), context.Canceled) {
		logger.Debug(ctx, "action listing cancelled", "plugin", plugin, "error", err)
		return
	}
	if _, failing := g.listFailing.Swap(plugin, struct{}{}); failing {
		logger.Debug(ctx, "unable to list plugin actions", "plugin", plugin, "error", err)
		return
	}
	logger.Warn(ctx, "unable to list plugin actions", "plugin", plugin, "error", err)
}

// resolveDescSchemas best-effort resolves any "genkit:" schema references in
// the descriptor's InputSchema and OutputSchema. Unresolvable references are
// left as-is.
func resolveDescSchemas(r api.Registry, desc *api.ActionDesc) {
	if resolved, err := core.ResolveSchema(r, desc.InputSchema); err == nil {
		desc.InputSchema = resolved
	}
	if resolved, err := core.ResolveSchema(r, desc.OutputSchema); err == nil {
		desc.OutputSchema = resolved
	}
}

// TODO: Pull these from common types in genkit-tools.

type runActionResponse struct {
	Result    json.RawMessage `json:"result"`
	Telemetry telemetry       `json:"telemetry"`
}

type telemetry struct {
	TraceID string `json:"traceId"`
}

type errorResponse struct {
	Error reflectionError `json:"error"`
}

func runAction(ctx context.Context, g *Genkit, key string, input, init json.RawMessage, telemetryLabels json.RawMessage, cb streamingCallback[json.RawMessage], runtimeContext map[string]any) (*runActionResponse, error) {
	action := g.reg.ResolveAction(key)
	if action == nil {
		return nil, status.Errorf(status.ErrActionNotFound, "action %q not found", key)
	}
	ctx = core.WithActionContext(ctx, runtimeContext)

	// Parse telemetry attributes if provided
	if base.HasJSONValue(telemetryLabels) {
		var telemetryAttributes map[string]string
		err := json.Unmarshal(telemetryLabels, &telemetryAttributes)
		if err != nil {
			return nil, status.Errorf(status.ErrInvalidArgument, "Error unmarshalling telemetryLabels: %w", err)
		}
		ctx = tracing.WithTelemetryLabels(ctx, telemetryAttributes)
	}

	// Run the action and capture trace ID. We need to ensure there's a valid trace context.
	var traceID string
	output, err := func() (json.RawMessage, error) {
		r, err := runActionWithOptionalInit(ctx, action, input, init, cb)
		if r != nil {
			traceID = r.TraceId
		}
		if err != nil {
			return nil, err
		}
		return r.Result, err
	}()
	if err != nil {
		return &runActionResponse{
			Telemetry: telemetry{TraceID: traceID},
		}, err
	}

	return &runActionResponse{
		Result:    output,
		Telemetry: telemetry{TraceID: traceID},
	}, nil
}

// checkInitSupported rejects an init payload aimed at an action that cannot
// accept one: it returns INVALID_ARGUMENT when init carries a value and the
// action is not bidi, and nil otherwise. Transports call it before committing
// to a response shape (e.g. before writing SSE headers) so the rejection
// surfaces as a proper request error on every path.
func checkInitSupported(a api.Action, init json.RawMessage) error {
	if base.HasJSONValue(init) {
		if _, ok := a.(api.BidiAction); !ok {
			return status.PublicErrorf(status.ErrInvalidArgument, "action %q does not accept init", a.Name())
		}
	}
	return nil
}

// runActionWithOptionalInit runs an action through its JSON surface,
// dispatching to the bidi one-shot path when init carries a value. Init on a
// non-bidi action is rejected with INVALID_ARGUMENT. Shared by the reflection
// servers and the HTTP action handler so the init-acceptance contract stays
// in one place.
func runActionWithOptionalInit(ctx context.Context, a api.Action, input, init json.RawMessage, cb streamingCallback[json.RawMessage]) (*api.ActionRunResult[json.RawMessage], error) {
	if err := checkInitSupported(a, init); err != nil {
		return nil, err
	}
	if bidi, ok := a.(api.BidiAction); ok && base.HasJSONValue(init) {
		return bidi.RunBidiJSON(ctx, input, cb, &api.BidiJSONOptions{Init: init})
	}
	return a.RunJSONWithTelemetry(ctx, input, cb)
}

// writeJSON writes a JSON-marshaled value to the response writer.
func writeJSON(ctx context.Context, w http.ResponseWriter, value any) error {
	w.Header().Set("Content-Type", "application/json")

	data, err := json.Marshal(value)
	if err != nil {
		return err
	}
	_, err = w.Write(data)
	if err != nil {
		logger.Error(ctx, "failed to write reflection response", "error", err)
	}
	if f, ok := w.(http.Flusher); ok {
		f.Flush()
	}
	return nil
}
