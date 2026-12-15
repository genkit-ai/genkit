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
	"crypto/sha256"
	"crypto/subtle"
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

	"genkit.dev/genkit/v2/action"
	"genkit.dev/genkit/v2/internal"
	"genkit.dev/genkit/v2/internal/base"
	"genkit.dev/genkit/v2/internal/bidibridge"
	"genkit.dev/genkit/v2/internal/tracingbridge"
	"genkit.dev/genkit/v2/logger"
	"genkit.dev/genkit/v2/status"
	"genkit.dev/genkit/v2/tracing"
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
	serveDone       chan struct{}     // Closed when Serve returns.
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
func listenReflection(ctx context.Context, cfg reflectionConfig) (net.Listener, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	var lc net.ListenConfig
	if cfg.pinned {
		// A chosen port is a contract with whoever chose it: bind exactly that
		// port or fail. Shifting to the next free one would leave them talking
		// to a dead port.
		return lc.Listen(ctx, "tcp", net.JoinHostPort(cfg.host, strconv.Itoa(cfg.port)))
	}
	end := min(cfg.port+99, 65535)
	for port := cfg.port; port <= end; port++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if l, err := lc.Listen(ctx, "tcp", net.JoinHostPort(cfg.host, strconv.Itoa(port))); err == nil {
			return l, nil
		}
	}
	return nil, fmt.Errorf("no available port found in range %d-%d", cfg.port, end)
}

// startReflectionServer binds and starts the Reflection API server using cfg.
// ctx bounds startup only; the returned server runs until shutdown is called.
func startReflectionServer(ctx context.Context, g *Genkit, cfg reflectionConfig) (*reflectionServer, error) {
	if g == nil {
		return nil, fmt.Errorf("nil Genkit provided")
	}

	// Listen before anything records the address: with port 0 only the
	// listener knows the real port, and the runtime file must point at it.
	listener, err := listenReflection(ctx, cfg)
	if err != nil {
		return nil, fmt.Errorf("failed to create listener: %w", err)
	}

	s := &reflectionServer{
		Server: &http.Server{
			Addr: listener.Addr().String(),
		},
		activeActions: newActiveActionsMap(),
		serveDone:     make(chan struct{}),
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
	if base.CurrentEnvironment() == base.EnvironmentDev {
		if err := s.writeRuntimeFile(advertisedReflectionAddr(s.Addr), cfg.secret); err != nil {
			listener.Close()
			return nil, fmt.Errorf("failed to write runtime file: %w", err)
		}
	}

	go func() {
		defer close(s.serveDone)
		slog.Info("reflection server listening", "addr", s.Addr)
		if err := s.Serve(listener); err != nil && !errors.Is(err, http.ErrServerClosed) {
			slog.Error("reflection server error", "error", err)
		}
	}()

	return s, nil
}

// shutdown drains the reflection HTTP server, waits for Serve to exit, and
// removes the runtime discovery file.
func (s *reflectionServer) shutdown(ctx context.Context) error {
	shutdownErr := s.Shutdown(ctx)
	if s.serveDone != nil {
		select {
		case <-s.serveDone:
		case <-ctx.Done():
			if shutdownErr == nil {
				shutdownErr = ctx.Err()
			}
		}
	}
	cleanupErr := s.cleanupRuntimeFile()
	return errors.Join(shutdownErr, cleanupErr)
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
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		return fmt.Errorf("failed to read runtime file: %w", err)
	}

	var data runtimeFileData
	if err := json.Unmarshal(content, &data); err != nil {
		return fmt.Errorf("failed to unmarshal runtime data: %w", err)
	}

	if data.PID == os.Getpid() {
		if err := os.Remove(s.RuntimeFilePath); err != nil && !errors.Is(err, os.ErrNotExist) {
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

		contextMap := map[string]any{}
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
		descMap := map[string]action.Desc{}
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
		for key, val := range g.reg.listValues() {
			if strings.HasPrefix(key, prefix) {
				name := strings.TrimPrefix(key, prefix)
				result[name] = val
			}
		}
		return writeJSON(r.Context(), w, result)
	}
}

func sortActionDescs(ads []action.Desc) {
	sort.Slice(ads, func(i, j int) bool {
		if ads[i].Name != ads[j].Name {
			return ads[i].Name < ads[j].Name
		}
		return descDedupKey(ads[i]) < descDedupKey(ads[j])
	})
}

// listActions lists all the registered actions.
func listActions(g *Genkit) []action.Desc {
	ads := []action.Desc{}

	actions := g.reg.listActions()
	for _, a := range actions {
		ads = append(ads, a.Desc())
	}

	sortActionDescs(ads)

	return ads
}

func descDedupKey(d action.Desc) string {
	if d.Key != "" {
		return d.Key
	}
	return action.KeyFromName(d.Type, d.Name)
}

// listResolvableActions lists all the registered and resolvable actions.
// Schema references in the descriptors are resolved to their concrete schemas
// so that consumers (e.g., the Dev UI) don't have to perform secondary lookups.
func listResolvableActions(ctx context.Context, g *Genkit) []action.Desc {
	ads := listActions(g)
	keys := make(map[string]struct{}, len(ads))
	for _, d := range ads {
		keys[descDedupKey(d)] = struct{}{}
	}

	plugins := g.reg.listPlugins()
	for _, p := range plugins {
		dp, ok := p.(DynamicPlugin)
		if !ok {
			// Not all plugins are DynamicPlugins; skip if not.
			continue
		}

		descs, err := dp.ListActions(ctx)
		logListFailure(ctx, g, dp.Name(), err)
		for _, desc := range descs {
			k := descDedupKey(desc)
			if _, exists := keys[k]; !exists {
				resolveDescSchemas(g.reg, &desc)
				ads = append(ads, desc)
				keys[k] = struct{}{}
			}
		}
	}

	sortActionDescs(ads)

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
func resolveDescSchemas(r *registry, desc *action.Desc) {
	if resolved, err := resolveSchema(r, desc.InputSchema); err == nil {
		desc.InputSchema = resolved
	}
	if resolved, err := resolveSchema(r, desc.OutputSchema); err == nil {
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

func runActionWithOptionalInit(ctx context.Context, a action.Any, input, init json.RawMessage, cb func(context.Context, json.RawMessage) error) (action.RunResult, error) {
	if base.HasJSONValue(init) {
		bidi, ok := bidibridge.AsBidi(a)
		if !ok {
			return action.RunResult{}, status.PublicErrorf(status.ErrInvalidArgument, "action %q does not accept init", a.Name())
		}
		return bidi.RunBidiJSON(ctx, input, cb, init)
	}
	return a.RunJSON(ctx, input, cb)
}

func runAction(ctx context.Context, g *Genkit, key string, input, init json.RawMessage, telemetryLabels json.RawMessage, cb streamingCallback[json.RawMessage], runtimeContext map[string]any) (*runActionResponse, error) {
	act := g.resolveAction(key)
	if act == nil {
		return nil, status.Errorf(status.ErrActionNotFound, "action %q not found", key)
	}
	ctx = base.WithActionContext(ctx, runtimeContext)

	// Parse telemetry attributes if provided
	if base.HasJSONValue(telemetryLabels) {
		var telemetryAttributes map[string]string
		err := json.Unmarshal(telemetryLabels, &telemetryAttributes)
		if err != nil {
			return nil, status.Errorf(status.ErrInvalidArgument, "Error unmarshalling telemetryLabels: %w", err)
		}
		ctx = tracing.WithTelemetryLabels(ctx, telemetryAttributes)
	}

	res, err := runActionWithOptionalInit(ctx, act, input, init, cb)
	if err != nil {
		return &runActionResponse{Telemetry: telemetry{TraceID: res.TraceID}}, err
	}
	return &runActionResponse{
		Result:    res.Output,
		Telemetry: telemetry{TraceID: res.TraceID},
	}, nil
}

func parseBoolQueryParam(r *http.Request, name string) (bool, error) {
	b := false
	if s := r.URL.Query().Get(name); s != "" {
		var err error
		b, err = strconv.ParseBool(s)
		if err != nil {
			return false, status.PublicErrorf(status.ErrInvalidArgument, "%w", err)
		}
	}
	return b, nil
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

const (
	// reflectionSecretHeader carries the reflection secret on v1 requests.
	reflectionSecretHeader = "x-genkit-reflection-secret"
	// defaultReflectionHost is the interface used when none is configured.
	defaultReflectionHost = "127.0.0.1"
	// defaultReflectionPort is the first port tried when none is pinned.
	defaultReflectionPort = 3100
	// reflectionAuthErrorCode is the JSON-RPC code the CLI returns when a v2
	// register fails auth. Terminal: the secret will not change, so a runtime
	// that sees it must stop reconnecting.
	reflectionAuthErrorCode = -32001
)

// advertisedReflectionAddr is the host:port to write into the runtime
// discovery file for a server listening on addr. A wildcard bind is reachable
// on loopback, and 0.0.0.0 is not a valid destination everywhere, so it is
// advertised as 127.0.0.1.
func advertisedReflectionAddr(addr string) string {
	host, port, err := net.SplitHostPort(addr)
	if err != nil {
		return addr
	}
	if ip := net.ParseIP(host); ip != nil && ip.IsUnspecified() {
		host = defaultReflectionHost
	}
	return net.JoinHostPort(host, port)
}

// reflectionMode is how the reflection API runs, if at all.
type reflectionMode int

const (
	// reflectionOff means no server: either nothing asked for one, or
	// GENKIT_REFLECTION_ENABLED=false turned it off. The zero value.
	reflectionOff reflectionMode = iota
	// reflectionV1 listens for the CLI.
	reflectionV1
	// reflectionV2 dials out to the CLI.
	reflectionV2
)

// reflectionConfig is the resolved reflection API configuration.
type reflectionConfig struct {
	mode reflectionMode
	// v2URL is set when mode is reflectionV2.
	v2URL string
	// host and port apply when mode is reflectionV1.
	host string
	port int
	// pinned reports whether port must be bound exactly, with no probing.
	pinned bool
	// secret is required on every call when non-empty.
	secret string
}

// enabled reports whether a reflection server (v1 or v2) should run.
func (c reflectionConfig) enabled() bool {
	return c.mode != reflectionOff
}

// resolveReflectionConfig decides how the reflection API should run.
//
// Whether it runs:
//   - GENKIT_REFLECTION_ENABLED=false turns it off, even under dev.
//   - GENKIT_REFLECTION_ENABLED=true turns it on in any environment.
//   - Unset, it runs only under GENKIT_ENV=dev, as it always has.
//
// How it runs, once on: GENKIT_REFLECTION_V2_SERVER dials out; otherwise the
// v1 server listens on GENKIT_REFLECTION_HOST/GENKIT_REFLECTION_PORT. Those
// are settings, not on-switches: a stray value in a production env does not
// expose the API, and is not even parsed while reflection is off.
//
// A chosen port, from the environment or optPort, is bound exactly; only an
// unchosen port probes upward from 3100. The environment beats optPort on
// purpose: whoever set the variable is typically the supervisor that already
// published that port. A nil optPort means unset; 0 lets the OS pick, the
// same as GENKIT_REFLECTION_PORT=0. optPort is validated even when unused so
// a bad value fails early.
//
// getenv is injected so this is testable without touching the process
// environment.
func resolveReflectionConfig(getenv func(string) string, optPort *int) (reflectionConfig, error) {
	if optPort != nil && (*optPort < 0 || *optPort > 65535) {
		return reflectionConfig{}, fmt.Errorf(
			"reflection port must be an integer between 0 and 65535, got %d", *optPort)
	}
	switch enabled := getenv("GENKIT_REFLECTION_ENABLED"); enabled {
	case "false":
		return reflectionConfig{mode: reflectionOff}, nil
	case "true":
	case "":
		if getenv("GENKIT_ENV") != "dev" {
			return reflectionConfig{mode: reflectionOff}, nil
		}
	default:
		return reflectionConfig{}, fmt.Errorf(
			"GENKIT_REFLECTION_ENABLED must be \"true\" or \"false\", got %q", enabled)
	}

	secret := getenv("GENKIT_REFLECTION_SECRET_TOKEN")
	if v2URL := getenv("GENKIT_REFLECTION_V2_SERVER"); v2URL != "" {
		return reflectionConfig{mode: reflectionV2, v2URL: v2URL, secret: secret}, nil
	}

	envPort := getenv("GENKIT_REFLECTION_PORT")
	host := getenv("GENKIT_REFLECTION_HOST")
	cfg := reflectionConfig{
		mode:   reflectionV1,
		host:   host,
		port:   defaultReflectionPort,
		secret: secret,
	}
	if cfg.host == "" {
		cfg.host = defaultReflectionHost
	}
	if optPort != nil {
		cfg.port, cfg.pinned = *optPort, true
	}
	if envPort != "" {
		// An invalid value fails startup rather than falling back to probing:
		// a typo in a deployment config should be loud.
		// Atoi alone accepts a leading sign ("+7"); require plain decimal digits.
		port, err := strconv.Atoi(envPort)
		if !isDecimalDigits(envPort) || err != nil || port < 0 || port > 65535 {
			return reflectionConfig{}, fmt.Errorf(
				"GENKIT_REFLECTION_PORT must be an integer between 0 and 65535, got %q", envPort)
		}
		cfg.port = port
		cfg.pinned = true
	}
	return cfg, nil
}

// isDecimalDigits reports whether s is non-empty and made only of ASCII digits.
func isDecimalDigits(s string) bool {
	if s == "" {
		return false
	}
	for _, r := range s {
		if r < '0' || r > '9' {
			return false
		}
	}
	return true
}

// requireReflectionSecret rejects requests that do not carry secret.
//
// /api/__health is exempt: it carries no registry content and is what
// orchestrators and the CLI probe before they have any reason to know a
// secret. The 401 body is empty on purpose.
func requireReflectionSecret(secret string, next http.Handler) http.Handler {
	if secret == "" {
		return next
	}
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/__health" {
			next.ServeHTTP(w, r)
			return
		}
		provided := r.Header.Get(reflectionSecretHeader)
		if provided == "" || !secretsEqual(provided, secret) {
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		next.ServeHTTP(w, r)
	})
}

// isLoopbackHost reports whether a host is unreachable from other machines.
// Only literal loopback IPs (any spelling of ::1, dotted-quad 127.x) and
// "localhost" count; a hostname like 127.internal.example does not.
func isLoopbackHost(host string) bool {
	if host == "localhost" {
		return true
	}
	ip := net.ParseIP(strings.TrimSuffix(strings.TrimPrefix(host, "["), "]"))
	return ip != nil && ip.IsLoopback()
}

// secretsEqual compares in constant time. Hashing first gives equal-length
// inputs without leaking the expected length.
func secretsEqual(a, b string) bool {
	ha := sha256.Sum256([]byte(a))
	hb := sha256.Sum256([]byte(b))
	return subtle.ConstantTimeCompare(ha[:], hb[:]) == 1
}
