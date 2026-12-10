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

package ollama

import (
	"bytes"
	"cmp"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"regexp"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/genkit-ai/genkit-go/v2/schema"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/action"
	"github.com/genkit-ai/genkit-go/v2/logger"
)

const (
	provider                       = "ollama"
	modelCapabilitiesTimeout       = 5 * time.Second
	capabilityFailureCacheLifetime = 30 * time.Second
	maxConcurrentCapabilityQueries = 4
)

var (
	mediaSupportedModels = []string{"llava", "bakllava", "llava-llama3", "llava:13b", "llava:7b", "llava:latest", "gemma3:4b", "gemma3:12b", "gemma3:27b"}
	toolSupportedModels  = []string{
		"qwq", "mistral-small3.1", "llama3.3", "llama3.2", "llama3.1", "mistral",
		"qwen2.5", "qwen2.5-coder", "qwen2", "mistral-nemo", "mixtral", "smollm2",
		"mistral-small", "command-r", "hermes3", "mistral-large", "command-r-plus",
		"phi4-mini", "granite3.1-dense", "granite3-dense", "granite3.2", "athene-v2",
		"nemotron-mini", "nemotron", "llama3-groq-tool-use", "aya-expanse", "granite3-moe",
		"granite3.2-vision", "granite3.1-moe", "cogito", "command-r7b", "firefunction-v2",
		"granite3.3", "command-a", "command-r7b-arabic", "gpt-oss",
	}
	roleMapping = map[genkit.Role]string{
		genkit.RoleUser:   "user",
		genkit.RoleModel:  "assistant",
		genkit.RoleSystem: "system",
		genkit.RoleTool:   "tool",
	}
	// defaultOllamaSupports preserves the historical fallback for dynamically
	// discovered Ollama models when capability detection is unavailable.
	defaultOllamaSupports = genkit.ModelSupports{
		Multiturn:  true,
		Media:      true,
		Tools:      true,
		SystemRole: true,
	}

	// thinkingRegex matches <think> or <thinking> tags case-insensitively across multiple lines.
	// It uses non-greedy matching (.*?) to correctly extract individual blocks when
	// multiple blocks are present in a single response.
	thinkingRegex = regexp.MustCompile("(?si)<(think|thinking)>(.*?)</(?:think|thinking)>")
)

// ollamaTagsResponse represents the response from GET /api/tags.
type ollamaTagsResponse struct {
	Models []ollamaLocalModel `json:"models"`
}

// ollamaLocalModel represents a locally available Ollama model from /api/tags.
type ollamaLocalModel struct {
	Name   string `json:"name"`
	Model  string `json:"model"`
	Digest string `json:"digest"`
}

// ollamaShowResponse represents the response from POST /api/show.
type ollamaShowResponse struct {
	Capabilities []string `json:"capabilities"`
}

// getModelCapabilities calls POST /api/show to retrieve the model's capabilities.
func (o *Ollama) getModelCapabilities(ctx context.Context, modelName string) ([]string, error) {
	body, err := json.Marshal(map[string]string{"model": modelName})
	if err != nil {
		return nil, fmt.Errorf("failed to encode /api/show request for %q: %w", modelName, err)
	}
	req, err := http.NewRequestWithContext(ctx, "POST", o.endpoint("/api/show"), bytes.NewReader(body))
	if err != nil {
		return nil, fmt.Errorf("failed to create /api/show request for %q: %w", modelName, err)
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := send(o.client, req, o.headers)
	if err != nil {
		return nil, fmt.Errorf("failed to query capabilities for %q: %w", modelName, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("ollama /api/show returned status %d for %q", resp.StatusCode, modelName)
	}
	var showResp ollamaShowResponse
	if err := json.NewDecoder(resp.Body).Decode(&showResp); err != nil {
		return nil, fmt.Errorf("failed to decode /api/show response for %q: %w", modelName, err)
	}
	if showResp.Capabilities == nil {
		return nil, fmt.Errorf("ollama /api/show response for %q omitted capabilities", modelName)
	}
	return showResp.Capabilities, nil
}

// send sets headers, whose keys must be canonical, over the ones req already
// has and sends it with client, or http.DefaultClient when client is nil.
func send(client *http.Client, req *http.Request, headers http.Header) (*http.Response, error) {
	for k, v := range headers {
		req.Header[k] = slices.Clone(v)
	}
	return cmp.Or(client, http.DefaultClient).Do(req)
}

func (o *Ollama) endpoint(path string) string {
	return strings.TrimRight(o.ServerAddress, "/") + path
}

// modelCapabilitiesContext bounds metadata lookups independently from the
// potentially longer generation timeout. A smaller configured timeout is honored.
func (o *Ollama) modelCapabilitiesContext(parent context.Context) (context.Context, context.CancelFunc) {
	timeout := time.Duration(o.Timeout) * time.Second
	if timeout <= 0 || timeout > modelCapabilitiesTimeout {
		timeout = modelCapabilitiesTimeout
	}
	return context.WithTimeout(parent, timeout)
}

// modelSupportsFromCapabilities derives ModelSupports from capabilities reported
// by the Ollama /api/show endpoint.
func modelSupportsFromCapabilities(caps []string) *genkit.ModelSupports {
	return &genkit.ModelSupports{
		Multiturn:  true,
		SystemRole: true,
		Tools:      slices.Contains(caps, "tools"),
		// concatImages only forwards image parts; audio input is not supported.
		Media: slices.Contains(caps, "vision"),
	}
}

// modelSupportsFromStaticLists preserves the fallback used by explicitly
// defined models when the server does not report capabilities.
func modelSupportsFromStaticLists(modelName string) *genkit.ModelSupports {
	return &genkit.ModelSupports{
		Multiturn:  true,
		SystemRole: true,
		Tools:      slices.Contains(toolSupportedModels, modelName),
		Media:      slices.Contains(mediaSupportedModels, modelName),
	}
}

// listLocalModels calls GET /api/tags to list locally installed Ollama models.
func (o *Ollama) listLocalModels(ctx context.Context) ([]ollamaLocalModel, error) {
	req, err := http.NewRequestWithContext(ctx, "GET", o.endpoint("/api/tags"), nil)
	if err != nil {
		return nil, fmt.Errorf("failed to create request: %w", err)
	}
	resp, err := send(o.client, req, o.headers)
	if err != nil {
		return nil, fmt.Errorf("failed to fetch local models from Ollama: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("ollama /api/tags returned status %d", resp.StatusCode)
	}

	var tagsResp ollamaTagsResponse
	if err := json.NewDecoder(resp.Body).Decode(&tagsResp); err != nil {
		return nil, fmt.Errorf("failed to decode /api/tags response: %w", err)
	}
	return tagsResp.Models, nil
}

// DefineModel registers an Ollama model with g. A nil opts takes the
// capabilities discovery has already found for the model, or the static
// fallback when it has not been asked about.
func (o *Ollama) DefineModel(g *genkit.Genkit, model ModelDefinition, opts *genkit.ModelOptions) *genkit.Model {
	o.mu.Lock()
	defer o.mu.Unlock()
	if !o.initted {
		panic("ollama.Init not called")
	}

	var modelOpts genkit.ModelOptions
	if opts != nil {
		modelOpts = *opts
	} else {
		// Explicitly registered models retain the static capability fallback used
		// before dynamic discovery was added. Reuse successful discovery results
		// when available without doing network I/O during registration.
		supports := modelSupportsFromStaticLists(model.Name)
		if cached, ok := o.cachedModelCapabilities(model.Name, ""); ok && cached.detected {
			supports = cached.supportsCopy()
		}
		// Only chat models use /api/chat, which is the endpoint that accepts tools.
		supports.Tools = model.Type == "chat" && supports.Tools
		modelOpts = genkit.ModelOptions{
			Label:    model.Name,
			Supports: supports,
			Versions: []string{},
		}
	}

	meta := &genkit.ModelOptions{
		Label:        providerLabel("Ollama", model.Name),
		Supports:     modelOpts.Supports,
		Versions:     []string{},
		ConfigSchema: schema.Infer(GenerateContentConfig{}),
	}
	gen := &generator{
		model:         model,
		serverAddress: o.ServerAddress,
		timeout:       o.Timeout,
		client:        o.client,
		headers:       o.headers,
		media:         meta.Supports != nil && meta.Supports.Media,
	}
	return genkit.DefineModel(g, action.NewName(provider, model.Name), meta, gen.generateAny)
}

// IsDefinedModel reports whether a model is defined.
func IsDefinedModel(g *genkit.Genkit, name string) bool {
	return genkit.LookupModel(g, action.NewName(provider, name)) != nil
}

// Model returns the [genkit.Model] with the given name.
// It returns nil if the model was not configured.
func Model(g *genkit.Genkit, name string) *genkit.Model {
	return genkit.LookupModel(g, action.NewName(provider, name))
}

// ModelDefinition represents a model with its name and api.
type ModelDefinition struct {
	Name string
	Type string
}

type generator struct {
	model         ModelDefinition
	serverAddress string
	timeout       int
	client        *http.Client
	headers       http.Header
	// media reports whether the model reads images, which decides whether
	// the images a tool returns are sent to it or described in a note.
	media bool
}

type ollamaMessage struct {
	Role      string           `json:"role"`
	Content   string           `json:"content,omitempty"`
	Images    []string         `json:"images,omitempty"`
	ToolCalls []ollamaToolCall `json:"tool_calls,omitempty"`
	Thinking  string           `json:"thinking,omitempty"`
	// ToolName names the tool whose result a tool message carries.
	ToolName string `json:"tool_name,omitempty"`
}

// ThinkOption controls thinking/reasoning behavior for models that support it.
// Use [ThinkEnabled] for Ollama models (e.g. deepseek-r1) or [ThinkEffort]
// for GPT-OSS models.
type ThinkOption struct {
	value any // bool or string; unexported to enforce use of constructors
}

// ThinkEnabled creates a ThinkOption that enables or disables thinking mode.
// This is used with Ollama models like deepseek-r1.
func ThinkEnabled(enabled bool) *ThinkOption {
	return &ThinkOption{value: enabled}
}

// ThinkEffort creates a ThinkOption with an effort level for GPT-OSS models.
// Valid values: "low", "medium", "high".
func ThinkEffort(level string) *ThinkOption {
	return &ThinkOption{value: level}
}

// IsEnabled reports whether thinking is active.
func (t *ThinkOption) IsEnabled() bool {
	if t == nil {
		return false
	}
	switch v := t.value.(type) {
	case bool:
		return v
	case string:
		return v != ""
	default:
		return false
	}
}

// MarshalJSON writes the option as the bool or string Ollama expects.
func (t ThinkOption) MarshalJSON() ([]byte, error) {
	return json.Marshal(t.value)
}

// UnmarshalJSON reads either the bool or the string form.
func (t *ThinkOption) UnmarshalJSON(data []byte) error {
	var b bool
	if err := json.Unmarshal(data, &b); err == nil {
		t.value = b
		return nil
	}
	var s string
	if err := json.Unmarshal(data, &s); err == nil {
		t.value = s
		return nil
	}
	return fmt.Errorf("think must be a boolean or string, got: %s", data)
}

// JSONSchema returns a schema allowing either a boolean or a string.
func (ThinkOption) JSONSchema() map[string]any {
	return map[string]any{
		"oneOf": []any{
			map[string]any{"type": "boolean"},
			map[string]any{"type": "string"},
		},
	}
}

// GenerateContentConfig is the per-request configuration an Ollama model
// accepts through [genkit.WithConfig]. Every field is optional; an unset one takes
// the model's own default.
type GenerateContentConfig struct {
	// Think controls thinking/reasoning mode.
	// Use ThinkEnabled(true/false) for Ollama models, or
	// ThinkEffort("low"/"medium"/"high") for GPT-OSS models.
	Think *ThinkOption `json:"think,omitempty"`

	// Runtime options
	Seed        *int     `json:"seed,omitempty"`
	Temperature *float64 `json:"temperature,omitempty"`
	TopK        *int     `json:"top_k,omitempty"`
	TopP        *float64 `json:"top_p,omitempty"`
	MinP        *float64 `json:"min_p,omitempty"`
	Stop        []string `json:"stop,omitempty"`
	NumCtx      *int     `json:"num_ctx,omitempty"`
	NumPredict  *int     `json:"num_predict,omitempty"`

	// Ollama-specific
	KeepAlive string `json:"keep_alive,omitempty"`
}

type ollamaModelRequest struct {
	System string   `json:"system,omitempty"`
	Images []string `json:"images,omitempty"`
	Model  string   `json:"model"`
	Prompt string   `json:"prompt"`
	Stream bool     `json:"stream"`
	Format string   `json:"format,omitempty"`
}

// Tool definition from Ollama API
type ollamaTool struct {
	Type     string         `json:"type"`
	Function ollamaFunction `json:"function"`
}

// Function definition for Ollama API
type ollamaFunction struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	Parameters  map[string]any `json:"parameters"`
}

// Tool Call from Ollama API
type ollamaToolCall struct {
	Function ollamaFunctionCall `json:"function"`
}

// Function Call for Ollama API
type ollamaFunctionCall struct {
	Name      string `json:"name"`
	Arguments any    `json:"arguments"`
}

// TODO: Add optional parameters (images, format, options, etc.) based on your use case
type ollamaChatResponse struct {
	Model     string `json:"model"`
	CreatedAt string `json:"created_at"`
	Message   struct {
		Role      string           `json:"role"`
		Content   string           `json:"content"`
		Thinking  string           `json:"thinking"`
		ToolCalls []ollamaToolCall `json:"tool_calls,omitempty"`
	} `json:"message"`
	// Error is set when a reply with a 200 status reports a failure, as a
	// stream line does once the stream has started.
	Error string `json:"error"`
	ollamaUsage
}

type ollamaModelResponse struct {
	Model     string `json:"model"`
	CreatedAt string `json:"created_at"`
	Response  string `json:"response"`
	// Error is as in [ollamaChatResponse].
	Error string `json:"error"`
	ollamaUsage
}

// ollamaUsage holds the token counts Ollama reports on a finished response,
// which a stream carries on its last chunk. prompt_eval_count includes the
// prompt tokens served from Ollama's cache, and prompt_eval_cached_count is
// that cached part. Older servers left prompt_eval_count out when the whole
// prompt came from the cache (ollama/ollama#2068).
type ollamaUsage struct {
	PromptEvalCount       int `json:"prompt_eval_count"`
	PromptEvalCachedCount int `json:"prompt_eval_cached_count"`
	EvalCount             int `json:"eval_count"`
}

// toGenkit maps Ollama's counts onto [genkit.GenerationUsage]'s convention.
// Thinking is inside eval_count with no separate count, so ThoughtsTokens
// stays zero. The input is never less than its cached part, which an older
// server reports with no prompt_eval_count.
func (u ollamaUsage) toGenkit() *genkit.GenerationUsage {
	input := max(u.PromptEvalCount, u.PromptEvalCachedCount)
	return &genkit.GenerationUsage{
		InputTokens:         input,
		CachedContentTokens: u.PromptEvalCachedCount,
		OutputTokens:        u.EvalCount,
		TotalTokens:         input + u.EvalCount,
	}
}

// Ollama provides configuration options for the Init function.
type Ollama struct {
	ServerAddress string // Server address of oLLama.
	Timeout       int    // Response timeout in seconds (defaulted to 30 seconds)

	// Headers are additional HTTP headers to send with every request, such as
	// the Authorization header a hosted or proxied server needs. A header set
	// here wins over the plugin's own. Without an Authorization header, the
	// value of the environment variable OLLAMA_API_KEY, when set, is sent as a
	// bearer token, as Ollama's own clients do. Optional.
	Headers http.Header
	// HTTPClient overrides the HTTP client used for every request. Supply a
	// custom client to configure proxies or TLS, or authentication that
	// changes per request, such as an oauth2.Transport that refreshes a
	// short-lived token. Timeout still bounds each generate request. Optional.
	HTTPClient *http.Client

	mu      sync.Mutex   // Guards the plugin's own state below.
	initted bool         // Whether the plugin has been initialized.
	client  *http.Client // HTTPClient, or a default client when it is nil.
	headers http.Header  // Headers plus the OLLAMA_API_KEY bearer token.

	// The capabilities cache has its own lock: the discovery goroutines write
	// to it while DefineModel reads it holding mu, so sharing one lock would
	// mean dropping and retaking mu mid-function.
	capMu             sync.Mutex
	capabilitiesCache map[string]modelCapabilitiesCacheEntry
}

// modelCapabilitiesCacheEntry is one model's detected capabilities. A
// successful detection is kept for the process's life, keyed by the digest
// /api/tags reports so a re-pulled model is re-detected; a failure is kept only
// briefly, so a server that was down is retried.
type modelCapabilitiesCacheEntry struct {
	digest   string
	supports genkit.ModelSupports
	detected bool
	expires  time.Time
}

// Name implements genkit.Plugin.
func (o *Ollama) Name() string {
	return provider
}

// Init initializes the plugin.
// Since Ollama models are locally hosted, the plugin doesn't initialize any default models.
// After downloading a model, call [DefineModel] to use it.
func (o *Ollama) Init(ctx context.Context) ([]action.Any, error) {
	o.mu.Lock()
	defer o.mu.Unlock()
	if o.initted {
		return nil, errors.New("ollama.Init already called")
	}
	if o == nil || o.ServerAddress == "" {
		return nil, errors.New("ollama: need ServerAddress")
	}
	o.initted = true
	if o.Timeout == 0 {
		o.Timeout = 30
	}
	o.client = cmp.Or(o.HTTPClient, &http.Client{})
	o.headers = http.Header{}
	for k, v := range o.Headers {
		o.headers[http.CanonicalHeaderKey(k)] = slices.Clone(v)
	}
	if key := os.Getenv("OLLAMA_API_KEY"); key != "" && o.headers.Get("Authorization") == "" {
		o.headers.Set("Authorization", "Bearer "+key)
	}
	o.capabilitiesCache = make(map[string]modelCapabilitiesCacheEntry)
	return nil, nil
}

// supportsCopy returns a copy of the entry's capabilities, so the model built
// from it cannot reach the cache through the pointer.
func (e modelCapabilitiesCacheEntry) supportsCopy() *genkit.ModelSupports {
	supports := e.supports
	return &supports
}

func (o *Ollama) cachedModelCapabilities(name, digest string) (modelCapabilitiesCacheEntry, bool) {
	key := normalizeModelName(name)
	o.capMu.Lock()
	defer o.capMu.Unlock()
	entry, ok := o.capabilitiesCache[key]
	if !ok || (digest != "" && entry.digest != digest) {
		return modelCapabilitiesCacheEntry{}, false
	}
	if !entry.expires.IsZero() && time.Now().After(entry.expires) {
		delete(o.capabilitiesCache, key)
		return modelCapabilitiesCacheEntry{}, false
	}
	return entry, true
}

func (o *Ollama) cacheModelSupports(name, digest string, supports *genkit.ModelSupports, detected bool) {
	if supports == nil {
		return
	}
	var expires time.Time
	if !detected {
		expires = time.Now().Add(capabilityFailureCacheLifetime)
	}
	key := normalizeModelName(name)
	o.capMu.Lock()
	defer o.capMu.Unlock()
	if o.capabilitiesCache == nil {
		o.capabilitiesCache = make(map[string]modelCapabilitiesCacheEntry)
	}
	o.capabilitiesCache[key] = modelCapabilitiesCacheEntry{
		digest: digest, supports: *supports, detected: detected, expires: expires,
	}
}

// normalizeModelName makes Ollama's implicit latest tag use the same cache key
// as the explicit name returned by /api/tags.
func normalizeModelName(name string) string {
	return strings.TrimSuffix(name, ":latest")
}

// newModel creates an Ollama model without registering it in the Genkit registry.
// It is used by ListActions (to generate ActionDesc) and ResolveAction (to return an Action).
func (o *Ollama) newModel(name string, opts genkit.ModelOptions) *genkit.Model {
	meta := &genkit.ModelOptions{
		Label:        providerLabel("Ollama", name),
		Supports:     opts.Supports,
		Versions:     []string{},
		ConfigSchema: schema.Infer(GenerateContentConfig{}),
	}
	gen := &generator{
		model:         ModelDefinition{Name: name, Type: "chat"},
		serverAddress: o.ServerAddress,
		timeout:       o.Timeout,
		client:        o.client,
		headers:       o.headers,
		media:         meta.Supports != nil && meta.Supports.Media,
	}
	return genkit.NewModel(action.NewName(provider, name), meta, gen.generateAny)
}

// ListActions calls /api/tags to discover locally installed Ollama models.
func (o *Ollama) ListActions(ctx context.Context) ([]action.Desc, error) {
	models, err := o.listLocalModels(ctx)
	if err != nil {
		return nil, err
	}

	filtered := make([]ollamaLocalModel, 0, len(models))
	for _, m := range models {
		// Filter out embedding models (following JS: !m.model.includes('embed'))
		if strings.Contains(m.Name, "embed") {
			continue
		}
		filtered = append(filtered, m)
	}

	supports := make([]*genkit.ModelSupports, len(filtered))
	var wg sync.WaitGroup
	querySlots := make(chan struct{}, maxConcurrentCapabilityQueries)

scheduleQueries:
	for i, m := range filtered {
		if cached, ok := o.cachedModelCapabilities(m.Name, m.Digest); ok {
			supports[i] = cached.supportsCopy()
			continue
		}
		select {
		case querySlots <- struct{}{}:
		case <-ctx.Done():
			break scheduleQueries
		}
		wg.Add(1)
		go func(i int, m ollamaLocalModel) {
			defer wg.Done()
			defer func() { <-querySlots }()
			capabilityCtx, cancel := o.modelCapabilitiesContext(ctx)
			defer cancel()
			caps, err := o.getModelCapabilities(capabilityCtx, m.Name)
			modelSupports := &defaultOllamaSupports
			if err != nil {
				if ctx.Err() == nil {
					logger.Warn(ctx, "unable to detect ollama model capabilities", "model", m.Name, "error", err)
				}
			} else {
				modelSupports = modelSupportsFromCapabilities(caps)
			}
			supports[i] = modelSupports
			if ctx.Err() == nil {
				o.cacheModelSupports(m.Name, m.Digest, modelSupports, err == nil)
			}
		}(i, m)
	}
	wg.Wait()
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	actions := make([]action.Desc, 0, len(filtered))
	for i, m := range filtered {
		actions = append(actions, o.newModel(m.Name, genkit.ModelOptions{Supports: supports[i]}).Desc())
	}
	return actions, nil
}

// ResolveAction dynamically creates a model action on demand.
func (o *Ollama) ResolveAction(atype action.Type, id string) action.Any {
	if atype != action.TypeModel {
		return nil
	}
	supports := &defaultOllamaSupports
	if cached, ok := o.cachedModelCapabilities(id, ""); ok {
		supports = cached.supportsCopy()
	}
	return o.newModel(id, genkit.ModelOptions{Supports: supports})
}

// Ptr returns a pointer to the given value.
func Ptr[T any](v T) *T {
	return &v
}

// Generate makes a request to the Ollama API and processes the response.
// generateAny is generate as an [genkit.ModelFunc] that takes its config
// untyped: generate reads the config from the request itself.
func (g *generator) generateAny(ctx context.Context, input *genkit.ModelRequest, _ any, cb func(context.Context, *genkit.ModelResponseChunk) error) (*genkit.ModelResponse, error) {
	return g.generate(ctx, input, cb)
}

func (g *generator) generate(ctx context.Context, input *genkit.ModelRequest, cb func(context.Context, *genkit.ModelResponseChunk) error) (*genkit.ModelResponse, error) {
	stream := cb != nil
	var payload any
	var thinkingEnabled bool
	isChatModel := g.model.Type == "chat"

	// Extract images from the request. Ollama will handle unsupported media
	// gracefully, matching the JS plugin behavior of unconditionally forwarding images.
	images, err := concatImages(input, []genkit.Role{genkit.RoleUser, genkit.RoleModel})
	if err != nil {
		return nil, fmt.Errorf("failed to grab image parts: %v", err)
	}

	if !isChatModel {
		payload = ollamaModelRequest{
			Model:  g.model.Name,
			Prompt: concatMessages(input, []genkit.Role{genkit.RoleUser, genkit.RoleModel, genkit.RoleTool}),
			System: concatMessages(input, []genkit.Role{genkit.RoleSystem}),
			Images: images,
			Stream: stream,
		}
	} else {
		var messages []*ollamaMessage
		// Translate all messages to ollama message format.
		for _, m := range input.Messages {
			if m.Role == genkit.RoleTool && slices.ContainsFunc(m.Content, (*genkit.Part).IsToolResponse) {
				tm, err := toolMessages(m.Content, g.media)
				if err != nil {
					return nil, fmt.Errorf("failed to convert tool responses: %v", err)
				}
				messages = append(messages, tm...)
				continue
			}
			message, err := convertParts(m.Role, m.Content)
			if err != nil {
				return nil, fmt.Errorf("failed to convert message parts: %v", err)
			}
			messages = append(messages, message)
		}

		chatReq := ollamaChatRequest{
			Messages: messages,
			Model:    g.model.Name,
			Stream:   stream,
			Images:   images,
		}
		if err := chatReq.ApplyOptions(input.Config); err != nil {
			return nil, fmt.Errorf("failed to apply options: %v", err)
		}
		thinkingEnabled = chatReq.Think.IsEnabled()

		if len(input.Tools) > 0 {
			tools, err := convertTools(input.Tools)
			if err != nil {
				return nil, fmt.Errorf("failed to convert tools: %v", err)
			}
			chatReq.Tools = tools
		}
		payload = chatReq
	}

	payloadBytes, err := json.Marshal(payload)
	if err != nil {
		return nil, err
	}

	// Determine the correct endpoint
	endpoint := g.serverAddress + "/api/chat"
	if !isChatModel {
		endpoint = g.serverAddress + "/api/generate"
	}

	// The timeout covers reading the body, as http.Client.Timeout does, and
	// leaves any timeout on a caller-supplied client in force.
	if g.timeout > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, time.Duration(g.timeout)*time.Second)
		defer cancel()
	}
	req, err := http.NewRequestWithContext(ctx, "POST", endpoint, bytes.NewReader(payloadBytes))
	if err != nil {
		return nil, fmt.Errorf("failed to create request: %v", err)
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := send(g.client, req, g.headers)
	if err != nil {
		return nil, fmt.Errorf("failed to send request: %w", err)
	}
	defer resp.Body.Close()

	// Check the status before reading the body in either mode: a streaming
	// request would otherwise decode the error reply as a chunk. Ollama's
	// error replies are short, so a longer body is cut off.
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 4<<10))
		return nil, fmt.Errorf("server returned non-200 status: %d, body: %s", resp.StatusCode, body)
	}

	if cb == nil {
		// Existing behavior for non-streaming responses
		var err error
		body, err := io.ReadAll(resp.Body)
		if err != nil {
			return nil, fmt.Errorf("failed to read response body: %w", err)
		}

		var response *genkit.ModelResponse
		if isChatModel {
			response, err = translateChatResponse(body, thinkingEnabled)
		} else {
			response, err = translateModelResponse(body)
		}
		if err != nil {
			return nil, fmt.Errorf("failed to parse response: %w", err)
		}
		response.Request = input
		return response, nil
	} else {
		var chunks []*genkit.ModelResponseChunk
		var usage ollamaUsage
		decoder := json.NewDecoder(resp.Body)
		chunkCount := 0

		for {
			var raw json.RawMessage
			if err := decoder.Decode(&raw); errors.Is(err, io.EOF) {
				break
			} else if err != nil {
				return nil, fmt.Errorf("reading response stream: %w", err)
			}
			chunkCount++

			var chunk *genkit.ModelResponseChunk
			var u ollamaUsage
			if isChatModel {
				chunk, u, err = translateChatChunk(string(raw))
			} else {
				chunk, u, err = translateGenerateChunk(string(raw))
			}
			if err != nil {
				return nil, fmt.Errorf("failed to translate chunk: %w", err)
			}
			if u != (ollamaUsage{}) {
				usage = u
			}
			chunks = append(chunks, chunk)
			if err := cb(ctx, chunk); err != nil {
				return nil, err
			}
		}

		// Create a final response with the merged chunks
		finalResponse := &genkit.ModelResponse{
			Request:      input,
			FinishReason: genkit.FinishReason("stop"),
			Message: &genkit.Message{
				Role: genkit.RoleModel,
			},
			Usage: usage.toGenkit(),
		}
		// Add all the merged content to the final response's candidate
		var content []*genkit.Part
		for _, chunk := range chunks {
			content = append(content, chunk.Content...)
		}
		finalResponse.Message.Content = genkit.MergeAdjacentText(content)
		return finalResponse, nil // Return the final merged response

	}
}

// convertTools converts Genkit tool definitions to Ollama tool format
func convertTools(tools []*genkit.ToolDefinition) ([]ollamaTool, error) {
	ollamaTools := make([]ollamaTool, 0, len(tools))
	for _, tool := range tools {
		ollamaTools = append(ollamaTools, ollamaTool{
			Type: "function",
			Function: ollamaFunction{
				Name:        tool.Name,
				Description: tool.Description,
				Parameters:  tool.InputSchema,
			},
		})
	}
	return ollamaTools, nil
}

func convertParts(role genkit.Role, parts []*genkit.Part) (*ollamaMessage, error) {
	message := &ollamaMessage{
		Role: roleMapping[role],
	}
	var contentBuilder strings.Builder
	var toolCalls []ollamaToolCall
	var images []string
	for _, part := range parts {
		if part.IsText() {
			contentBuilder.WriteString(part.Text)
		} else if part.IsMedia() {
			_, data, err := part.InlineData()
			if err != nil {
				return nil, fmt.Errorf("failed to extract media data: %v", err)
			}
			base64Encoded := base64.StdEncoding.EncodeToString(data)
			images = append(images, base64Encoded)
		} else if part.ToolRequest.IsProviderExecuted() || part.ToolResponse.IsProviderExecuted() {
			continue
		} else if part.IsToolRequest() {
			toolReq := part.ToolRequest
			toolCalls = append(toolCalls, ollamaToolCall{
				Function: ollamaFunctionCall{
					Name:      toolReq.Name,
					Arguments: toolReq.Input,
				},
			})
		} else if part.IsToolResponse() {
			output, err := toolOutputText(part.ToolResponse.Output)
			if err != nil {
				return nil, err
			}
			contentBuilder.WriteString(output)
		} else if part.IsReasoning() {
			contentBuilder.WriteString(part.Reasoning)
		} else {
			return nil, errors.New("unsupported content type")
		}
	}

	message.Content = contentBuilder.String()
	if len(toolCalls) > 0 {
		message.ToolCalls = toolCalls
	}
	if len(images) > 0 {
		message.Images = images
	}
	return message, nil
}

// toolMessages converts the tool responses among parts to one tool message
// each, named for its tool. A tool message carries only text, so a
// response's text content follows its output, and the inline images it
// returns go in one user message after the tool messages when media, the
// model's support for images, is set. Any other content is described in a
// note. A response whose output is nil but whose content
// says something sends no output, rather than a "null" ahead of what the
// tool returned.
func toolMessages(parts []*genkit.Part, media bool) ([]*ollamaMessage, error) {
	var messages []*ollamaMessage
	var images []string
	for _, p := range parts {
		if !p.IsToolResponse() {
			continue
		}
		resp := p.ToolResponse
		var text []string
		for _, c := range resp.Content {
			switch {
			case c == nil:
			case c.IsText():
				text = append(text, c.Text)
			case c.IsMedia():
				if image, ok := ollamaImage(c); ok && media {
					images = append(images, image)
				} else {
					text = append(text, fmt.Sprintf("[%s content omitted: not supported by the model]", cmp.Or(mediaType(c), "media")))
				}
			case c.IsResource() && c.Resource != nil:
				text = append(text, "Resource: "+c.Resource.URI)
			case c.IsData():
				text = append(text, c.DataString())
			default:
				b, err := json.Marshal(c)
				if err != nil {
					return nil, fmt.Errorf("failed to marshal tool response content: %v", err)
				}
				text = append(text, string(b))
			}
		}
		if resp.Output != nil || len(text) == 0 {
			output, err := toolOutputText(resp.Output)
			if err != nil {
				return nil, err
			}
			text = slices.Insert(text, 0, output)
		}
		messages = append(messages, &ollamaMessage{
			Role:     roleMapping[genkit.RoleTool],
			Content:  strings.Join(text, "\n\n"),
			ToolName: resp.Name,
		})
	}
	if len(images) > 0 {
		messages = append(messages, &ollamaMessage{
			Role:    roleMapping[genkit.RoleUser],
			Content: "Images returned by the tool calls above:",
			Images:  images,
		})
	}
	return messages, nil
}

// ollamaImage returns the base64 data of an inline image, the form Ollama
// takes images in, and false for any other media.
func ollamaImage(p *genkit.Part) (string, bool) {
	if p == nil || p.Media == nil || !p.Media.IsInline() || !strings.HasPrefix(mediaType(p), "image/") {
		return "", false
	}
	_, data, err := p.Media.Bytes()
	if err != nil {
		return "", false
	}
	return base64.StdEncoding.EncodeToString(data), true
}

// mediaType returns a media part's type, lowercased and without parameters:
// the declared content type, or else the one its data URI names.
func mediaType(p *genkit.Part) string {
	if p == nil || p.Media == nil {
		return ""
	}
	contentType := p.Media.EffectiveContentType()
	contentType, _, _ = strings.Cut(contentType, ";")
	return strings.ToLower(strings.TrimSpace(contentType))
}

// translateChatResponse translates Ollama chat response into a genkit response.
// When thinkingEnabled is true, the function will also parse <think>/<thinking>
// tags from content text as a fallback for models that don't return a dedicated
// "thinking" JSON field.
func translateChatResponse(responseData []byte, thinkingEnabled bool) (*genkit.ModelResponse, error) {
	var response ollamaChatResponse

	if err := json.Unmarshal(responseData, &response); err != nil {
		return nil, fmt.Errorf("failed to parse response JSON: %v", err)
	}
	if response.Error != "" {
		return nil, fmt.Errorf("server reported an error: %s", response.Error)
	}

	modelResponse := &genkit.ModelResponse{
		FinishReason: genkit.FinishReason("stop"),
		Message: &genkit.Message{
			Role: genkit.RoleModel,
		},
		Usage: response.toGenkit(),
	}

	// Check for thinking/reasoning in the dedicated JSON field first.
	if response.Message.Thinking != "" {
		aiPart := genkit.NewReasoningPart(response.Message.Thinking, "")
		modelResponse.Message.Content = append(modelResponse.Message.Content, aiPart)
	} else if thinkingEnabled {
		// Only parse <think>/<thinking> tags from content when thinking was
		// explicitly requested. Without this guard, a model could legitimately
		// return these tags as part of normal text output and they would be
		// incorrectly hijacked.
		thinking, content := parseThinking(response.Message.Content)
		if thinking != "" {
			aiPart := genkit.NewReasoningPart(thinking, "")
			modelResponse.Message.Content = append(modelResponse.Message.Content, aiPart)
			response.Message.Content = content
		}
	}

	if len(response.Message.ToolCalls) > 0 {
		for _, toolCall := range response.Message.ToolCalls {
			toolRequest := &genkit.ToolRequest{
				Name:  toolCall.Function.Name,
				Input: toolCall.Function.Arguments,
			}
			toolPart := genkit.NewToolRequestPart(toolRequest)
			modelResponse.Message.Content = append(modelResponse.Message.Content, toolPart)
		}
	}

	// Add remaining content as text if present
	if response.Message.Content != "" {
		aiPart := genkit.NewTextPart(response.Message.Content)
		modelResponse.Message.Content = append(modelResponse.Message.Content, aiPart)
	}

	return modelResponse, nil
}

// translateModelResponse translates Ollama generate response into a genkit response.
func translateModelResponse(responseData []byte) (*genkit.ModelResponse, error) {
	var response ollamaModelResponse

	if err := json.Unmarshal(responseData, &response); err != nil {
		return nil, fmt.Errorf("failed to parse response JSON: %v", err)
	}
	if response.Error != "" {
		return nil, fmt.Errorf("server reported an error: %s", response.Error)
	}

	modelResponse := &genkit.ModelResponse{
		FinishReason: genkit.FinishReason("stop"),
		Message: &genkit.Message{
			Role: genkit.RoleModel,
		},
		Usage: response.toGenkit(),
	}

	aiPart := genkit.NewTextPart(response.Response)
	modelResponse.Message.Content = append(modelResponse.Message.Content, aiPart)
	return modelResponse, nil
}

// translateChatChunk translates an Ollama chat stream chunk into a genkit
// chunk, and returns the token counts it carries, which only the last has.
func translateChatChunk(input string) (*genkit.ModelResponseChunk, ollamaUsage, error) {
	var response ollamaChatResponse

	if err := json.Unmarshal([]byte(input), &response); err != nil {
		return nil, ollamaUsage{}, fmt.Errorf("failed to parse response JSON: %v", err)
	}
	if response.Error != "" {
		return nil, ollamaUsage{}, fmt.Errorf("server reported an error: %s", response.Error)
	}
	chunk := &genkit.ModelResponseChunk{}

	// Check for thinking/reasoning first
	if response.Message.Thinking != "" {
		aiPart := genkit.NewReasoningPart(response.Message.Thinking, "")
		chunk.Content = append(chunk.Content, aiPart)
	}

	if response.Message.Content != "" {
		aiPart := genkit.NewTextPart(response.Message.Content)
		chunk.Content = append(chunk.Content, aiPart)
	}
	if len(response.Message.ToolCalls) > 0 {
		for _, toolCall := range response.Message.ToolCalls {
			toolRequest := &genkit.ToolRequest{
				Name:  toolCall.Function.Name,
				Input: toolCall.Function.Arguments,
			}
			toolPart := genkit.NewToolRequestPart(toolRequest)
			chunk.Content = append(chunk.Content, toolPart)
		}
	}

	return chunk, response.ollamaUsage, nil
}

// translateGenerateChunk translates an Ollama generate stream chunk into a
// genkit chunk, and returns the token counts it carries, which only the last
// has.
func translateGenerateChunk(input string) (*genkit.ModelResponseChunk, ollamaUsage, error) {
	var response ollamaModelResponse

	if err := json.Unmarshal([]byte(input), &response); err != nil {
		return nil, ollamaUsage{}, fmt.Errorf("failed to parse response JSON: %v", err)
	}
	if response.Error != "" {
		return nil, ollamaUsage{}, fmt.Errorf("server reported an error: %s", response.Error)
	}
	chunk := &genkit.ModelResponseChunk{}
	aiPart := genkit.NewTextPart(response.Response)
	chunk.Content = append(chunk.Content, aiPart)
	return chunk, response.ollamaUsage, nil
}

// concatMessages translates a list of messages into a prompt-style format
func concatMessages(input *genkit.ModelRequest, roles []genkit.Role) string {
	roleSet := make(map[genkit.Role]bool)
	for _, role := range roles {
		roleSet[role] = true // Create a set for faster lookup
	}
	var sb strings.Builder
	for _, message := range input.Messages {
		// Check if the message role is in the allowed set
		if !roleSet[message.Role] {
			continue
		}
		for _, part := range message.Content {
			if !part.IsText() {
				continue
			}
			sb.WriteString(part.Text)
		}
	}
	return sb.String()
}

// concatImages grabs the images from genkit message parts
func concatImages(input *genkit.ModelRequest, roleFilter []genkit.Role) ([]string, error) {
	roleSet := make(map[genkit.Role]bool)
	for _, role := range roleFilter {
		roleSet[role] = true
	}

	var images []string

	for _, message := range input.Messages {
		// Check if the message role is in the allowed set
		if roleSet[message.Role] {
			for _, part := range message.Content {
				if !part.IsMedia() {
					continue
				}

				// Get the media type and data
				mediaType, data, err := part.InlineData()
				if err != nil {
					return nil, fmt.Errorf("failed to extract image data: %v", err)
				}

				// Only include image media types
				if !strings.HasPrefix(mediaType, "image/") {
					continue
				}

				base64Encoded := base64.StdEncoding.EncodeToString(data)
				images = append(images, base64Encoded)
			}
		}
	}
	return images, nil
}

// parseThinking extracts the thinking content from the response string.
func parseThinking(content string) (string, string) {
	matches := thinkingRegex.FindAllStringSubmatch(content, -1)
	if len(matches) == 0 {
		return "", content
	}

	var thinkingParts []string
	for _, match := range matches {
		thinkingParts = append(thinkingParts, strings.TrimSpace(match[2]))
	}

	rest := thinkingRegex.ReplaceAllString(content, "")
	return strings.Join(thinkingParts, "\n\n"), strings.TrimSpace(rest)
}

// toolOutputText returns the text of a tool's output for its tool message: a
// string as it is, as in the JS plugin, and any other value as JSON.
func toolOutputText(output any) (string, error) {
	if s, ok := output.(string); ok {
		return s, nil
	}
	b, err := json.Marshal(output)
	if err != nil {
		return "", fmt.Errorf("failed to marshal tool response: %v", err)
	}
	return string(b), nil
}
