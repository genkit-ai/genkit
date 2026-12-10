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
	"cmp"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	neturl "net/url"
	"reflect"
	"slices"
	"strings"

	"github.com/genkit-ai/genkit-go/v2/internal/base"
	"github.com/genkit-ai/genkit-go/v2/status"
)

// A Document is a piece of data that can be embedded (see [Embed]) or passed
// as context to a model (see [WithDocs]). It can contain multiple parts and
// optional metadata.
type Document struct {
	// The data that is part of this document.
	Content []*Part `json:"content,omitempty"`
	// The metadata for this document.
	Metadata map[string]any `json:"metadata,omitempty"`
}

// Message represents the contents of a model message in a conversation.
type Message struct {
	// Content holds the message parts (text, media, tool calls, etc.).
	Content []*Part `json:"content,omitempty"`
	// Metadata contains arbitrary key-value data associated with this message.
	Metadata map[string]any `json:"metadata,omitempty"`
	// Role indicates which entity (system, user, model, or tool) generated this message.
	Role Role `json:"role,omitempty"`
	// Model is the full Genkit model name that produced this message (e.g.
	// "googleai/gemini-4-neon"). The model wrapper stamps it on model responses
	// so plugins can identify cross-provider history. Carried on the wire under
	// Metadata["model"] for compatibility with the JS runtime.
	Model string `json:"-"`
}

const metaMessageModel = "model"

type messageWire struct {
	Content  []*Part        `json:"content,omitempty"`
	Metadata map[string]any `json:"metadata,omitempty"`
	Role     Role           `json:"role,omitempty"`
}

// MarshalJSON implements [json.Marshaler], folding [Message.Model] into wire
// metadata under "model" for compatibility with the JS runtime.
func (m *Message) MarshalJSON() ([]byte, error) {
	if m == nil {
		return []byte("null"), nil
	}
	meta := m.Metadata
	if m.Model != "" {
		meta = maps.Clone(m.Metadata)
		if meta == nil {
			meta = make(map[string]any, 1)
		}
		meta[metaMessageModel] = m.Model
	}
	return json.Marshal(messageWire{
		Content:  m.Content,
		Metadata: meta,
		Role:     m.Role,
	})
}

// UnmarshalJSON implements [json.Unmarshaler], lifting wire metadata["model"]
// back onto [Message.Model].
func (m *Message) UnmarshalJSON(b []byte) error {
	var w messageWire
	if err := json.Unmarshal(b, &w); err != nil {
		return err
	}
	*m = Message{
		Content:  w.Content,
		Metadata: w.Metadata,
		Role:     w.Role,
	}
	if model, ok := m.Metadata[metaMessageModel].(string); ok && model != "" {
		m.Model = model
		delete(m.Metadata, metaMessageModel)
		if len(m.Metadata) == 0 {
			m.Metadata = nil
		}
	}
	return nil
}

// Clone returns a shallow copy of the Message with its own Content slice
// and Metadata map. Callers can replace parts or add metadata keys without
// mutating the original.
func (m *Message) Clone() *Message {
	if m == nil {
		return nil
	}
	cp := *m
	cp.Content = slices.Clone(m.Content)
	cp.Metadata = maps.Clone(m.Metadata)
	return &cp
}

// Media represents media content, either referenced by URL or carried inline
// as raw bytes in Data. URL and Data are mutually exclusive.
type Media struct {
	// ContentType specifies the MIME type of the media. Inferred from a "data:"
	// URL if not provided.
	ContentType string `json:"contentType,omitempty"`
	// URL is a remote URI (such as "https:" or "gs:") or a "data:" URI.
	URL string `json:"url,omitempty"`
	// Data holds inline raw media bytes. On the wire it marshals as a base64
	// "data:" URL in URL.
	Data []byte `json:"-"`
}

// IsInline reports whether m carries inline bytes (in Data or as a "data:" URL).
func (m *Media) IsInline() bool {
	return m != nil && (m.Data != nil || strings.HasPrefix(m.URL, "data:"))
}

// EffectiveContentType returns m.ContentType when set, or the MIME type from
// a "data:" URL header otherwise.
func (m *Media) EffectiveContentType() string {
	if m == nil {
		return ""
	}
	if m.ContentType != "" {
		return m.ContentType
	}
	if rest, ok := strings.CutPrefix(m.URL, "data:"); ok {
		if header, _, ok := strings.Cut(rest, ","); ok {
			ct, _ := strings.CutSuffix(header, ";base64")
			return ct
		}
	}
	return ""
}

// Bytes returns the content type and decoded bytes of inline media.
// When Data is populated, it is returned directly without base64 decoding.
// Otherwise URL must be a "data:" URL, with m.ContentType taking precedence
// over the URL's media type.
func (m *Media) Bytes() (contentType string, data []byte, err error) {
	if m == nil {
		return "", nil, errors.New("media is nil")
	}
	if m.Data != nil {
		return m.ContentType, m.Data, nil
	}
	ct, data, err := ParseDataURL(m.URL)
	if err != nil {
		return "", nil, err
	}
	if m.ContentType != "" {
		ct = m.ContentType
	}
	return ct, data, nil
}

// DataURL returns m.URL if set, or encodes m.Data as a base64 "data:" URL.
func (m *Media) DataURL() string {
	if m == nil {
		return ""
	}
	if m.Data != nil {
		return "data:" + m.ContentType + ";base64," + base64.StdEncoding.EncodeToString(m.Data)
	}
	return m.URL
}

// A ToolRequest is a message from the model to the client that it should run a
// specific tool and pass a ToolResponse to the model on the next chat request it makes.
// Any client ToolRequest corresponds to a ToolDefinition previously sent by the client.
// When ProviderExecuted is true, the model provider ran the tool server-side and
// this request is recorded for conversation history and observability.
type ToolRequest struct {
	// Input is a JSON object containing the input parameters for the tool.
	// For example: map[string]any{"country":"USA", "president":3}.
	Input any `json:"input,omitempty"`
	// Name is the name of the tool to call.
	Name string `json:"name,omitempty"`
	// Partial indicates whether this is a partial streaming chunk.
	Partial bool `json:"partial,omitempty"`
	// Ref is the call ID or reference for this specific request.
	Ref string `json:"ref,omitempty"`
	// ProviderExecuted reports whether the model provider executed this tool
	// server-side (e.g. web search, code execution). Carried on the wire in
	// Part.Metadata under "providerExecuted".
	ProviderExecuted bool `json:"-"`
	// Interrupt is the interrupt state when this tool request paused execution.
	// Carried on the wire in Part.Metadata for compatibility with the JS runtime.
	Interrupt *ToolInterrupt `json:"-"`
	// Restart is the restart state when this tool request resumes an interrupted
	// call. Carried on the wire in Part.Metadata for compatibility with the JS runtime.
	Restart *ToolRestart `json:"-"`
}

// A ToolResponse is a message containing the results of running a specific tool
// on the arguments passed in a ToolRequest.
type ToolResponse struct {
	// Content holds additional message parts that provide context or details about the tool response.
	Content []*Part `json:"content,omitempty"`
	// Name is the name of the tool that was executed.
	Name string `json:"name,omitempty"`
	// Output is a JSON object describing the results of running the tool.
	// For example: map[string]any{"name":"Thomas Jefferson", "born":1743}.
	Output any `json:"output,omitempty"`
	// Ref is the call ID or reference matching the original request.
	Ref string `json:"ref,omitempty"`
	// IsError reports whether this response answers the call with a tool error
	// rather than a result. Carried on the wire in Part.Metadata under "isError".
	IsError bool `json:"-"`
	// Partial reports whether this response is a partial progress update streamed
	// during tool execution. Carried on the wire in Part.Metadata under "partial".
	Partial bool `json:"-"`
	// ProviderExecuted reports whether this response came from a server-side tool
	// executed by the model provider. Carried on the wire in Part.Metadata under
	// "providerExecuted".
	ProviderExecuted bool `json:"-"`
}

// A Part is one piece of content in a [Message] or [Document]: text, media,
// structured data, reasoning, a tool request or response, a resource
// reference, or custom plugin data. Use the New*Part constructors to build one.
type Part struct {
	Kind         PartKind       `json:"kind,omitempty"`
	Text         string         `json:"text,omitempty"`         // payload for PartText
	Media        *Media         `json:"media,omitempty"`        // payload for PartMedia
	Data         any            `json:"data,omitempty"`         // payload for PartData
	Reasoning    string         `json:"reasoning,omitempty"`    // payload for PartReasoning
	Signature    string         `json:"-"`                      // opaque provider thought signature (wire-folded to Metadata["signature"])
	ToolRequest  *ToolRequest   `json:"toolRequest,omitempty"`  // payload for PartToolRequest
	ToolResponse *ToolResponse  `json:"toolResponse,omitempty"` // payload for PartToolResponse
	Resource     *ResourcePart  `json:"resource,omitempty"`     // payload for PartResource
	Custom       map[string]any `json:"custom,omitempty"`       // payload for PartCustom
	Metadata     map[string]any `json:"metadata,omitempty"`     // arbitrary metadata for any kind
}

// ToolInterrupt is the interrupt state of a [ToolRequest]. A non-nil
// Interrupt on a tool request means the tool paused execution and returned
// control to the caller; the caller resolves it through the tool, with
// [ResumableTool.Interrupted], or on the part, with
// [Part.ToToolRestart] and [Part.ToToolResponse].
//
// On the wire it is carried in the part's metadata map (under "interrupt", or
// "resolvedInterrupt" once resolved, plus "interruptedBy" when a hook raised
// it) for compatibility with the JS runtime;
// marshaling folds it in and unmarshaling lifts it back out. In process the
// state lives on [ToolRequest.Interrupt] alone: the generate loop and unmarshaling
// set the field and leave the metadata map to user and plugin metadata, so
// the key is not on Metadata in process. A part assembled with the key
// instead of the field reads as the same state through [Part.IsInterrupt],
// [InterruptAs] and [ResumableTool.Interrupted], while its field
// stays nil, so read the state through those rather than through the field.
type ToolInterrupt struct {
	// Data is the payload the tool interrupted with, e.g. the question it
	// needs answered. It must serialize to a JSON object (a struct or a map);
	// nil means the tool interrupted without data.
	Data any
	// Resolved reports whether the interrupt has been resolved (by a restart
	// that re-executed the tool or by a caller-provided response). A resolved
	// interrupt is kept for history; the part no longer awaits resolution.
	Resolved bool
	// RaisedBy names the WrapTool hook that raised the interrupt, as the
	// middleware's name (suffixed "#n" when the name repeats in the chain), and
	// is empty when the tool itself did. A restart answers the stage named
	// here: the hook reads the payload with
	// [github.com/genkit-ai/genkit-go/v2/tool.ResumeData] and the tool then runs
	// as a fresh call, while [ResumableTool.Interrupted] claims only
	// the tool's own interrupts. Carried on the wire as "interruptedBy".
	RaisedBy string
	// ReleasedBy names, in chain order, the WrapTool hooks that let the call
	// through before it interrupted. A restart that keeps the call's input
	// reports [github.com/genkit-ai/genkit-go/v2/tool.Released] to exactly
	// these hooks, so a hook that approved the call is not asked again, while
	// a hook added to the chain since, or one facing a replaced input, decides
	// afresh. Carried on the wire as "releasedBy".
	ReleasedBy []string
}

// ToolRestart marks a [ToolRequest] as a restart of an interrupted call,
// carrying the data the caller sends back to the tool when it re-executes.
//
// On the wire it is carried in the part's metadata map (under "resumed" and
// "replacedInput") for compatibility with the JS runtime; marshaling folds it
// in and unmarshaling lifts it back out. As with [ToolInterrupt], a part
// assembled with the keys reads as the same state through [Part.IsRestart]
// and the generate loop while its [ToolRequest.Restart] field stays nil.
type ToolRestart struct {
	// Resume is the payload delivered to the tool function's resume parameter,
	// e.g. the user's answer to the question the tool interrupted with. It must
	// serialize to a JSON object (a struct or a map); nil means a bare restart,
	// i.e. restarting is itself the approval. A tool with a resume type takes
	// a value of that type as is and validates anything else against its
	// resume schema (see [ResumableTool.Definition]) before it
	// re-executes.
	Resume any
	// OriginalInput preserves the tool's original input when the caller
	// provided a new one for re-execution (via [InterruptedCall.RestartWithInput]
	// or [Part.ToToolRestartWithInput]). On the wire it
	// is carried under the metadata key "replacedInput" for compatibility with
	// the JS runtime.
	OriginalInput any
}

// Clone returns a copy of the Part with its own Metadata and Custom maps,
// Media, ToolRequest (including Interrupt and Restart), ToolResponse, and
// Resource structs. When Data, or a payload of the interrupt or restart state,
// holds a map[string]any or []any, the top-level container is cloned too so
// callers can mutate its keys/elements without disturbing the original; nested
// values are still shared by reference.
func (p *Part) Clone() *Part {
	if p == nil {
		return nil
	}
	cp := *p
	cp.Custom = maps.Clone(p.Custom)
	cp.Metadata = maps.Clone(p.Metadata)
	cp.Data = cloneContainer(p.Data)
	if p.Media != nil {
		m := *p.Media
		if p.Media.Data != nil {
			m.Data = slices.Clone(p.Media.Data)
		}
		cp.Media = &m
	}
	if p.ToolRequest != nil {
		tr := *p.ToolRequest
		if tr.Interrupt != nil {
			i := *tr.Interrupt
			i.Data = cloneContainer(i.Data)
			i.ReleasedBy = slices.Clone(i.ReleasedBy)
			tr.Interrupt = &i
		}
		if tr.Restart != nil {
			r := *tr.Restart
			r.Resume = cloneContainer(r.Resume)
			r.OriginalInput = cloneContainer(r.OriginalInput)
			tr.Restart = &r
		}
		cp.ToolRequest = &tr
	}
	if p.ToolResponse != nil {
		tr := *p.ToolResponse
		tr.Content = slices.Clone(tr.Content)
		cp.ToolResponse = &tr
	}
	if p.Resource != nil {
		r := *p.Resource
		cp.Resource = &r
	}
	return &cp
}

// cloneContainer returns a copy of v's top-level container when v is a
// map[string]any or a []any, and v itself otherwise (a struct, a scalar, or
// nil). It is what [Part.Clone] applies to every payload it owns.
func cloneContainer(v any) any {
	switch d := v.(type) {
	case map[string]any:
		return maps.Clone(d)
	case []any:
		return slices.Clone(d)
	}
	return v
}

// PartKind is what a [Part] carries: text, media, a tool request, and so on.
type PartKind int8

const (
	PartText PartKind = iota
	PartMedia
	PartData
	PartToolRequest
	PartToolResponse
	PartCustom
	PartReasoning
	PartResource
)

// partKindNames maps each valid PartKind to its wire name, mirroring the field
// names of the JS part union. Shared by [PartKind.String] and [Part.Validate]
// so the two cannot drift.
var partKindNames = map[PartKind]string{
	PartText:         "text",
	PartMedia:        "media",
	PartData:         "data",
	PartToolRequest:  "toolRequest",
	PartToolResponse: "toolResponse",
	PartCustom:       "custom",
	PartReasoning:    "reasoning",
	PartResource:     "resource",
}

// String returns the wire name of the part kind (e.g. "toolRequest"), or
// "unknown" for a value outside the defined kinds.
func (k PartKind) String() string {
	if name, ok := partKindNames[k]; ok {
		return name
	}
	return "unknown"
}

// NewTextPart returns a Part containing plain text.
func NewTextPart(text string) *Part {
	return &Part{Kind: PartText, Text: text}
}

// NewMediaPart returns a Part containing media referenced by a URL or "data:"
// URI described by contentType. For raw binary bytes, prefer [NewMediaBytesPart].
func NewMediaPart(contentType, url string) *Part {
	return &Part{Kind: PartMedia, Media: &Media{ContentType: contentType, URL: url}}
}

// NewMediaBytesPart returns a Part containing inline raw media bytes described
// by contentType.
func NewMediaBytesPart(contentType string, data []byte) *Part {
	cp := make([]byte, len(data))
	copy(cp, data)
	return &Part{Kind: PartMedia, Media: &Media{ContentType: contentType, Data: cp}}
}

// NewDataPart returns a Part containing arbitrary structured data. The value is
// serialized to the part's `data` field as-is, so it may be a string, a map, a
// slice, nil (JSON null), or any other JSON-serializable value.
func NewDataPart(data any) *Part {
	return &Part{Kind: PartData, Data: data}
}

// NewToolRequestPart returns a Part containing a request from
// the model to the client to run a Tool.
// (Only genkit plugins should need to use this function.)
func NewToolRequestPart(r *ToolRequest) *Part {
	return &Part{Kind: PartToolRequest, ToolRequest: r}
}

// NewToolResponsePart returns a Part containing the results
// of applying a Tool that the model requested.
func NewToolResponsePart(r *ToolResponse) *Part {
	return &Part{Kind: PartToolResponse, ToolResponse: r}
}

// NewResponseForToolRequest returns a Part containing the results
// of executing the tool request part.
func NewResponseForToolRequest(p *Part, output any) *Part {
	if !p.IsToolRequest() {
		return nil
	}
	return &Part{Kind: PartToolResponse, ToolResponse: &ToolResponse{
		Name:   p.ToolRequest.Name,
		Ref:    p.ToolRequest.Ref,
		Output: output,
	}}
}

// NewCustomPart returns a Part containing custom plugin-specific data.
func NewCustomPart(customData map[string]any) *Part {
	return &Part{Kind: PartCustom, Custom: customData}
}

// NewReasoningPart returns a Part containing reasoning text and an optional
// opaque provider signature.
func NewReasoningPart(text, signature string) *Part {
	return &Part{
		Kind:      PartReasoning,
		Reasoning: text,
		Signature: signature,
	}
}

// NewResourcePart returns a Part containing a resource reference.
func NewResourcePart(uri string) *Part {
	return &Part{Kind: PartResource, Resource: &ResourcePart{URI: uri}}
}

// IsText reports whether the [Part] contains plain text.
func (p *Part) IsText() bool {
	return p != nil && p.Kind == PartText
}

// IsMedia reports whether the [Part] contains media content.
func (p *Part) IsMedia() bool {
	return p != nil && p.Kind == PartMedia
}

// IsData reports whether the [Part] contains structured data.
func (p *Part) IsData() bool {
	return p != nil && p.Kind == PartData
}

// DataString returns a data part's payload as a string: the string as-is if
// Data already holds one (e.g. a "data:" URI), otherwise its JSON encoding.
// Returns "" for a nil Part or nil Data.
func (p *Part) DataString() string {
	if p == nil || p.Data == nil {
		return ""
	}
	if s, ok := p.Data.(string); ok {
		return s
	}
	b, err := json.Marshal(p.Data)
	if err != nil {
		return ""
	}
	return string(b)
}

// IsToolRequest reports whether the [Part] contains a request to run a tool.
func (p *Part) IsToolRequest() bool {
	return p != nil && p.Kind == PartToolRequest
}

// IsToolResponse reports whether the [Part] contains the result of running a tool.
func (p *Part) IsToolResponse() bool {
	return p != nil && p.Kind == PartToolResponse
}

// IsProviderExecuted reports whether the [Part] is a tool request or response
// executed server-side by the model provider rather than locally by Genkit.
func (p *Part) IsProviderExecuted() bool {
	if p == nil {
		return false
	}
	if p.IsToolRequest() {
		return (p.ToolRequest != nil && p.ToolRequest.ProviderExecuted) ||
			(p.Metadata != nil && p.Metadata[metaProviderExecuted] == true)
	}
	if p.IsToolResponse() {
		return (p.ToolResponse != nil && p.ToolResponse.ProviderExecuted) ||
			(p.Metadata != nil && p.Metadata[metaProviderExecuted] == true)
	}
	return false
}

// isClientToolRequest reports whether p is a tool request that Genkit (or its
// caller) must execute, excluding server-side provider-executed tool calls.
func (p *Part) isClientToolRequest() bool {
	return p.IsToolRequest() && !p.IsProviderExecuted()
}

// IsInterrupt reports whether the [Part] contains a tool request whose
// interrupt is awaiting resolution. Resolved interrupts are kept on the part
// (see [ToolInterrupt.Resolved]) but no longer count.
func (p *Part) IsInterrupt() bool {
	it := p.interruptState()
	return it != nil && !it.Resolved
}

// IsRestart reports whether the [Part] contains a tool request that restarts an
// interrupted call.
func (p *Part) IsRestart() bool {
	return p.restartState() != nil
}

// IsPartial reports whether the [Part] contains a partial tool response
// streamed during tool execution (e.g., a progress update).
func (p *Part) IsPartial() bool {
	if p == nil || !p.IsToolResponse() {
		return false
	}
	return (p.ToolResponse != nil && p.ToolResponse.Partial) ||
		(p.Metadata != nil && p.Metadata[metaPartial] == true)
}

// IsToolError reports whether the [Part] is a tool response that answers the
// call with an error the model can act on, rather than a result. Its output
// is {"error": message} and [ToolResponse.IsError] is true (carried on the
// wire in metadata as {"isError": true}).
func (p *Part) IsToolError() bool {
	if p == nil || !p.IsToolResponse() {
		return false
	}
	return (p.ToolResponse != nil && p.ToolResponse.IsError) ||
		(p.Metadata != nil && p.Metadata[metaIsError] == true)
}

// NewPartialToolResponsePart returns a [Part] containing a partial tool response.
// Partial tool responses are streamed during tool execution for client-side
// display (e.g., progress indicators) and are not included in conversation history.
func NewPartialToolResponsePart(r *ToolResponse) *Part {
	if r == nil {
		r = &ToolResponse{Partial: true}
	} else {
		cp := *r
		cp.Partial = true
		r = &cp
	}
	return NewToolResponsePart(r)
}

// IsCustom reports whether the [Part] contains custom plugin-specific data.
func (p *Part) IsCustom() bool {
	return p != nil && p.Kind == PartCustom
}

// IsReasoning reports whether the [Part] contains reasoning text.
func (p *Part) IsReasoning() bool {
	return p != nil && p.Kind == PartReasoning
}

// IsOutputInstructions reports whether p holds the output-format
// instructions that the generate loop injects for a request with an output
// schema. Middleware that drops or summarizes messages must keep the message
// that holds this part, or the model loses the format directive.
func (p *Part) IsOutputInstructions() bool {
	return p != nil && p.Metadata[partPurposeKey] == partPurposeOutput
}

// IsImage reports whether the [Part] contains an image.
func (p *Part) IsImage() bool {
	if p == nil || !p.IsMedia() || p.Media == nil {
		return false
	}
	return IsImageContentType(p.Media.EffectiveContentType())
}

// IsVideo reports whether the [Part] contains a video.
func (p *Part) IsVideo() bool {
	if p == nil || !p.IsMedia() || p.Media == nil {
		return false
	}
	return IsVideoContentType(p.Media.EffectiveContentType())
}

// IsAudio reports whether the [Part] contains an audio file.
func (p *Part) IsAudio() bool {
	if p == nil || !p.IsMedia() || p.Media == nil {
		return false
	}
	return IsAudioContentType(p.Media.EffectiveContentType())
}

// IsResource reports whether the [Part] contains a resource reference.
func (p *Part) IsResource() bool {
	return p != nil && p.Kind == PartResource
}

// MarshalJSON is called by the JSON marshaler to write out a Part.
func (p *Part) MarshalJSON() ([]byte, error) {
	if p == nil {
		return nil, status.Errorf(ErrInvalidPart, "part is nil")
	}

	// This is not handled by the schema generator because
	// Part is defined in TypeScript as a union.
	meta := p.wireMetadata()
	switch p.Kind {
	case PartText:
		v := textPart{
			Text:     p.Text,
			Metadata: meta,
		}
		return json.Marshal(v)
	case PartMedia:
		var m *Media
		if p.Media != nil {
			m = &Media{
				ContentType: p.Media.ContentType,
				URL:         p.Media.DataURL(),
			}
		}
		v := mediaPart{
			Media:    m,
			Metadata: meta,
		}
		return json.Marshal(v)
	case PartData:
		v := dataPart{
			Data:     p.Data,
			Metadata: meta,
		}
		return json.Marshal(v)
	case PartToolRequest:
		v := toolRequestPart{
			ToolRequest: p.ToolRequest,
			Metadata:    meta,
		}
		return json.Marshal(v)
	case PartToolResponse:
		v := toolResponsePart{
			ToolResponse: p.ToolResponse,
			Metadata:     meta,
		}
		return json.Marshal(v)
	case PartResource:
		v := resourcePart{
			Resource: p.Resource,
			Metadata: meta,
		}
		return json.Marshal(v)
	case PartCustom:
		v := customPart{
			Custom:   p.Custom,
			Metadata: meta,
		}
		return json.Marshal(v)
	case PartReasoning:
		v := reasoningPart{
			Reasoning: p.Reasoning,
			Metadata:  meta,
		}
		return json.Marshal(v)
	default:
		return nil, status.Errorf(ErrInvalidPart, "invalid part kind %v", p.Kind)
	}
}

// Metadata keys of the wire contract, mirroring the JS runtime so that messages
// cross runtimes intact. In memory this state lives on typed fields on [Part],
// [ToolRequest], and [ToolResponse]; marshaling folds it into these keys and
// unmarshaling lifts it back out.
const (
	// metaSignature carries [Part.Signature] on the wire.
	metaSignature = "signature"
	// metaProviderExecuted marks a tool request or response executed server-side
	// by the model provider.
	metaProviderExecuted = "providerExecuted"
	// metaIsError marks a tool response that answers the call with a tool error.
	metaIsError = "isError"
	// metaPartial marks a streamed partial tool response.
	metaPartial = "partial"
	// metaInterrupt marks a tool request part as interrupted. Holds the
	// interrupt data object, or true for a bare interrupt.
	metaInterrupt = "interrupt"
	// metaResolvedInterrupt preserves the original interrupt data on a tool
	// request part once its interrupt has been resolved.
	metaResolvedInterrupt = "resolvedInterrupt"
	// metaResumed marks a tool request part as a restart of an interrupted
	// call. Holds the resume data object, or true for a bare restart. Also
	// used on tool message metadata to carry resume metadata.
	metaResumed = "resumed"
	// metaReplacedInput preserves the original input on a restart part when
	// the caller replaced it.
	metaReplacedInput = "replacedInput"
	// metaInterruptedBy names, on an interrupted tool request part, the
	// WrapTool hook that raised the interrupt (ToolInterrupt.RaisedBy);
	// absent when the tool itself did.
	metaInterruptedBy = "interruptedBy"
	// metaReleasedBy lists, on an interrupted tool request part, the WrapTool
	// hooks that let the call through before it interrupted
	// (ToolInterrupt.ReleasedBy).
	metaReleasedBy = "releasedBy"
	// metaInterruptResponse marks a caller-provided tool response part that
	// resolves an interrupt in place of re-executing the tool.
	metaInterruptResponse = "interruptResponse"
)

// wireMetadata returns the metadata map to serialize for the Part, folding
// typed Go-only fields into the wire keys. The Part's own Metadata map is
// never mutated.
func (p *Part) wireMetadata() map[string]any {
	tr := p.ToolRequest
	resp := p.ToolResponse
	hasReqState := tr != nil && (tr.Interrupt != nil || tr.Restart != nil || tr.ProviderExecuted)
	hasRespState := resp != nil && (resp.IsError || resp.Partial || resp.ProviderExecuted)
	if p.Signature == "" && !hasReqState && !hasRespState {
		return p.Metadata
	}
	m := maps.Clone(p.Metadata)
	if m == nil {
		m = make(map[string]any, 2)
	}
	if p.Signature != "" {
		m[metaSignature] = p.Signature
	}
	if tr != nil {
		if tr.ProviderExecuted {
			m[metaProviderExecuted] = true
		}
		if it := tr.Interrupt; it != nil {
			// The typed state is authoritative: a stale key of the other
			// resolution state, left by a part assembled with the keys and then
			// resolved on the field, would otherwise read back as the state.
			key, stale := metaInterrupt, metaResolvedInterrupt
			if it.Resolved {
				key, stale = stale, key
			}
			m[key] = orTrue(it.Data)
			delete(m, stale)
			if it.RaisedBy != "" {
				m[metaInterruptedBy] = it.RaisedBy
			} else {
				delete(m, metaInterruptedBy)
			}
			if len(it.ReleasedBy) > 0 {
				m[metaReleasedBy] = it.ReleasedBy
			} else {
				delete(m, metaReleasedBy)
			}
		}
		if rs := tr.Restart; rs != nil {
			m[metaResumed] = orTrue(rs.Resume)
			if rs.OriginalInput != nil {
				m[metaReplacedInput] = rs.OriginalInput
			} else {
				delete(m, metaReplacedInput)
			}
		}
	}
	if resp != nil {
		if resp.IsError {
			m[metaIsError] = true
		}
		if resp.Partial {
			m[metaPartial] = true
		}
		if resp.ProviderExecuted {
			m[metaProviderExecuted] = true
		}
	}
	return m
}

// orTrue encodes an optional payload for the wire: a nil payload, a nil map
// or pointer included, is carried as the JSON literal true (a "bare"
// interrupt or restart), matching the JS runtime, rather than as null, which
// reads back as no state.
func orTrue(v any) any {
	if base.IsNil(v) {
		return true
	}
	return v
}

// wirePayload decodes a wire marker written by orTrue, the way the JS runtime
// reads these keys, by truthiness: an absent key, null, false, "" and 0 mean
// no state, true means state with no payload, and any other value is the
// payload itself.
func wirePayload(v any) (payload any, set bool) {
	switch b := v.(type) {
	case nil:
		return nil, false
	case bool:
		return nil, b
	case string:
		return v, b != ""
	case json.Number:
		f, err := b.Float64()
		return v, err != nil || f != 0
	}
	switch rv := reflect.ValueOf(v); rv.Kind() {
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		return v, rv.Int() != 0
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr:
		return v, rv.Uint() != 0
	case reflect.Float32, reflect.Float64:
		return v, rv.Float() != 0
	}
	return v, true
}

// wireStrings reads a list of strings a wire key carries: a []string set in
// process or the []any a JSON decode yields. Entries that are not strings are
// dropped, and an empty or absent list is nil.
func wireStrings(v any) []string {
	switch l := v.(type) {
	case []string:
		if len(l) == 0 {
			return nil
		}
		return slices.Clone(l)
	case []any:
		var out []string
		for _, e := range l {
			if s, ok := e.(string); ok {
				out = append(out, s)
			}
		}
		return out
	}
	return nil
}

// interruptState returns the interrupt state of a tool request part: the
// typed field on [ToolRequest.Interrupt], or the state a part hand-assembled
// with the wire keys describes.
func (p *Part) interruptState() *ToolInterrupt {
	if !p.IsToolRequest() || p.ToolRequest == nil {
		return nil
	}
	if p.ToolRequest.Interrupt != nil {
		return p.ToolRequest.Interrupt
	}
	raisedBy, _ := p.Metadata[metaInterruptedBy].(string)
	releasedBy := wireStrings(p.Metadata[metaReleasedBy])
	if v, ok := wirePayload(p.Metadata[metaInterrupt]); ok {
		return &ToolInterrupt{Data: v, RaisedBy: raisedBy, ReleasedBy: releasedBy}
	}
	if v, ok := wirePayload(p.Metadata[metaResolvedInterrupt]); ok {
		return &ToolInterrupt{Data: v, Resolved: true, RaisedBy: raisedBy, ReleasedBy: releasedBy}
	}
	return nil
}

// restartState is [Part.interruptState] for the restart state.
func (p *Part) restartState() *ToolRestart {
	if !p.IsToolRequest() || p.ToolRequest == nil {
		return nil
	}
	if p.ToolRequest.Restart != nil {
		return p.ToolRequest.Restart
	}
	resume, resumed := wirePayload(p.Metadata[metaResumed])
	if !resumed {
		return nil
	}
	return &ToolRestart{Resume: resume, OriginalInput: p.Metadata[metaReplacedInput]}
}

// liftWireMetadata moves wire-contract keys carried in Metadata onto the typed
// fields of p, leaving Metadata for user and plugin metadata. Typed state
// already present is kept.
func (p *Part) liftWireMetadata() {
	if p == nil || p.Metadata == nil {
		return
	}
	if p.Signature == "" {
		switch sig := p.Metadata[metaSignature].(type) {
		case string:
			p.Signature = sig
		case []byte:
			if len(sig) > 0 {
				p.Signature = base64.StdEncoding.EncodeToString(sig)
			}
		}
	}
	delete(p.Metadata, metaSignature)

	if p.IsToolRequest() && p.ToolRequest != nil {
		p.ToolRequest.Interrupt = p.interruptState()
		p.ToolRequest.Restart = p.restartState()
		if !p.ToolRequest.ProviderExecuted && p.Metadata[metaProviderExecuted] == true {
			p.ToolRequest.ProviderExecuted = true
		}
		p.Metadata = stripWireKeys(p.Metadata)
		return
	}
	if p.IsToolResponse() && p.ToolResponse != nil {
		if !p.ToolResponse.IsError && p.Metadata[metaIsError] == true {
			p.ToolResponse.IsError = true
		}
		if !p.ToolResponse.Partial && p.Metadata[metaPartial] == true {
			p.ToolResponse.Partial = true
		}
		if !p.ToolResponse.ProviderExecuted && p.Metadata[metaProviderExecuted] == true {
			p.ToolResponse.ProviderExecuted = true
		}
		delete(p.Metadata, metaIsError)
		delete(p.Metadata, metaPartial)
		delete(p.Metadata, metaProviderExecuted)
	}
	if len(p.Metadata) == 0 {
		p.Metadata = nil
	}
}

// stripWireKeys deletes the tool-request wire keys from m in place and returns
// m, or nil when nothing is left.
func stripWireKeys(m map[string]any) map[string]any {
	for _, key := range [...]string{
		metaInterrupt, metaResolvedInterrupt, metaInterruptedBy,
		metaReleasedBy, metaResumed, metaReplacedInput, metaProviderExecuted,
	} {
		delete(m, key)
	}
	if len(m) == 0 {
		return nil
	}
	return m
}

// typedClone returns a copy of p with its wire-key state lifted onto the typed
// fields, for the loop to mark interrupted or resolved without mutating the
// caller's part.
func (p *Part) typedClone() *Part {
	cp := p.Clone()
	cp.liftWireMetadata()
	return cp
}

// Validate checks that the Part's fields are consistent with its Kind: that the
// kind's own payload field is set and that no field belonging to another kind
// is set. It reports the first inconsistency found.
func (p *Part) Validate() error {
	if p == nil {
		return status.Errorf(ErrInvalidPart, "part is nil")
	}
	if _, ok := partKindNames[p.Kind]; !ok {
		return status.Errorf(ErrInvalidPart, "invalid part kind %d", int8(p.Kind))
	}
	fields := []struct {
		name    string
		set     bool
		validOn bool
	}{
		{"Text", p.Text != "", p.Kind == PartText},
		{"Media", p.Media != nil, p.Kind == PartMedia},
		{"Data", p.Data != nil, p.Kind == PartData},
		{"Reasoning", p.Reasoning != "", p.Kind == PartReasoning},
		{"Signature", p.Signature != "", p.Kind == PartReasoning || p.Kind == PartToolRequest || p.Kind == PartText || p.Kind == PartToolResponse},
		{"ToolRequest", p.ToolRequest != nil, p.Kind == PartToolRequest},
		{"ToolResponse", p.ToolResponse != nil, p.Kind == PartToolResponse},
		{"Resource", p.Resource != nil, p.Kind == PartResource},
		{"Custom", p.Custom != nil, p.Kind == PartCustom},
	}
	for _, f := range fields {
		if f.set && !f.validOn {
			return status.Errorf(ErrInvalidPart, "field %s is not valid on a %s part", f.name, p.Kind)
		}
	}
	required := map[PartKind]struct {
		name string
		set  bool
	}{
		PartMedia:        {"Media", p.Media != nil},
		PartToolRequest:  {"ToolRequest", p.ToolRequest != nil},
		PartToolResponse: {"ToolResponse", p.ToolResponse != nil},
		PartResource:     {"Resource", p.Resource != nil},
		PartCustom:       {"Custom", p.Custom != nil},
	}
	if r, ok := required[p.Kind]; ok && !r.set {
		return status.Errorf(ErrInvalidPart, "field %s is required on a %s part", r.name, p.Kind)
	}
	if p.Kind == PartMedia && p.Media.URL != "" && p.Media.Data != nil {
		return status.Errorf(ErrInvalidPart, "Media.URL and Media.Data cannot both be set")
	}
	return nil
}

type partSchema struct {
	Text         string         `json:"text,omitempty" yaml:"text,omitempty"`
	Media        *Media         `json:"media,omitempty" yaml:"media,omitempty"`
	Data         any            `json:"data,omitempty" yaml:"data,omitempty"`
	ToolRequest  *ToolRequest   `json:"toolRequest,omitempty" yaml:"toolRequest,omitempty"`
	ToolResponse *ToolResponse  `json:"toolResponse,omitempty" yaml:"toolResponse,omitempty"`
	Resource     *ResourcePart  `json:"resource,omitempty" yaml:"resource,omitempty"`
	Custom       map[string]any `json:"custom,omitempty" yaml:"custom,omitempty"`
	Metadata     map[string]any `json:"metadata,omitempty" yaml:"metadata,omitempty"`
	// Reasoning is a pointer so that a reasoning part with empty text stays a
	// reasoning part: what marks the kind is the key being present, not the
	// text being non-empty.
	Reasoning *string `json:"reasoning,omitempty" yaml:"reasoning,omitempty"`
}

// unmarshalPartFromSchema updates Part p based on the schema s. nullData
// reports that s holds a null data payload that marks a data part.
func (p *Part) unmarshalPartFromSchema(s partSchema, nullData bool) {
	*p = Part{}
	switch {
	case s.Media != nil:
		p.Kind = PartMedia
		m := &Media{ContentType: s.Media.ContentType, URL: s.Media.URL}
		if strings.HasPrefix(s.Media.URL, "data:") {
			if ct, data, err := ParseDataURL(s.Media.URL); err == nil {
				if data == nil {
					data = []byte{}
				}
				m = &Media{ContentType: cmp.Or(s.Media.ContentType, ct), Data: data}
			}
		}
		p.Media = m
	case s.ToolRequest != nil:
		p.Kind = PartToolRequest
		p.ToolRequest = s.ToolRequest
	case s.ToolResponse != nil:
		p.Kind = PartToolResponse
		p.ToolResponse = s.ToolResponse
	case s.Resource != nil:
		p.Kind = PartResource
		p.Resource = s.Resource
	case s.Custom != nil:
		p.Kind = PartCustom
		p.Custom = s.Custom
	case s.Reasoning != nil:
		p.Kind = PartReasoning
		p.Reasoning = *s.Reasoning
	case s.Data != nil || nullData:
		p.Kind = PartData
		p.Data = s.Data
	default:
		// Note: if part is completely empty, we use text by default.
		p.Kind = PartText
		p.Text = s.Text
	}
	p.Metadata = s.Metadata
	p.liftWireMetadata()
}

// partJSON decodes a part in one pass. Its fields shadow those of partSchema
// to also record which keys decide the kind of a part with a null data
// payload: Text is nil for a missing or null text, and Data records whether
// the data key is present at all.
type partJSON struct {
	partSchema
	Text *string      `json:"text"`
	Data jsonPresence `json:"data"`
}

// jsonPresence decodes any JSON value and records that its key is present.
type jsonPresence struct {
	value   any
	present bool
}

// UnmarshalJSON is called for every value of the key, including null.
func (v *jsonPresence) UnmarshalJSON(b []byte) error {
	v.present = true
	return json.Unmarshal(b, &v.value)
}

// UnmarshalJSON is called by the JSON unmarshaler to read a Part.
func (p *Part) UnmarshalJSON(b []byte) error {
	var d partJSON
	if err := json.Unmarshal(b, &d); err != nil {
		return err
	}
	s := d.partSchema
	if d.Text != nil {
		s.Text = *d.Text
	}
	s.Data = d.Data.value
	// A null data payload marks a data part only when there is no text,
	// since many encoders write every unset field of a part as null.
	nullData := d.Data.present && d.Text == nil
	p.unmarshalPartFromSchema(s, nullData)
	return nil
}

// yamlNonNull records that a YAML mapping value is not null, without decoding
// it. The decoder does not call UnmarshalYAML for a null value.
type yamlNonNull bool

func (v *yamlNonNull) UnmarshalYAML(func(any) error) error {
	*v = true
	return nil
}

// UnmarshalYAML implements goccy/go-yaml library's InterfaceUnmarshaler interface.
func (p *Part) UnmarshalYAML(unmarshal func(any) error) error {
	var s partSchema
	if err := unmarshal(&s); err != nil {
		return err
	}
	// go-yaml skips the unmarshaler of a struct field whose value is null, so
	// key presence comes from a mapping that does not decode the values.
	var keys map[string]yamlNonNull
	if err := unmarshal(&keys); err != nil {
		return err
	}
	_, hasData := keys["data"]
	nullData := hasData && !bool(keys["text"])
	p.unmarshalPartFromSchema(s, nullData)
	return nil
}

// JSONSchemaAlias tells the JSON schema reflection code to use a different
// type for the schema for this type. This is needed because the JSON
// marshaling of Part uses a schema that matches the TypeScript code,
// rather than the natural JSON marshaling.
func (Part) JSONSchemaAlias() any {
	return partSchema{}
}

// DocumentFromText returns a [Document] containing a single plain text part.
// This takes ownership of the metadata map.
func DocumentFromText(text string, metadata map[string]any) *Document {
	return &Document{
		Content: []*Part{
			{
				Kind: PartText,
				Text: text,
			},
		},
		Metadata: metadata,
	}
}

// IsImageContentType checks if the content type represents an image.
func IsImageContentType(contentType string) bool {
	return strings.HasPrefix(contentType, "image/") || strings.HasPrefix(contentType, "data:image/")
}

// IsVideoContentType checks if the content type represents a video.
func IsVideoContentType(contentType string) bool {
	return strings.HasPrefix(contentType, "video/") || strings.HasPrefix(contentType, "data:video/")
}

// IsAudioContentType checks if the content type represents an audio file.
func IsAudioContentType(contentType string) bool {
	return strings.HasPrefix(contentType, "audio/") || strings.HasPrefix(contentType, "data:audio/")
}

// ParseDataURL decodes a "data:" URL (RFC 2397). It returns the URL's media
// type, with any parameters (as in "text/plain;charset=utf-8"), and the decoded
// bytes. The media type is empty when the URL names none. A URL of another
// scheme, such as http or gs, is an error.
func ParseDataURL(url string) (contentType string, data []byte, err error) {
	rest, ok := strings.CutPrefix(url, "data:")
	if !ok {
		return "", nil, errors.New("not a data URL")
	}
	meta, payload, ok := strings.Cut(rest, ",")
	if !ok {
		return "", nil, errors.New("malformed data URL: no comma")
	}
	if mediaType, isBase64 := strings.CutSuffix(meta, ";base64"); isBase64 {
		data, err := base64.StdEncoding.DecodeString(payload)
		if err != nil {
			return "", nil, fmt.Errorf("malformed data URL: %w", err)
		}
		return mediaType, data, nil
	}
	text, err := neturl.PathUnescape(payload)
	if err != nil {
		return "", nil, fmt.Errorf("malformed data URL: %w", err)
	}
	return meta, []byte(text), nil
}

// InlineData returns the content type and bytes of a media part whose content
// is inline (in [Media.Data] or as a "data:" [Media.URL]), or of a legacy data
// part carrying a "data:" URL string. A remote URL such as http or gs is an
// error.
func (p *Part) InlineData() (contentType string, data []byte, err error) {
	switch {
	case p.IsMedia():
		return p.Media.Bytes()
	case p.IsData():
		return ParseDataURL(p.DataString())
	default:
		return "", nil, errors.New("not a media or data part")
	}
}

// MergeAdjacentText merges each run of adjacent text parts, and each run of
// adjacent reasoning parts, into one part. Plugins call it when they fold a
// stream back into the final message.
//
// Only bare parts merge. A part that carries a signature, metadata, or custom
// data is a boundary and stays as it is, so a per-part provider payload never
// joins or moves to another part.
func MergeAdjacentText(parts []*Part) []*Part {
	out := make([]*Part, 0, len(parts))
	var b strings.Builder
	for i := 0; i < len(parts); {
		p := parts[i]
		j := i + 1
		if mergeable(p) {
			for j < len(parts) && mergeable(parts[j]) && parts[j].Kind == p.Kind {
				j++
			}
		}
		if j == i+1 {
			out = append(out, p)
			i = j
			continue
		}
		b.Reset()
		if p.IsText() {
			for _, q := range parts[i:j] {
				b.WriteString(q.Text)
			}
			out = append(out, &Part{Kind: PartText, Text: b.String()})
		} else {
			for _, q := range parts[i:j] {
				b.WriteString(q.Reasoning)
			}
			out = append(out, &Part{Kind: PartReasoning, Reasoning: b.String()})
		}
		i = j
	}
	return out
}

// mergeable reports whether p is a text or reasoning part with nothing on it
// but its text.
func mergeable(p *Part) bool {
	return (p.IsText() || p.IsReasoning()) && p.Signature == "" && len(p.Metadata) == 0 && p.Custom == nil
}

// NewModelRequest creates a new ModelRequest with provided config and
// messages.
func NewModelRequest(config any, messages ...*Message) *ModelRequest {
	return &ModelRequest{
		Config:   config,
		Messages: messages,
	}
}

// NewUserMessageWithMetadata creates a new Message with role "user" with provided metadata and parts.
// Use NewUserTextMessage if you have a text-only message.
func NewUserMessageWithMetadata(metadata map[string]any, parts ...*Part) *Message {
	return NewMessage(RoleUser, metadata, parts...)
}

// NewUserMessage creates a new Message with role "user" and provided parts.
// Use NewUserTextMessage if you have a text-only message.
func NewUserMessage(parts ...*Part) *Message {
	return NewMessage(RoleUser, nil, parts...)
}

// NewUserTextMessage creates a new Message with role "user" and content with
// a single text part with the content of provided text.
func NewUserTextMessage(text string) *Message {
	return NewTextMessage(RoleUser, text)
}

// NewModelMessage creates a new Message with role "model" and provided parts.
// Use NewModelTextMessage if you have a text-only message.
func NewModelMessage(parts ...*Part) *Message {
	return NewMessage(RoleModel, nil, parts...)
}

// NewModelTextMessage creates a new Message with role "model" and content with
// a single text part with the content of provided text.
func NewModelTextMessage(text string) *Message {
	return NewTextMessage(RoleModel, text)
}

// NewSystemMessage creates a new Message with role "system" and provided parts.
// Use NewSystemTextMessage if you have a text-only message.
func NewSystemMessage(parts ...*Part) *Message {
	return NewMessage(RoleSystem, nil, parts...)
}

// NewSystemTextMessage creates a new Message with role "system" and content with
// a single text part with the content of provided text.
func NewSystemTextMessage(text string) *Message {
	return NewTextMessage(RoleSystem, text)
}

// NewMessage creates a new Message with the provided role, metadata and parts.
// Use NewTextMessage if you have a text-only message.
func NewMessage(role Role, metadata map[string]any, parts ...*Part) *Message {
	return &Message{
		Role:     role,
		Content:  parts,
		Metadata: metadata,
	}
}

// NewTextMessage creates a new Message with the provided role and content with
// a single part containing provided text.
func NewTextMessage(role Role, text string) *Message {
	return &Message{
		Role:    role,
		Content: []*Part{NewTextPart(text)},
	}
}
