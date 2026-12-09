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

package mcp

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"

	genkit "github.com/genkit-ai/genkit-go/v2"
	sdk "github.com/modelcontextprotocol/go-sdk/mcp"
)

// metadataKey is the key under which MCP details are kept in the metadata of
// Genkit parts, tool responses, and action descriptors.
const metadataKey = "mcp"

// mediaPart returns a media part with data inlined as a data: URI. A missing
// MIME type is sniffed from the data, since models reject media without one.
func mediaPart(mimeType string, data []byte) *genkit.Part {
	if mimeType == "" {
		mimeType = http.DetectContentType(data)
	}
	return genkit.NewMediaPart(mimeType, "data:"+mimeType+";base64,"+base64.StdEncoding.EncodeToString(data))
}

// withMCPMetadata sets the MCP details of p, if there are any, and returns p.
func withMCPMetadata(p *genkit.Part, details map[string]any) *genkit.Part {
	for k, v := range details {
		if isEmpty(v) {
			delete(details, k)
		}
	}
	if len(details) == 0 {
		return p
	}
	if p.Metadata == nil {
		p.Metadata = map[string]any{}
	}
	p.Metadata[metadataKey] = details
	return p
}

func isEmpty(v any) bool {
	switch v := v.(type) {
	case nil:
		return true
	case string:
		return v == ""
	case sdk.Meta:
		return len(v) == 0
	case *sdk.Annotations:
		return v == nil
	case *int64:
		return v == nil
	}
	return false
}

// partFromContent converts a block of MCP content to a Genkit part.
func partFromContent(c sdk.Content) (*genkit.Part, error) {
	switch c := c.(type) {
	case *sdk.TextContent:
		return withMCPMetadata(genkit.NewTextPart(c.Text), map[string]any{"_meta": c.Meta, "annotations": c.Annotations}), nil
	case *sdk.ImageContent:
		return withMCPMetadata(mediaPart(c.MIMEType, c.Data), map[string]any{"_meta": c.Meta, "annotations": c.Annotations}), nil
	case *sdk.AudioContent:
		return withMCPMetadata(mediaPart(c.MIMEType, c.Data), map[string]any{"_meta": c.Meta, "annotations": c.Annotations}), nil
	case *sdk.EmbeddedResource:
		if c.Resource == nil {
			return nil, fmt.Errorf("embedded resource has no contents")
		}
		p := partFromResourceContents(c.Resource)
		if md, ok := p.Metadata[metadataKey].(map[string]any); ok {
			md["annotations"] = c.Annotations
			withMCPMetadata(p, md)
		}
		return p, nil
	case *sdk.ResourceLink:
		return withMCPMetadata(genkit.NewTextPart(resourceLinkText(c)), map[string]any{
			"resourceLink": map[string]any{"uri": c.URI, "name": c.Name, "title": c.Title, "mimeType": c.MIMEType, "size": c.Size},
			"annotations":  c.Annotations,
			"_meta":        c.Meta,
		}), nil
	case nil:
		return nil, fmt.Errorf("missing content")
	}
	return nil, fmt.Errorf("unsupported content type %T", c)
}

// toolPartFromContent converts a block of an MCP tool result to a content
// part of a Genkit tool response. A resource link, and an embedded resource
// with neither text nor a blob, become a resource part, which each model
// plugin delivers in its own way; other blocks convert as in
// [partFromContent].
func toolPartFromContent(c sdk.Content) (*genkit.Part, error) {
	switch c := c.(type) {
	case *sdk.ResourceLink:
		return withMCPMetadata(genkit.NewResourcePart(c.URI), map[string]any{
			"name": c.Name, "title": c.Title, "description": c.Description, "mimeType": c.MIMEType, "size": c.Size,
			"annotations": c.Annotations, "_meta": c.Meta,
		}), nil
	case *sdk.EmbeddedResource:
		if rc := c.Resource; rc != nil && rc.Blob == nil && rc.Text == "" {
			return withMCPMetadata(genkit.NewResourcePart(rc.URI), map[string]any{
				"mimeType": rc.MIMEType, "annotations": c.Annotations, "_meta": rc.Meta,
			}), nil
		}
	}
	return partFromContent(c)
}

// resourceLinkText describes a resource link for a model, which cannot follow
// it itself.
func resourceLinkText(l *sdk.ResourceLink) string {
	var b strings.Builder
	b.WriteString("Resource: ")
	if l.Title != "" {
		b.WriteString(l.Title)
	} else {
		b.WriteString(l.Name)
	}
	fmt.Fprintf(&b, " <%s>", l.URI)
	if l.MIMEType != "" {
		fmt.Fprintf(&b, " (%s)", l.MIMEType)
	}
	if l.Description != "" {
		b.WriteString("\n")
		b.WriteString(l.Description)
	}
	return b.String()
}

// partFromResourceContents converts the contents of a resource to a Genkit
// part: text as text, and a blob as media.
func partFromResourceContents(rc *sdk.ResourceContents) *genkit.Part {
	details := map[string]any{"uri": rc.URI, "mimeType": rc.MIMEType, "_meta": rc.Meta}
	if rc.Blob != nil {
		return withMCPMetadata(mediaPart(rc.MIMEType, rc.Blob), details)
	}
	return withMCPMetadata(genkit.NewTextPart(rc.Text), details)
}

// contentFromPart converts a Genkit part to a block of MCP content. Text and
// data become text; inline media becomes image or audio content, or an
// embedded resource for other media types; media given by URL and resource
// parts become resource links. uri names the resource that embeds inline
// media that is neither an image nor audio.
func contentFromPart(p *genkit.Part, uri string) (sdk.Content, error) {
	switch {
	case p.IsText(), p.IsReasoning():
		return &sdk.TextContent{Text: p.Text}, nil
	case p.IsData():
		b, err := json.Marshal(p.Data)
		if err != nil {
			return nil, err
		}
		return &sdk.TextContent{Text: string(b)}, nil
	case p.IsMedia():
		if !strings.HasPrefix(p.Text, "data:") {
			return &sdk.ResourceLink{URI: p.Text, Name: p.Text, MIMEType: p.ContentType}, nil
		}
		mimeType, data, err := p.InlineData()
		if err != nil {
			return nil, err
		}
		switch {
		case strings.HasPrefix(mimeType, "image/"):
			return &sdk.ImageContent{MIMEType: mimeType, Data: data}, nil
		case strings.HasPrefix(mimeType, "audio/"):
			return &sdk.AudioContent{MIMEType: mimeType, Data: data}, nil
		}
		return &sdk.EmbeddedResource{Resource: &sdk.ResourceContents{URI: uri, MIMEType: mimeType, Blob: data}}, nil
	case p.IsResource():
		return &sdk.ResourceLink{URI: p.Resource.URI, Name: p.Resource.URI}, nil
	}
	return nil, fmt.Errorf("MCP has no content for a %s part", partKindName(p))
}

// partKindName names the kind of p for errors.
func partKindName(p *genkit.Part) string {
	switch {
	case p.IsToolRequest():
		return "tool request"
	case p.IsToolResponse():
		return "tool response"
	case p.IsCustom():
		return "custom"
	}
	return fmt.Sprintf("kind %d", p.Kind)
}
