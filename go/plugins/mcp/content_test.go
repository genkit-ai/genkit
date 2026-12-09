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
	"testing"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/google/go-cmp/cmp"
	sdk "github.com/modelcontextprotocol/go-sdk/mcp"
)

func TestPartFromContent(t *testing.T) {
	tests := []struct {
		name        string
		in          sdk.Content
		wantKind    genkit.PartKind
		wantType    string
		wantText    string
		wantMCPKeys []string
	}{
		{name: "text", in: &sdk.TextContent{Text: "hi"}, wantKind: genkit.PartText, wantType: "plain/text", wantText: "hi"},
		{name: "image sniffed", in: &sdk.ImageContent{Data: pngBytes}, wantKind: genkit.PartMedia, wantType: "image/png"},
		{name: "audio", in: &sdk.AudioContent{Data: []byte("RIFF"), MIMEType: "audio/wav"}, wantKind: genkit.PartMedia, wantType: "audio/wav"},
		{
			name:     "embedded text",
			in:       &sdk.EmbeddedResource{Resource: &sdk.ResourceContents{URI: "file:///a.txt", MIMEType: "text/plain", Text: "body"}},
			wantKind: genkit.PartText, wantType: "plain/text", wantText: "body", wantMCPKeys: []string{"mimeType", "uri"},
		},
		{
			name:     "embedded blob",
			in:       &sdk.EmbeddedResource{Resource: &sdk.ResourceContents{URI: "file:///a.pdf", MIMEType: "application/pdf", Blob: []byte("%PDF")}},
			wantKind: genkit.PartMedia, wantType: "application/pdf", wantMCPKeys: []string{"mimeType", "uri"},
		},
		{
			name:     "resource link",
			in:       &sdk.ResourceLink{URI: "file:///b.md", Name: "b.md", Description: "Notes."},
			wantKind: genkit.PartText, wantType: "plain/text", wantText: "Resource: b.md <file:///b.md>\nNotes.", wantMCPKeys: []string{"resourceLink"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			p, err := partFromContent(tc.in)
			if err != nil {
				t.Fatal(err)
			}
			if p.Kind != tc.wantKind || p.ContentType != tc.wantType {
				t.Errorf("part kind %v type %q, want %v %q", p.Kind, p.ContentType, tc.wantKind, tc.wantType)
			}
			if tc.wantText != "" && p.Text != tc.wantText {
				t.Errorf("part text %q, want %q", p.Text, tc.wantText)
			}
			md, _ := p.Metadata[metadataKey].(map[string]any)
			var keys []string
			for _, k := range []string{"mimeType", "resourceLink", "uri"} {
				if _, ok := md[k]; ok {
					keys = append(keys, k)
				}
			}
			if diff := cmp.Diff(tc.wantMCPKeys, keys); diff != "" {
				t.Errorf("MCP metadata keys (-want +got):\n%s", diff)
			}
		})
	}
	if _, err := partFromContent(nil); err == nil {
		t.Error("partFromContent(nil) succeeded")
	}
}

func TestContentFromPart(t *testing.T) {
	tests := []struct {
		name string
		in   *genkit.Part
		want sdk.Content
	}{
		{"text", genkit.NewTextPart("hi"), &sdk.TextContent{Text: "hi"}},
		{"data", genkit.NewDataPart(map[string]any{"a": 1}), &sdk.TextContent{Text: `{"a":1}`}},
		{"image", genkit.NewMediaPart("image/png", "data:image/png;base64,iVBORw0KGgo="), &sdk.ImageContent{MIMEType: "image/png", Data: []byte("\x89PNG\r\n\x1a\n")}},
		{"audio", genkit.NewMediaPart("audio/mpeg", "data:audio/mpeg;base64,SUQz"), &sdk.AudioContent{MIMEType: "audio/mpeg", Data: []byte("ID3")}},
		{"other media", genkit.NewMediaPart("application/pdf", "data:application/pdf;base64,JVBERg=="), &sdk.EmbeddedResource{Resource: &sdk.ResourceContents{URI: "genkit://x", MIMEType: "application/pdf", Blob: []byte("%PDF")}}},
		{"media URL", genkit.NewMediaPart("image/jpeg", "https://example.com/a.jpg"), &sdk.ResourceLink{URI: "https://example.com/a.jpg", Name: "https://example.com/a.jpg", MIMEType: "image/jpeg"}},
		{"resource", genkit.NewResourcePart("docs://a"), &sdk.ResourceLink{URI: "docs://a", Name: "docs://a"}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := contentFromPart(tc.in, "genkit://x")
			if err != nil {
				t.Fatal(err)
			}
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("content (-want +got):\n%s", diff)
			}
		})
	}
	if _, err := contentFromPart(genkit.NewToolRequestPart(&genkit.ToolRequest{Name: "x"}), ""); err == nil {
		t.Error("contentFromPart of a tool request succeeded")
	}
}
