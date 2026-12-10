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

package systemone

import (
	"reflect"
	"strings"
	"testing"

	"github.com/genkit-ai/genkit-go/plugins/internal/plugintest"

	genkit "github.com/genkit-ai/genkit-go/v2"
)

func TestStateJSONKeepsNumbersVerbatim(t *testing.T) {
	// The JSON goes out as written, so an ID past a float64's integer range
	// is not rounded.
	wire, _, err := BuildState(&genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserTextMessage(`{"id": 9007199254740993}`)}}, true, Reads{})
	if err != nil {
		t.Fatal(err)
	}
	if got := plugintest.JSONString(wire); got != `{"id":9007199254740993}` {
		t.Errorf("state on the wire = %s, want the number unchanged", got)
	}
}

func TestMedia(t *testing.T) {
	const png = "data:image/png;base64,iVBORw0KGgo="
	const wav, mp4 = "data:audio/wav;base64,UklGRg==", "data:video/mp4;base64,AAAAIGZ0eXA="
	req := &genkit.ModelRequest{
		Messages: []*genkit.Message{
			genkit.NewUserMessage(genkit.NewTextPart("Is this the product?"), genkit.NewMediaPart("image/png", png), genkit.NewMediaPart("audio/wav", wav)),
			genkit.NewModelMessage(genkit.NewTextPart("Which one?")),
			genkit.NewUserMessage(genkit.NewMediaPart("", "data:image/jpeg;base64,/9j/4AAQ"), genkit.NewMediaPart("video/mp4", mp4)),
		},
		Docs: []*genkit.Document{
			{Content: []*genkit.Part{genkit.NewMediaPart("image/webp", "data:image/webp;base64,UklGRg==")}},
			genkit.DocumentFromText("The catalog photo.", nil),
		},
	}
	state, media, err := BuildState(req, false, Reads{Images: true, Audio: true, Video: true})
	if err != nil {
		t.Fatal(err)
	}
	// On the native wire, each kind keeps its order, messages first, and
	// leaves the state.
	body := (&Request{Media: media}).Body("m")
	for field, want := range map[string][]string{
		"images": {png, "data:image/jpeg;base64,/9j/4AAQ", "data:image/webp;base64,UklGRg=="},
		"audio":  {wav},
		"videos": {mp4},
	} {
		if !reflect.DeepEqual(body[field], want) {
			t.Errorf("%s = %v, want %v", field, body[field], want)
		}
	}
	// The media keeps the order across kinds, for a wire of typed blocks.
	wantParts := Media{
		{Kind: MediaImage, ContentType: "image/png", Data: "iVBORw0KGgo="},
		{Kind: MediaAudio, ContentType: "audio/wav", Data: "UklGRg=="},
		{Kind: MediaImage, ContentType: "image/jpeg", Data: "/9j/4AAQ"},
		{Kind: MediaVideo, ContentType: "video/mp4", Data: "AAAAIGZ0eXA="},
		{Kind: MediaImage, ContentType: "image/webp", Data: "UklGRg=="},
	}
	if !reflect.DeepEqual(media, wantParts) {
		t.Errorf("media = %+v, want %+v", media, wantParts)
	}
	wantState := map[string]any{
		"messages": []map[string]any{
			{"role": "user", "content": "Is this the product?"},
			{"role": "model", "content": "Which one?"},
			{"role": "user", "content": ""},
		},
		"context": []any{"The catalog photo."},
	}
	if !reflect.DeepEqual(state, wantState) {
		t.Errorf("state = %s, want %s", plugintest.JSONString(state), plugintest.JSONString(wantState))
	}

	// An image alone is a request with an empty state.
	state, media, err = BuildState(&genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserMessage(genkit.NewMediaPart("image/png", png))}}, false, Reads{Images: true})
	if err != nil || state != "" || len(nativeImages(media)) != 1 {
		t.Errorf("image alone: state = %q, images = %v, err = %v", state, nativeImages(media), err)
	}

	// A data URL that is not base64 is encoded; the part's type names it.
	_, media, err = BuildState(&genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserMessage(genkit.NewMediaPart("image/svg+xml", "data:,<svg/>"))}}, false, Reads{Images: true})
	if err != nil || len(nativeImages(media)) != 1 || nativeImages(media)[0] != "data:image/svg+xml;base64,PHN2Zy8+" {
		t.Errorf("plain data URL: images = %v, err = %v", nativeImages(media), err)
	}

	// A payload that is not base64 is percent-decoded first.
	_, media, err = BuildState(&genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserMessage(genkit.NewMediaPart("", "data:image/png,%89PNG%0D%0A%1A%0A"))}}, false, Reads{Images: true})
	if err != nil || len(nativeImages(media)) != 1 || nativeImages(media)[0] != png {
		t.Errorf("percent-encoded data URL: images = %v, err = %v", nativeImages(media), err)
	}

	// A message of images alone is still a turn, so another message is
	// not sent as the state with its role lost.
	state, _, err = BuildState(&genkit.ModelRequest{Messages: []*genkit.Message{
		genkit.NewUserMessage(genkit.NewMediaPart("image/png", png)),
		genkit.NewModelTextMessage("Looks like water damage."),
	}}, false, Reads{Images: true})
	if want := []map[string]any{{"role": "user", "content": ""}, {"role": "model", "content": "Looks like water damage."}}; err != nil || !reflect.DeepEqual(state, want) {
		t.Errorf("image-only turn: state = %s, err = %v, want %s", plugintest.JSONString(state), err, plugintest.JSONString(want))
	}

	// The base64 token is read without regard to case, and the payload
	// goes out as it is.
	_, media, err = BuildState(&genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserMessage(genkit.NewMediaPart("image/png", "data:image/png;BASE64,iVBORw0KGgo="))}}, false, Reads{Images: true})
	if err != nil || len(nativeImages(media)) != 1 || nativeImages(media)[0] != png {
		t.Errorf("upper-case base64 token: images = %v, err = %v", nativeImages(media), err)
	}

	// The scheme and the media type are read without regard to case.
	_, media, err = BuildState(&genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserMessage(genkit.NewMediaPart("", "DATA:Image/PNG;base64,iVBORw0KGgo="))}}, false, Reads{Images: true})
	if err != nil || len(nativeImages(media)) != 1 || nativeImages(media)[0] != png {
		t.Errorf("upper-case data URL: images = %v, err = %v", nativeImages(media), err)
	}
}

func TestNoStateRefused(t *testing.T) {
	// Documents are context for a state, not the state itself.
	_, _, err := BuildState(&genkit.ModelRequest{
		Messages: []*genkit.Message{genkit.NewSystemTextMessage("Judge the ticket.")},
		Docs:     []*genkit.Document{genkit.DocumentFromText("The catalog photo.", nil)},
	}, false, Reads{Images: true})
	if err == nil || !strings.Contains(err.Error(), "no state") {
		t.Errorf("error = %v, want a request without messages refused", err)
	}
}

func TestDocumentsAndURLs(t *testing.T) {
	// A model that reads documents and URLs takes a PDF and a fetched
	// image as parts, and neither as a native field.
	req := &genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserMessage(
		genkit.NewTextPart("The contract and the signature."),
		genkit.NewMediaPart("application/pdf", "data:application/pdf;base64,JVBERi0="),
		genkit.NewMediaPart("Image/PNG", "https://example.com/sig.png"),
	)}}
	_, media, err := BuildState(req, false, Reads{Images: true, Documents: true, URLs: true})
	if err != nil {
		t.Fatal(err)
	}
	want := Media{
		{Kind: MediaDocument, ContentType: "application/pdf", Data: "JVBERi0="},
		{Kind: MediaImage, ContentType: "image/png", URI: "https://example.com/sig.png"},
	}
	if !reflect.DeepEqual(media, want) || len(nativeImages(media)) != 0 {
		t.Errorf("media = %+v, want parts %+v and no native images", media, want)
	}
}

func TestMediaRefused(t *testing.T) {
	images := Reads{Images: true}
	for _, tt := range []struct {
		name  string
		part  *genkit.Part
		reads Reads
		want  string
	}{
		{"text-only model", genkit.NewMediaPart("image/png", "data:image/png;base64,iVBORw0KGgo="), Reads{}, "reads no image/png media"},
		{"audio to a vision model", genkit.NewMediaPart("audio/wav", "data:audio/wav;base64,UklGRg=="), images, "reads no audio/wav media"},
		{"video to a vision model", genkit.NewMediaPart("video/mp4", "data:video/mp4;base64,AAAAIGZ0eXA="), images, "reads no video/mp4 media"},
		{"remote URL", genkit.NewMediaPart("image/png", "https://example.com/cat.png"), images, "DownloadRequestMedia"},
		{"upper-case remote URL", genkit.NewMediaPart("image/png", "HTTPS://example.com/cat.png"), images, "DownloadRequestMedia"},
		{"not an image, audio, or video", genkit.NewMediaPart("application/pdf", "data:application/pdf;base64,JVBERi0="), Reads{Images: true, Audio: true, Video: true}, "not an image, audio, or video"},
		{"not a PDF", genkit.NewMediaPart("text/csv", "data:text/csv;base64,YQ=="), Reads{Documents: true}, "not an image, audio, video, or PDF"},
		{"plain HTTP to a URL reader", genkit.NewMediaPart("image/png", "http://example.com/cat.png"), Reads{Images: true, URLs: true}, "not an HTTPS URL"},
		{"Cloud Storage to a URL reader", genkit.NewMediaPart("image/png", "gs://bucket/cat.png"), Reads{Images: true, URLs: true}, "not an HTTPS URL"},
		{"URL without a content type", genkit.NewMediaPart("", "https://example.com/cat.png"), Reads{Images: true, URLs: true}, "no content type"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			_, _, err := BuildState(&genkit.ModelRequest{Messages: []*genkit.Message{genkit.NewUserMessage(genkit.NewTextPart("hi"), tt.part)}}, false, tt.reads)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("error = %v, want one containing %q", err, tt.want)
			}
		})
	}
}

// nativeImages is the images field the native wire sends for the media.
func nativeImages(media Media) []string {
	images, _ := (&Request{Media: media}).Body("m")["images"].([]string)
	return images
}
