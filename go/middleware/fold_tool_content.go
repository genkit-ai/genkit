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

package middleware

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"genkit.dev/genkit/v2"
)

// FoldToolResponseContent is a middleware for models whose plugin does not
// deliver the content parts of tool responses ([genkit.ToolResponse.Content]).
// Each model plugin of this repository delivers them itself; use this one
// for other plugins. Before each model call it changes the request:
//
//   - text parts, and resource parts as a line with their URI, are added to
//     the tool response's output;
//   - media parts go in a user message right after the tool message, or are
//     replaced with a text note when NoMedia is set.
//
// The request's history is not changed.
//
// Usage:
//
//	resp, err := g.Generate(ctx,
//	    genkit.WithModel(thirdPartyModel),
//	    genkit.WithTools(screenshotTool),
//	    genkit.WithUse(&middleware.FoldToolResponseContent{}),
//	)
type FoldToolResponseContent struct {
	// NoMedia replaces media parts with a text note, for models that do not
	// accept media in user messages.
	NoMedia bool `json:"noMedia,omitempty" jsonschema_description:"Replace media parts of tool responses with a text note, for models that do not accept media. Otherwise media goes in a user message right after the tool message."`
}

// Name implements [genkit.Middleware].
func (f FoldToolResponseContent) Name() string { return provider + "/foldToolResponseContent" }

// New implements [genkit.Middleware], changing the request of each model call.
func (f FoldToolResponseContent) New(ctx context.Context) (*genkit.Hooks, error) {
	return &genkit.Hooks{
		WrapModel: func(ctx context.Context, params *genkit.ModelParams, next genkit.ModelNext) (*genkit.ModelResponse, error) {
			if params == nil || params.Request == nil || !hasToolContent(params.Request.Messages) {
				return next(ctx, params)
			}
			req := *params.Request
			req.Messages = foldToolContent(params.Request.Messages, !f.NoMedia)
			folded := *params
			folded.Request = &req
			resp, err := next(ctx, &folded)
			if resp != nil && resp.Request != nil {
				restored := *resp.Request
				restored.Messages = params.Request.Messages
				resp.Request = &restored
			}
			return resp, err
		},
	}, nil
}

// hasToolContent reports whether a tool response in msgs has content.
func hasToolContent(msgs []*genkit.Message) bool {
	for _, m := range msgs {
		if m == nil {
			continue
		}
		for _, p := range m.Content {
			if p != nil && p.IsToolResponse() && p.ToolResponse != nil && p.ToolResponse.Content != nil {
				return true
			}
		}
	}
	return false
}

// foldToolContent returns msgs with the content of tool responses folded as
// [FoldToolResponseContent] describes. It copies what it changes.
func foldToolContent(msgs []*genkit.Message, media bool) []*genkit.Message {
	out := make([]*genkit.Message, 0, len(msgs))
	for _, m := range msgs {
		if m == nil || !hasToolContent([]*genkit.Message{m}) {
			out = append(out, m)
			continue
		}
		var mediaParts []*genkit.Part
		content := make([]*genkit.Part, len(m.Content))
		for i, p := range m.Content {
			if p == nil || !p.IsToolResponse() || p.ToolResponse == nil || p.ToolResponse.Content == nil {
				content[i] = p
				continue
			}
			tr := p.ToolResponse
			var notes []string
			var toolMediaParts []*genkit.Part
			for _, c := range tr.Content {
				switch {
				case c == nil:
				case c.IsText():
					notes = append(notes, c.Text)
				case c.IsResource() && c.Resource != nil:
					notes = append(notes, "Resource: "+c.Resource.URI)
				case c.IsMedia() && media:
					toolMediaParts = append(toolMediaParts, c)
				case c.IsMedia():
					ct := c.Media.EffectiveContentType()
					if ct == "" {
						ct = "media"
					}
					notes = append(notes, fmt.Sprintf("[%s omitted: the model does not accept media]", ct))
				case c.IsData():
					notes = append(notes, jsonText(c.Data))
				default:
					notes = append(notes, jsonText(c))
				}
			}
			if len(toolMediaParts) > 0 {
				mediaParts = append(mediaParts, genkit.NewTextPart(fmt.Sprintf("Media returned by tool %q:", tr.Name)))
				mediaParts = append(mediaParts, toolMediaParts...)
				notes = append(notes, fmt.Sprintf("[%d media part(s) follow in the next message]", len(toolMediaParts)))
			}
			folded := *p
			folded.ToolResponse = &genkit.ToolResponse{
				Name:   tr.Name,
				Ref:    tr.Ref,
				Output: foldText(tr.Output, strings.Join(notes, "\n")),
			}
			content[i] = &folded
		}
		folded := *m
		folded.Content = content
		out = append(out, &folded)
		if len(mediaParts) > 0 {
			out = append(out, genkit.NewUserMessage(mediaParts...))
		}
	}
	return out
}

// foldText adds text to a tool output. Strings are joined; any other output
// is kept under "output" next to the text, so neither is lost.
func foldText(output any, text string) any {
	if text == "" {
		return output
	}
	switch o := output.(type) {
	case nil:
		return text
	case string:
		if o == "" {
			return text
		}
		return o + "\n\n" + text
	}
	return map[string]any{"output": output, "text": text}
}

// jsonText returns v as JSON text, or as Go's text when it is not JSON.
func jsonText(v any) string {
	b, err := json.Marshal(v)
	if err != nil {
		return fmt.Sprint(v)
	}
	return string(b)
}
