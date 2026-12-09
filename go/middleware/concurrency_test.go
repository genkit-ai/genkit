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

package middleware_test

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"testing/fstest"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/internal/genkittest"
	"github.com/genkit-ai/genkit-go/v2/middleware"
	"github.com/genkit-ai/genkit-go/v2/status"
)

// TestMiddlewareConcurrentSharedInstances runs parallel Generate calls sharing
// single instances of Retry, Fallback, Skills, and Filesystem middleware,
// verifying race safety and per-request isolation.
func TestMiddlewareConcurrentSharedInstances(t *testing.T) {
	t.Parallel()

	t.Run("Retry and Fallback", func(t *testing.T) {
		t.Parallel()
		g := genkittest.MustInit(t)

		var primaryCalls atomic.Int64
		primary := genkittest.DefineModelFunc(t, g, "test/primary",
			func(ctx context.Context, req *genkit.ModelRequest, _ genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
				n := primaryCalls.Add(1)
				if n%2 == 1 {
					return nil, status.Errorf(status.ErrUnavailable, "transient")
				}
				return &genkit.ModelResponse{
					Request: req,
					Message: genkit.NewModelTextMessage("primary:" + req.Messages[0].Text()),
				}, nil
			},
		)
		backup := genkittest.DefineModelFunc(t, g, "test/backup",
			func(ctx context.Context, req *genkit.ModelRequest, _ genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
				return &genkit.ModelResponse{
					Request: req,
					Message: genkit.NewModelTextMessage("backup:" + req.Messages[0].Text()),
				}, nil
			},
		)

		retryMW := &middleware.Retry{MaxRetries: 2, InitialDelayMs: 1, MaxDelayMs: 2, NoJitter: true}
		fallbackMW := &middleware.Fallback{Models: []genkit.ModelRef{genkit.NewModelRef(backup.Name(), nil)}}

		genkittest.Parallel(t, 24, func(id int) error {
			tag := fmt.Sprintf("req-%d", id)
			resp, err := genkit.Generate(t.Context(), g,
				genkit.WithModel(primary),
				genkit.WithPrompt(tag),
				genkit.WithUse(fallbackMW, retryMW),
			)
			if err != nil {
				return err
			}
			if got := resp.Text(); got != "primary:"+tag && got != "backup:"+tag {
				return fmt.Errorf("got %q, want primary:%s or backup:%s", got, tag, tag)
			}
			return nil
		})
	})

	t.Run("Skills and Filesystem", func(t *testing.T) {
		t.Parallel()
		g := genkittest.MustInit(t)

		root := t.TempDir()
		for i := range 8 {
			name := fmt.Sprintf("doc-%d.txt", i)
			if err := os.WriteFile(filepath.Join(root, name), []byte("body-"+name), 0o600); err != nil {
				t.Fatal(err)
			}
		}

		skillFS := fstest.MapFS{
			"skills/alpha/SKILL.md": {Data: []byte("---\nname: alpha\ndescription: alpha skill\n---\nalpha body")},
		}
		skillsMW := &middleware.Skills{SkillFS: skillFS, SkillPaths: []string{"skills"}}
		fsMW := &middleware.Filesystem{RootDir: root}

		model := genkittest.DefineModelFunc(t, g, "test/tools-mw",
			func(ctx context.Context, req *genkit.ModelRequest, _ genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
				// Answer once both tools have responded.
				var gotSkill, gotFile string
				for _, m := range req.Messages {
					for _, p := range m.Content {
						if !p.IsToolResponse() {
							continue
						}
						switch p.ToolResponse.Name {
						case middleware.SkillToolName:
							gotSkill = fmt.Sprint(p.ToolResponse.Output)
						case "read_file":
							var b strings.Builder
							b.WriteString(fmt.Sprint(p.ToolResponse.Output))
							for _, cp := range p.ToolResponse.Content {
								b.WriteString(cp.Text)
							}
							gotFile = b.String()
						}
					}
				}
				if gotSkill != "" && gotFile != "" {
					var all strings.Builder
					for _, m := range req.Messages {
						all.WriteString(m.Text())
						all.WriteString("\n")
					}
					return &genkit.ModelResponse{
						Request: req,
						Message: genkit.NewModelTextMessage(all.String()),
					}, nil
				}
				var fileName string
				for _, m := range req.Messages {
					if m.Role == genkit.RoleUser {
						fileName = strings.TrimSpace(m.Text())
					}
				}
				return &genkit.ModelResponse{
					Request: req,
					Message: &genkit.Message{
						Role: genkit.RoleModel,
						Content: []*genkit.Part{
							genkit.NewToolRequestPart(&genkit.ToolRequest{
								Name:  middleware.SkillToolName,
								Input: map[string]any{"name": "alpha"},
								Ref:   "s1",
							}),
							genkit.NewToolRequestPart(&genkit.ToolRequest{
								Name:  "read_file",
								Input: map[string]any{"filePath": fileName},
								Ref:   "f1",
							}),
						},
					},
				}, nil
			},
		)

		genkittest.Parallel(t, 16, func(id int) error {
			fileName := fmt.Sprintf("doc-%d.txt", id%8)
			resp, err := genkit.Generate(t.Context(), g,
				genkit.WithModel(model),
				genkit.WithPrompt(fileName),
				genkit.WithUse(skillsMW, fsMW),
			)
			if err != nil {
				return err
			}
			if !strings.Contains(resp.Text(), "body-"+fileName) {
				return fmt.Errorf("response %q missing %q", resp.Text(), "body-"+fileName)
			}
			return nil
		})
	})
}
