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

package genkit

import (
	"context"
	"testing"

	"github.com/coder/websocket"
)

// ReflectionV2Harness exposes the reflection V2 test manager to the external
// genkit_test package. Tests that define agents live there because package
// genkitx imports genkit, so a test in package genkit cannot import it.
type ReflectionV2Harness struct {
	m    *fakeManager
	conn *websocket.Conn
	ctx  context.Context
}

// StartReflectionV2Harness starts g's reflection V2 runtime against a fake
// manager and completes registration. The harness is torn down on cleanup.
func StartReflectionV2Harness(t *testing.T, g *Genkit) *ReflectionV2Harness {
	t.Helper()
	m := newFakeManager(t)
	t.Cleanup(m.close)
	ctx, cancel := startRuntime(t, g, m)
	t.Cleanup(cancel)
	conn := m.waitForConnection(t)
	m.ackRegister(t, ctx, conn)
	return &ReflectionV2Harness{m: m, conn: conn, ctx: ctx}
}

// Write sends msg to the runtime.
func (h *ReflectionV2Harness) Write(t *testing.T, msg any) {
	t.Helper()
	h.m.write(t, h.ctx, h.conn, msg)
}

// Read receives the next message from the runtime.
func (h *ReflectionV2Harness) Read(t *testing.T) map[string]any {
	t.Helper()
	return h.m.read(t, h.ctx, h.conn)
}
