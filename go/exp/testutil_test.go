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

package genkitx

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"sync"
	"sync/atomic"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/action"
	"github.com/genkit-ai/genkit-go/v2/internal/base"
)

// Test-local define helpers: New* + Register in one call, mirroring the
// removed registry-taking genkit.Define* helpers so tests stay concise.

// untypedModelFunc is a test model function that reads its config from the
// request rather than taking it as a parameter.
type untypedModelFunc = func(context.Context, *genkit.ModelRequest, genkit.ModelStreamCallback) (*genkit.ModelResponse, error)

// withAnyConfig adapts fn to an [genkit.ModelFunc] that accepts any config.
func withAnyConfig(fn untypedModelFunc) genkit.ModelFunc[any] {
	return func(ctx context.Context, req *genkit.ModelRequest, _ any, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
		return fn(ctx, req, cb)
	}
}

func defineTestModel(r *genkit.Genkit, name string, opts *genkit.ModelOptions, fn untypedModelFunc) *genkit.Model {
	m := genkit.NewModel(name, opts, withAnyConfig(fn))
	genkit.RegisterAction(r, m)
	return m
}

func defineTestTool[In, Out any](r *genkit.Genkit, name, description string, fn genkit.ToolFunc[In, Out], opts ...genkit.ToolOption) *genkit.Tool[In, Out] {
	t := genkit.NewTool(name, description, fn, opts...)
	genkit.RegisterAction(r, t)
	return t
}

func resolveTestAction[In, Out, Stream any](g *genkit.Genkit, atype action.Type, name string) *action.Action[In, Out, Stream] {
	a := genkit.LookupAction(g, action.KeyFromName(atype, name))
	if a == nil {
		return nil
	}
	return a.(*action.Action[In, Out, Stream])
}

// Below is a private session store fixture used only by the agent's
// internal tests (which need access to unexported package symbols and so
// must remain in [package genkitx]). The production in-memory and file stores
// live in [github.com/genkit-ai/genkit-go/v2/exp/localstore]; importing that
// package here would create an import cycle, since localstore depends on
// exp.

// testInMemStore is a thread-safe in-memory snapshot store. Its semantics
// mirror localstore.InMemorySessionStore so the agent's internal tests
// exercise the same store behavior that production users see.
type testInMemStore[State any] struct {
	mu        sync.RWMutex
	snapshots map[string]*SessionSnapshot[State]
	subs      map[string][]chan SnapshotStatus
	// deleted mirrors localstore: IDs of snapshots removed by DeleteSession.
	deleted map[string]struct{}
	// saved, when set, receives the ID of every SaveSnapshot attempt after it
	// completes, so a test can wait for a background write instead of sleeping.
	saved chan string
}

func newTestInMemStore[State any]() *testInMemStore[State] {
	return &testInMemStore[State]{
		snapshots: make(map[string]*SessionSnapshot[State]),
		subs:      make(map[string][]chan SnapshotStatus),
		deleted:   make(map[string]struct{}),
	}
}

// snapshotCount reports the number of stored snapshot rows.
func (s *testInMemStore[State]) snapshotCount() int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return len(s.snapshots)
}

func (s *testInMemStore[State]) GetSnapshot(_ context.Context, snapshotID string) (*SessionSnapshot[State], error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	snap, ok := s.snapshots[snapshotID]
	if !ok {
		return nil, nil
	}
	return testCopySnapshot(snap)
}

// testInMemStore deliberately implements no [SnapshotMetadataReader], so the
// package's metadata-only reads exercise the fallback (a full read with the
// state dropped); metadataCountingStore layers the capability on for the
// tests that pin the fast path.
var _ SessionStore[testState] = (*testInMemStore[testState])(nil)

func (s *testInMemStore[State]) GetLatestSnapshot(_ context.Context, sessionID string) (*SessionSnapshot[State], error) {
	if sessionID == "" {
		return nil, errors.New("testInMemStore: session ID is empty")
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	var latest *SessionSnapshot[State]
	for _, snap := range s.snapshots {
		if snap.SessionID != sessionID {
			continue
		}
		if latest == nil || snap.CreatedAt.After(latest.CreatedAt) ||
			(snap.CreatedAt.Equal(latest.CreatedAt) && snap.SnapshotID > latest.SnapshotID) {
			latest = snap
		}
	}
	if latest == nil {
		return nil, nil
	}
	return testCopySnapshot(latest)
}

func (s *testInMemStore[State]) SaveSnapshot(
	_ context.Context,
	id string,
	fn func(existing *SessionSnapshot[State]) (*SessionSnapshot[State], error),
) (*SessionSnapshot[State], error) {
	if s.saved != nil {
		// Registered before the lock's defer, so it runs after the unlock.
		defer func() {
			select {
			case s.saved <- id:
			default:
			}
		}()
	}
	s.mu.Lock()
	defer s.mu.Unlock()

	if id == "" {
		id = base.NewUUID()
	}

	var existing *SessionSnapshot[State]
	var prevStatus SnapshotStatus
	if stored, ok := s.snapshots[id]; ok {
		copied, err := testCopySnapshot(stored)
		if err != nil {
			return nil, err
		}
		existing = copied
		// Captured before fn runs: a mutator that edits existing in place
		// and returns it would otherwise hide the status change from the
		// notification below.
		prevStatus = existing.Status
	}

	next, err := fn(existing)
	if err != nil {
		return nil, err
	}
	if next == nil {
		return nil, nil
	}

	next.SnapshotID = id
	// SessionID is preserved (a row's session never changes); CreatedAt,
	// UpdatedAt, and HeartbeatAt are caller-managed and persisted verbatim.
	if existing != nil && existing.SessionID != "" {
		next.SessionID = existing.SessionID
	}
	if next.Status == "" {
		next.Status = SnapshotStatusCompleted
	}
	_, rowGone := s.deleted[id]
	_, parentGone := s.deleted[next.ParentID]
	if rowGone || (next.ParentID != "" && parentGone) {
		return nil, fmt.Errorf("session %q was deleted: %w", next.SessionID, ErrSessionDeleted)
	}

	copied, err := testCopySnapshot(next)
	if err != nil {
		return nil, err
	}
	s.snapshots[id] = copied
	if existing == nil || prevStatus != next.Status {
		s.notifyLocked(id, next.Status)
	}
	return next, nil
}

func (s *testInMemStore[State]) OnSnapshotStatusChange(ctx context.Context, snapshotID string) <-chan SnapshotStatus {
	ch := make(chan SnapshotStatus, 1)

	s.mu.Lock()
	snap, ok := s.snapshots[snapshotID]
	if !ok {
		s.mu.Unlock()
		close(ch)
		return ch
	}
	ch <- snap.Status
	s.subs[snapshotID] = append(s.subs[snapshotID], ch)
	s.mu.Unlock()

	context.AfterFunc(ctx, func() { s.removeSub(snapshotID, ch) })
	return ch
}

// DeleteSession mirrors localstore.InMemorySessionStore.DeleteSession.
func (s *testInMemStore[State]) DeleteSession(_ context.Context, sessionID string) (bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	removed := false
	for id, snap := range s.snapshots {
		if snap.SessionID != sessionID {
			continue
		}
		delete(s.snapshots, id)
		s.deleted[id] = struct{}{}
		removed = true
		s.notifyLocked(id, SnapshotStatusAborted)
		for _, ch := range s.subs[id] {
			close(ch)
		}
		delete(s.subs, id)
	}
	return removed, nil
}

func (s *testInMemStore[State]) removeSub(snapshotID string, ch chan SnapshotStatus) {
	s.mu.Lock()
	defer s.mu.Unlock()
	subs := s.subs[snapshotID]
	i := slices.Index(subs, ch)
	if i < 0 {
		return
	}
	subs = slices.Delete(subs, i, i+1)
	if len(subs) == 0 {
		delete(s.subs, snapshotID)
	} else {
		s.subs[snapshotID] = subs
	}
	close(ch)
}

func (s *testInMemStore[State]) notifyLocked(snapshotID string, status SnapshotStatus) {
	// Coalesce to the latest status, mirroring localstore's coalesceSend: drop
	// a stale unread value before sending so a newer status is never dropped
	// while the seed sits in the size-1 buffer. (Can't share that helper here:
	// localstore imports exp, so exp's test fixture can't import localstore.)
	for _, ch := range s.subs[snapshotID] {
		select {
		case <-ch:
		default:
		}
		select {
		case ch <- status:
		default:
		}
	}
}

// ctxHonoringStore wraps a store and rejects a write whose context has been
// cancelled, the way a store doing real I/O does. testInMemStore and
// localstore.InMemorySessionStore both ignore their context, so a write made
// on a dead context succeeds there and hides the defect; this is what a test
// needs to see it.
type ctxHonoringStore[State any] struct {
	SessionStore[State]
	// rejected counts the writes turned away, so a test can tell a write
	// that landed on a live context from one that was never attempted.
	rejected atomic.Int32
}

func (s *ctxHonoringStore[State]) SaveSnapshot(
	ctx context.Context,
	id string,
	fn func(existing *SessionSnapshot[State]) (*SessionSnapshot[State], error),
) (*SessionSnapshot[State], error) {
	if err := ctx.Err(); err != nil {
		s.rejected.Add(1)
		return nil, err
	}
	return s.SessionStore.SaveSnapshot(ctx, id, fn)
}

func testCopySnapshot[State any](snap *SessionSnapshot[State]) (*SessionSnapshot[State], error) {
	if snap == nil {
		return nil, nil
	}
	bytes, err := json.Marshal(snap)
	if err != nil {
		return nil, fmt.Errorf("copy snapshot: marshal: %w", err)
	}
	var copied SessionSnapshot[State]
	if err := json.Unmarshal(bytes, &copied); err != nil {
		return nil, fmt.Errorf("copy snapshot: unmarshal: %w", err)
	}
	return &copied, nil
}
