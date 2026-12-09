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

package localstore

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	genkitx "github.com/genkit-ai/genkit-go/v2/exp"
	"github.com/genkit-ai/genkit-go/v2/internal/base"
	"github.com/genkit-ai/genkit-go/v2/status"
)

// Compile-time checks that the store has the capabilities it documents. The
// conformance suite skips the checks for a capability a store lacks, so losing
// one would otherwise go unnoticed.
var (
	_ genkitx.SessionStore[any]           = (*FileSessionStore[any])(nil)
	_ genkitx.SnapshotMetadataReader[any] = (*FileSessionStore[any])(nil)
	_ genkitx.SnapshotSubscriber          = (*FileSessionStore[any])(nil)
)

// FileSessionStore is a snapshot store that persists snapshots as JSON files on
// the local filesystem. Each snapshot is written to its own file named
// "<snapshotID>.json", under a per-call subdirectory ("prefix"):
//
//	<dir>/<prefix>/<snapshotID>.json
//
// The prefix is derived from each call's context (see [WithSnapshotPathPrefix])
// and defaults to "global" when none is configured; snapshots therefore always
// live under a subdirectory, never directly in the store root. That default
// places every session in one shared "global" directory, so pass
// [WithSnapshotPathPrefix] to scope them per tenant when identifiers could
// repeat across users (e.g. per-user session IDs).
//
// The snapshot ID is the primary key: GetSnapshot, the by-ID SaveSnapshot
// (heartbeat, abort, finalize), and OnSnapshotStatusChange all open that file
// directly. GetLatestSnapshot, the only by-session lookup, resolves through a
// small per-session pointer file ("<prefix>/.pointers/<sessionID>.json") that
// records the session's current greatest-CreatedAt snapshot - one pointer read
// plus one snapshot read instead of scanning and parsing every row in the
// prefix. A missing (legacy store), stale, or unusable pointer transparently
// falls back to scanning the prefix directory for the most-recently-created row,
// then rewrites the pointer so later lookups are fast again. The prefix is
// always known on a by-ID call - unlike the session ID, which a by-ID caller
// does not have. That is why snapshots are grouped by prefix and kept flat
// within it rather than nested under a per-session directory.
//
// The store is safe for concurrent use, and [FileSessionStore.OnSnapshotStatusChange]
// surfaces status changes written by other processes (or other store instances)
// sharing the directory by polling the snapshot files on an interval (see
// [WithPollInterval]); that cross-process visibility is what lets one process
// abort a detached turn another process is running. The store still does not
// provide cross-process transactions: the last successful rename wins. Each
// write is atomic (temp file + rename), so a concurrent reader sees either the
// old file or the new one, never a torn write.
type FileSessionStore[State any] struct {
	// mu serializes the read-modify-write paths and the subscriber bookkeeping.
	// File I/O happens under the lock; this matches the simplicity of
	// [InMemorySessionStore] and is adequate when writes are infrequent
	// (typically once per turn).
	mu  sync.Mutex
	dir string
	// maxChain, when > 0, bounds how many snapshots a single conversation chain
	// retains on disk; see [WithMaxPersistedChainLength].
	maxChain int
	// prefixFn, when set, derives the per-call subdirectory from context; see
	// [WithSnapshotPathPrefix].
	prefixFn func(context.Context) string
	// poll is the interval at which the background poller re-reads subscribed
	// snapshot files to detect cross-process status changes; <= 0 disables it.
	poll time.Duration
	subs map[string]*snapshotSubs
	// deleted holds the snapshots removed by DeleteSession, keyed by prefix and
	// snapshot ID, so a late writer continuing a deleted chain is rejected even
	// after a fresh root snapshot reuses the session ID; see SaveSnapshot. It
	// grows by one entry per deleted snapshot for the life of the store.
	// In-process only: a writer in another process sharing the directory is not
	// stopped.
	deleted map[string]struct{}
	// pollCancel stops the background poller. It is non-nil exactly while the
	// poller runs: while at least one subscription is active and poll > 0.
	pollCancel context.CancelFunc
}

// snapshotSubs holds the live subscribers to one snapshot plus the state the
// poller needs to surface its status changes.
type snapshotSubs struct {
	chans []chan genkitx.SnapshotStatus
	// path is the file the poller re-reads, captured at subscription time
	// because the snapshot's prefix is derived from the subscriber's context
	// and is not otherwise known on a by-poll re-read.
	path string
	// last is the status most recently delivered to chans (seeded at the first
	// subscription). It is the single dedup gate shared by the in-process write
	// path and the poller, so a change is delivered once regardless of which
	// observes it first.
	last genkitx.SnapshotStatus
}

// defaultPollInterval is how often the poller re-reads subscribed snapshot
// files when no interval is configured. It sits well below the agent heartbeat
// interval so an operator-driven abort propagates promptly while the idle I/O
// cost stays negligible.
const defaultPollInterval = time.Second * 2

// defaultPrefix is the per-call subdirectory snapshots are written under when no
// [WithSnapshotPathPrefix] is configured, so snapshots always live at least one
// level below the store root rather than directly in it. A configured function
// must return a non-empty value: the default is requested by omitting the
// option, not by returning an empty prefix.
const defaultPrefix = "global"

// pointersSubdir is the hidden directory (within each prefix) that holds the
// per-session pointer files (see [pointerDoc]). It begins with "." so it can
// never collide with a snapshot ID or prefix segment (both reject a leading
// ".") and is a directory, so the prefix-dir scan in snapshotFileNames - which
// keeps only *.json files - skips it.
const pointersSubdir = ".pointers"

// NewFileSessionStore creates a file-based snapshot store rooted at dir.
// The directory is created (mode 0o700) if it does not already exist.
// Returns an error if dir is empty, cannot be created, or an option value is
// invalid. A repeated option replaces the earlier one. See [WithMaxPersistedChainLength] and
// [WithSnapshotPathPrefix].
func NewFileSessionStore[State any](dir string, opts ...FileStoreOption) (*FileSessionStore[State], error) {
	if dir == "" {
		return nil, errors.New("FileSessionStore: dir is required")
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, fmt.Errorf("FileSessionStore: create dir %q: %w", dir, err)
	}
	var resolved fileStoreOptions
	for _, o := range opts {
		if err := o.applyFileStore(&resolved); err != nil {
			return nil, err
		}
	}
	maxChain := 0
	if resolved.maxChain != nil {
		maxChain = *resolved.maxChain
	}
	poll := defaultPollInterval
	if resolved.poll != nil {
		poll = *resolved.poll
	}
	return &FileSessionStore[State]{
		dir:      dir,
		maxChain: maxChain,
		prefixFn: resolved.prefixFn,
		poll:     poll,
		subs:     make(map[string]*snapshotSubs),
		deleted:  make(map[string]struct{}),
	}, nil
}

// GetSnapshot retrieves a snapshot by ID. Returns nil if not found.
func (s *FileSessionStore[State]) GetSnapshot(ctx context.Context, snapshotID string) (*genkitx.SessionSnapshot[State], error) {
	if err := validateSnapshotID(snapshotID); err != nil {
		return nil, err
	}
	prefix, err := s.derivePrefix(ctx)
	if err != nil {
		return nil, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.readAt(s.pathFor(prefix, snapshotID))
}

// GetSnapshotMetadata retrieves a snapshot by ID without its state, per
// [genkitx.SnapshotMetadataReader]. The file is still read whole,
// but its state payload is skipped rather than decoded into messages.
// Returns nil if not found.
func (s *FileSessionStore[State]) GetSnapshotMetadata(ctx context.Context, snapshotID string) (*genkitx.SessionSnapshot[State], error) {
	if err := validateSnapshotID(snapshotID); err != nil {
		return nil, err
	}
	prefix, err := s.derivePrefix(ctx)
	if err != nil {
		return nil, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.readMetadataAt(s.pathFor(prefix, snapshotID))
}

// SaveSnapshot atomically reads, applies fn, and persists. See
// [genkitx.SnapshotWriter] for the full contract; this implementation calls fn
// exactly once per call.
func (s *FileSessionStore[State]) SaveSnapshot(
	ctx context.Context,
	id string,
	fn func(existing *genkitx.SessionSnapshot[State]) (*genkitx.SessionSnapshot[State], error),
) (*genkitx.SessionSnapshot[State], error) {
	if id == "" {
		id = base.NewUUID()
	} else if err := validateSnapshotID(id); err != nil {
		return nil, err
	}
	prefix, err := s.derivePrefix(ctx)
	if err != nil {
		return nil, err
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	existing, err := s.readAt(s.pathFor(prefix, id))
	if err != nil {
		return nil, err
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
	if next.SessionID == "" {
		// A snapshot must belong to a session; stores never mint or infer one. The
		// runtime stamps a session ID on every row it writes, so an empty one
		// indicates misuse.
		return nil, status.Errorf(genkitx.ErrSessionIDRequired, "FileSessionStore requires sessionId to be set on the snapshot")
	}
	// The session ID names the per-session pointer file, so it must be a safe
	// path segment - the same rule snapshot IDs and prefixes obey. Reject up
	// front, before any write, so a bad ID never leaves a half-written row.
	if err := validateSessionID(next.SessionID); err != nil {
		return nil, err
	}
	if next.Status == "" {
		next.Status = genkitx.SnapshotStatusCompleted
	}
	// A late writer continuing a deleted chain (or rewriting one of its rows)
	// must not bring the session back, even if a fresh root has since reused the
	// session ID.
	_, rowGone := s.deleted[tombstoneKey(prefix, id)]
	_, parentGone := s.deleted[tombstoneKey(prefix, next.ParentID)]
	if rowGone || (next.ParentID != "" && parentGone) {
		return nil, status.Errorf(genkitx.ErrSessionDeleted, "session %q was deleted", next.SessionID)
	}

	if err := s.writeAt(prefix, next); err != nil {
		return nil, err
	}
	// Advance the per-session pointer so by-session lookups stay fast. Only a
	// brand-new row (existing == nil) can introduce a new greatest-CreatedAt; a
	// rewrite (heartbeat / abort / finalize) preserves CreatedAt and never
	// changes which row is latest, so it leaves the pointer alone. The advance
	// is conditional (a backdated new row does not move the pointer) and
	// best-effort - the scan self-heals a missed update.
	if existing == nil {
		s.advancePointerLocked(prefix, next.SessionID, id, next.CreatedAt)
	}
	s.maybeNotifyLocked(id, next.Status)
	if s.maxChain > 0 {
		s.pruneLocked(prefix, next)
	}
	return next, nil
}

// tombstoneKey identifies a deleted snapshot within its tenant prefix.
func tombstoneKey(prefix, snapshotID string) string {
	return prefix + "\x00" + snapshotID
}

// DeleteSession removes every snapshot file of the session, and its pointer,
// under the call's prefix directory, per [genkitx.SessionDeleter]. Matching rows
// are found by scanning the prefix directory, so the cost grows with the
// number of rows in the prefix. Subscribers of a removed snapshot see
// [genkitx.SnapshotStatusAborted] before their channel closes. Deletion across
// processes sharing the directory is best effort: a row another process writes
// after the scan is not removed.
func (s *FileSessionStore[State]) DeleteSession(ctx context.Context, sessionID string) (bool, error) {
	if sessionID == "" {
		return false, status.Errorf(genkitx.ErrSessionIDRequired, "DeleteSession requires a session ID")
	}
	if err := validateSessionID(sessionID); err != nil {
		return false, err
	}
	prefix, err := s.derivePrefix(ctx)
	if err != nil {
		return false, err
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	names, err := s.snapshotFileNames(s.prefixDir(prefix))
	if err != nil {
		return false, err
	}
	removed := false
	for _, name := range names {
		path := filepath.Join(s.prefixDir(prefix), name)
		var header snapshotHeader
		if ok, err := readJSONAt(path, &header); err != nil || !ok || header.SessionID != sessionID {
			// Unreadable, vanished, or another session's row: not ours to remove.
			continue
		}
		if err := os.Remove(path); err != nil && !errors.Is(err, os.ErrNotExist) {
			return removed, fmt.Errorf("FileSessionStore: remove %s: %w", path, err)
		}
		removed = true
		snapshotID := strings.TrimSuffix(name, ".json")
		s.deleted[tombstoneKey(prefix, snapshotID)] = struct{}{}
		s.endSubsLocked(snapshotID, genkitx.SnapshotStatusAborted)
	}
	if err := os.Remove(s.pointerPathFor(prefix, sessionID)); err == nil {
		removed = true
	} else if !errors.Is(err, os.ErrNotExist) {
		return removed, fmt.Errorf("FileSessionStore: remove pointer: %w", err)
	}
	return removed, nil
}

// snapshotHeader is the subset of snapshot fields needed to pick a session's
// latest row during the scan. Decoding only these avoids materializing every
// row's full conversation state; only the winning row is fully decoded.
type snapshotHeader struct {
	SessionID string    `json:"sessionId"`
	CreatedAt time.Time `json:"createdAt"`
}

// pointerDoc is the per-session pointer file. It records the session's current
// greatest-CreatedAt snapshot - the row [FileSessionStore.GetLatestSnapshot]
// resolves to - so a by-session lookup is one small pointer read plus one
// snapshot read instead of a scan of every row in the prefix. It is the file
// analog of the Firestore store's session pointer.
//
// CurrentCreatedAt lets a save decide whether a brand-new row actually sorts
// ahead of the current pointer by (CreatedAt, snapshotID): a backdated row must
// not advance it, keeping the fast path in agreement with the scan's
// greatest-CreatedAt, tie-broken-by-ID ordering.
type pointerDoc struct {
	// CurrentSnapshotID is the snapshot the session currently resolves to.
	CurrentSnapshotID string `json:"currentSnapshotId"`
	// CurrentCreatedAt is that snapshot's CreatedAt, so a save can rank a new
	// row against the pointer without re-reading the pointed snapshot.
	CurrentCreatedAt time.Time `json:"currentCreatedAt"`
	// UpdatedAt is when this pointer was last written (diagnostic only; it plays
	// no part in resolution).
	UpdatedAt time.Time `json:"updatedAt"`
}

// GetLatestSnapshot returns the session's most recently created snapshot
// regardless of status, per the [genkitx.SnapshotReader.GetLatestSnapshot]
// contract. It resolves under the call's prefix directory (see
// [WithSnapshotPathPrefix]), so a session is only resolvable under the prefix it
// was written with.
//
// The fast path reads the session's pointer file ([pointerDoc]) and loads the
// row it names - one pointer read plus one snapshot read. When the pointer is
// missing, stale (names a row that no longer exists or belongs to another
// session), or corrupt, it falls back to scanning the prefix directory and then
// rewrites the pointer for next time.
//
// Recency is judged by the [genkitx.SessionSnapshot.CreatedAt] field (not file
// mtime), so a later rewrite of an older row - which preserves CreatedAt - does
// not move it ahead of a newer-created sibling. Ties are broken by snapshot ID.
// A file that fails to parse or vanishes mid-scan is skipped, so one corrupted
// row cannot hide every other session.
func (s *FileSessionStore[State]) GetLatestSnapshot(ctx context.Context, sessionID string) (*genkitx.SessionSnapshot[State], error) {
	return s.latest(ctx, sessionID, s.readAt)
}

// GetLatestSnapshotMetadata is [FileSessionStore.GetLatestSnapshot] without
// the state, per [genkitx.SnapshotMetadataReader]: the same
// resolution, with the winning row decoded the way
// [FileSessionStore.GetSnapshotMetadata] decodes one.
func (s *FileSessionStore[State]) GetLatestSnapshotMetadata(ctx context.Context, sessionID string) (*genkitx.SessionSnapshot[State], error) {
	return s.latest(ctx, sessionID, s.readMetadataAt)
}

// latest resolves the session's most recently created row and decodes it
// with read: the pointer fast path first, then the directory scan that
// rebuilds the pointer.
func (s *FileSessionStore[State]) latest(ctx context.Context, sessionID string, read func(path string) (*genkitx.SessionSnapshot[State], error)) (*genkitx.SessionSnapshot[State], error) {
	if sessionID == "" {
		return nil, errors.New("FileSessionStore: session ID is empty")
	}
	// The session ID names the per-session pointer file, so it must be a safe
	// path segment - the same rule snapshot IDs and prefixes obey.
	if err := validateSessionID(sessionID); err != nil {
		return nil, err
	}
	prefix, err := s.derivePrefix(ctx)
	if err != nil {
		return nil, err
	}

	// Fast path: resolve through the per-session pointer (one pointer read plus
	// one snapshot read). Honor it only when the row it names still exists and
	// belongs to this session; a missing, stale, or corrupt pointer falls
	// through to the scan below, which rewrites it. The pointer is trusted as
	// the latest row without re-verifying it against every sibling - that is the
	// whole point of avoiding the scan - so a pointer left behind by a lost update
	// (crash or out-of-band write between the snapshot and pointer writes) can
	// briefly resolve to a valid-but-older same-session row until the next save
	// advances it or a pointer-less lookup rescans.
	s.mu.Lock()
	var fast *genkitx.SessionSnapshot[State]
	if ptr := s.loadPointerLocked(prefix, sessionID); ptr != nil && validateSnapshotID(ptr.CurrentSnapshotID) == nil {
		fast, _ = read(s.pathFor(prefix, ptr.CurrentSnapshotID))
	}
	s.mu.Unlock()
	if fast != nil && fast.SessionID == sessionID {
		return fast, nil
	}

	dir := s.prefixDir(prefix)
	names, err := s.snapshotFileNames(dir)
	if err != nil {
		return nil, err
	}
	var (
		bestName string
		bestID   string
		bestAt   time.Time
		found    bool
	)
	for _, name := range names {
		s.mu.Lock()
		data, err := os.ReadFile(filepath.Join(dir, name))
		s.mu.Unlock()
		if err != nil {
			continue
		}
		var h snapshotHeader
		if err := json.Unmarshal(data, &h); err != nil {
			continue
		}
		if h.SessionID != sessionID {
			continue
		}
		// Most recently created wins, ties broken by snapshot ID. Compare the
		// bare ID (not the "<id>.json" file name) so this matches the
		// (CreatedAt, snapshotID) order advancePointerLocked uses - otherwise the
		// scan and the pointer fast path could pick different leaves on an exact
		// CreatedAt tie (e.g. ids "a" vs "a-", where "a-.json" < "a.json").
		id := strings.TrimSuffix(name, ".json")
		if !found || h.CreatedAt.After(bestAt) ||
			(h.CreatedAt.Equal(bestAt) && id > bestID) {
			bestName, bestID, bestAt, found = name, id, h.CreatedAt, true
		}
	}
	if !found {
		return nil, nil
	}
	// Fully decode only the winner. CreatedAt is preserved across rewrites, so a
	// concurrent rewrite of this row between scan and read still yields the
	// right snapshot (with possibly fresher state). A parse failure here is
	// treated like a vanished row: report no tip rather than erroring.
	s.mu.Lock()
	snap, _ := read(filepath.Join(dir, bestName))
	if snap != nil {
		// Refresh the pointer to the scanned winner so later lookups take the fast
		// path. Best-effort: a write failure leaves the next lookup to rescan.
		s.writePointerLocked(prefix, sessionID, snap.SnapshotID, snap.CreatedAt)
	}
	s.mu.Unlock()
	if snap == nil {
		return nil, nil
	}
	return snap, nil
}

// snapshotFileNames returns the names of dir's snapshot files (non-directory
// *.json entries; the ".tmp" temp files an atomic write leaves never match, and
// the ".pointers" sub-directory is skipped as a directory). Returns nil if the
// directory does not exist. The listing is not atomic with respect to
// concurrent writes; a snapshot that appears or disappears mid-scan may or may
// not be observed.
func (s *FileSessionStore[State]) snapshotFileNames(dir string) ([]string, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, nil
		}
		return nil, fmt.Errorf("FileSessionStore: list dir: %w", err)
	}
	var names []string
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".json") {
			continue
		}
		names = append(names, e.Name())
	}
	return names, nil
}

// OnSnapshotStatusChange subscribes to status changes for a snapshot. The
// returned channel yields the status at subscription time and every subsequent
// change until ctx is cancelled. A change is surfaced immediately when written
// through this store instance, and within one poll interval when written by
// another process sharing the directory (see [WithPollInterval]); polling
// re-reads the file the snapshot was found under at subscription time. If the
// snapshot does not exist at subscription time, the channel is closed without
// yielding a value.
//
// Values are level-triggered: the latest status is always delivered, but a slow
// reader may skip intermediate values, and a subscriber that joins concurrently
// with a change may observe that status twice. Treat a received value as "the
// status is now X", not "X just happened once".
func (s *FileSessionStore[State]) OnSnapshotStatusChange(ctx context.Context, snapshotID string) <-chan genkitx.SnapshotStatus {
	ch := make(chan genkitx.SnapshotStatus, 1)
	if err := validateSnapshotID(snapshotID); err != nil {
		close(ch)
		return ch
	}
	prefix, err := s.derivePrefix(ctx)
	if err != nil {
		close(ch)
		return ch
	}
	path := s.pathFor(prefix, snapshotID)

	s.mu.Lock()
	snap, err := s.readAt(path)
	if err != nil || snap == nil {
		s.mu.Unlock()
		close(ch)
		return ch
	}
	ch <- snap.Status
	sub := s.subs[snapshotID]
	if sub == nil {
		// First subscriber: seed the dedup baseline with the current status and
		// remember the path so the poller can re-read it.
		sub = &snapshotSubs{path: path, last: snap.Status}
		s.subs[snapshotID] = sub
	}
	sub.chans = append(sub.chans, ch)
	s.startPollerLocked()
	s.mu.Unlock()

	context.AfterFunc(ctx, func() { s.removeSub(snapshotID, ch) })
	return ch
}

// derivePrefix resolves the per-call subdirectory snapshots live under. With no
// prefix function configured it returns [defaultPrefix] ("global"); otherwise it
// sanitizes the function's result and requires it to be non-empty. As with every
// other option, the default is requested by omitting [WithSnapshotPathPrefix],
// not by returning an empty value from it, so an empty or separator-only result
// is rejected rather than silently mapped to the default.
func (s *FileSessionStore[State]) derivePrefix(ctx context.Context) (string, error) {
	if s.prefixFn == nil {
		return defaultPrefix, nil
	}
	raw := s.prefixFn(ctx)
	prefix, err := sanitizePrefix(raw)
	if err != nil {
		return "", err
	}
	if prefix == "" {
		return "", fmt.Errorf("FileSessionStore: WithSnapshotPathPrefix returned %q, which is empty after normalization; omit the option to use the default %q prefix", raw, defaultPrefix)
	}
	return prefix, nil
}

// readAt reads and parses the snapshot file at path. Returns (nil, nil) if the
// file does not exist. Caller must hold s.mu.
func (s *FileSessionStore[State]) readAt(path string) (*genkitx.SessionSnapshot[State], error) {
	var snap genkitx.SessionSnapshot[State]
	if ok, err := readJSONAt(path, &snap); !ok {
		return nil, err
	}
	return &snap, nil
}

// snapshotWithoutState decodes a snapshot file without materializing its state:
// the outer State field shadows the embedded row's under the same JSON key,
// so the payload is handed to skipJSON and never decoded or copied.
type snapshotWithoutState[State any] struct {
	genkitx.SessionSnapshot[State]
	State skipJSON `json:"state,omitempty"`
}

// skipJSON is a JSON value that decodes to nothing. encoding/json hands an
// Unmarshaler the value's bytes as a sub-slice of the input, so the payload is
// skipped without the copy a json.RawMessage would take.
type skipJSON struct{}

func (skipJSON) UnmarshalJSON([]byte) error { return nil }

// readMetadataAt is readAt without the state: the row at path with State
// nil, or nil if the file does not exist. Caller must hold s.mu.
func (s *FileSessionStore[State]) readMetadataAt(path string) (*genkitx.SessionSnapshot[State], error) {
	var m snapshotWithoutState[State]
	if ok, err := readJSONAt(path, &m); !ok {
		return nil, err
	}
	return &m.SessionSnapshot, nil
}

// readJSONAt reads the file at path and decodes it into v. It reports
// (false, nil) when the file does not exist.
func readJSONAt(path string, v any) (bool, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return false, nil
		}
		return false, fmt.Errorf("FileSessionStore: read %s: %w", path, err)
	}
	if err := json.Unmarshal(data, v); err != nil {
		return false, fmt.Errorf("FileSessionStore: unmarshal %s: %w", path, err)
	}
	return true, nil
}

// writeAt atomically writes snap to <prefix>/<id>.json via a temp file +
// rename, creating the prefix directory as needed. Caller must hold s.mu.
func (s *FileSessionStore[State]) writeAt(prefix string, snap *genkitx.SessionSnapshot[State]) error {
	data, err := json.MarshalIndent(snap, "", "  ")
	if err != nil {
		return fmt.Errorf("FileSessionStore: marshal: %w", err)
	}
	// Snapshot data is the source of truth, so flush it to disk (fsync) before
	// the rename; a lost snapshot is real data loss.
	if err := atomicWriteFile(s.pathFor(prefix, snap.SnapshotID), data, true); err != nil {
		return fmt.Errorf("FileSessionStore: %w", err)
	}
	return nil
}

// atomicWriteFile writes data to path atomically: it writes to a temp file in
// the same directory, then renames over path (atomic on POSIX and Windows), so
// a concurrent reader sees either the old file or the new one, never a torn
// write. The parent directory is created (mode 0o700) if needed, and the temp
// file is removed if anything fails before the rename.
//
// When fsync is true the temp file is flushed before the rename, so the new
// contents survive a crash. Pass false for a best-effort cache that can be
// rebuilt (the session pointer, which GetLatestSnapshot self-heals via the
// scan), trading durability for one fewer fsync on the write path - a torn or
// lost pointer just sends the next lookup to the scan.
func atomicWriteFile(path string, data []byte, fsync bool) error {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return fmt.Errorf("create dir: %w", err)
	}
	f, err := os.CreateTemp(dir, filepath.Base(path)+".*.tmp")
	if err != nil {
		return fmt.Errorf("create temp: %w", err)
	}
	tmpName := f.Name()
	// Best-effort cleanup if anything fails before the rename succeeds.
	// Once renamed, the temp file no longer exists so Remove is a no-op.
	defer os.Remove(tmpName)

	if _, err := f.Write(data); err != nil {
		f.Close()
		return fmt.Errorf("write: %w", err)
	}
	if fsync {
		if err := f.Sync(); err != nil {
			f.Close()
			return fmt.Errorf("sync: %w", err)
		}
	}
	if err := f.Close(); err != nil {
		return fmt.Errorf("close: %w", err)
	}
	if err := os.Rename(tmpName, path); err != nil {
		return fmt.Errorf("rename: %w", err)
	}
	return nil
}

// pruneLocked enforces maxChain by walking the parentId chain back from the
// just-written snapshot and unlinking every row past the newest maxChain
// entries. Parents live in the same prefix directory, addressed directly by ID,
// so no scan is needed. A broken or cyclic chain stops the walk early (a visited
// set guards against cycles). Deletion is best-effort: a failed unlink leaves a
// stale row rather than failing the already-committed save. Caller holds s.mu
// and has checked maxChain > 0.
func (s *FileSessionStore[State]) pruneLocked(prefix string, tip *genkitx.SessionSnapshot[State]) {
	chain := []string{tip.SnapshotID}
	seen := map[string]bool{tip.SnapshotID: true}
	for cur := tip; cur.ParentID != "" && !seen[cur.ParentID]; {
		parent, err := s.readAt(s.pathFor(prefix, cur.ParentID))
		if err != nil || parent == nil {
			break
		}
		seen[cur.ParentID] = true
		chain = append(chain, cur.ParentID)
		cur = parent
	}
	for _, oldID := range chain[min(s.maxChain, len(chain)):] {
		_ = os.Remove(s.pathFor(prefix, oldID))
	}
}

// prefixDir returns the on-disk directory snapshots under prefix are stored in.
func (s *FileSessionStore[State]) prefixDir(prefix string) string {
	return filepath.Join(s.dir, prefix)
}

// pathFor returns the on-disk path for a snapshot ID under prefix. Both are
// assumed validated (by validateSnapshotID and sanitizePrefix).
func (s *FileSessionStore[State]) pathFor(prefix, snapshotID string) string {
	return filepath.Join(s.dir, prefix, snapshotID+".json")
}

// pointerPathFor returns the on-disk path of a session's pointer file under
// prefix. Both are assumed validated (by validateSessionID and sanitizePrefix),
// like pathFor.
func (s *FileSessionStore[State]) pointerPathFor(prefix, sessionID string) string {
	return filepath.Join(s.dir, prefix, pointersSubdir, sessionID+".json")
}

// loadPointerLocked reads and parses a session's pointer file. It returns nil
// when the pointer is absent (legacy store / never written) or the file is
// unreadable or corrupt - every case sends the caller to the scan fallback.
// Best-effort by design: the pointer can never make a by-session lookup fail
// where the scan-only baseline would have succeeded. Caller must hold s.mu.
func (s *FileSessionStore[State]) loadPointerLocked(prefix, sessionID string) *pointerDoc {
	data, err := os.ReadFile(s.pointerPathFor(prefix, sessionID))
	if err != nil {
		return nil
	}
	var doc pointerDoc
	if err := json.Unmarshal(data, &doc); err != nil {
		return nil
	}
	return &doc
}

// writePointerLocked atomically (re)writes a session's pointer to name
// snapshotID / createdAt. Best-effort: any write error is ignored, since
// GetLatestSnapshot self-heals the pointer via the scan. Caller must hold s.mu.
func (s *FileSessionStore[State]) writePointerLocked(prefix, sessionID, snapshotID string, createdAt time.Time) {
	data, err := json.MarshalIndent(&pointerDoc{
		CurrentSnapshotID: snapshotID,
		CurrentCreatedAt:  createdAt,
		UpdatedAt:         time.Now().UTC(),
	}, "", "  ")
	if err != nil {
		return
	}
	// No fsync: the pointer is a best-effort cache the scan rebuilds, so a
	// crash-lost write costs at most one extra scan, not correctness.
	_ = atomicWriteFile(s.pointerPathFor(prefix, sessionID), data, false)
}

// advancePointerLocked moves the session pointer to (snapshotID, createdAt) when
// that row sorts to the front of the session by (CreatedAt, snapshotID) - i.e.
// it is the new greatest-CreatedAt row, matching GetLatestSnapshot's contract. A
// backdated new row (created before the current pointer target) does not move
// the pointer; a missing or corrupt pointer is treated as "no pointer" and
// replaced. This mirrors the Firestore store's pointer-advance rule, keeping the
// two stores' by-session resolution behaviorally aligned. Caller must hold s.mu.
func (s *FileSessionStore[State]) advancePointerLocked(prefix, sessionID, snapshotID string, createdAt time.Time) {
	cur := s.loadPointerLocked(prefix, sessionID)
	sortsAhead := cur == nil ||
		createdAt.After(cur.CurrentCreatedAt) ||
		(createdAt.Equal(cur.CurrentCreatedAt) && snapshotID > cur.CurrentSnapshotID)
	if sortsAhead {
		s.writePointerLocked(prefix, sessionID, snapshotID, createdAt)
	}
}

// removeSub detaches a subscriber and closes its channel, dropping the
// snapshot's bookkeeping (and stopping the poller) once no subscribers remain.
func (s *FileSessionStore[State]) removeSub(snapshotID string, ch chan genkitx.SnapshotStatus) {
	s.mu.Lock()
	defer s.mu.Unlock()
	sub := s.subs[snapshotID]
	if sub == nil {
		return
	}
	i := slices.Index(sub.chans, ch)
	if i < 0 {
		return
	}
	sub.chans = slices.Delete(sub.chans, i, i+1)
	if len(sub.chans) == 0 {
		delete(s.subs, snapshotID)
	}
	if len(s.subs) == 0 {
		s.stopPollerLocked()
	}
	close(ch)
}

// endSubsLocked delivers a final status to every subscriber of snapshotID and
// closes their channels, dropping the snapshot's bookkeeping (and stopping the
// poller once no subscriptions remain). Used when the row is gone. Caller must
// hold s.mu.
func (s *FileSessionStore[State]) endSubsLocked(snapshotID string, status genkitx.SnapshotStatus) {
	sub := s.subs[snapshotID]
	if sub == nil {
		return
	}
	for _, ch := range sub.chans {
		coalesceSend(ch, status)
		close(ch)
	}
	delete(s.subs, snapshotID)
	if len(s.subs) == 0 {
		s.stopPollerLocked()
	}
}

// maybeNotifyLocked fans status out to snapshotID's subscribers, but only when
// it differs from the value they last saw. It is the shared dedup gate for both
// the in-process write path ([SaveSnapshot]) and the cross-process poller, so
// whichever observes a change first delivers it once and the other is a no-op.
// Caller must hold s.mu. A slow subscriber may miss intermediate values, but the
// latest is always delivered (see [coalesceSend]).
func (s *FileSessionStore[State]) maybeNotifyLocked(snapshotID string, status genkitx.SnapshotStatus) {
	sub := s.subs[snapshotID]
	if sub == nil || sub.last == status {
		return
	}
	sub.last = status
	for _, ch := range sub.chans {
		coalesceSend(ch, status)
	}
}

// startPollerLocked launches the background poller if it is not already running
// and polling is enabled. Caller must hold s.mu.
func (s *FileSessionStore[State]) startPollerLocked() {
	if s.pollCancel != nil || s.poll <= 0 {
		return
	}
	ctx, cancel := context.WithCancel(context.Background())
	s.pollCancel = cancel
	go s.pollLoop(ctx, s.poll)
}

// stopPollerLocked signals the poller to exit. Caller must hold s.mu. It does
// not wait: the goroutine observes the cancellation and returns promptly, and
// the shared dedup gate keeps a briefly-overlapping successor poller correct.
func (s *FileSessionStore[State]) stopPollerLocked() {
	if s.pollCancel == nil {
		return
	}
	s.pollCancel()
	s.pollCancel = nil
}

// pollLoop re-reads every subscribed snapshot on each tick until ctx is
// cancelled, delivering status changes written by other processes (or other
// store instances) sharing the directory - the only way such changes reach
// subscribers, since a cross-process write never runs this instance's
// in-process notification.
func (s *FileSessionStore[State]) pollLoop(ctx context.Context, interval time.Duration) {
	ticker := time.NewTicker(interval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			s.pollOnce()
		}
	}
}

// pollOnce re-reads each subscribed snapshot's file and delivers any status
// change through the shared dedup gate. It snapshots the subscription set under
// the lock, then reads each file under its own lock acquisition, so a tick never
// blocks a write for longer than a single file read and the read pairs
// atomically with the dedup check (ruling out delivering a status the file no
// longer holds). A read error is skipped; a vanished file means the row was
// deleted, which ends its subscriptions as aborted.
func (s *FileSessionStore[State]) pollOnce() {
	type target struct{ id, path string }
	s.mu.Lock()
	targets := make([]target, 0, len(s.subs))
	for id, sub := range s.subs {
		targets = append(targets, target{id: id, path: sub.path})
	}
	s.mu.Unlock()

	for _, t := range targets {
		s.mu.Lock()
		if snap, err := s.readAt(t.path); err == nil {
			if snap != nil {
				s.maybeNotifyLocked(t.id, snap.Status)
			} else {
				// Writes replace the file atomically, so a subscribed file that
				// is gone was deleted (possibly by another process).
				s.endSubsLocked(t.id, genkitx.SnapshotStatusAborted)
			}
		}
		s.mu.Unlock()
	}
}

// sanitizePrefix turns a raw prefix (which may contain "/" to nest
// subdirectories) into a cleaned relative path under the store root, rejecting
// any value that could escape it. Empty and separator-only inputs yield "".
func sanitizePrefix(raw string) (string, error) {
	if strings.Contains(raw, `\`) {
		return "", fmt.Errorf("FileSessionStore: path prefix %q must use '/' separators", raw)
	}
	var segs []string
	for _, seg := range strings.Split(raw, "/") {
		if seg == "" {
			continue // collapse empty segments (leading/trailing/double slash)
		}
		if err := validatePathSegment(seg); err != nil {
			return "", fmt.Errorf("FileSessionStore: invalid path prefix %q: %w", raw, err)
		}
		segs = append(segs, seg)
	}
	return filepath.Join(segs...), nil
}

// validateSnapshotID rejects IDs that would escape the store directory or
// collide with reserved filenames; the ID is used directly as a file name.
// UUIDs (the default produced by an empty id) pass trivially.
func validateSnapshotID(id string) error {
	if err := validatePathSegment(id); err != nil {
		return fmt.Errorf("FileSessionStore: invalid snapshot ID %q: %w", id, err)
	}
	return nil
}

// validateSessionID rejects session IDs that cannot serve as a safe on-disk path
// component, since each session's pointer file is named "<sessionID>.json". This
// holds the session ID to the same rule as snapshot IDs and prefixes; unlike the
// scan (which compares the session ID as a stored field), the pointer makes it a
// path, so an unchecked "../x" could escape the store. Framework-minted session
// IDs are UUIDs, which pass trivially.
func validateSessionID(id string) error {
	if err := validatePathSegment(id); err != nil {
		return fmt.Errorf("FileSessionStore: invalid session ID %q: %w", id, err)
	}
	return nil
}

// validatePathSegment rejects a value that cannot serve as a single on-disk path
// component without risking directory escape or hidden/reserved-name collisions.
func validatePathSegment(s string) error {
	if s == "" {
		return errors.New("empty")
	}
	if strings.ContainsAny(s, `/\`) || strings.Contains(s, "..") {
		return errors.New("contains path separators")
	}
	if strings.HasPrefix(s, ".") {
		return errors.New("must not start with '.'")
	}
	// Disallow NUL and control characters that some filesystems reject.
	for _, r := range s {
		if r < 0x20 {
			return errors.New("contains control characters")
		}
	}
	return nil
}
