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

package firestorex

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"time"

	"cloud.google.com/go/firestore"
	"github.com/google/uuid"
	"google.golang.org/grpc/codes"
	grpcstatus "google.golang.org/grpc/status"

	genkitx "genkit.dev/genkit/v2/exp"
	"genkit.dev/genkit/v2/status"
)

const (
	streamBufferSize = 100
	streamEventChunk = "chunk"
	streamEventDone  = "done"
	streamEventError = "error"
)

var _ genkitx.StreamManager = (*StreamManager)(nil)

// StreamManager implements [genkitx.StreamManager] using Cloud Firestore as the
// backend. Stream state is persisted in Firestore documents, allowing streams
// to survive server restarts and be accessible across multiple instances.
type StreamManager struct {
	client     *firestore.Client
	collection string
	timeout    time.Duration
	ttl        time.Duration
}

// streamDocument represents the structure of a stream document in Firestore.
type streamDocument struct {
	Stream    []streamEntry `firestore:"stream"`
	CreatedAt time.Time     `firestore:"createdAt"`
	UpdatedAt time.Time     `firestore:"updatedAt"`
	ExpiresAt *time.Time    `firestore:"expiresAt,omitempty"`
}

// streamEntry represents a single entry in the stream array.
//
// Chunk and Output are []byte rather than json.RawMessage: Firestore stores
// either as a Bytes value, but its decoder only sets a Bytes value back into a
// plain []byte field (decoding into the named json.RawMessage type fails with
// "cannot set type json.RawMessage to bytes"). The json.RawMessage values from
// the StreamInput API assign to and from []byte without conversion.
type streamEntry struct {
	Type   string       `firestore:"type"`
	Chunk  []byte       `firestore:"chunk,omitempty"`
	Output []byte       `firestore:"output,omitempty"`
	Err    *streamError `firestore:"err,omitempty"`
	UUID   string       `firestore:"uuid,omitempty"`
}

// streamError represents a serializable error for Firestore storage.
type streamError struct {
	Status  string `firestore:"status"`
	Message string `firestore:"message"`
	// Public records whether Message was safe to return to a client. Without
	// it, a subscriber resuming the stream would have to guess, and treating
	// every persisted message as public would let an internal failure from the
	// producing process reach a client by round-tripping through Firestore.
	// Absent on documents written before this field existed, which decodes to
	// false: the safe default.
	Public bool `firestore:"public,omitempty"`
}

// NewStreamManager creates a [StreamManager] for durable streaming using the
// provided Firestore client. The caller owns client and is responsible for
// closing it when done.
func NewStreamManager(client *firestore.Client, opts ...StreamManagerOption) (*StreamManager, error) {
	if client == nil {
		return nil, errors.New("firestorex.NewStreamManager: a Firestore client is required")
	}
	streamOpts := &streamManagerOptions{}
	for _, opt := range opts {
		if opt == nil {
			continue
		}
		if err := opt.applyStreamManager(streamOpts); err != nil {
			return nil, fmt.Errorf("firestorex.NewStreamManager: error applying options: %w", err)
		}
	}
	if streamOpts.collection == "" {
		return nil, errors.New("firestorex.NewStreamManager: Collection name is required.\n" +
			"  Specify the Firestore collection where stream documents will be stored:\n" +
			"    firestorex.NewStreamManager(client, firestorex.WithCollection(\"genkit-streams\"))")
	}
	if streamOpts.timeout == 0 {
		streamOpts.timeout = defaultTimeout
	}
	if streamOpts.ttl == 0 {
		streamOpts.ttl = DefaultTTL
	}

	return &StreamManager{
		client:     client,
		collection: streamOpts.collection,
		timeout:    streamOpts.timeout,
		ttl:        streamOpts.ttl,
	}, nil
}

// Open creates a new stream for writing.
// Returns ALREADY_EXISTS error if a stream with the given ID already exists.
func (m *StreamManager) Open(ctx context.Context, streamID string) (genkitx.StreamInput, error) {
	ctx = withAttribution(ctx)
	docRef := m.client.Collection(m.collection).Doc(streamID)
	now := time.Now()
	expiresAt := now.Add(m.timeout + m.ttl)
	_, err := docRef.Create(ctx, streamDocument{
		Stream:    []streamEntry{},
		CreatedAt: now,
		UpdatedAt: now,
		ExpiresAt: &expiresAt,
	})
	if err != nil {
		if grpcstatus.Code(err) == codes.AlreadyExists {
			return nil, status.PublicErrorf(genkitx.ErrStreamAlreadyExists, "stream already exists")
		}
		return nil, err
	}
	return &firestoreStreamInput{
		manager:  m,
		streamID: streamID,
		docRef:   docRef,
	}, nil
}

// Subscribe subscribes to an existing stream.
func (m *StreamManager) Subscribe(ctx context.Context, streamID string) (<-chan genkitx.StreamEvent, func(), error) {
	ctx = withAttribution(ctx)
	docRef := m.client.Collection(m.collection).Doc(streamID)

	snapshot, err := docRef.Get(ctx)
	if err != nil {
		if isNotFound(err) {
			return nil, nil, status.PublicErrorf(genkitx.ErrStreamNotFound, "stream not found")
		}
		return nil, nil, err
	}
	if !snapshot.Exists() {
		return nil, nil, status.PublicErrorf(genkitx.ErrStreamNotFound, "stream not found")
	}

	ch, unsubscribe := subscribeStream(ctx, streamID, m.timeout, func(snapCtx context.Context) streamDocIterator {
		return firestoreDocIterator{it: docRef.Snapshots(snapCtx)}
	})
	return ch, unsubscribe, nil
}

// streamDocIterator yields successive snapshots of a Firestore stream document.
type streamDocIterator interface {
	Next() (*streamDocument, bool, error)
	Stop()
}

type firestoreDocIterator struct {
	it *firestore.DocumentSnapshotIterator
}

func (f firestoreDocIterator) Next() (*streamDocument, bool, error) {
	snap, err := f.it.Next()
	if err != nil {
		return nil, false, err
	}
	if !snap.Exists() {
		return nil, false, nil
	}
	var doc streamDocument
	if err := snap.DataTo(&doc); err != nil {
		return nil, false, err
	}
	return &doc, true, nil
}

func (f firestoreDocIterator) Stop() {
	f.it.Stop()
}

// subscribeStream owns the event channel and streams entries from openIter
// until the stream ends, times out, fails, or the caller unsubscribes.
func subscribeStream(
	ctx context.Context,
	streamID string,
	timeout time.Duration,
	openIter func(context.Context) streamDocIterator,
) (<-chan genkitx.StreamEvent, func()) {
	ch := make(chan genkitx.StreamEvent, streamBufferSize)
	unsubCtx, cancelUnsub := context.WithCancel(ctx)
	snapCtx, cancelSnap := context.WithCancel(unsubCtx)

	send := func(ev genkitx.StreamEvent) bool {
		select {
		case ch <- ev:
			return true
		case <-unsubCtx.Done():
			return false
		}
	}

	go func() {
		defer close(ch)
		defer cancelUnsub()
		defer cancelSnap()

		if unsubCtx.Err() != nil {
			return
		}

		var timedOut atomic.Bool
		timer := time.AfterFunc(timeout, func() {
			timedOut.Store(true)
			cancelSnap()
		})
		defer timer.Stop()

		snapshots := openIter(snapCtx)
		defer snapshots.Stop()

		lastIndex := -1
		chunkIndex := 0

		for {
			doc, exists, err := snapshots.Next()
			timer.Stop()
			if err != nil {
				if unsubCtx.Err() != nil {
					return
				}
				if timedOut.Load() && snapCtx.Err() != nil {
					send(genkitx.StreamEvent{
						Type: genkitx.StreamEventError,
						Err:  status.PublicErrorf(genkitx.ErrStreamTimeout, "stream %q timed out", streamID),
					})
					return
				}
				send(genkitx.StreamEvent{
					Type: genkitx.StreamEventError,
					Err:  err,
				})
				return
			}

			if exists {
				for i := lastIndex + 1; i < len(doc.Stream); i++ {
					entry := doc.Stream[i]
					switch entry.Type {
					case streamEventChunk:
						chunkIndex++
						if !send(genkitx.StreamEvent{
							Type:  genkitx.StreamEventChunk,
							Index: chunkIndex,
							Chunk: entry.Chunk,
						}) {
							return
						}
					case streamEventDone:
						send(genkitx.StreamEvent{
							Type:   genkitx.StreamEventDone,
							Output: entry.Output,
						})
						return
					case streamEventError:
						send(genkitx.StreamEvent{
							Type: genkitx.StreamEventError,
							Err:  rebuildStreamError(entry.Err),
						})
						return
					}
				}
				lastIndex = len(doc.Stream) - 1
			}

			if unsubCtx.Err() != nil {
				return
			}
			timer.Reset(timeout)
		}
	}()

	return ch, cancelUnsub
}

// rebuildStreamError reconstructs a status error with the publicness recorded
// by the producer, so an internal failure never becomes public through storage.
func rebuildStreamError(entry *streamError) error {
	errStatus := status.Unknown
	var errMsg string
	var errPublic bool
	if entry != nil {
		errMsg = entry.Message
		errPublic = entry.Public
		if entry.Status != "" {
			errStatus = status.Name(entry.Status)
		}
	}
	rebuild := status.Errorf
	if errPublic {
		rebuild = status.PublicErrorf
	}
	return rebuild(status.Base(errStatus), "%s", errMsg)
}

// isNotFound checks if the error is a not found error.
func isNotFound(err error) bool {
	if err == nil {
		return false
	}
	if grpcErr, ok := grpcstatus.FromError(err); ok {
		return grpcErr.Code() == codes.NotFound
	}
	return false
}

// firestoreStreamInput implements genkitx.StreamInput for Firestore.
type firestoreStreamInput struct {
	manager  *StreamManager
	streamID string
	docRef   *firestore.DocumentRef
	closed   bool
	mu       sync.Mutex
}

func (s *firestoreStreamInput) Write(ctx context.Context, chunk json.RawMessage) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.closed {
		return status.PublicErrorf(genkitx.ErrStreamWriterClosed, "stream writer is closed")
	}

	_, err := s.docRef.Update(withAttribution(ctx), []firestore.Update{
		{
			Path: "stream",
			Value: firestore.ArrayUnion(streamEntry{
				Type:  streamEventChunk,
				Chunk: chunk,
				UUID:  uuid.New().String(),
			}),
		},
		{
			Path:  "updatedAt",
			Value: firestore.ServerTimestamp,
		},
	})
	return err
}

func (s *firestoreStreamInput) Done(ctx context.Context, output json.RawMessage) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.closed {
		return status.PublicErrorf(genkitx.ErrStreamWriterClosed, "stream writer is closed")
	}
	s.closed = true

	expiresAt := time.Now().Add(s.manager.ttl)
	_, err := s.docRef.Update(withAttribution(ctx), []firestore.Update{
		{
			Path: "stream",
			Value: firestore.ArrayUnion(streamEntry{
				Type:   streamEventDone,
				Output: output,
			}),
		},
		{
			Path:  "updatedAt",
			Value: firestore.ServerTimestamp,
		},
		{
			Path:  "expiresAt",
			Value: expiresAt,
		},
	})
	return err
}

func (s *firestoreStreamInput) Error(ctx context.Context, err error) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.closed {
		return status.PublicErrorf(genkitx.ErrStreamWriterClosed, "stream writer is closed")
	}
	s.closed = true

	// For a non-public error, persist the full text: Firestore is the
	// developer's own store, the message is worth having for diagnosis, and
	// Public=false keeps it from subscribers. For a public error, persist
	// exactly the message PublicMessage cleared for clients, so an internal
	// wrapper prefix around a public error cannot ride along and be replayed
	// to a subscriber as public.
	msg, public := status.PublicMessage(err)
	if !public {
		msg = err.Error()
	}
	streamErr := &streamError{
		Status:  string(status.Of(err)),
		Message: msg,
		Public:  public,
	}

	expiresAt := time.Now().Add(s.manager.ttl)
	_, updateErr := s.docRef.Update(withAttribution(ctx), []firestore.Update{
		{
			Path: "stream",
			Value: firestore.ArrayUnion(streamEntry{
				Type: streamEventError,
				Err:  streamErr,
			}),
		},
		{
			Path:  "updatedAt",
			Value: firestore.ServerTimestamp,
		},
		{
			Path:  "expiresAt",
			Value: expiresAt,
		},
	})
	return updateErr
}

func (s *firestoreStreamInput) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.closed = true
	return nil
}
