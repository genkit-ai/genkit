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
	"flag"
	"testing"
	"time"

	"cloud.google.com/go/firestore"
	genkitx "genkit.dev/genkit/v2/exp"
	"genkit.dev/genkit/v2/status"
	"google.golang.org/api/iterator"
)

var (
	testStreamProjectID  = flag.String("test-stream-project-id", "", "GCP Project ID to use for stream manager tests")
	testStreamCollection = flag.String("test-stream-collection", "genkit-streams", "Firestore collection to use for stream manager tests")
)

/*
 * Pre-requisites to run this test:
 *
 * 1. **Option A - Use Firestore Emulator (Recommended for local development):**
 *    Start the Firestore emulator:
 *    ```bash
 *    export FIRESTORE_EMULATOR_HOST=127.0.0.1:8080
 *    gcloud emulators firestore start --host-port=127.0.0.1:8080
 *    ```
 *
 * 2. **Option B - Use a Real Firestore Database:**
 *    - Set up a Google Cloud project with Firestore enabled
 *    - Authenticate using:
 *      ```bash
 *      gcloud auth application-default login
 *      ```
 *
 * 3. **Running the Test:**
 *    ```bash
 *    go test -test-stream-project-id=<YOUR_PROJECT_ID> -test-stream-collection=genkit-streams
 *    ```
 */

func TestNewStreamManagerValidation(t *testing.T) {
	if _, err := NewStreamManager(nil, WithCollection("genkit-streams")); err == nil {
		t.Error("expected error for nil client")
	}
	client := &firestore.Client{}
	if _, err := NewStreamManager(client); err == nil {
		t.Error("expected error when collection is omitted")
	}
	if _, err := NewStreamManager(client, WithCollection("genkit-streams"), WithTimeout(0)); err == nil {
		t.Error("expected error for zero timeout")
	}
	sm, err := NewStreamManager(client, nil, WithCollection("genkit-streams"), nil)
	if err != nil {
		t.Fatalf("NewStreamManager with nil options: %v", err)
	}
	if sm.collection != "genkit-streams" {
		t.Errorf("collection = %q, want %q", sm.collection, "genkit-streams")
	}
}

type fakeDocUpdate struct {
	doc    *streamDocument
	exists bool
	err    error
}

type fakeDocIterator struct {
	ctx     context.Context
	updates <-chan fakeDocUpdate
	stopped chan struct{}
}

func (f *fakeDocIterator) Next() (*streamDocument, bool, error) {
	select {
	case u, ok := <-f.updates:
		if !ok {
			return nil, false, context.Canceled
		}
		return u.doc, u.exists, u.err
	case <-f.ctx.Done():
		return nil, false, f.ctx.Err()
	}
}

func (f *fakeDocIterator) Stop() {
	select {
	case <-f.stopped:
	default:
		close(f.stopped)
	}
}

func TestSubscribeStream_ReplayOverBufferCapacity(t *testing.T) {
	const totalChunks = streamBufferSize + 50
	entries := make([]streamEntry, 0, totalChunks+1)
	for i := range totalChunks {
		b, _ := json.Marshal(i)
		entries = append(entries, streamEntry{Type: streamEventChunk, Chunk: b})
	}
	doneOut := json.RawMessage(`"ok"`)
	entries = append(entries, streamEntry{Type: streamEventDone, Output: doneOut})

	updates := make(chan fakeDocUpdate, 1)
	updates <- fakeDocUpdate{doc: &streamDocument{Stream: entries}, exists: true}

	var capturedCtx context.Context
	stopped := make(chan struct{})
	ch, _ := subscribeStream(context.Background(), "big-stream", time.Second, func(snapCtx context.Context) streamDocIterator {
		capturedCtx = snapCtx
		return &fakeDocIterator{ctx: snapCtx, updates: updates, stopped: stopped}
	})

	var gotChunks int
	var gotDone json.RawMessage
	for ev := range ch {
		switch ev.Type {
		case genkitx.StreamEventChunk:
			gotChunks++
			if ev.Index != gotChunks {
				t.Fatalf("chunk index = %d, want %d", ev.Index, gotChunks)
			}
		case genkitx.StreamEventDone:
			gotDone = ev.Output
		case genkitx.StreamEventError:
			t.Fatalf("unexpected error event: %v", ev.Err)
		}
	}
	if gotChunks != totalChunks {
		t.Errorf("received %d chunks, want %d", gotChunks, totalChunks)
	}
	if string(gotDone) != string(doneOut) {
		t.Errorf("done output = %s, want %s", gotDone, doneOut)
	}
	// Normal completion must cancel snapCtx and stop the iterator without
	// requiring the caller to call unsubscribe.
	select {
	case <-stopped:
	case <-time.After(time.Second):
		t.Fatal("iterator was not stopped after Done")
	}
	if capturedCtx.Err() == nil {
		t.Error("snapshot context was not cancelled after Done")
	}
}

func TestSubscribeStream_UnsubscribeWhenBufferFullDoesNotDeadlock(t *testing.T) {
	entries := make([]streamEntry, streamBufferSize+10)
	for i := range entries {
		entries[i] = streamEntry{Type: streamEventChunk, Chunk: json.RawMessage(`"x"`)}
	}
	updates := make(chan fakeDocUpdate, 2)
	updates <- fakeDocUpdate{doc: &streamDocument{Stream: entries}, exists: true}

	stopped := make(chan struct{})
	ch, unsubscribe := subscribeStream(context.Background(), "full-stream", 20*time.Millisecond, func(snapCtx context.Context) streamDocIterator {
		return &fakeDocIterator{ctx: snapCtx, updates: updates, stopped: stopped}
	})

	// Wait until the buffer is full and the timeout has elapsed while blocked.
	deadline := time.After(time.Second)
	for len(ch) < streamBufferSize {
		select {
		case <-deadline:
			t.Fatalf("buffer only filled to %d/%d", len(ch), streamBufferSize)
		default:
			time.Sleep(time.Millisecond)
		}
	}
	time.Sleep(40 * time.Millisecond)

	unsubDone := make(chan struct{})
	go func() {
		unsubscribe()
		close(unsubDone)
	}()
	select {
	case <-unsubDone:
	case <-time.After(time.Second):
		t.Fatal("unsubscribe deadlocked when channel buffer was full")
	}
	select {
	case <-stopped:
	case <-time.After(time.Second):
		t.Fatal("subscriber goroutine did not exit after unsubscribe")
	}
	// Drain buffered events and verify ch closes.
	for range ch {
	}
}

func TestSubscribeStream_TimeoutAndErrorPublicness(t *testing.T) {
	t.Run("timeout emits public DEADLINE_EXCEEDED and cancels context", func(t *testing.T) {
		updates := make(chan fakeDocUpdate)
		var capturedCtx context.Context
		stopped := make(chan struct{})
		ch, _ := subscribeStream(context.Background(), "idle", 25*time.Millisecond, func(snapCtx context.Context) streamDocIterator {
			capturedCtx = snapCtx
			return &fakeDocIterator{ctx: snapCtx, updates: updates, stopped: stopped}
		})

		select {
		case ev, ok := <-ch:
			if !ok {
				t.Fatal("channel closed without timeout error")
			}
			if ev.Type != genkitx.StreamEventError {
				t.Fatalf("event type = %v, want StreamEventError", ev.Type)
			}
			se, ok := ev.Err.(*status.Error)
			if !ok || !se.Public || se.Status != status.DeadlineExceeded {
				t.Fatalf("err = %v, want public DEADLINE_EXCEEDED", ev.Err)
			}
		case <-time.After(time.Second):
			t.Fatal("timed out waiting for stream timeout")
		}
		select {
		case <-stopped:
		case <-time.After(time.Second):
			t.Fatal("iterator was not stopped after timeout")
		}
		if capturedCtx.Err() == nil {
			t.Error("snapshot context was not cancelled after timeout")
		}
	})

	t.Run("error event preserves Public flag", func(t *testing.T) {
		for _, tc := range []struct {
			name   string
			public bool
		}{
			{"public error", true},
			{"internal error", false},
		} {
			t.Run(tc.name, func(t *testing.T) {
				updates := make(chan fakeDocUpdate, 1)
				updates <- fakeDocUpdate{
					doc: &streamDocument{
						Stream: []streamEntry{{
							Type: streamEventError,
							Err: &streamError{
								Status:  string(status.InvalidArgument),
								Message: "detail",
								Public:  tc.public,
							},
						}},
					},
					exists: true,
				}
				var capturedCtx context.Context
				ch, _ := subscribeStream(context.Background(), "err-stream", time.Second, func(snapCtx context.Context) streamDocIterator {
					capturedCtx = snapCtx
					return &fakeDocIterator{ctx: snapCtx, updates: updates, stopped: make(chan struct{})}
				})

				ev := <-ch
				se, ok := ev.Err.(*status.Error)
				if !ok {
					t.Fatalf("err = %T (%v), want *status.Error", ev.Err, ev.Err)
				}
				if se.Public != tc.public {
					t.Errorf("Public = %v, want %v", se.Public, tc.public)
				}
				if se.Status != status.InvalidArgument {
					t.Errorf("Status = %v, want INVALID_ARGUMENT", se.Status)
				}
				for range ch {
				}
				if capturedCtx.Err() == nil {
					t.Error("snapshot context was not cancelled after Error")
				}
			})
		}
	})
}

func skipIfNoFirestore(t *testing.T) {
	if *testStreamProjectID == "" {
		t.Skip("Skipping test: -test-stream-project-id flag not provided")
	}
}

func setupTestStreamManager(t *testing.T) (*StreamManager, *firestore.Client, func()) {
	skipIfNoFirestore(t)

	ctx := context.Background()
	client, err := firestore.NewClient(ctx, *testStreamProjectID)
	if err != nil {
		t.Fatalf("Failed to create Firestore client: %v", err)
	}
	t.Cleanup(func() { client.Close() })

	manager, err := NewStreamManager(client,
		WithCollection(*testStreamCollection),
	)
	if err != nil {
		t.Fatalf("Failed to create stream manager: %v", err)
	}

	cleanup := func() {
		deleteStreamCollection(ctx, client, *testStreamCollection, t)
	}

	return manager, client, cleanup
}

func deleteStreamCollection(ctx context.Context, client *firestore.Client, collectionName string, t *testing.T) {
	iter := client.Collection(collectionName).Documents(ctx)
	for {
		doc, err := iter.Next()
		if err == iterator.Done {
			break
		}
		if err != nil {
			t.Logf("Failed to iterate documents for deletion: %v", err)
			return
		}
		_, err = doc.Ref.Delete(ctx)
		if err != nil {
			t.Logf("Failed to delete document %s: %v", doc.Ref.ID, err)
		}
	}
}

func TestStreamManager_OpenDuplicateFails(t *testing.T) {
	manager, _, cleanup := setupTestStreamManager(t)
	defer cleanup()

	ctx := context.Background()
	streamID := "test-stream-dup"

	_, err := manager.Open(ctx, streamID)
	if err != nil {
		t.Fatalf("First Open failed: %v", err)
	}

	_, err = manager.Open(ctx, streamID)
	if err == nil {
		t.Fatal("Expected error when opening duplicate stream")
	}

	publicErr, ok := err.(*status.Error)
	if !ok || !publicErr.Public {
		t.Fatalf("Expected a public *status.Error, got %T: %v", err, err)
	}
	if publicErr.Status != status.AlreadyExists {
		t.Errorf("Expected ALREADY_EXISTS error, got %v", publicErr.Status)
	}
}

func TestStreamManager_OpenAndWrite(t *testing.T) {
	manager, client, cleanup := setupTestStreamManager(t)
	defer cleanup()

	ctx := context.Background()
	streamID := "test-stream-open-write"

	stream, err := manager.Open(ctx, streamID)
	if err != nil {
		t.Fatalf("Failed to open stream: %v", err)
	}

	chunk1, _ := json.Marshal(map[string]string{"foo": "bar"})
	chunk2, _ := json.Marshal(map[string]string{"bar": "baz"})

	if err := stream.Write(ctx, chunk1); err != nil {
		t.Fatalf("Failed to write chunk 1: %v", err)
	}
	if err := stream.Write(ctx, chunk2); err != nil {
		t.Fatalf("Failed to write chunk 2: %v", err)
	}

	snapshot, err := client.Collection(*testStreamCollection).Doc(streamID).Get(ctx)
	if err != nil {
		t.Fatalf("Failed to get document: %v", err)
	}

	data := snapshot.Data()
	streamArr, ok := data["stream"].([]interface{})
	if !ok {
		t.Fatalf("Expected stream array, got %T", data["stream"])
	}

	if len(streamArr) != 2 {
		t.Errorf("Expected 2 stream entries, got %d", len(streamArr))
	}

	entry0, _ := streamArr[0].(map[string]interface{})
	if entry0["type"] != streamEventChunk {
		t.Errorf("Expected type 'chunk', got %v", entry0["type"])
	}
	if entry0["uuid"] == nil || entry0["uuid"] == "" {
		t.Error("Expected uuid to be set for chunk")
	}

	if data["expiresAt"] == nil {
		t.Error("Expected expiresAt to be set on open (for abandoned stream cleanup)")
	}
}

func TestStreamManager_PreserveDuplicateChunks(t *testing.T) {
	manager, client, cleanup := setupTestStreamManager(t)
	defer cleanup()

	ctx := context.Background()
	streamID := "test-stream-dupes"

	stream, err := manager.Open(ctx, streamID)
	if err != nil {
		t.Fatalf("Failed to open stream: %v", err)
	}

	chunk, _ := json.Marshal(map[string]string{"foo": "bar"})

	if err := stream.Write(ctx, chunk); err != nil {
		t.Fatalf("Failed to write chunk 1: %v", err)
	}
	if err := stream.Write(ctx, chunk); err != nil {
		t.Fatalf("Failed to write chunk 2: %v", err)
	}

	snapshot, err := client.Collection(*testStreamCollection).Doc(streamID).Get(ctx)
	if err != nil {
		t.Fatalf("Failed to get document: %v", err)
	}

	data := snapshot.Data()
	streamArr, _ := data["stream"].([]interface{})

	if len(streamArr) != 2 {
		t.Errorf("Expected 2 stream entries (duplicates should be preserved), got %d", len(streamArr))
	}

	entry0, _ := streamArr[0].(map[string]interface{})
	entry1, _ := streamArr[1].(map[string]interface{})
	if entry0["uuid"] == entry1["uuid"] {
		t.Error("UUIDs should be different for duplicate chunks")
	}
}

func TestStreamManager_Done(t *testing.T) {
	manager, client, cleanup := setupTestStreamManager(t)
	defer cleanup()

	ctx := context.Background()
	streamID := "test-stream-done"

	stream, err := manager.Open(ctx, streamID)
	if err != nil {
		t.Fatalf("Failed to open stream: %v", err)
	}

	output, _ := json.Marshal(map[string]string{"result": "success"})
	if err := stream.Done(ctx, output); err != nil {
		t.Fatalf("Failed to mark stream done: %v", err)
	}

	snapshot, err := client.Collection(*testStreamCollection).Doc(streamID).Get(ctx)
	if err != nil {
		t.Fatalf("Failed to get document: %v", err)
	}

	data := snapshot.Data()
	streamArr, _ := data["stream"].([]interface{})

	if len(streamArr) != 1 {
		t.Errorf("Expected 1 stream entry, got %d", len(streamArr))
	}

	entry, _ := streamArr[0].(map[string]interface{})
	if entry["type"] != streamEventDone {
		t.Errorf("Expected type 'done', got %v", entry["type"])
	}

	if data["expiresAt"] == nil {
		t.Error("Expected expiresAt to be set after done")
	}
}

func TestStreamManager_Error(t *testing.T) {
	manager, client, cleanup := setupTestStreamManager(t)
	defer cleanup()

	ctx := context.Background()
	streamID := "test-stream-error"

	stream, err := manager.Open(ctx, streamID)
	if err != nil {
		t.Fatalf("Failed to open stream: %v", err)
	}

	testError := errors.New("test error message")
	if err := stream.Error(ctx, testError); err != nil {
		t.Fatalf("Failed to mark stream error: %v", err)
	}

	snapshot, err := client.Collection(*testStreamCollection).Doc(streamID).Get(ctx)
	if err != nil {
		t.Fatalf("Failed to get document: %v", err)
	}

	data := snapshot.Data()
	streamArr, _ := data["stream"].([]interface{})

	if len(streamArr) != 1 {
		t.Errorf("Expected 1 stream entry, got %d", len(streamArr))
	}

	entry, _ := streamArr[0].(map[string]interface{})
	if entry["type"] != streamEventError {
		t.Errorf("Expected type 'error', got %v", entry["type"])
	}

	errData, _ := entry["err"].(map[string]interface{})
	if errData["message"] != "test error message" {
		t.Errorf("Expected error message 'test error message', got %v", errData["message"])
	}
	if errData["status"] != string(status.Unknown) {
		t.Errorf("Expected status UNKNOWN for plain error, got %v", errData["status"])
	}

	if data["expiresAt"] == nil {
		t.Error("Expected expiresAt to be set after error")
	}
}

func TestStreamManager_ErrorStatusPreserved(t *testing.T) {
	manager, client, cleanup := setupTestStreamManager(t)
	defer cleanup()

	ctx := context.Background()
	streamID := "test-stream-error-status"

	stream, err := manager.Open(ctx, streamID)
	if err != nil {
		t.Fatalf("Failed to open stream: %v", err)
	}

	testError := status.PublicErrorf(status.ErrInvalidArgument, "invalid input")
	if err := stream.Error(ctx, testError); err != nil {
		t.Fatalf("Failed to mark stream error: %v", err)
	}

	snapshot, err := client.Collection(*testStreamCollection).Doc(streamID).Get(ctx)
	if err != nil {
		t.Fatalf("Failed to get document: %v", err)
	}

	data := snapshot.Data()
	streamArr, _ := data["stream"].([]interface{})
	entry, _ := streamArr[0].(map[string]interface{})
	errData, _ := entry["err"].(map[string]interface{})

	if errData["status"] != string(status.InvalidArgument) {
		t.Errorf("Expected status INVALID_ARGUMENT, got %v", errData["status"])
	}
	if errData["message"] != "invalid input" {
		t.Errorf("Expected message 'invalid input', got %v", errData["message"])
	}
}

func TestStreamManager_Subscribe(t *testing.T) {
	manager, client, cleanup := setupTestStreamManager(t)
	defer cleanup()

	ctx := context.Background()
	streamID := "test-stream-subscribe"

	chunk1, _ := json.Marshal(map[string]string{"foo": "bar"})
	chunk2, _ := json.Marshal(map[string]string{"bar": "baz"})
	output, _ := json.Marshal(map[string]string{"result": "success"})

	_, err := client.Collection(*testStreamCollection).Doc(streamID).Set(ctx, map[string]interface{}{
		"stream": []map[string]interface{}{
			{"type": "chunk", "chunk": chunk1, "uuid": "uuid1"},
			{"type": "chunk", "chunk": chunk2, "uuid": "uuid2"},
			{"type": "done", "output": output},
		},
		"createdAt": time.Now(),
		"updatedAt": time.Now(),
	})
	if err != nil {
		t.Fatalf("Failed to create test document: %v", err)
	}

	ch, unsubscribe, err := manager.Subscribe(ctx, streamID)
	if err != nil {
		t.Fatalf("Failed to subscribe: %v", err)
	}
	defer unsubscribe()

	var chunks []json.RawMessage
	var finalOutput json.RawMessage
	timeout := time.After(5 * time.Second)

	for {
		select {
		case event, ok := <-ch:
			if !ok {
				goto verify
			}
			switch event.Type {
			case genkitx.StreamEventChunk:
				chunks = append(chunks, event.Chunk)
			case genkitx.StreamEventDone:
				finalOutput = event.Output
				goto verify
			case genkitx.StreamEventError:
				t.Fatalf("Unexpected error: %v", event.Err)
			}
		case <-timeout:
			t.Fatal("Timeout waiting for stream events")
		}
	}

verify:
	if len(chunks) != 2 {
		t.Errorf("Expected 2 chunks, got %d", len(chunks))
	}
	if finalOutput == nil {
		t.Error("Expected final output")
	}
}

func TestStreamManager_SubscribeErrorStatusPreserved(t *testing.T) {
	manager, client, cleanup := setupTestStreamManager(t)
	defer cleanup()

	ctx := context.Background()
	streamID := "test-stream-sub-error-status"

	_, err := client.Collection(*testStreamCollection).Doc(streamID).Set(ctx, map[string]interface{}{
		"stream": []map[string]interface{}{
			{"type": "error", "err": map[string]interface{}{
				"status":  string(status.InvalidArgument),
				"message": "bad input",
				"public":  true,
			}},
		},
		"createdAt": time.Now(),
		"updatedAt": time.Now(),
	})
	if err != nil {
		t.Fatalf("Failed to create test document: %v", err)
	}

	ch, unsubscribe, err := manager.Subscribe(ctx, streamID)
	if err != nil {
		t.Fatalf("Failed to subscribe: %v", err)
	}
	defer unsubscribe()

	timeout := time.After(5 * time.Second)
	select {
	case event, ok := <-ch:
		if !ok {
			t.Fatal("Channel closed unexpectedly")
		}
		if event.Type != genkitx.StreamEventError {
			t.Fatalf("Expected error event, got %v", event.Type)
		}
		publicErr, ok := event.Err.(*status.Error)
		if !ok || !publicErr.Public {
			t.Fatalf("Expected a public *status.Error, got %T: %v", event.Err, event.Err)
		}
		if publicErr.Status != status.InvalidArgument {
			t.Errorf("Expected INVALID_ARGUMENT status, got %v", publicErr.Status)
		}
	case <-timeout:
		t.Fatal("Timeout waiting for error event")
	}
}

func TestStreamManager_SubscribeNotFound(t *testing.T) {
	manager, _, cleanup := setupTestStreamManager(t)
	defer cleanup()

	ctx := context.Background()
	_, _, err := manager.Subscribe(ctx, "non-existent-stream")
	if err == nil {
		t.Fatal("Expected error for non-existent stream")
	}

	publicErr, ok := err.(*status.Error)
	if !ok || !publicErr.Public {
		t.Fatalf("Expected a public *status.Error, got %T: %v", err, err)
	}
	if publicErr.Status != status.NotFound {
		t.Errorf("Expected NOT_FOUND error, got %v", publicErr.Status)
	}
}

func TestStreamManager_Timeout(t *testing.T) {
	skipIfNoFirestore(t)

	ctx := context.Background()
	client, err := firestore.NewClient(ctx, *testStreamProjectID)
	if err != nil {
		t.Fatalf("Failed to create Firestore client: %v", err)
	}
	t.Cleanup(func() { client.Close() })
	defer deleteStreamCollection(ctx, client, *testStreamCollection, t)

	manager, err := NewStreamManager(client,
		WithCollection(*testStreamCollection),
		WithTimeout(100*time.Millisecond),
	)
	if err != nil {
		t.Fatalf("Failed to create stream manager: %v", err)
	}

	streamID := "test-stream-timeout"

	_, err = manager.Open(ctx, streamID)
	if err != nil {
		t.Fatalf("Failed to open stream: %v", err)
	}

	ch, _, err := manager.Subscribe(ctx, streamID)
	if err != nil {
		t.Fatalf("Failed to subscribe: %v", err)
	}

	timeout := time.After(2 * time.Second)
	for {
		select {
		case event, ok := <-ch:
			if !ok {
				t.Fatal("Channel closed without timeout error")
				return
			}
			if event.Type == genkitx.StreamEventError {
				publicErr, ok := event.Err.(*status.Error)
				if !ok || !publicErr.Public {
					t.Fatalf("Expected a public *status.Error, got %T: %v", event.Err, event.Err)
				}
				if publicErr.Status != status.DeadlineExceeded {
					t.Errorf("Expected DEADLINE_EXCEEDED, got %v", publicErr.Status)
				}
				return
			}
		case <-timeout:
			t.Fatal("Test timeout - stream timeout didn't trigger")
		}
	}
}

func TestStreamManager_WriteAfterClose(t *testing.T) {
	manager, _, cleanup := setupTestStreamManager(t)
	defer cleanup()

	ctx := context.Background()
	streamID := "test-stream-write-after-close"

	stream, err := manager.Open(ctx, streamID)
	if err != nil {
		t.Fatalf("Failed to open stream: %v", err)
	}

	if err := stream.Close(); err != nil {
		t.Fatalf("Failed to close stream: %v", err)
	}

	chunk, _ := json.Marshal(map[string]string{"foo": "bar"})
	err = stream.Write(ctx, chunk)
	if err == nil {
		t.Fatal("Expected error when writing after close")
	}

	publicErr, ok := err.(*status.Error)
	if !ok || !publicErr.Public {
		t.Fatalf("Expected a public *status.Error, got %T: %v", err, err)
	}
	if publicErr.Status != status.FailedPrecondition {
		t.Errorf("Expected FAILED_PRECONDITION, got %v", publicErr.Status)
	}
}
