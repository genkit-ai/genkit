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

package firestorex

import (
	"context"
	"net"
	"strings"
	"testing"

	"cloud.google.com/go/firestore"
	"genkit.dev/genkit/v2"
	"google.golang.org/api/option"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/metadata"
	grpcstatus "google.golang.org/grpc/status"
)

func newMetadataRecordingClient(t *testing.T) (*firestore.Client, <-chan metadata.MD) {
	t.Helper()
	// With the emulator, Firestore dials its own connection directly.
	t.Setenv("FIRESTORE_EMULATOR_HOST", "")

	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	mdc := make(chan metadata.MD, 1)
	srv := grpc.NewServer(grpc.UnknownServiceHandler(func(_ any, stream grpc.ServerStream) error {
		md, _ := metadata.FromIncomingContext(stream.Context())
		select {
		case mdc <- md:
		default:
		}
		return grpcstatus.Error(codes.PermissionDenied, "recorded by test")
	}))
	go srv.Serve(lis)
	t.Cleanup(srv.Stop)

	client, err := firestore.NewClient(context.Background(), "test-project",
		option.WithEndpoint(lis.Addr().String()),
		option.WithoutAuthentication(),
		option.WithGRPCDialOption(grpc.WithTransportCredentials(insecure.NewCredentials())),
	)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { client.Close() })
	return client, mdc
}

func assertGenkitAttribution(t *testing.T, md metadata.MD) {
	t.Helper()
	header := strings.Join(md.Get("x-goog-api-client"), " ")
	wantGenkit := "genkit-go/" + genkit.Version()
	if !strings.Contains(header, wantGenkit) {
		t.Errorf("x-goog-api-client = %q, want token %q", header, wantGenkit)
	}
	if !strings.Contains(header, "gccl/") {
		t.Errorf("x-goog-api-client = %q, want Firestore gccl/ token preserved", header)
	}
}

func TestSessionStoreAttribution(t *testing.T) {
	t.Run("GetSnapshotMetadata", func(t *testing.T) {
		client, mdc := newMetadataRecordingClient(t)
		store, err := NewSessionStore[testState](client)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := store.GetSnapshotMetadata(context.Background(), "snap-1"); err == nil {
			t.Fatal("expected PermissionDenied error from recording server")
		}
		assertGenkitAttribution(t, <-mdc)
	})

	t.Run("GetSnapshot transaction", func(t *testing.T) {
		client, mdc := newMetadataRecordingClient(t)
		store, err := NewSessionStore[testState](client)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := store.GetSnapshot(context.Background(), "snap-1"); err == nil {
			t.Fatal("expected PermissionDenied error from recording server")
		}
		assertGenkitAttribution(t, <-mdc)
	})
}

func TestStreamManagerAttribution(t *testing.T) {
	t.Run("Open", func(t *testing.T) {
		client, mdc := newMetadataRecordingClient(t)
		sm, err := NewStreamManager(client, WithCollection("genkit-streams"))
		if err != nil {
			t.Fatal(err)
		}
		if _, err := sm.Open(context.Background(), "stream-1"); err == nil {
			t.Fatal("expected PermissionDenied error from recording server")
		}
		assertGenkitAttribution(t, <-mdc)
	})

	t.Run("Subscribe", func(t *testing.T) {
		client, mdc := newMetadataRecordingClient(t)
		sm, err := NewStreamManager(client, WithCollection("genkit-streams"))
		if err != nil {
			t.Fatal(err)
		}
		if _, _, err := sm.Subscribe(context.Background(), "stream-1"); err == nil {
			t.Fatal("expected PermissionDenied error from recording server")
		}
		assertGenkitAttribution(t, <-mdc)
	})
}
