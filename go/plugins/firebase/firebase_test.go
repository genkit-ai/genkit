// Copyright 2024 Google LLC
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

package firebase

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	firebasev4 "firebase.google.com/go/v4"
	"genkit.dev/genkit/v2"
	"google.golang.org/api/option"
	"google.golang.org/api/transport"
)

func TestInit(t *testing.T) {
	t.Parallel()

	ctx := context.Background()

	firebaseApp, err := firebasev4.NewApp(ctx, nil)
	if err != nil {
		t.Fatalf("firebasev4.NewApp: %v", err)
	}

	tests := []struct {
		name      string
		projectId string
		app       *firebasev4.App
	}{
		{
			name:      "Successful initialization with project id",
			projectId: "test-app",
			app:       nil,
		},
		{
			name:      "Successful initialization with app",
			projectId: "",
			app:       firebaseApp,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f := &Firebase{
				ProjectId: tt.projectId,
				App:       tt.app,
			}
			if _, err := f.Init(ctx); err != nil {
				t.Fatalf("Init() error = %v", err)
			}
		})
	}
}

func TestDefaultAppOptionsSetUserAgent(t *testing.T) {
	t.Parallel()

	var gotUA string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotUA = r.Header.Get("User-Agent")
		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(srv.Close)

	opts := append(defaultAppOptions(), option.WithoutAuthentication())
	client, _, err := transport.NewHTTPClient(context.Background(), opts...)
	if err != nil {
		t.Fatalf("transport.NewHTTPClient: %v", err)
	}
	resp, err := client.Get(srv.URL)
	if err != nil {
		t.Fatalf("client.Get: %v", err)
	}
	resp.Body.Close()

	want := "genkit-go/" + genkit.Version()
	if !strings.Contains(gotUA, want) {
		t.Errorf("User-Agent = %q, want substring %q", gotUA, want)
	}
}
