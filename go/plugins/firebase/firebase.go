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

package firebase

import (
	"context"
	"errors"
	"fmt"
	"os"
	"sync"

	"cloud.google.com/go/firestore"
	firebasev4 "firebase.google.com/go/v4"
	"firebase.google.com/go/v4/auth"
	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/action"
	"google.golang.org/api/option"
)

const provider = "firebase"
const projectIdEnv = "FIREBASE_PROJECT_ID"

var genkitUserAgent = fmt.Sprintf("genkit-go/%s", genkit.Version())

// defaultAppOptions returns the client options for the Firebase app that Init
// creates when no App is provided. The user agent is sent on the app's Google
// API requests, including Firestore's gRPC calls.
func defaultAppOptions() []option.ClientOption {
	return []option.ClientOption{option.WithUserAgent(genkitUserAgent)}
}

const pluginInstruction = "Pass the Firebase plugin to genkit.Init():\n" +
	"  g, err := genkit.Init(ctx, genkit.WithPlugins(&firebase.Firebase{ProjectId: \"your-project\"}))"

var errPluginNotInitialized = errors.New("firebase: plugin not initialized. " + pluginInstruction)
var errPluginNotFound = errors.New("firebase: plugin not found. " + pluginInstruction)
var errCredentials = "Ensure you have proper credentials. For local development, run: gcloud auth application-default login"

// Firebase is the Genkit plugin for Firebase services.
// It provides integration with Firebase Auth, Firestore, and durable streaming.
//
// Usage:
//
//	g, err := genkit.Init(ctx, genkit.WithPlugins(&firebase.Firebase{ProjectId: "my-project"}))
//	if err != nil {
//		log.Fatal(err)
//	}
//
// Or with an existing Firebase app:
//
//	g, err := genkit.Init(ctx, genkit.WithPlugins(&firebase.Firebase{App: myFirebaseApp}))
//	if err != nil {
//		log.Fatal(err)
//	}
type Firebase struct {
	// ProjectId is the Firebase/GCP project ID. If set, a Firebase app is created automatically.
	// Can also be set via the FIREBASE_PROJECT_ID environment variable.
	ProjectId string
	// App is an existing Firebase app instance. Provide either ProjectId or App, not both.
	App *firebasev4.App

	mu              sync.Mutex
	initted         bool
	firestoreClient *firestore.Client
	authClient      *auth.Client
}

// Name returns the name of the plugin.
func (f *Firebase) Name() string {
	return provider
}

// Init initializes the Firebase plugin. Called automatically by genkit.Init().
func (f *Firebase) Init(ctx context.Context) ([]action.Any, error) {
	f.mu.Lock()
	defer f.mu.Unlock()

	if f.initted {
		return nil, errors.New("firebase.Init: plugin already initialized")
	}

	projectId := resolveProjectId(f.ProjectId)

	if f.App == nil && projectId == "" {
		return nil, errors.New("firebase.Init: Firebase plugin requires either ProjectId or App to be set.\n" +
			"  Option 1: Set ProjectId directly: &firebase.Firebase{ProjectId: \"your-project-id\"}\n" +
			"  Option 2: Set FIREBASE_PROJECT_ID environment variable\n" +
			"  Option 3: Provide an existing Firebase App: &firebase.Firebase{App: yourApp}")
	}

	if f.App != nil && f.ProjectId != "" {
		return nil, errors.New("firebase.Init: provide either ProjectId or App, not both")
	}

	if f.App == nil {
		firebaseApp, err := firebasev4.NewApp(
			ctx,
			&firebasev4.Config{ProjectID: projectId},
			defaultAppOptions()...,
		)
		if err != nil {
			return nil, fmt.Errorf("firebase.Init: failed to initialize Firebase App: %w", err)
		}
		f.App = firebaseApp
	}

	f.initted = true
	return nil, nil
}

// Firestore returns a cached Firestore client for the Firebase project.
// The client is created lazily on first call and reused for subsequent calls.
// This client is shared across all Firebase plugin features (session stores, stream managers, etc.).
func (f *Firebase) Firestore(ctx context.Context) (*firestore.Client, error) {
	f.mu.Lock()
	defer f.mu.Unlock()

	if !f.initted {
		return nil, errPluginNotInitialized
	}

	if f.firestoreClient != nil {
		return f.firestoreClient, nil
	}

	client, err := f.App.Firestore(ctx)
	if err != nil {
		return nil, fmt.Errorf("firebase: failed to create Firestore client: %w. %s", err, errCredentials)
	}

	f.firestoreClient = client
	return client, nil
}

// Auth returns a cached Firebase Auth client for the Firebase project.
// The client is created lazily on first call and reused for subsequent calls.
func (f *Firebase) Auth(ctx context.Context) (*auth.Client, error) {
	f.mu.Lock()
	defer f.mu.Unlock()

	if !f.initted {
		return nil, errPluginNotInitialized
	}

	if f.authClient != nil {
		return f.authClient, nil
	}

	client, err := f.App.Auth(ctx)
	if err != nil {
		return nil, fmt.Errorf("firebase: failed to create Auth client: %w. %s", err, errCredentials)
	}

	f.authClient = client
	return client, nil
}

// resolveProjectId resolves the Firebase project ID from various sources.
func resolveProjectId(projectId string) string {
	if projectId != "" {
		return projectId
	}
	return os.Getenv(projectIdEnv)
}

// resolvePlugin resolves the Firebase plugin from the Genkit registry.
func resolvePlugin(g *genkit.Genkit) (*Firebase, error) {
	plugin := genkit.LookupPlugin(g, provider)
	if plugin == nil {
		return nil, errPluginNotFound
	}
	f, ok := plugin.(*Firebase)
	if !ok {
		return nil, fmt.Errorf("firebase: unexpected plugin type %T for provider %q", plugin, provider)
	}
	return f, nil
}
