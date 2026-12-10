// Copyright 2025 Google LLC
// SPDX-License-Identifier: Apache-2.0

package googlegenai

import (
	"context"
	"slices"
	"strings"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"google.golang.org/genai"
)

// ListActions lists all the actions supported by the Google AI plugin.
func (ga *GoogleAI) ListActions(ctx context.Context) ([]genkit.ActionDesc, error) {
	return listActions(ctx, ga.gclient, ga.catalog())
}

// ListActions lists all the actions supported by the Vertex AI plugin.
func (v *VertexAI) ListActions(ctx context.Context) ([]genkit.ActionDesc, error) {
	return listActions(ctx, v.gclient, v.catalog())
}

// listActions is the shared implementation for listing actions.
func listActions(ctx context.Context, client *genai.Client, c catalog) ([]genkit.ActionDesc, error) {
	models, err := listGenaiModels(ctx, client)
	if err != nil {
		return nil, err
	}

	actions := []genkit.ActionDesc{}

	// Gemini and Imagen models
	for _, name := range slices.Concat(models.gemini, models.imagen) {
		actions = append(actions, newModel(client, name, c.modelOptions(name), c.usesInteractions(name)).Desc())
	}

	// Veo models (background models). The Gemini API no longer serves Veo, so
	// a listing from it offers none even while it still names some.
	if client.ClientConfig().Backend == genai.BackendGeminiAPI {
		models.veo = nil
	}
	for _, name := range models.veo {
		actions = append(actions, newVeoModel(client, name, c.modelOptions(name)).Desc())
	}

	// Embedders
	for _, name := range models.embedders {
		opts := c.embedderOptions(name)
		actions = append(actions, newEmbedder(client, name, &opts).Desc())
	}

	return actions, nil
}

// ResolveAction resolves an action with the given ID.
func (ga *GoogleAI) ResolveAction(atype genkit.ActionType, id string) genkit.AnyAction {
	return resolveAction(ga.gclient, ga.catalog(), atype, id)
}

// ResolveAction resolves an action with the given ID.
func (v *VertexAI) ResolveAction(atype genkit.ActionType, id string) genkit.AnyAction {
	return resolveAction(v.gclient, v.catalog(), atype, id)
}

// resolveAction is the shared implementation for resolving actions.
func resolveAction(client *genai.Client, c catalog, atype genkit.ActionType, id string) genkit.AnyAction {
	mt := ClassifyModel(id)

	switch atype {
	case genkit.ActionTypeEmbedder:
		opts := c.embedderOptions(id)
		return newEmbedder(client, id, &opts)

	case genkit.ActionTypeModel:
		// Veo models should not be resolved as regular models
		if mt == ModelTypeVeo {
			return nil
		}
		return newModel(client, id, c.modelOptions(id), c.usesInteractions(id))

	// A background model is a bundle: registering it registers both its start
	// and check actions. The registry registers what we return and then looks
	// up the key it was asked for.
	case genkit.ActionTypeBackgroundModel, genkit.ActionTypeCheckOperation:
		// The two keys differ: start is the bare model, and the check companion
		// is the model plus the operation it performs. Strip the suffix to get
		// back the model the companion belongs to.
		modelID := id
		if atype == genkit.ActionTypeCheckOperation {
			modelID = strings.TrimSuffix(id, "/check")
		}
		if ClassifyModel(modelID) != ModelTypeVeo {
			return nil
		}
		return newVeoModel(client, modelID, c.modelOptions(modelID))
	}

	return nil
}
