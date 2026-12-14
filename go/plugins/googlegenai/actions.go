// Copyright 2025 Google LLC
// SPDX-License-Identifier: Apache-2.0

package googlegenai

import (
	"context"
	"slices"
	"strings"

	"genkit.dev/genkit/v2/action"
	"genkit.dev/genkit/v2/status"
	"google.golang.org/genai"
)

// ListActions lists all the actions supported by the active backend.
func (p *GoogleGenAI) ListActions(ctx context.Context) ([]action.Desc, error) {
	p.mu.Lock()
	client, initted, c := p.gclient, p.initted, p.catalogLocked()
	p.mu.Unlock()
	if !initted {
		return nil, status.Errorf(status.ErrFailedPrecondition, "GoogleGenAI plugin not initialized")
	}
	return listActions(ctx, client, c)
}

// listActions is the shared implementation for listing actions.
func listActions(ctx context.Context, client *genai.Client, c catalog) ([]action.Desc, error) {
	models, err := listGenaiModels(ctx, client)
	if err != nil {
		return nil, err
	}

	backend := client.ClientConfig().Backend
	actions := []action.Desc{}

	// Gemini and Imagen models, omitting models the active backend does not serve.
	for _, name := range slices.Concat(models.gemini, models.imagen) {
		if checkModelBackend(name, backend) != nil {
			continue
		}
		actions = append(actions, newModel(client, name, c.modelOptions(name), c.usesInteractions(name)).Desc())
	}

	// Veo models (background models), Vertex AI only.
	for _, name := range models.veo {
		if checkModelBackend(name, backend) != nil {
			continue
		}
		actions = append(actions, newVeoModel(client, name, c.modelOptions(name)).Desc())
	}

	// Embedders, omitting embedders the active backend does not serve.
	for _, name := range models.embedders {
		if checkEmbedderBackend(name, backend) != nil {
			continue
		}
		opts := c.embedderOptions(name)
		actions = append(actions, newEmbedder(client, name, &opts).Desc())
	}

	return actions, nil
}

// ResolveAction resolves an action with the given ID.
func (p *GoogleGenAI) ResolveAction(atype action.Type, id string) action.Any {
	p.mu.Lock()
	client, initted, c := p.gclient, p.initted, p.catalogLocked()
	p.mu.Unlock()
	if !initted {
		return nil
	}
	return resolveAction(client, c, atype, id)
}

// resolveAction is the shared implementation for resolving actions.
func resolveAction(client *genai.Client, c catalog, atype action.Type, id string) action.Any {
	mt := ClassifyModel(id)

	switch atype {
	case action.TypeEmbedder:
		opts := c.embedderOptions(id)
		return newEmbedder(client, id, &opts)

	case action.TypeModel:
		// Veo models should not be resolved as regular models
		if mt == ModelTypeVeo {
			return nil
		}
		return newModel(client, id, c.modelOptions(id), c.usesInteractions(id))

	// A background model is a bundle: registering it registers both its start
	// and check actions. The registry registers what we return and then looks
	// up the key it was asked for.
	case action.TypeBackgroundModel, action.TypeCheckOperation:
		// The two keys differ: start is the bare model, and the check companion
		// is the model plus the operation it performs. Strip the suffix to get
		// back the model the companion belongs to.
		modelID := id
		if atype == action.TypeCheckOperation {
			modelID = strings.TrimSuffix(id, "/check")
		}
		if ClassifyModel(modelID) != ModelTypeVeo {
			return nil
		}
		return newVeoModel(client, modelID, c.modelOptions(modelID))
	}

	return nil
}

// checkModelBackend rejects model families that only the other backend serves
// with NOT_FOUND before any request is sent.
func checkModelBackend(id string, backend genai.Backend) error {
	mt := ClassifyModel(id)
	bare := modelID(id)
	if backend != genai.BackendVertexAI {
		if mt == ModelTypeVeo || mt == ModelTypeImagen || isTunedGeminiName(id) || bare == "lyria-002" {
			return errEnterpriseOnlyModel(id)
		}
		return nil
	}
	if strings.HasPrefix(bare, "gemma") || strings.Contains(bare, "-transcribe") || strings.HasPrefix(bare, "antigravity") {
		return errDeveloperOnlyModel(id)
	}
	return nil
}

// checkEmbedderBackend rejects embedders that only Vertex AI serves when the
// Gemini Developer API is active. The Gemini Developer API only serves
// gemini-embedding-* embedders.
func checkEmbedderBackend(id string, backend genai.Backend) error {
	if backend != genai.BackendVertexAI && !isDeveloperEmbedder(id) {
		return status.Errorf(status.ErrNotFound,
			"%s/%s is only available on Vertex AI; set ClientConfig.Backend to genai.BackendEnterprise (or GOOGLE_GENAI_USE_ENTERPRISE=true)",
			provider, id)
	}
	return nil
}

func isDeveloperEmbedder(id string) bool {
	return strings.HasPrefix(modelID(id), "gemini-embedding-")
}

func errEnterpriseOnlyModel(id string) error {
	return status.Errorf(status.ErrNotFound,
		"%s/%s is only available on Vertex AI; set ClientConfig.Backend to genai.BackendEnterprise (or GOOGLE_GENAI_USE_ENTERPRISE=true)",
		provider, id)
}

func errDeveloperOnlyModel(id string) error {
	return status.Errorf(status.ErrNotFound,
		"%s/%s is only available on the Gemini Developer API; use genai.BackendGeminiAPI (and unset GOOGLE_GENAI_USE_ENTERPRISE)",
		provider, id)
}
