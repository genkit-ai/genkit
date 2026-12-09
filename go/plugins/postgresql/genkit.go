// Copyright 2025 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// You may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package postgresql

import (
	"context"
	"errors"
	"sync"

	genkit "github.com/genkit-ai/genkit-go/v2"
)

// The provider used in the registry.
const provider = "postgres"

// Postgres holds the current plugin state.
type Postgres struct {
	mu      sync.Mutex
	initted bool
	Engine  *PostgresEngine
}

func (p *Postgres) Name() string {
	return provider
}

// Init initialize the PostgreSQL
func (p *Postgres) Init(ctx context.Context) ([]genkit.AnyAction, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.initted {
		return nil, errors.New("postgres.Init already initted")
	}

	if p.Engine == nil {
		return nil, errors.New("postgres.Init engine is nil")
	}

	if p.Engine.Pool == nil {
		return nil, errors.New("postgres.Init engine has no pool")
	}

	p.initted = true
	return nil, nil
}
