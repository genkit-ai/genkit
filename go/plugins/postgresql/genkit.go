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
	"sync"

	"github.com/firebase/genkit/go/v2/core/api"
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
func (p *Postgres) Init(ctx context.Context) []api.Action {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.initted {
		panic("postgres.Init already initted")
	}

	if p.Engine == nil {
		panic("postgres.Init engine is nil")
	}

	if p.Engine.Pool == nil {
		panic("postgres.Init engine has no pool")
	}

	p.initted = true
	return []api.Action{}
}
