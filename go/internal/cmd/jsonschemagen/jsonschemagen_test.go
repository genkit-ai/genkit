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

package main

import (
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
)

func TestResolveSchemaPath(t *testing.T) {
	t.Run("flag wins over env and default", func(t *testing.T) {
		t.Setenv(schemaEnvVar, "/from/env.json")
		if got := resolveSchemaPath("/from/flag.json"); got != "/from/flag.json" {
			t.Errorf("resolveSchemaPath() = %q, want %q", got, "/from/flag.json")
		}
	})

	t.Run("env wins over default", func(t *testing.T) {
		t.Setenv(schemaEnvVar, "/from/env.json")
		if got := resolveSchemaPath(""); got != "/from/env.json" {
			t.Errorf("resolveSchemaPath() = %q, want %q", got, "/from/env.json")
		}
	})

	t.Run("local snapshot wins over monorepo default", func(t *testing.T) {
		t.Setenv(schemaEnvVar, "")
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, localSchemaFile), []byte("{}"), 0o644); err != nil {
			t.Fatal(err)
		}
		t.Chdir(dir)
		if got := resolveSchemaPath(""); got != localSchemaFile {
			t.Errorf("resolveSchemaPath() = %q, want %q", got, localSchemaFile)
		}
	})

	t.Run("falls back to monorepo default", func(t *testing.T) {
		t.Setenv(schemaEnvVar, "")
		t.Chdir(t.TempDir())
		if got := resolveSchemaPath(""); got != monorepoSchemaPath {
			t.Errorf("resolveSchemaPath() = %q, want %q", got, monorepoSchemaPath)
		}
	})
}

func TestNormalizeSchemaURL(t *testing.T) {
	tests := []struct {
		in   string
		want string
	}{
		{
			in:   "https://github.com/firebase/genkit/blob/abc123/genkit-tools/genkit-schema.json",
			want: "https://raw.githubusercontent.com/firebase/genkit/abc123/genkit-tools/genkit-schema.json",
		},
		{
			in:   "https://github.com/firebase/genkit/blob/refs/tags/v1.0.0/genkit-tools/genkit-schema.json?plain=1#L1",
			want: "https://raw.githubusercontent.com/firebase/genkit/refs/tags/v1.0.0/genkit-tools/genkit-schema.json",
		},
		{
			in:   "https://github.com/firebase/genkit/raw/abc123/genkit-tools/genkit-schema.json",
			want: "https://raw.githubusercontent.com/firebase/genkit/abc123/genkit-tools/genkit-schema.json",
		},
		{
			in:   "https://raw.githubusercontent.com/firebase/genkit/abc123/genkit-tools/genkit-schema.json",
			want: "https://raw.githubusercontent.com/firebase/genkit/abc123/genkit-tools/genkit-schema.json",
		},
		{
			in:   "https://example.com/genkit-schema.json",
			want: "https://example.com/genkit-schema.json",
		},
	}
	for _, tt := range tests {
		if got := normalizeSchemaURL(tt.in); got != tt.want {
			t.Errorf("normalizeSchemaURL(%q) = %q, want %q", tt.in, got, tt.want)
		}
	}
}

func TestGenerateFromRemoteURL(t *testing.T) {
	schemaBody := `{"$defs":{"Item":{"type":"object","properties":{"id":{"type":"string"}}}}}`
	configYAML := "packages:\n  .:\n    name: demo\n    types:\n      Item: {}\n"

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/ok.json":
			_, _ = w.Write([]byte(schemaBody))
		case "/bad.json":
			_, _ = w.Write([]byte(`{"$defs":{}}`))
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	t.Run("fetches and saves local snapshot", func(t *testing.T) {
		dir := t.TempDir()
		cfgPath := filepath.Join(dir, "schemas.yaml")
		outDir := filepath.Join(dir, "out")
		if err := os.WriteFile(cfgPath, []byte(configYAML), 0o644); err != nil {
			t.Fatal(err)
		}

		if err := run(srv.URL+"/ok.json", cfgPath, outDir, false); err != nil {
			t.Fatalf("run() error = %v", err)
		}

		saved, err := os.ReadFile(filepath.Join(outDir, localSchemaFile))
		if err != nil {
			t.Fatalf("expected local snapshot: %v", err)
		}
		if string(saved) != schemaBody {
			t.Errorf("saved snapshot = %q, want %q", saved, schemaBody)
		}

		genSrc, err := os.ReadFile(filepath.Join(outDir, "gen.go"))
		if err != nil {
			t.Fatalf("read gen.go: %v", err)
		}
		if !strings.Contains(string(genSrc), "type Item struct") {
			t.Errorf("gen.go missing Item struct:\n%s", genSrc)
		}
	})

	t.Run("http error fails cleanly", func(t *testing.T) {
		dir := t.TempDir()
		cfgPath := filepath.Join(dir, "schemas.yaml")
		outDir := filepath.Join(dir, "out")
		if err := os.WriteFile(cfgPath, []byte(configYAML), 0o644); err != nil {
			t.Fatal(err)
		}

		err := run(srv.URL+"/missing.json", cfgPath, outDir, false)
		if err == nil || !strings.Contains(err.Error(), "404") {
			t.Fatalf("run() error = %v, want 404", err)
		}
		if _, statErr := os.Stat(filepath.Join(outDir, localSchemaFile)); !os.IsNotExist(statErr) {
			t.Errorf("snapshot should not be written on fetch error")
		}
	})

	t.Run("invalid remote schema does not overwrite existing snapshot", func(t *testing.T) {
		dir := t.TempDir()
		cfgPath := filepath.Join(dir, "schemas.yaml")
		outDir := filepath.Join(dir, "out")
		if err := os.MkdirAll(outDir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(cfgPath, []byte(configYAML), 0o644); err != nil {
			t.Fatal(err)
		}
		snapPath := filepath.Join(outDir, localSchemaFile)
		if err := os.WriteFile(snapPath, []byte("previous"), 0o644); err != nil {
			t.Fatal(err)
		}

		if err := run(srv.URL+"/bad.json", cfgPath, outDir, false); err == nil {
			t.Fatal("run() succeeded on empty $defs, want error")
		}
		got, _ := os.ReadFile(snapPath)
		if string(got) != "previous" {
			t.Errorf("snapshot was overwritten: got %q, want %q", got, "previous")
		}
	})
}

func TestGenerateMultiPackage(t *testing.T) {
	schemaJSON := `{
  "$schema": "http://json-schema.org/draft-07/schema#",
  "$defs": {
    "UnusedType": {
      "type": "object",
      "minLength": 1,
      "uniqueItems": true,
      "properties": {
        "ignored": { "type": "string" }
      }
    },
    "Part": {
      "anyOf": [{ "$ref": "#/$defs/TextPart" }]
    },
    "BasePart": {
      "type": "object",
      "properties": {
        "text": { "not": {} },
        "media": { "not": {} },
        "metadata": { "type": "object", "additionalProperties": {} }
      }
    },
    "TextPart": {
      "type": "object",
      "properties": {
        "text": { "type": "string" },
        "media": { "$ref": "#/$defs/BasePart/properties/media" },
        "metadata": { "$ref": "#/$defs/BasePart/properties/metadata" },
        "extra": {}
      }
    },
    "Role": {
      "type": "string",
      "enum": ["user", "model"]
    },
    "Message": {
      "type": "object",
      "properties": {
        "role": { "$ref": "#/$defs/Role" },
        "content": { "type": "array", "items": { "$ref": "#/$defs/Part" } },
        "schema": {
          "anyOf": [
            { "type": "object", "additionalProperties": {} },
            { "type": "null" }
          ]
        },
        "raw": {},
        "error": { "$ref": "#/$defs/RuntimeError" },
        "mode": { "type": "string", "enum": ["fast", "no-tools"] }
      }
    },
    "RuntimeError": {
      "type": "object",
      "properties": {
        "status": { "type": "string" },
        "message": { "type": "string" },
        "self": { "$ref": "#/$defs/RuntimeError" }
      }
    },
    "PatchOp": {
      "type": "object",
      "properties": {
        "path": { "type": "string" }
      }
    },
    "Patch": {
      "type": "array",
      "items": { "$ref": "#/$defs/PatchOp" }
    },
    "SessionState": {
      "type": "object",
      "properties": {
        "messages": { "type": "array", "items": { "$ref": "#/$defs/Message" } },
        "custom": {}
      }
    },
    "AgentOutput": {
      "type": "object",
      "properties": {
        "state": { "$ref": "#/$defs/SessionState" },
        "patch": { "$ref": "#/$defs/Patch" },
        "error": { "$ref": "#/$defs/RuntimeError" },
        "createdAt": { "type": "string" }
      }
    }
  }
}`

	configYAML := `
module: example.com/mod

externals:
  Part:
    pkg: .
    name: Part

packages:
  .:
    name: root
    types:
      Role:
        doc: Role names the message sender.
        values:
          user: RoleUser is the end user.
          model: RoleModel is the model.
      TextPart:
        name: textPart
        omit_fields: [extra]
      Message:
        doc: Message is one turn.
        extra_fields:
          internal: int
        fields:
          raw:
            type: json.RawMessage
            no_omitempty: true
      MessageMode:
        name: Mode
  exp:
    name: expx
    types:
      PatchOp: {}
      Patch: {}
      SessionState:
        type_params: "[State any]"
        fields:
          custom:
            type: State
      AgentOutput:
        type_params: "[State any]"
        fields:
          createdAt:
            type: time.Time
            no_omitempty: true
  status:
    types:
      RuntimeError:
        name: errorWire
        ref_type: "*status.Error"
        fields:
          status:
            type: Name
          message:
            no_omitempty: true
`

	dir := t.TempDir()
	schemaPath := filepath.Join(dir, "schema.json")
	cfgPath := filepath.Join(dir, "schemas.yaml")
	outDir := filepath.Join(dir, "out")
	if err := os.WriteFile(schemaPath, []byte(schemaJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(cfgPath, []byte(configYAML), 0o644); err != nil {
		t.Fatal(err)
	}

	if err := run(schemaPath, cfgPath, outDir, false); err != nil {
		t.Fatalf("run() error = %v", err)
	}

	wantRoot := license + `
// This file was generated by jsonschemagen. DO NOT EDIT.

package root

import (
	"encoding/json"

	"example.com/mod/status"
)

// Message is one turn.
type Message struct {
	Content  []*Part         ` + "`json:\"content,omitempty\"`" + `
	Error    *status.Error   ` + "`json:\"error,omitempty\"`" + `
	Mode     Mode            ` + "`json:\"mode,omitempty\"`" + `
	Raw      json.RawMessage ` + "`json:\"raw\"`" + `
	Role     Role            ` + "`json:\"role,omitempty\"`" + `
	Schema   map[string]any  ` + "`json:\"schema,omitempty\"`" + `
	internal int
}

type Mode string

const (
	ModeFast    Mode = "fast"
	ModeNoTools Mode = "no-tools"
)

// Role names the message sender.
type Role string

const (
	// RoleUser is the end user.
	RoleUser Role = "user"
	// RoleModel is the model.
	RoleModel Role = "model"
)

type textPart struct {
	Metadata map[string]any ` + "`json:\"metadata,omitempty\"`" + `
	Text     string         ` + "`json:\"text,omitempty\"`" + `
}
`

	wantExp := license + `
// This file was generated by jsonschemagen. DO NOT EDIT.

package expx

import (
	"time"

	"example.com/mod"
	"example.com/mod/status"
)

type AgentOutput[State any] struct {
	CreatedAt time.Time            ` + "`json:\"createdAt\"`" + `
	Error     *status.Error        ` + "`json:\"error,omitempty\"`" + `
	Patch     Patch                ` + "`json:\"patch,omitempty\"`" + `
	State     *SessionState[State] ` + "`json:\"state,omitempty\"`" + `
}

type Patch []*PatchOp

type PatchOp struct {
	Path string ` + "`json:\"path,omitempty\"`" + `
}

type SessionState[State any] struct {
	Custom   State           ` + "`json:\"custom,omitempty\"`" + `
	Messages []*root.Message ` + "`json:\"messages,omitempty\"`" + `
}
`

	wantStatus := license + `
// This file was generated by jsonschemagen. DO NOT EDIT.

package status

type errorWire struct {
	Message string ` + "`json:\"message\"`" + `
	Self    *Error ` + "`json:\"self,omitempty\"`" + `
	Status  Name   ` + "`json:\"status,omitempty\"`" + `
}
`

	checks := map[string]string{
		"gen.go":        wantRoot,
		"exp/gen.go":    wantExp,
		"status/gen.go": wantStatus,
	}
	for rel, want := range checks {
		gotBytes, err := os.ReadFile(filepath.Join(outDir, rel))
		if err != nil {
			t.Fatalf("read %s: %v", rel, err)
		}
		if diff := cmp.Diff(want, string(gotBytes)); diff != "" {
			t.Errorf("%s mismatch (-want +got):\n%s", rel, diff)
		}
	}
}

func TestGenerateErrors(t *testing.T) {
	baseSchema := `{
  "$defs": {
    "Color": { "type": "string", "enum": ["red", "blue"] },
    "List": { "type": "array", "items": { "type": "string" } },
    "NullDef": null,
    "RefNullNested": {
      "type": "object",
      "properties": {
        "x": { "$ref": "#/$defs/NullDef/properties/a" }
      }
    },
    "Union": { "anyOf": [{ "type": "string" }, { "type": "number" }] },
    "Child": { "type": "object", "properties": { "id": { "type": "string" } } },
    "Parent": {
      "type": "object",
      "properties": {
        "name": { "type": "string" },
        "child": { "$ref": "#/$defs/Child" }
      }
    }
  }
}`

	tests := []struct {
		name       string
		schemaFile string // empty means use baseSchema
		configYAML string
		wantErr    string
	}{
		{
			name:       "missing schema file",
			schemaFile: "does-not-exist.json",
			configYAML: "packages:\n  .:\n    name: p\n    types:\n      Color: {}\n",
			wantErr:    schemaEnvVar,
		},
		{
			name:       "unknown YAML field",
			configYAML: "packages:\n  .:\n    name: p\n    bogus: 1\n    types:\n      Color: {}\n",
			wantErr:    "unknown field",
		},
		{
			name:       "opted-in type missing from schema",
			configYAML: "packages:\n  .:\n    name: p\n    types:\n      NoSuchType: {}\n",
			wantErr:    "not found in schema",
		},
		{
			name:       "duplicate opted-in type",
			configYAML: "module: m\npackages:\n  .:\n    name: p\n    types:\n      Color: {}\n  sub:\n    types:\n      Color: {}\n",
			wantErr:    "declared more than once",
		},
		{
			name:       "unknown property in omit_fields",
			configYAML: "packages:\n  .:\n    name: p\n    types:\n      Child:\n        omit_fields: [nope]\n",
			wantErr:    "unknown property",
		},
		{
			name:       "unknown property in fields",
			configYAML: "packages:\n  .:\n    name: p\n    types:\n      Child:\n        fields:\n          nope:\n            doc: hi\n",
			wantErr:    "unknown property",
		},
		{
			name:       "property in both omit_fields and fields",
			configYAML: "packages:\n  .:\n    name: p\n    types:\n      Child:\n        omit_fields: [id]\n        fields:\n          id:\n            doc: hi\n",
			wantErr:    "both omit_fields and fields",
		},
		{
			name:       "unknown enum value in values",
			configYAML: "packages:\n  .:\n    name: p\n    types:\n      Color:\n        values:\n          green: nope\n",
			wantErr:    "unknown enum value",
		},
		{
			name:       "values on non-enum",
			configYAML: "packages:\n  .:\n    name: p\n    types:\n      Child:\n        values:\n          a: b\n",
			wantErr:    "only valid for string enums",
		},
		{
			name:       "referenced type not opted in",
			configYAML: "packages:\n  .:\n    name: p\n    types:\n      Parent: {}\n",
			wantErr:    "not listed in packages or externals",
		},
		{
			name:       "opting into anyOf schema",
			configYAML: "packages:\n  .:\n    name: p\n    types:\n      Union: {}\n",
			wantErr:    "cannot generate anyOf",
		},
		{
			name:       "opted-in type is null in schema",
			configYAML: "packages:\n  .:\n    name: p\n    types:\n      NullDef: {}\n",
			wantErr:    "not found in schema",
		},
		{
			name:       "nested ref through null schema",
			configYAML: "packages:\n  .:\n    name: p\n    types:\n      RefNullNested: {}\n",
			wantErr:    "unknown or null type in reference",
		},
		{
			name:       "type_params on array type",
			configYAML: "packages:\n  .:\n    name: p\n    types:\n      List:\n        type_params: \"[T any]\"\n",
			wantErr:    "type_params is only valid for struct types",
		},
		{
			name:       "fields on enum type",
			configYAML: "packages:\n  .:\n    name: p\n    types:\n      Color:\n        fields:\n          x:\n            doc: nope\n",
			wantErr:    "fields is only valid for struct types",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dir := t.TempDir()
			schemaPath := filepath.Join(dir, "schema.json")
			if tt.schemaFile != "" {
				schemaPath = filepath.Join(dir, tt.schemaFile)
			} else if err := os.WriteFile(schemaPath, []byte(baseSchema), 0o644); err != nil {
				t.Fatal(err)
			}
			cfgPath := filepath.Join(dir, "schemas.yaml")
			if err := os.WriteFile(cfgPath, []byte(tt.configYAML), 0o644); err != nil {
				t.Fatal(err)
			}

			err := run(schemaPath, cfgPath, filepath.Join(dir, "out"), false)
			if err == nil {
				t.Fatalf("run() succeeded, want error containing %q", tt.wantErr)
			}
			if !strings.Contains(err.Error(), tt.wantErr) {
				t.Errorf("run() error = %q, want substring %q", err.Error(), tt.wantErr)
			}
		})
	}
}

func TestStripLocalPkg(t *testing.T) {
	tests := []struct {
		expr string
		pkg  string
		want string
	}{
		{"*status.Error", "status", "*Error"},
		{"[]*status.Error", "status", "[]*Error"},
		{"map[string]*status.Error", "status", "map[string]*Error"},
		{"*fast.Type", "ast", "*fast.Type"},
		{"*ast.Node", "ast", "*Node"},
	}
	for _, tt := range tests {
		if got := stripLocalPkg(tt.expr, tt.pkg); got != tt.want {
			t.Errorf("stripLocalPkg(%q, %q) = %q, want %q", tt.expr, tt.pkg, got, tt.want)
		}
	}
}

func TestAdjustIdentifier(t *testing.T) {
	tests := []struct {
		in   string
		want string
	}{
		{"", ""},
		{"id", "ID"},
		{"ids", "IDs"},
		{"traceId", "TraceID"},
		{"traceIds", "TraceIDs"},
		{"url", "URL"},
		{"urls", "URLs"},
		{"schemaUrl", "SchemaURL"},
		{"telemetryServerUrl", "TelemetryServerURL"},
		{"uri", "URI"},
		{"uris", "URIs"},
		{"apiKey", "APIKey"},
		{"reflectionApiSpecVersion", "ReflectionAPISpecVersion"},
		{"pid", "PID"},
		{"jsonSchema", "JSONSchema"},
		{"inputJsonSchema", "InputJSONSchema"},
		{"JsonPatch", "JSONPatch"},
		{"JsonPatchOp", "JSONPatchOp"},
		{"JsonPatchOperation", "JSONPatchOperation"},
		{"json", "JSON"},
		{"http", "HTTP"},
		{"https", "HTTPS"},
		{"httpsUrl", "HTTPSURL"},
		{"mimeType", "MIMEType"},
		{"utf8Text", "UTF8Text"},
		{"no-tools", "NoTools"},
		{"json_schema", "JSONSchema"},
		{"latencyMs", "LatencyMs"},
		{"topK", "TopK"},
		{"topP", "TopP"},
		{"HTMLParser", "HTMLParser"},
		{"XMLUsage", "XMLUsage"},
		{"TraceIDs", "TraceIDs"},
		{"IDsList", "IDsList"},
		{"UNKNOWN", "UNKNOWN"},
	}
	for _, tt := range tests {
		t.Run(tt.in, func(t *testing.T) {
			if got := adjustIdentifier(tt.in); got != tt.want {
				t.Errorf("adjustIdentifier(%q) = %q, want %q", tt.in, got, tt.want)
			}
		})
	}
}

func TestTypeParamArgs(t *testing.T) {
	tests := []struct {
		in   string
		want string
	}{
		{"", ""},
		{"[]", ""},
		{"[State any]", "[State]"},
		{"  [State any]  ", "[State]"},
		{"[A any, B comparable]", "[A, B]"},
		{"[K, V any]", "[K, V]"},
	}
	for _, tt := range tests {
		t.Run(tt.in, func(t *testing.T) {
			if got := typeParamArgs(tt.in); got != tt.want {
				t.Errorf("typeParamArgs(%q) = %q, want %q", tt.in, got, tt.want)
			}
		})
	}
}
