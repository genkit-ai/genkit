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

package main

import (
	"fmt"
	"maps"
	"os"
	"path"
	"slices"

	"github.com/goccy/go-yaml"
)

// Config is the top-level YAML configuration for jsonschemagen.
// Generation is opt-in: only schema types listed under Packages are emitted.
type Config struct {
	// Module is the Go module path (e.g. "github.com/genkit-ai/genkit-go/v2").
	// Required when generated types reference types in other packages.
	Module string `yaml:"module,omitempty"`

	// Externals maps JSON Schema type names to hand-written or aliased Go types
	// that are not generated from their own schema definition.
	Externals map[string]ExternalConfig `yaml:"externals,omitempty"`

	// Packages maps package directory paths (relative to outdir, "." for module
	// root) to the schema types to generate into that package's gen.go file.
	Packages map[string]PackageConfig `yaml:"packages"`
}

// ExternalConfig binds a JSON Schema type name to a Go type defined outside
// this type's generated output (such as a hand-written struct or alias).
type ExternalConfig struct {
	// Pkg is the package directory relative to the module root (e.g. ".").
	Pkg string `yaml:"pkg"`

	// Name is the Go identifier for the type (e.g. "Document", "ModelOperation").
	Name string `yaml:"name"`

	// Value controls whether references emit T instead of *T (for enums, slices,
	// or other non-pointer types).
	Value bool `yaml:"value,omitempty"`
}

// PackageConfig configures one generated gen.go file.
type PackageConfig struct {
	// Name is the Go package name. Defaults to path.Base(dir) when omitted.
	Name string `yaml:"name,omitempty"`

	// Imports lists any extra import paths that cannot be inferred automatically.
	Imports []string `yaml:"imports,omitempty"`

	// Types lists the JSON Schema $defs names to generate into this package.
	// A nil entry opts the type in with default settings.
	Types map[string]*TypeConfig `yaml:"types"`
}

// TypeConfig customizes one opted-in JSON Schema definition.
type TypeConfig struct {
	// Name overrides the generated Go type name.
	Name string `yaml:"name,omitempty"`

	// TypeParams adds Go type parameters to the declaration (e.g. "[State any]").
	// References to this type from other generated fields automatically forward
	// the matching type arguments (e.g. "*SessionState[State]").
	TypeParams string `yaml:"type_params,omitempty"`

	// RefType overrides the Go type expression used when OTHER types reference
	// this schema (e.g. "*status.Error" for RuntimeError, which is generated as
	// an unexported wire struct in package status).
	RefType string `yaml:"ref_type,omitempty"`

	// Doc is the GoDoc comment for the type (without leading "// ").
	Doc string `yaml:"doc,omitempty"`

	// OmitFields lists JSON property names to exclude from the generated struct.
	OmitFields []string `yaml:"omit_fields,omitempty"`

	// Fields customizes individual struct fields, keyed by JSON property name.
	Fields map[string]FieldConfig `yaml:"fields,omitempty"`

	// Values provides GoDoc comments for string enum constants, keyed by JSON
	// enum string value (e.g. "system", "user").
	Values map[string]string `yaml:"values,omitempty"`

	// ExtraFields adds Go-only fields (without JSON tags) to the generated struct,
	// mapping Go field name to Go type expression.
	ExtraFields map[string]string `yaml:"extra_fields,omitempty"`
}

// FieldConfig customizes one generated struct field.
type FieldConfig struct {
	// Name overrides the generated Go field name.
	Name string `yaml:"name,omitempty"`

	// Type overrides the generated Go type expression.
	Type string `yaml:"type,omitempty"`

	// Doc is the GoDoc comment for the field (without leading "// ").
	Doc string `yaml:"doc,omitempty"`

	// NoOmitEmpty omits ",omitempty" from the field's json struct tag.
	NoOmitEmpty bool `yaml:"no_omitempty,omitempty"`
}

// loadConfig reads and strictly decodes a YAML config file.
func loadConfig(filename string) (*Config, error) {
	data, err := os.ReadFile(filename)
	if err != nil {
		return nil, err
	}
	var cfg Config
	if err := yaml.UnmarshalWithOptions(data, &cfg, yaml.DisallowUnknownField()); err != nil {
		return nil, fmt.Errorf("parse %s: %w", filename, err)
	}
	if len(cfg.Packages) == 0 {
		return nil, fmt.Errorf("%s: packages must not be empty", filename)
	}
	return &cfg, nil
}

// pkgInfo describes a package directory in Config.
type pkgInfo struct {
	dir        string
	name       string
	importPath string
}

// typeBinding records where a schema name resolves in Go.
type typeBinding struct {
	pkg        pkgInfo
	goName     string
	refType    string
	typeParams string
	valueType  bool
}

// typeIndex maps JSON Schema names to their resolved Go bindings, and maps Go
// package names to their module import paths.
type typeIndex struct {
	types         map[string]typeBinding
	pkgByDir      map[string]pkgInfo
	importByIdent map[string]string
}

func buildTypeIndex(cfg *Config, schemas map[string]*Schema) (*typeIndex, error) {
	idx := &typeIndex{
		types:         map[string]typeBinding{},
		pkgByDir:      map[string]pkgInfo{},
		importByIdent: map[string]string{},
	}

	// Register packages first so externals and cross-package refs can resolve them.
	for _, dir := range slices.Sorted(maps.Keys(cfg.Packages)) {
		pcfg := cfg.Packages[dir]
		cleanDir := path.Clean(dir)
		name := pcfg.Name
		if name == "" {
			if cleanDir == "." {
				return nil, fmt.Errorf("package %q must set name", dir)
			}
			name = path.Base(cleanDir)
		}
		var imp string
		if cfg.Module != "" {
			if cleanDir == "." {
				imp = cfg.Module
			} else {
				imp = path.Join(cfg.Module, cleanDir)
			}
		}
		info := pkgInfo{dir: cleanDir, name: name, importPath: imp}
		idx.pkgByDir[cleanDir] = info
		if imp != "" {
			idx.importByIdent[name] = imp
		}
	}

	// Register externals.
	for _, name := range slices.Sorted(maps.Keys(cfg.Externals)) {
		ext := cfg.Externals[name]
		if ext.Name == "" {
			return nil, fmt.Errorf("external %q must set name", name)
		}
		cleanDir := path.Clean(ext.Pkg)
		info, ok := idx.pkgByDir[cleanDir]
		if !ok {
			if cleanDir == "." {
				return nil, fmt.Errorf("external %q references unknown package %q", name, ext.Pkg)
			}
			var imp string
			if cfg.Module != "" {
				imp = path.Join(cfg.Module, cleanDir)
			}
			info = pkgInfo{dir: cleanDir, name: path.Base(cleanDir), importPath: imp}
			idx.pkgByDir[cleanDir] = info
			if imp != "" {
				idx.importByIdent[info.name] = imp
			}
		}
		idx.types[name] = typeBinding{
			pkg:       info,
			goName:    ext.Name,
			valueType: ext.Value,
		}
	}

	// Register opted-in generated types.
	for _, dir := range slices.Sorted(maps.Keys(cfg.Packages)) {
		pcfg := cfg.Packages[dir]
		info := idx.pkgByDir[path.Clean(dir)]
		for _, name := range slices.Sorted(maps.Keys(pcfg.Types)) {
			s, ok := schemas[name]
			if !ok || s == nil {
				return nil, fmt.Errorf("package %q: opted-in type %q not found in schema", dir, name)
			}
			if prev, exists := idx.types[name]; exists {
				return nil, fmt.Errorf("type %q is declared more than once (already in package %q)", name, prev.pkg.dir)
			}
			tcfg := pcfg.Types[name]
			if tcfg == nil {
				tcfg = &TypeConfig{}
			}
			goName := tcfg.Name
			if goName == "" {
				goName = adjustIdentifier(name)
			}
			idx.types[name] = typeBinding{
				pkg:        info,
				goName:     goName,
				refType:    tcfg.RefType,
				typeParams: tcfg.TypeParams,
				valueType:  isValueSchema(s),
			}
		}
	}

	return idx, nil
}

// isValueSchema reports whether references to s should emit T instead of *T.
func isValueSchema(s *Schema) bool {
	if s.Enum != nil {
		return true
	}
	typ, _ := s.Type.Any().(string)
	switch typ {
	case "array", "string", "boolean", "number":
		return true
	case "object":
		return s.Properties == nil && s.AdditionalProperties != nil
	}
	return false
}
