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

// Command jsonschemagen generates Go types from a JSON Schema $defs document
// using an opt-in YAML configuration file.
package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"go/ast"
	"go/format"
	"go/parser"
	"go/token"
	"io"
	"log"
	"maps"
	"net/http"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"time"
	"unicode"
)

const (
	schemaEnvVar       = "GENKIT_SCHEMA"
	localSchemaFile    = "genkit-schema.json"
	monorepoSchemaPath = "../genkit-tools/genkit-schema.json"
	defaultConfigPath  = "schemas.yaml"
	refPrefix          = "#/$defs/"
)

var (
	schemaFlag = flag.String("schema", "", fmt.Sprintf("path or URL to genkit-schema.json (defaults to $%s, ./%s, or %s)", schemaEnvVar, localSchemaFile, monorepoSchemaPath))
	configFlag = flag.String("config", defaultConfigPath, "path to YAML config file")
	outputDir  = flag.String("outdir", ".", "root directory to write generated files to")
	noFormat   = flag.Bool("nofmt", false, "do not gofmt generated output")
)

func main() {
	log.SetPrefix("jsonschemagen: ")
	log.SetFlags(0)
	flag.Usage = func() {
		out := flag.CommandLine.Output()
		fmt.Fprintf(out, "usage: jsonschemagen [flags]\n")
		flag.PrintDefaults()
	}
	flag.Parse()
	if flag.NArg() != 0 {
		flag.Usage()
		os.Exit(1)
	}
	schemaPath := resolveSchemaPath(*schemaFlag)
	if err := run(schemaPath, *configFlag, *outputDir, *noFormat); err != nil {
		log.Fatal(err)
	}
}

func resolveSchemaPath(flagVal string) string {
	if flagVal != "" {
		return flagVal
	}
	if envVal := os.Getenv(schemaEnvVar); envVal != "" {
		return envVal
	}
	if _, err := os.Stat(localSchemaFile); err == nil {
		return localSchemaFile
	}
	return monorepoSchemaPath
}

func isHTTPURL(s string) bool {
	return strings.HasPrefix(s, "https://") || strings.HasPrefix(s, "http://")
}

// normalizeSchemaURL rewrites GitHub /blob/ and /raw/ file URLs to
// raw.githubusercontent.com.
func normalizeSchemaURL(rawURL string) string {
	u, err := url.Parse(rawURL)
	if err != nil || !strings.EqualFold(u.Host, "github.com") {
		return rawURL
	}
	parts := strings.Split(strings.TrimPrefix(u.Path, "/"), "/")
	if len(parts) < 5 || (parts[2] != "blob" && parts[2] != "raw") {
		return rawURL
	}
	u.Host = "raw.githubusercontent.com"
	u.Path = "/" + parts[0] + "/" + parts[1] + "/" + strings.Join(parts[3:], "/")
	u.RawQuery = ""
	u.Fragment = ""
	return u.String()
}

func readSchema(source string) (data []byte, isRemote bool, err error) {
	if isHTTPURL(source) {
		fetchURL := normalizeSchemaURL(source)
		client := &http.Client{Timeout: 30 * time.Second}
		resp, err := client.Get(fetchURL)
		if err != nil {
			return nil, true, fmt.Errorf("fetch %s: %w", fetchURL, err)
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			return nil, true, fmt.Errorf("fetch %s: unexpected HTTP status %s", fetchURL, resp.Status)
		}
		data, err := io.ReadAll(resp.Body)
		if err != nil {
			return nil, true, fmt.Errorf("read %s: %w", fetchURL, err)
		}
		return data, true, nil
	}

	data, err = os.ReadFile(source)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, false, fmt.Errorf("schema file %q not found (set -schema flag or %s environment variable to a local path or URL)", source, schemaEnvVar)
		}
		return nil, false, err
	}
	return data, false, nil
}

func run(schemaSource, configFile, outRoot string, skipFormat bool) error {
	data, isRemote, err := readSchema(schemaSource)
	if err != nil {
		return err
	}

	var doc *Schema
	if err := json.Unmarshal(data, &doc); err != nil {
		return fmt.Errorf("parse %s: %w", schemaSource, err)
	}
	if doc == nil || len(doc.Defs) == 0 {
		return fmt.Errorf("%s: no $defs found", schemaSource)
	}

	cfg, err := loadConfig(configFile)
	if err != nil {
		return err
	}

	// Hoist inline enums and structs from $defs so they can be opted into and
	// referenced as named Go types.
	allSchemas := doc.Defs
	nameAnonymousTypes(allSchemas)

	idx, err := buildTypeIndex(cfg, allSchemas)
	if err != nil {
		return err
	}

	if outRoot == "" {
		outRoot = "."
	}

	type renderedFile struct {
		path string
		src  []byte
	}
	var outputs []renderedFile

	for _, dir := range slices.Sorted(maps.Keys(cfg.Packages)) {
		pcfg := cfg.Packages[dir]
		pkg := idx.pkgByDir[path.Clean(dir)]

		gen := &generator{
			pkg:        pkg,
			pkgCfg:     pcfg,
			allSchemas: allSchemas,
			index:      idx,
			imports:    map[string]bool{},
		}
		src, err := gen.generate()
		if err != nil {
			return fmt.Errorf("package %s: %w", dir, err)
		}

		if !skipFormat {
			src, err = format.Source(src)
			if err != nil {
				return fmt.Errorf("format package %s: %w", dir, err)
			}
		}

		outFile := filepath.Join(outRoot, filepath.FromSlash(pkg.dir), "gen.go")
		outputs = append(outputs, renderedFile{path: outFile, src: src})
	}

	for _, out := range outputs {
		if err := os.MkdirAll(filepath.Dir(out.path), 0o755); err != nil {
			return err
		}
		if err := os.WriteFile(out.path, out.src, 0o644); err != nil {
			return err
		}
		log.Printf("wrote %s\n", out.path)
	}

	if isRemote {
		localPath := filepath.Join(outRoot, localSchemaFile)
		if err := os.MkdirAll(filepath.Dir(localPath), 0o755); err != nil {
			return err
		}
		if err := os.WriteFile(localPath, data, 0o644); err != nil {
			return err
		}
		log.Printf("wrote %s\n", localPath)
	}

	return nil
}

// nameAnonymousTypes hoists inline enum and struct properties into top-level
// $defs entries named <Parent><Field> and replaces the inline schema with a $ref.
func nameAnonymousTypes(schemas map[string]*Schema) {
	var nameFields func(prefix string, props map[string]*Schema)
	nameFields = func(prefix string, props map[string]*Schema) {
		for _, fieldName := range slices.Sorted(maps.Keys(props)) {
			fs := props[fieldName]
			if fs == nil {
				continue
			}
			if fs.Enum != nil || (fs.Type.Any() == "object" && fs.Properties != nil) {
				fname := adjustIdentifier(fieldName)
				newName := prefix + fname
				schemas[newName] = fs
				props[fieldName] = &Schema{Ref: refPrefix + newName}
				nameFields(newName, fs.Properties)
			}
		}
	}
	for _, typeName := range slices.Sorted(maps.Keys(schemas)) {
		if ts := schemas[typeName]; ts != nil {
			nameFields(typeName, ts.Properties)
		}
	}
}

const license = `// Copyright 2026 Google LLC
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
`

// stdlibImports maps common Go standard library package identifiers used in
// explicit field type overrides to their full import paths.
var stdlibImports = map[string]string{
	"json": "encoding/json",
	"time": "time",
	"url":  "net/url",
}

type generator struct {
	pkg        pkgInfo
	pkgCfg     PackageConfig
	allSchemas map[string]*Schema
	index      *typeIndex
	imports    map[string]bool
	buf        bytes.Buffer
}

func (g *generator) pr(format string, args ...any) {
	fmt.Fprintf(&g.buf, format, args...)
}

func (g *generator) generate() ([]byte, error) {
	for _, imp := range g.pkgCfg.Imports {
		g.imports[imp] = true
	}

	for _, name := range slices.Sorted(maps.Keys(g.pkgCfg.Types)) {
		tcfg := g.pkgCfg.Types[name]
		if tcfg == nil {
			tcfg = &TypeConfig{}
		}
		if err := g.generateType(name, tcfg); err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
	}

	var out bytes.Buffer
	fmt.Fprintf(&out, "%s\n", license)
	fmt.Fprintf(&out, "// This file was generated by jsonschemagen. DO NOT EDIT.\n\n")
	fmt.Fprintf(&out, "package %s\n\n", g.pkg.name)

	if len(g.imports) > 0 {
		var std, other []string
		for _, imp := range slices.Sorted(maps.Keys(g.imports)) {
			first, _, _ := strings.Cut(imp, "/")
			if strings.Contains(first, ".") {
				other = append(other, imp)
			} else {
				std = append(std, imp)
			}
		}
		fmt.Fprintf(&out, "import (\n")
		for _, imp := range std {
			fmt.Fprintf(&out, "\t%q\n", imp)
		}
		if len(std) > 0 && len(other) > 0 {
			fmt.Fprintf(&out, "\n")
		}
		for _, imp := range other {
			fmt.Fprintf(&out, "\t%q\n", imp)
		}
		fmt.Fprintf(&out, ")\n\n")
	}

	out.Write(g.buf.Bytes())
	return out.Bytes(), nil
}

func (g *generator) generateType(name string, tcfg *TypeConfig) error {
	s := g.allSchemas[name]
	if s.Type.Any() == nil {
		if s.AllOf != nil {
			return errors.New("cannot generate allOf schema; bind it under externals instead")
		}
		if s.AnyOf != nil {
			return errors.New("cannot generate anyOf schema; bind it under externals instead")
		}
		return errors.New("schema has no type")
	}
	typ, ok := s.Type.Any().(string)
	if !ok {
		return fmt.Errorf("cannot handle multiple types: %v", s.Type.Any())
	}

	goName := g.index.types[name].goName

	if s.Enum != nil {
		if typ != "string" {
			return fmt.Errorf("unsupported enum type %q", typ)
		}
		if err := validateNonStructConfig(tcfg); err != nil {
			return err
		}
		return g.generateStringEnum(goName, s, tcfg)
	}

	if len(tcfg.Values) > 0 {
		return errors.New("values is only valid for string enums")
	}

	switch typ {
	case "object":
		if s.Properties == nil && s.AdditionalProperties != nil {
			if err := validateNonStructConfig(tcfg); err != nil {
				return err
			}
			expr, err := g.typeExpr(s)
			if err != nil {
				return err
			}
			g.generateDoc(s.Description, tcfg.Doc)
			g.pr("type %s %s\n\n", goName, expr)
			return nil
		}
		return g.generateStruct(goName, s, tcfg)
	case "array":
		if err := validateNonStructConfig(tcfg); err != nil {
			return err
		}
		if s.Items == nil {
			return errors.New("array type without items")
		}
		itemType, err := g.typeExpr(s.Items)
		if err != nil {
			return fmt.Errorf("items: %w", err)
		}
		g.generateDoc(s.Description, tcfg.Doc)
		g.pr("type %s []%s\n\n", goName, itemType)
		return nil
	default:
		return fmt.Errorf("unsupported schema type %q", typ)
	}
}

func validateNonStructConfig(tcfg *TypeConfig) error {
	if len(tcfg.Fields) > 0 {
		return errors.New("fields is only valid for struct types")
	}
	if len(tcfg.OmitFields) > 0 {
		return errors.New("omit_fields is only valid for struct types")
	}
	if len(tcfg.ExtraFields) > 0 {
		return errors.New("extra_fields is only valid for struct types")
	}
	if tcfg.TypeParams != "" {
		return errors.New("type_params is only valid for struct types")
	}
	return nil
}

func (g *generator) generateStruct(goName string, s *Schema, tcfg *TypeConfig) error {
	omitted := map[string]bool{}
	for _, f := range tcfg.OmitFields {
		if _, ok := s.Properties[f]; !ok {
			return fmt.Errorf("omit_fields: unknown property %q", f)
		}
		omitted[f] = true
	}
	for f := range tcfg.Fields {
		if _, ok := s.Properties[f]; !ok {
			return fmt.Errorf("fields: unknown property %q", f)
		}
		if omitted[f] {
			return fmt.Errorf("property %q is listed in both omit_fields and fields", f)
		}
	}

	g.generateDoc(s.Description, tcfg.Doc)
	g.pr("type %s%s struct {\n", goName, tcfg.TypeParams)

	for _, field := range slices.Sorted(maps.Keys(s.Properties)) {
		if omitted[field] {
			continue
		}
		fs := s.Properties[field]
		if g.isNeverSchema(fs) {
			continue
		}

		fcfg := tcfg.Fields[field]
		typeExpr := fcfg.Type
		if typeExpr != "" {
			g.collectImports(typeExpr)
		} else {
			var err error
			typeExpr, err = g.typeExpr(fs)
			if err != nil {
				return fmt.Errorf("%s: %w", field, err)
			}
		}

		g.generateDoc(fs.Description, fcfg.Doc)

		jsonTag := fmt.Sprintf(`json:"%s,omitempty"`, field)
		if fcfg.NoOmitEmpty {
			jsonTag = fmt.Sprintf(`json:"%s"`, field)
		}
		fieldName := fcfg.Name
		if fieldName == "" {
			fieldName = adjustIdentifier(field)
		}
		g.pr("\t%s %s `%s`\n", fieldName, typeExpr, jsonTag)
	}

	for _, fname := range slices.Sorted(maps.Keys(tcfg.ExtraFields)) {
		typeExpr := tcfg.ExtraFields[fname]
		g.collectImports(typeExpr)
		g.pr("\t%s %s\n", fname, typeExpr)
	}

	g.pr("}\n\n")
	return nil
}

func (g *generator) generateStringEnum(goName string, s *Schema, tcfg *TypeConfig) error {
	validVals := map[string]bool{}
	for _, v := range s.Enum {
		validVals[v] = true
	}
	for v := range tcfg.Values {
		if !validVals[v] {
			return fmt.Errorf("values: unknown enum value %q", v)
		}
	}

	g.generateDoc(s.Description, tcfg.Doc)
	g.pr("type %s string\n\n", goName)
	g.pr("const (\n")
	for _, v := range s.Enum {
		if doc := tcfg.Values[v]; doc != "" {
			g.generateDoc("", doc)
		}
		goVName := goName + adjustIdentifier(v)
		g.pr("\t%s %s = %q\n", goVName, goName, v)
	}
	g.pr(")\n\n")
	return nil
}

func (g *generator) generateDoc(schemaDesc, cfgDoc string) {
	text := cfgDoc
	if text == "" {
		text = schemaDesc
	}
	if text == "" {
		return
	}
	text = strings.TrimRight(text, "\n")
	for _, line := range strings.Split(text, "\n") {
		if line == "" {
			g.pr("//\n")
		} else {
			g.pr("// %s\n", line)
		}
	}
}

// typeExpr returns the Go type expression for s, recording any needed imports.
func (g *generator) typeExpr(s *Schema) (string, error) {
	if s == nil {
		return "any", nil
	}
	if s.Ref != "" {
		s2, name, err := g.resolveRef(s.Ref)
		if err != nil {
			return "", err
		}
		// Nested property refs (e.g. "#/$defs/GenerateRequest/properties/messages")
		// do not denote a top-level Go type; resolve the target sub-schema directly.
		if strings.Count(s.Ref, "/") > 2 {
			return g.typeExpr(s2)
		}
		return g.refTypeExpr(name)
	}
	if inner := unwrapNullable(s); inner != nil {
		return g.typeExpr(inner)
	}
	if s.Type.Any() == nil {
		return "any", nil
	}
	typ, ok := s.Type.Any().(string)
	if !ok {
		return "", fmt.Errorf("cannot handle multiple types %v (set explicit field type in config)", s.Type.Any())
	}
	switch typ {
	case "object":
		if s.Properties == nil {
			if s.AdditionalProperties == nil {
				return "", errors.New("object with no properties or additionalProperties")
			}
			vte, err := g.typeExpr(s.AdditionalProperties)
			if err != nil {
				return "", err
			}
			return "map[string]" + vte, nil
		}
		return "any", nil
	case "array":
		el, err := g.typeExpr(s.Items)
		if err != nil {
			return "", err
		}
		return "[]" + el, nil
	case "string":
		return "string", nil
	case "boolean":
		return "bool", nil
	case "number":
		return "float64", nil
	case "":
		return "any", nil
	default:
		return "", fmt.Errorf("unsupported type %q", typ)
	}
}

// refTypeExpr resolves a top-level $defs name to its Go type expression in g.pkg.
func (g *generator) refTypeExpr(name string) (string, error) {
	b, ok := g.index.types[name]
	if !ok {
		return "", fmt.Errorf("referenced type %q is not listed in packages or externals", name)
	}
	if b.refType != "" {
		expr := b.refType
		if b.pkg.dir == g.pkg.dir {
			expr = stripLocalPkg(expr, g.pkg.name)
		}
		g.collectImports(expr)
		return expr, nil
	}

	qualName := b.goName
	if b.pkg.dir != g.pkg.dir {
		if b.pkg.importPath == "" {
			return "", fmt.Errorf("cross-package reference to %q requires module in config", name)
		}
		g.imports[b.pkg.importPath] = true
		qualName = b.pkg.name + "." + b.goName
	}

	typeArgs := typeParamArgs(b.typeParams)
	if b.valueType {
		return qualName + typeArgs, nil
	}
	return "*" + qualName + typeArgs, nil
}

// stripLocalPkg removes a package qualifier matching pkgName from typeExpr
// without modifying identifiers that merely contain pkgName as a substring.
func stripLocalPkg(typeExpr, pkgName string) string {
	expr, err := parser.ParseExpr(typeExpr)
	if err != nil {
		return typeExpr
	}
	var rewrite func(ast.Expr) ast.Expr
	rewrite = func(e ast.Expr) ast.Expr {
		switch x := e.(type) {
		case *ast.SelectorExpr:
			if id, ok := x.X.(*ast.Ident); ok && id.Name == pkgName {
				return x.Sel
			}
		case *ast.StarExpr:
			x.X = rewrite(x.X)
		case *ast.ArrayType:
			x.Elt = rewrite(x.Elt)
		case *ast.MapType:
			x.Key = rewrite(x.Key)
			x.Value = rewrite(x.Value)
		case *ast.IndexExpr:
			x.X = rewrite(x.X)
			x.Index = rewrite(x.Index)
		case *ast.IndexListExpr:
			x.X = rewrite(x.X)
			for i, idx := range x.Indices {
				x.Indices[i] = rewrite(idx)
			}
		}
		return e
	}
	var buf bytes.Buffer
	if err := format.Node(&buf, token.NewFileSet(), rewrite(expr)); err != nil {
		return typeExpr
	}
	return buf.String()
}

// collectImports inspects a Go type expression and adds imports for any
// qualified package identifiers belonging to the module or known stdlib packages.
func (g *generator) collectImports(typeExpr string) {
	expr, err := parser.ParseExpr(typeExpr)
	if err != nil {
		return
	}
	ast.Inspect(expr, func(n ast.Node) bool {
		sel, ok := n.(*ast.SelectorExpr)
		if !ok {
			return true
		}
		id, ok := sel.X.(*ast.Ident)
		if !ok || id.Name == g.pkg.name {
			return true
		}
		if imp, ok := g.index.importByIdent[id.Name]; ok && imp != g.pkg.importPath {
			g.imports[imp] = true
		} else if imp, ok := stdlibImports[id.Name]; ok {
			g.imports[imp] = true
		}
		return true
	})
}

// isNeverSchema reports whether s (following any $ref chain) carries a "not"
// constraint, which Zod emits for z.never() fields.
func (g *generator) isNeverSchema(s *Schema) bool {
	seen := map[string]bool{}
	for s != nil {
		if s.Not != nil {
			return true
		}
		if s.Ref == "" || seen[s.Ref] {
			return false
		}
		seen[s.Ref] = true
		next, _, err := g.resolveRef(s.Ref)
		if err != nil {
			return false
		}
		s = next
	}
	return false
}

// unwrapNullable unwraps {"anyOf": [T, {"type": "null"}]} to T.
func unwrapNullable(s *Schema) *Schema {
	if len(s.AnyOf) != 2 {
		return nil
	}
	isNull := func(sub *Schema) bool {
		if sub == nil {
			return false
		}
		typ, ok := sub.Type.Any().(string)
		return ok && typ == "null"
	}
	if isNull(s.AnyOf[0]) && !isNull(s.AnyOf[1]) {
		return s.AnyOf[1]
	}
	if isNull(s.AnyOf[1]) && !isNull(s.AnyOf[0]) {
		return s.AnyOf[0]
	}
	return nil
}

// resolveRef resolves a local JSON Pointer reference against all $defs.
func (g *generator) resolveRef(ref string) (*Schema, string, error) {
	name, ok := strings.CutPrefix(ref, refPrefix)
	if !ok {
		return nil, "", fmt.Errorf("ref %q does not begin with prefix %q", ref, refPrefix)
	}
	parts := strings.Split(name, "/")
	s, ok := g.allSchemas[parts[0]]
	if !ok || s == nil {
		return nil, "", fmt.Errorf("unknown or null type in reference: %q", parts[0])
	}
	for i := 1; i < len(parts); i++ {
		switch parts[i] {
		case "properties":
			if i+1 >= len(parts) {
				return nil, "", fmt.Errorf("invalid ref (ends in properties): %q", ref)
			}
			s = s.Properties[parts[i+1]]
			i++
		case "additionalProperties":
			s = s.AdditionalProperties
		case "items":
			s = s.Items
		default:
			return nil, "", fmt.Errorf("cannot handle ref segment %q in %q", parts[i], ref)
		}
		if s == nil {
			return nil, "", fmt.Errorf("ref path not found: %q", ref)
		}
	}
	return s, parts[0], nil
}

// commonInitialisms is the standard Go set of initialisms (per the Go style
// guide and staticcheck ST1003), plus MIME and PID which appear in Genkit schemas.
var commonInitialisms = map[string]bool{
	"ACL":   true,
	"API":   true,
	"ASCII": true,
	"CPU":   true,
	"CSS":   true,
	"DNS":   true,
	"EOF":   true,
	"GID":   true,
	"GUID":  true,
	"HTML":  true,
	"HTTP":  true,
	"HTTPS": true,
	"ID":    true,
	"IP":    true,
	"JSON":  true,
	"LHS":   true,
	"MIME":  true,
	"PID":   true,
	"QPS":   true,
	"RAM":   true,
	"RHS":   true,
	"RPC":   true,
	"SLA":   true,
	"SMTP":  true,
	"SQL":   true,
	"SSH":   true,
	"TCP":   true,
	"TLS":   true,
	"TTL":   true,
	"UDP":   true,
	"UI":    true,
	"UID":   true,
	"URI":   true,
	"URL":   true,
	"UTF8":  true,
	"UUID":  true,
	"VM":    true,
	"XML":   true,
	"XMPP":  true,
	"XSRF":  true,
	"XSS":   true,
}

// adjustIdentifier converts a schema identifier (camelCase, PascalCase,
// kebab-case, or snake_case) into an exported Go identifier with idiomatic
// initialism capitalization (e.g. "id" -> "ID", "url" -> "URL",
// "jsonSchema" -> "JSONSchema", "traceIds" -> "TraceIDs").
func adjustIdentifier(name string) string {
	words := splitIdentifierWords(name)
	var b strings.Builder
	for _, w := range words {
		b.WriteString(formatIdentifierWord(w))
	}
	return b.String()
}

// splitIdentifierWords splits an identifier on '-', '_', and camelCase/PascalCase
// word boundaries, preserving existing plural initialisms such as "IDs" or "URLs".
func splitIdentifierWords(s string) []string {
	runes := []rune(s)
	var words []string
	start := -1
	flush := func(end int) {
		if start >= 0 && start < end {
			words = append(words, string(runes[start:end]))
		}
		start = -1
	}
	for i, r := range runes {
		if r == '-' || r == '_' {
			flush(i)
			continue
		}
		if start < 0 {
			start = i
			continue
		}
		prev := runes[i-1]
		if unicode.IsUpper(r) {
			if unicode.IsLower(prev) || unicode.IsDigit(prev) {
				flush(i)
				start = i
			} else if unicode.IsUpper(prev) && i+1 < len(runes) && unicode.IsLower(runes[i+1]) {
				isPluralS := runes[i+1] == 's' && (i+2 == len(runes) || !unicode.IsLower(runes[i+2]))
				if !isPluralS {
					flush(i)
					start = i
				}
			}
		}
	}
	flush(len(runes))
	return words
}

func formatIdentifierWord(w string) string {
	if w == "" {
		return ""
	}
	upper := strings.ToUpper(w)
	if commonInitialisms[upper] {
		return upper
	}
	if len(w) > 1 && w[len(w)-1] == 's' {
		base := strings.ToUpper(w[:len(w)-1])
		if commonInitialisms[base] {
			return base + "s"
		}
	}
	runes := []rune(w)
	runes[0] = unicode.ToUpper(runes[0])
	return string(runes)
}

// typeParamArgs converts a Go type-parameter list like "[State any]" or
// "[A any, B comparable]" into the matching type-argument list "[State]"
// or "[A, B]". Returns "" for an empty input.
func typeParamArgs(typeparams string) string {
	inner := strings.TrimSpace(typeparams)
	if inner == "" {
		return ""
	}
	inner = strings.TrimPrefix(inner, "[")
	inner = strings.TrimSuffix(inner, "]")
	var names []string
	for _, clause := range strings.Split(inner, ",") {
		fields := strings.Fields(strings.TrimSpace(clause))
		if len(fields) == 0 {
			continue
		}
		names = append(names, fields[0])
	}
	if len(names) == 0 {
		return ""
	}
	return "[" + strings.Join(names, ", ") + "]"
}
