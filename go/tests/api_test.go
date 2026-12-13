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

package api_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/goccy/go-yaml"
)

type testFile struct {
	App   string
	Tests []test
}

type test struct {
	Path string
	Post any
	Body any
}

func freePort(t *testing.T) int {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("allocate port: %v", err)
	}
	port := ln.Addr().(*net.TCPAddr).Port
	_ = ln.Close()
	return port
}

func TestReflectionAPI(t *testing.T) {
	filenames, err := filepath.Glob(filepath.FromSlash("../../tests/specs/reflection_api.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	for _, fn := range filenames {
		if filepath.Base(fn) == "pnpm-lock.yaml" {
			continue
		}
		data, err := os.ReadFile(fn)
		if err != nil {
			t.Fatal(err)
		}
		var file testFile
		if err := yaml.Unmarshal(data, &file); err != nil {
			t.Fatal(err)
		}
		t.Run(file.App, func(t *testing.T) {
			binPath := buildGenkitApp(t, file.App)
			baseURL := startReadyApp(t, binPath)
			t.Log("app ready")
			for _, test := range file.Tests {
				runTest(t, baseURL, test)
			}
		})
	}
}

// startReadyApp runs the compiled app on a free port, waits for its health
// endpoint, and stops it when t ends. freePort releases its listener before
// the app binds, so another process can take the port first; the app then
// fails to start and exits, and the start is retried on a new port.
func startReadyApp(t *testing.T, binPath string) string {
	t.Helper()
	const attempts = 3
	var lastErr error
	for range attempts {
		port := freePort(t)
		baseURL := fmt.Sprintf("http://127.0.0.1:%d", port)
		// Start the runtime timeout only after compilation succeeds so slow
		// parallel -race builds in CI do not exhaust the app budget.
		ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
		exited, err := startGenkitApp(ctx, binPath, port)
		if err != nil {
			cancel()
			t.Fatal(err)
		}
		err = waitReady(ctx, baseURL, exited)
		if err == nil {
			t.Cleanup(func() {
				cancel()
				t.Logf("app exited: %v", <-exited)
			})
			return baseURL
		}
		cancel()
		if !errors.Is(err, errAppExited) {
			t.Logf("app exited: %v", <-exited)
			t.Fatalf("app did not become ready on %s: %v", baseURL, err)
		}
		lastErr = err
		t.Logf("app on %s exited before becoming ready, retrying on a new port: %v", baseURL, err)
	}
	t.Fatalf("app did not start after %d attempts: %v", attempts, lastErr)
	return ""
}

var errAppExited = errors.New("app exited")

// waitReady polls the app's health endpoint until it answers 200, the app
// exits, or ctx ends. Each probe is bound to ctx so a server that accepts
// but never answers cannot outlast the startup budget.
func waitReady(ctx context.Context, baseURL string, exited <-chan error) error {
	for {
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, baseURL+"/api/__health", nil)
		if err != nil {
			return err
		}
		if res, err := http.DefaultClient.Do(req); err == nil {
			_ = res.Body.Close()
			if res.StatusCode == http.StatusOK {
				return nil
			}
		}
		select {
		case err := <-exited:
			return fmt.Errorf("%w: %v", errAppExited, err)
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(50 * time.Millisecond):
		}
	}
}

func runTest(t *testing.T, baseURL string, test test) {
	t.Run(test.Path[1:], func(t *testing.T) {
		if t.Name() == "TestReflectionAPI/test_app/api/actions" {
			t.Skip("FIXME: skipping because Go and JS schemas are not aligned")
		}
		url := baseURL + test.Path
		var (
			res *http.Response
			err error
		)
		if test.Post != nil {
			body, err := json.Marshal(yamlToJSON(test.Post))
			if err != nil {
				t.Fatal(err)
			}
			res, err = http.Post(url, "application/json", bytes.NewReader(body))
		} else {
			res, err = http.Get(url)
		}
		if err != nil {
			t.Fatal(err)
		}
		defer res.Body.Close()
		if res.StatusCode != http.StatusOK {
			t.Fatalf("got status %s", res.Status)
		}
		var got any
		dec := json.NewDecoder(res.Body)
		dec.UseNumber()
		if err := dec.Decode(&got); err != nil {
			t.Fatal(err)
		}
		want := yamlToJSON(test.Body)
		msgs := compare(got, want)
		if len(msgs) > 0 {
			t.Logf("%s", prettyJSON(got))
			t.Fatal(strings.Join(msgs, "\n"))
		}
	})
}

func buildGenkitApp(t *testing.T, dir string) string {
	t.Helper()
	// Compile the app first rather than using `go run` so the child process can
	// be terminated cleanly when the test ends.
	binPath := filepath.Join(t.TempDir(), filepath.Base(dir))
	cmd := exec.Command("go", "build", "-o", binPath, ".")
	cmd.Dir = dir
	cmd.Stderr = os.Stderr
	if err := cmd.Run(); err != nil {
		t.Fatalf("build %s: %v", dir, err)
	}
	return binPath
}

// startGenkitApp starts the app and returns a channel that receives its exit
// error once the process ends.
func startGenkitApp(ctx context.Context, binPath string, port int) (<-chan error, error) {
	cmd := exec.CommandContext(ctx, binPath)
	cmd.Dir = filepath.Dir(binPath)
	cmd.Env = append(os.Environ(), "GENKIT_ENV=dev", fmt.Sprintf("GENKIT_REFLECTION_PORT=%d", port))
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	cmd.WaitDelay = time.Second
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	exited := make(chan error, 1)
	go func() { exited <- cmd.Wait() }()
	return exited, nil
}

func compare(got, want any) []string {
	var msgs []string
	compare1(nil, got, want, func(path []string, format string, args ...any) {
		msg := fmt.Sprintf(format, args...)
		prefix := strings.Join(path, ".")
		if prefix == "" {
			prefix = "top level"
		}
		msgs = append(msgs, fmt.Sprintf("%s: %s", prefix, msg))
	})
	return msgs
}

func compare1(path []string, got, want any, add func([]string, string, ...any)) {
	check := func() {
		if got != want {
			add(path, "\ngot  %v (%[1]T)\nwant %v (%[2]T)", got, want)
		}
	}

	switch w := want.(type) {
	case map[string]any:
		g, ok := got.(map[string]any)
		if !ok {
			add(path, "want map, got %T", got)
			return
		}
		for k, wv := range w {
			gv, ok := g[k]
			if !ok {
				add(path, "missing key %q", k)
			} else {
				compare1(append(path, k), gv, wv, add)
			}
		}
	case int:
		if n, ok := got.(json.Number); ok {
			g, err := n.Int64()
			if err != nil {
				add(path, "got number %s, want %d (%[2]T)", n, w)
			}
			if g != int64(w) {
				add(path, "got %d, want %d", g, w)
			}
		} else {
			check()
		}
	case uint64:
		if n, ok := got.(json.Number); ok {
			g, err := n.Int64()
			if err != nil {
				add(path, "got number %s, want %d (%[2]T)", n, w)
			}
			if uint64(g) != w {
				add(path, "got %d, want %d", g, w)
			}
		} else {
			check()
		}

	case float64:
		if n, ok := got.(json.Number); ok {
			g, err := n.Float64()
			if err != nil {
				add(path, "got number %s, want %f (%[2]T)", n, w)
			}
			if g != w {
				add(path, "got %f, want %f", g, w)
			}
		} else {
			check()
		}

	case []any:
		g, ok := got.([]any)
		if !ok {
			add(path, "want slice, got %T", got)
			return
		}
		if len(g) != len(w) {
			add(path, "got slice length %d, want %d", len(g), len(w))
			return
		}
		for i, ew := range w {
			compare1(append(path, strconv.Itoa(i)), g[i], ew, add)
		}
	default:
		check()
	}
}

// The yaml package unmarshals using different types than
// the json package. Convert the yaml form to the JSON form.
func yamlToJSON(y any) any {
	switch y := y.(type) {
	case map[any]any:
		j := map[string]any{}
		for k, v := range y {
			j[fmt.Sprint(k)] = yamlToJSON(v)
		}
		return j
	case []any:
		j := make([]any, len(y))
		for i, e := range y {
			j[i] = yamlToJSON(e)
		}
		return j
	default:
		return y
	}
}

func prettyJSON(x any) string {
	var sb strings.Builder
	enc := json.NewEncoder(&sb)
	enc.SetIndent("", "    ")
	if err := enc.Encode(x); err != nil {
		panic(err)
	}
	return sb.String()
}
