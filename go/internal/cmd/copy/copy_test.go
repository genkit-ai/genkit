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
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
)

func TestParseCommand(t *testing.T) {
	for _, test := range []struct {
		line    string
		want    *command
		wantErr bool
	}{
		{"", nil, false},
		{"x", nil, false},
		{"//coopy:x", nil, false},
		{"// copy:x", nil, false},
		{"//copy:start", nil, true},
		{"//copy:start file sink", &command{"start", "file", "sink"}, false},
		{"//copy:stop", &command{name: "stop"}, false},
		{"//copy:sink foo", &command{name: "sink", sink: "foo"}, false},
		{"//copy:endsink bar", &command{name: "endsink", sink: "bar"}, false},
	} {
		got, err := parseCommand([]byte(test.line))
		if err != nil {
			if !test.wantErr {
				t.Fatalf("%q: got error %q", test.line, err)
			}
			continue
		}
		if !cmp.Equal(got, test.want, cmp.AllowUnexported(command{})) {
			t.Errorf("%q:\ngot  %+v\nwant %+v", test.line, got, test.want)
		}

	}
}

func TestFull(t *testing.T) {
	files, err := filepath.Glob(filepath.Join("testdata", "*.txt"))
	if err != nil {
		t.Fatal(err)
	}

	doit := func(t *testing.T, dest, src []byte) []byte {
		chunks, err := parseSource(src)
		if err != nil {
			t.Fatal(err)
		}
		if err := setChunkFilenames(chunks, "source", ""); err != nil {
			t.Fatal(err)
		}
		pieces, err := parseDest(dest)
		if err != nil {
			t.Fatal(err)
		}
		if err := insertChunksIntoPieces(pieces, chunks); err != nil {
			t.Fatal(err)
		}
		return concatPieces(pieces)
	}

	for _, file := range files {
		t.Run(strings.TrimPrefix(filepath.Base(file), ".txt"), func(t *testing.T) {
			ar, err := parseTxtarFile(file)
			if err != nil {
				t.Fatal(err)
			}
			var source, dest, want []byte
			for _, f := range ar {
				switch f.name {
				case "source":
					source = f.data
				case "dest":
					dest = f.data
				case "want":
					want = f.data
				default:
					t.Fatal("unknown txtar filename")
				}
			}
			got := doit(t, dest, source)
			if diff := cmp.Diff(want, got); diff != "" {
				t.Errorf("mismatch (-want, +got)\n%s", diff)
			}

			// Running it on the output should produce the same result.
			got = doit(t, got, source)
			if diff := cmp.Diff(want, got); diff != "" {
				t.Errorf("second time: mismatch (-want, +got)\n%s", diff)
			}
		})
	}
}

type txtarFile struct {
	name string
	data []byte
}

// parseTxtarFile splits a txtar archive on "-- <name> --" header lines. As in
// golang.org/x/tools/txtar, a marker needs a non-blank name, text before the
// first marker is ignored, and each non-empty file ends with a newline.
func parseTxtarFile(filename string) ([]txtarFile, error) {
	raw, err := os.ReadFile(filename)
	if err != nil {
		return nil, err
	}
	var files []txtarFile
	curIdx := -1
	for len(raw) > 0 {
		var line []byte
		if i := bytes.IndexByte(raw, '\n'); i >= 0 {
			line, raw = raw[:i+1], raw[i+1:]
		} else {
			line, raw = raw, nil
		}
		trimmed := bytes.TrimSuffix(bytes.TrimSuffix(line, []byte("\n")), []byte("\r"))
		if after, ok := bytes.CutPrefix(trimmed, []byte("-- ")); ok {
			if name, ok := bytes.CutSuffix(after, []byte(" --")); ok {
				if name := strings.TrimSpace(string(name)); name != "" {
					files = append(files, txtarFile{name: name})
					curIdx = len(files) - 1
					continue
				}
			}
		}
		if curIdx >= 0 {
			files[curIdx].data = append(files[curIdx].data, line...)
		}
	}
	for i := range files {
		if d := files[i].data; len(d) > 0 && d[len(d)-1] != '\n' {
			files[i].data = append(d, '\n')
		}
	}
	return files, nil
}

func TestUnused(t *testing.T) {
	chunks := []*chunk{{sink: "S"}}
	pieces := []*piece{{sink: "T"}}
	err := insertChunksIntoPieces(pieces, chunks)
	if err == nil {
		t.Fatal("want error")
	}
}

func TestRelativePathTo(t *testing.T) {
	for _, test := range []struct {
		p1, p2 string
		want   string
	}{
		{"a", "b", "a"},
		{"d/a", "d/b", "a"},
		{"d1/a", "b", "d1/a"},
		{"a", "d1/b", "../a"},
		{"d1/a", "d2/b", "../d1/a"},
		{"g.go", "../vertexai/v.go", "../copy/g.go"},
	} {
		got, err := relativePathTo(test.p1, test.p2)
		if err != nil {
			t.Fatal(err)
		}
		if got != test.want {
			t.Errorf("relativePathTo(%q, %q) = %q, want %q", test.p1, test.p2, got, test.want)
		}
	}
}
