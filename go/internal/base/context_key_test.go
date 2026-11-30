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

package base

import (
	"slices"
	"testing"
)

// TestPartSink_DropsPartsAttachedAfterClose pins the sink's lifetime: Close
// returns what was attached, in order, once, and a part attached after it,
// by a goroutine that outlived the call, is dropped rather than held.
func TestPartSink_DropsPartsAttachedAfterClose(t *testing.T) {
	var s PartSink
	s.Add("a")
	s.Add("b")
	s.AddMetadata(map[string]any{"k": 1})
	s.AddMetadata(map[string]any{"k": 2})
	if got, md := s.Close(); !slices.Equal(got, []any{"a", "b"}) || md["k"] != 2 {
		t.Fatalf("Close() = %v, %v; want [a b] and the later metadata value", got, md)
	}
	s.Add("late")
	s.AddMetadata(map[string]any{"late": true})
	if got, md := s.Close(); len(got) != 0 || len(md) != 0 {
		t.Errorf("Close() after a late Add = %v, %v; want nothing", got, md)
	}
	if len(s.parts) != 0 {
		t.Errorf("sink holds %v after close, want nothing", s.parts)
	}
}
