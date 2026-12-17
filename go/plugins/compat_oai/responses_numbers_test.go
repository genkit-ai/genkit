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

package compat_oai

import (
	"strings"
	"testing"
)

// TestReplayKeepsLargeIntegers pins that an integer past float64's exact
// range, in a field the plugin does not know, replays as written, and as a
// number rather than a string.
func TestReplayKeepsLargeIntegers(t *testing.T) {
	out := convertOutput(t, `[{"type":"web_search_call","id":"ws_1","status":"completed","big":9007199254740993,"ratio":0.5}]`, true)
	items, err := toModelTurnItems(out.Message.Content, false, map[string]bool{}, true)
	if err != nil {
		t.Fatal(err)
	}
	got := asJSON(t, items)
	if !strings.Contains(got, `"big":9007199254740993`) || !strings.Contains(got, `"ratio":0.5`) {
		t.Errorf("items = %s, want the numbers exact", got)
	}
}
