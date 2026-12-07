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

package genkit

import (
	"context"
	"errors"
	"testing"
)

// TestBidiConnectionRecordedAbortWins pins that a cause the framework recorded
// against a connection still becomes the session's error even when the
// caller's context was cancelled first.
func TestBidiConnectionRecordedAbortWins(t *testing.T) {
	ctx, cancel := context.WithCancelCause(context.Background())
	defer cancel(nil)

	action := NewBidiAction(ActionTypeCustom, "test/recorded-abort", nil,
		func(ctx context.Context, _ struct{}, inCh <-chan string, outCh chan<- string) (string, error) {
			for range inCh {
			}
			return "committed", nil
		})
	conn, err := action.Connect(ctx, struct{}{})
	if err != nil {
		t.Fatalf("Connect() error = %v", err)
	}

	abort := errors.New("stream callback failed")
	cancel(errors.New("caller gave up"))
	conn.cancel(abort)
	if err := conn.Close(); err != nil {
		t.Fatalf("Close() error = %v", err)
	}
	<-conn.Done()
	if _, err := conn.Output(); !errors.Is(err, abort) {
		t.Errorf("Output() error = %v, want the recorded abort %v", err, abort)
	}
}
