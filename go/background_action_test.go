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

package genkit

import (
	"context"
	"testing"
)

func TestNewBackgroundActionValidation(t *testing.T) {
	noopStart := func(context.Context, string) (*Operation[string], error) { return nil, nil }
	noopCheck := func(context.Context, *Operation[string]) (*Operation[string], error) { return nil, nil }

	for _, tc := range []struct {
		name string
		fn   func()
	}{
		{"empty name", func() { newBackgroundAction("", ActionTypeCustom, nil, noopStart, noopCheck, nil) }},
		{"nil startFn", func() { newBackgroundAction[string, string]("test/a", ActionTypeCustom, nil, nil, noopCheck, nil) }},
		{"nil checkFn", func() { newBackgroundAction("test/a", ActionTypeCustom, nil, noopStart, nil, nil) }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			assertPanic(t, tc.fn, "NewBackgroundAction")
		})
	}
}

func TestBackgroundActionLifecycle(t *testing.T) {
	startFn := func(ctx context.Context, input string) (*Operation[string], error) {
		return &Operation[string]{ID: "op-1", Metadata: map[string]any{"input": input}}, nil
	}
	checkFn := func(ctx context.Context, op *Operation[string]) (*Operation[string], error) {
		return &Operation[string]{ID: op.ID, Done: true, Output: "completed", Metadata: map[string]any{}}, nil
	}
	cancelFn := func(ctx context.Context, op *Operation[string]) (*Operation[string], error) {
		return &Operation[string]{ID: op.ID, Done: true, Metadata: map[string]any{"cancelled": true}}, nil
	}

	t.Run("registers sub-actions and runs start, check, cancel", func(t *testing.T) {
		r := MustInit(context.Background())
		meta := map[string]any{"description": "A test background action"}
		ba := defineBackgroundAction(r, "test/full", ActionTypeCustom, meta, startFn, checkFn, cancelFn)

		if !ba.SupportsCancel() {
			t.Error("SupportsCancel() = false, want true")
		}
		if got := ba.Desc().Description; got != "A test background action" {
			t.Errorf("Description = %q, want %q", got, "A test background action")
		}
		for _, key := range []string{
			KeyFromName(ActionTypeCustom, "test/full"),
			KeyFromName(ActionTypeCheckOperation, "test/full/check"),
			KeyFromName(ActionTypeCancelOperation, "test/full/cancel"),
		} {
			if LookupAction(r, key) == nil {
				t.Errorf("action %q not registered", key)
			}
		}

		op, err := ba.Start(context.Background(), "hello")
		if err != nil {
			t.Fatalf("Start error: %v", err)
		}
		if op.ID != "op-1" || op.Done || op.Action == "" {
			t.Fatalf("unexpected started op: %+v", op)
		}

		checked, err := ba.Check(context.Background(), op)
		if err != nil {
			t.Fatalf("Check error: %v", err)
		}
		if !checked.Done || checked.Output != "completed" {
			t.Errorf("unexpected checked op: %+v", checked)
		}

		cancelled, err := ba.Cancel(context.Background(), op)
		if err != nil {
			t.Fatalf("Cancel error: %v", err)
		}
		if !cancelled.Done {
			t.Error("cancelled.Done = false, want true")
		}
	})

	t.Run("without cancel omits cancel sub-action and rejects Cancel", func(t *testing.T) {
		r := MustInit(context.Background())
		ba := defineBackgroundAction(r, "test/nocancel", ActionTypeCustom, nil, startFn, checkFn, nil)

		if ba.SupportsCancel() {
			t.Error("SupportsCancel() = true, want false")
		}
		if LookupAction(r, KeyFromName(ActionTypeCancelOperation, "test/nocancel/cancel")) != nil {
			t.Error("cancel action should not be registered")
		}
		op, err := ba.Start(context.Background(), "input")
		if err != nil {
			t.Fatalf("Start error: %v", err)
		}
		if _, err := ba.Cancel(context.Background(), op); err == nil {
			t.Error("expected error for unsupported cancel, got nil")
		}
	})
}

func TestLookupBackgroundActionAndCheckOperation(t *testing.T) {
	r := MustInit(context.Background())
	ba := defineBackgroundAction(r, "test/checkop", ActionTypeCustom, nil,
		func(ctx context.Context, input string) (*Operation[string], error) {
			return &Operation[string]{ID: "check-op", Metadata: map[string]any{}}, nil
		},
		func(ctx context.Context, op *Operation[string]) (*Operation[string], error) {
			return &Operation[string]{ID: op.ID, Done: true, Output: "checked", Metadata: map[string]any{}}, nil
		},
		nil,
	)

	found := LookupBackgroundAction[string, string](r, KeyFromName(ActionTypeCustom, "test/checkop"))
	if found == nil || found.Name() != "test/checkop" {
		t.Fatalf("LookupBackgroundAction = %v, want test/checkop", found)
	}
	if missing := LookupBackgroundAction[string, string](r, KeyFromName(ActionTypeCustom, "test/nonexistent")); missing != nil {
		t.Errorf("LookupBackgroundAction(missing) = %v, want nil", missing)
	}

	op, err := ba.Start(context.Background(), "input")
	if err != nil {
		t.Fatalf("Start error: %v", err)
	}
	checked, err := CheckOperation[string, string](context.Background(), r, op)
	if err != nil {
		t.Fatalf("CheckOperation error: %v", err)
	}
	if !checked.Done || checked.Output != "checked" {
		t.Errorf("unexpected checked op: %+v", checked)
	}

	for _, tc := range []struct {
		name string
		op   *Operation[string]
	}{
		{"nil operation", nil},
		{"empty action", &Operation[string]{ID: "op-1"}},
		{"unknown action", &Operation[string]{ID: "op-1", Action: KeyFromName(ActionTypeCustom, "test/nonexistent")}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := CheckOperation[string, string](context.Background(), r, tc.op); err == nil {
				t.Errorf("CheckOperation(%s) = nil error, want error", tc.name)
			}
		})
	}
}
