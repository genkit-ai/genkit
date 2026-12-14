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

package action_test

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"

	"genkit.dev/genkit/v2"
	"genkit.dev/genkit/v2/action"
	"genkit.dev/genkit/v2/status"
)

func TestNewBackgroundActionValidation(t *testing.T) {
	noopStart := func(context.Context, string) (*action.Operation[string], error) { return nil, nil }
	noopCheck := func(context.Context, *action.Operation[string]) (*action.Operation[string], error) { return nil, nil }

	for _, tc := range []struct {
		name string
		fn   func()
	}{
		{"empty name", func() { newBackgroundAction("", action.TypeCustom, nil, noopStart, noopCheck, nil) }},
		{"nil startFn", func() { newBackgroundAction[string, string]("test/a", action.TypeCustom, nil, nil, noopCheck, nil) }},
		{"nil checkFn", func() { newBackgroundAction("test/a", action.TypeCustom, nil, noopStart, nil, nil) }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			assertPanic(t, tc.fn, "NewBackground")
		})
	}
}

func TestBackgroundActionLifecycle(t *testing.T) {
	startFn := func(ctx context.Context, input string) (*action.Operation[string], error) {
		return &action.Operation[string]{ID: "op-1", Metadata: map[string]any{"input": input}}, nil
	}
	checkFn := func(ctx context.Context, op *action.Operation[string]) (*action.Operation[string], error) {
		return &action.Operation[string]{ID: op.ID, Done: true, Output: "completed", Metadata: map[string]any{}}, nil
	}
	cancelFn := func(ctx context.Context, op *action.Operation[string]) (*action.Operation[string], error) {
		return &action.Operation[string]{ID: op.ID, Done: true, Metadata: map[string]any{"cancelled": true}}, nil
	}

	t.Run("registers sub-actions and runs start, check, cancel", func(t *testing.T) {
		r := genkit.MustInit(context.Background())
		meta := map[string]any{"description": "A test background action"}
		ba := defineBackgroundAction(r, "test/full", action.TypeCustom, meta, startFn, checkFn, cancelFn)

		if !ba.SupportsCancel() {
			t.Error("SupportsCancel() = false, want true")
		}
		if got := ba.Desc().Description; got != "A test background action" {
			t.Errorf("Description = %q, want %q", got, "A test background action")
		}
		for _, key := range []string{
			action.KeyFromName(action.TypeCustom, "test/full"),
			action.KeyFromName(action.TypeCheckOperation, "test/full/check"),
			action.KeyFromName(action.TypeCancelOperation, "test/full/cancel"),
		} {
			if r.LookupAction(key) == nil {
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
		r := genkit.MustInit(context.Background())
		ba := defineBackgroundAction(r, "test/nocancel", action.TypeCustom, nil, startFn, checkFn, nil)

		if ba.SupportsCancel() {
			t.Error("SupportsCancel() = true, want false")
		}
		if r.LookupAction(action.KeyFromName(action.TypeCancelOperation, "test/nocancel/cancel")) != nil {
			t.Error("cancel action should not be registered")
		}
		op, err := ba.Start(context.Background(), "input")
		if err != nil {
			t.Fatalf("Start error: %v", err)
		}
		if _, err := ba.Cancel(context.Background(), op); !errors.Is(err, status.ErrUnimplemented) {
			t.Errorf("Cancel() error = %v, want %v", err, status.ErrUnimplemented)
		}
	})
	t.Run("nil operation return does not panic", func(t *testing.T) {
		ba := newBackgroundAction("test/nilop", action.TypeCustom, nil,
			func(context.Context, string) (*action.Operation[string], error) { return nil, nil },
			func(context.Context, *action.Operation[string]) (*action.Operation[string], error) { return nil, nil },
			func(context.Context, *action.Operation[string]) (*action.Operation[string], error) { return nil, nil },
		)
		op := &action.Operation[string]{ID: "op-1"}
		for _, tc := range []struct {
			name string
			call func() (*action.Operation[string], error)
		}{
			{"Start", func() (*action.Operation[string], error) { return ba.Start(context.Background(), "in") }},
			{"Check", func() (*action.Operation[string], error) { return ba.Check(context.Background(), op) }},
			{"Cancel", func() (*action.Operation[string], error) { return ba.Cancel(context.Background(), op) }},
		} {
			t.Run(tc.name, func(t *testing.T) {
				if _, err := tc.call(); !errors.Is(err, status.ErrInvalidOutput) {
					t.Errorf("%s error = %v, want %v", tc.name, err, status.ErrInvalidOutput)
				}
			})
		}
	})
}

func TestCheckOperation(t *testing.T) {
	r := genkit.MustInit(context.Background())
	ba := defineBackgroundAction(r, "test/checkop", action.TypeCustom, nil,
		func(ctx context.Context, input string) (*action.Operation[string], error) {
			return &action.Operation[string]{ID: "check-op", Metadata: map[string]any{}}, nil
		},
		func(ctx context.Context, op *action.Operation[string]) (*action.Operation[string], error) {
			return &action.Operation[string]{ID: op.ID, Done: true, Output: "checked", Metadata: map[string]any{}}, nil
		},
		nil,
	)
	nonBg := action.New(action.TypeCustom, "test/plain", nil, func(ctx context.Context, in string) (string, error) {
		return in, nil
	})
	r.RegisterActions(nonBg)

	op, err := ba.Start(context.Background(), "input")
	if err != nil {
		t.Fatalf("Start error: %v", err)
	}
	checked, err := r.CheckOperation(context.Background(), op)
	if err != nil {
		t.Fatalf("CheckOperation error: %v", err)
	}
	if !checked.Done || checked.Output != "checked" {
		t.Errorf("unexpected checked op: %+v", checked)
	}

	for _, tc := range []struct {
		name string
		op   *action.Operation[string]
	}{
		{"nil operation", nil},
		{"empty action", &action.Operation[string]{ID: "op-1"}},
		{"unknown action", &action.Operation[string]{ID: "op-1", Action: action.KeyFromName(action.TypeCustom, "test/nonexistent")}},
		{"non-background action", &action.Operation[string]{ID: "op-1", Action: nonBg.Desc().Key}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := r.CheckOperation(context.Background(), tc.op); !errors.Is(err, status.ErrInvalidArgument) {
				t.Errorf("CheckOperation(%s) error = %v, want %v", tc.name, err, status.ErrInvalidArgument)
			}
		})
	}

	t.Run("mismatched output type", func(t *testing.T) {
		wrongOut := &action.Operation[int]{ID: op.ID, Action: ba.Desc().Key}
		if _, err := r.CheckOperation(context.Background(), wrongOut); !errors.Is(err, status.ErrInvalidArgument) {
			t.Errorf("CheckOperation(mismatched output type) error = %v, want %v", err, status.ErrInvalidArgument)
		}
	})
}

func TestCancelOperation(t *testing.T) {
	r := genkit.MustInit(context.Background())
	ba := defineBackgroundAction(r, "test/cancelop", action.TypeCustom, nil,
		func(ctx context.Context, input string) (*action.Operation[string], error) {
			return &action.Operation[string]{ID: "cancel-op", Metadata: map[string]any{}}, nil
		},
		func(ctx context.Context, op *action.Operation[string]) (*action.Operation[string], error) {
			return op, nil
		},
		func(ctx context.Context, op *action.Operation[string]) (*action.Operation[string], error) {
			return &action.Operation[string]{ID: op.ID, Done: true, Output: "cancelled", Metadata: map[string]any{"cancelled": true}}, nil
		},
	)
	noCancel := defineBackgroundAction(r, "test/nocancelop", action.TypeCustom, nil,
		func(ctx context.Context, input string) (*action.Operation[string], error) {
			return &action.Operation[string]{ID: "nocancel-op", Metadata: map[string]any{}}, nil
		},
		func(ctx context.Context, op *action.Operation[string]) (*action.Operation[string], error) {
			return op, nil
		},
		nil,
	)
	nonBg := action.New(action.TypeCustom, "test/plain-cancel", nil, func(ctx context.Context, in string) (string, error) {
		return in, nil
	})
	r.RegisterActions(nonBg)

	op, err := ba.Start(context.Background(), "input")
	if err != nil {
		t.Fatalf("Start error: %v", err)
	}
	cancelled, err := r.CancelOperation(context.Background(), op)
	if err != nil {
		t.Fatalf("CancelOperation error: %v", err)
	}
	if !cancelled.Done || cancelled.Output != "cancelled" {
		t.Errorf("unexpected cancelled op: %+v", cancelled)
	}

	t.Run("unsupported cancel returns UNIMPLEMENTED", func(t *testing.T) {
		ncOp, err := noCancel.Start(context.Background(), "input")
		if err != nil {
			t.Fatalf("Start error: %v", err)
		}
		if _, err := r.CancelOperation(context.Background(), ncOp); !errors.Is(err, status.ErrUnimplemented) {
			t.Errorf("CancelOperation(no cancel) error = %v, want %v", err, status.ErrUnimplemented)
		}
	})

	for _, tc := range []struct {
		name string
		op   *action.Operation[string]
	}{
		{"nil operation", nil},
		{"empty action", &action.Operation[string]{ID: "op-1"}},
		{"unknown action", &action.Operation[string]{ID: "op-1", Action: action.KeyFromName(action.TypeCustom, "test/nonexistent")}},
		{"non-background action", &action.Operation[string]{ID: "op-1", Action: nonBg.Desc().Key}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := r.CancelOperation(context.Background(), tc.op); !errors.Is(err, status.ErrInvalidArgument) {
				t.Errorf("CancelOperation(%s) error = %v, want %v", tc.name, err, status.ErrInvalidArgument)
			}
		})
	}

	t.Run("mismatched output type", func(t *testing.T) {
		wrongOut := &action.Operation[int]{ID: op.ID, Action: ba.Desc().Key}
		if _, err := r.CancelOperation(context.Background(), wrongOut); !errors.Is(err, status.ErrInvalidArgument) {
			t.Errorf("CancelOperation(mismatched output type) error = %v, want %v", err, status.ErrInvalidArgument)
		}
	})
}

func defineBackgroundAction[In, Out any](r *genkit.Genkit, name string, atype action.Type, metadata map[string]any, startFn action.StartOpFunc[In, Out], checkFn action.CheckOpFunc[Out], cancelFn action.CancelOpFunc[Out]) *action.Background[In, Out] {
	a := newBackgroundAction(name, atype, metadata, startFn, checkFn, cancelFn)
	r.RegisterActions(a)
	return a
}

func newBackgroundAction[In, Out any](name string, atype action.Type, metadata map[string]any, startFn action.StartOpFunc[In, Out], checkFn action.CheckOpFunc[Out], cancelFn action.CancelOpFunc[Out]) *action.Background[In, Out] {
	return action.NewBackground(atype, name, &action.BackgroundOptions[In, Out]{Metadata: metadata, Check: checkFn, Cancel: cancelFn}, startFn)
}

func assertPanic(t *testing.T, fn func(), wantContains string) {
	t.Helper()
	defer func() {
		r := recover()
		if r == nil {
			t.Fatal("expected panic, got none")
		}
		msg := fmt.Sprint(r)
		if !strings.Contains(msg, wantContains) {
			t.Errorf("panic %q does not contain %q", msg, wantContains)
		}
	}()
	fn()
}
