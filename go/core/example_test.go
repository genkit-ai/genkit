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

package core_test

import (
	"context"
	"fmt"
	"strings"

	"github.com/genkit-ai/genkit-go/v2/core"
)

// This example demonstrates defining a simple flow.
func ExampleNewFlow() {
	flow := core.NewFlow("uppercase",
		func(ctx context.Context, input string) (string, error) {
			return strings.ToUpper(input), nil
		},
	)

	result, err := flow.Run(context.Background(), "hello")
	if err != nil {
		fmt.Println("Error:", err)
		return
	}
	fmt.Println(result)
	// Output: HELLO
}

// This example demonstrates defining a streaming flow.
func ExampleNewStreamingFlow() {
	flow := core.NewStreamingFlow("countdown",
		func(ctx context.Context, start int, cb core.StreamCallback[int]) (string, error) {
			for i := start; i > 0; i-- {
				if cb != nil {
					if err := cb(ctx, i); err != nil {
						return "", err
					}
				}
			}
			return "Done!", nil
		},
	)

	iter := flow.Stream(context.Background(), 3)
	iter(func(val *core.FlowStreamValue[string, int], err error) bool {
		if err != nil {
			fmt.Println("Error:", err)
			return false
		}
		if val.Done {
			fmt.Println("Result:", val.Output)
		} else {
			fmt.Println("Count:", val.Chunk)
		}
		return true
	})
	// Output:
	// Count: 3
	// Count: 2
	// Count: 1
	// Result: Done!
}

// This example demonstrates using Run to create traced sub-steps.
func ExampleRun() {
	flow := core.NewFlow("pipeline",
		func(ctx context.Context, input string) (string, error) {
			upper, err := core.Run(ctx, "toUpper", func(ctx context.Context) (string, error) {
				return strings.ToUpper(input), nil
			})
			if err != nil {
				return "", err
			}

			result, err := core.Run(ctx, "addPrefix", func(ctx context.Context) (string, error) {
				return "RESULT: " + upper, nil
			})
			return result, err
		},
	)

	result, err := flow.Run(context.Background(), "hello")
	if err != nil {
		fmt.Println("Error:", err)
		return
	}
	fmt.Println(result)
	// Output: RESULT: HELLO
}
