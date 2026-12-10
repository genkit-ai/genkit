// Copyright 2025 Google LLC
// SPDX-License-Identifier: Apache-2.0

package googlegenai

import (
	genkit "github.com/genkit-ai/genkit-go/v2"
	"google.golang.org/genai"
)

const codeExecutionToolName = "code_execution"

// CodeExecutionResult represents the result of a code execution.
type CodeExecutionResult struct {
	Outcome string `json:"outcome"`
	Output  string `json:"output"`
}

// ExecutableCode represents executable code.
type ExecutableCode struct {
	Language string `json:"language"`
	Code     string `json:"code"`
}

// newCodeExecutionResultPart returns a provider-executed ToolResponse Part
// containing the result of server-side code execution.
func newCodeExecutionResultPart(outcome string, output string) *genkit.Part {
	return genkit.NewToolResponsePart(&genkit.ToolResponse{
		Name: codeExecutionToolName,
		Output: map[string]any{
			"outcome": outcome,
			"output":  output,
		},
		IsError:          outcome != "" && outcome != string(genai.OutcomeOK),
		ProviderExecuted: true,
	})
}

// newExecutableCodePart returns a provider-executed ToolRequest Part
// containing executable code run server-side by the model.
func newExecutableCodePart(language string, code string) *genkit.Part {
	return genkit.NewToolRequestPart(&genkit.ToolRequest{
		Name: codeExecutionToolName,
		Input: map[string]any{
			"language": language,
			"code":     code,
		},
		ProviderExecuted: true,
	})
}

// ToCodeExecutionResult tries to convert a genkit.Part to a CodeExecutionResult.
// Returns nil if the part doesn't contain code execution results.
func ToCodeExecutionResult(part *genkit.Part) *CodeExecutionResult {
	if part == nil {
		return nil
	}
	if part.IsToolResponse() && part.ToolResponse != nil && part.IsProviderExecuted() && part.ToolResponse.Name == codeExecutionToolName {
		if result, ok := part.ToolResponse.Output.(map[string]any); ok {
			outcome, _ := result["outcome"].(string)
			output, _ := result["output"].(string)
			return &CodeExecutionResult{
				Outcome: outcome,
				Output:  output,
			}
		}
	}
	// Legacy PartCustom form for previously persisted sessions.
	if !part.IsCustom() {
		return nil
	}
	codeExec, ok := part.Custom["codeExecutionResult"]
	if !ok {
		return nil
	}
	result, ok := codeExec.(map[string]any)
	if !ok {
		return nil
	}
	outcome, _ := result["outcome"].(string)
	output, _ := result["output"].(string)
	return &CodeExecutionResult{
		Outcome: outcome,
		Output:  output,
	}
}

// ToExecutableCode tries to convert a genkit.Part to an ExecutableCode.
// Returns nil if the part doesn't contain executable code.
func ToExecutableCode(part *genkit.Part) *ExecutableCode {
	if part == nil {
		return nil
	}
	if part.IsToolRequest() && part.ToolRequest != nil && part.IsProviderExecuted() && part.ToolRequest.Name == codeExecutionToolName {
		if code, ok := part.ToolRequest.Input.(map[string]any); ok {
			language, _ := code["language"].(string)
			codeStr, _ := code["code"].(string)
			return &ExecutableCode{
				Language: language,
				Code:     codeStr,
			}
		}
	}
	// Legacy PartCustom form for previously persisted sessions.
	if !part.IsCustom() {
		return nil
	}
	execCode, ok := part.Custom["executableCode"]
	if !ok {
		return nil
	}
	code, ok := execCode.(map[string]any)
	if !ok {
		return nil
	}
	language, _ := code["language"].(string)
	codeStr, _ := code["code"].(string)
	return &ExecutableCode{
		Language: language,
		Code:     codeStr,
	}
}

// HasCodeExecution checks if a message contains code execution results or executable code.
func HasCodeExecution(msg *genkit.Message) bool {
	return GetCodeExecutionResult(msg) != nil || GetExecutableCode(msg) != nil
}

// GetExecutableCode returns the first executable code from a message.
// Returns nil if the message doesn't contain executable code.
func GetExecutableCode(msg *genkit.Message) *ExecutableCode {
	for _, part := range msg.Content {
		if code := ToExecutableCode(part); code != nil {
			return code
		}
	}
	return nil
}

// GetCodeExecutionResult returns the first code execution result from a message.
// Returns nil if the message doesn't contain a code execution result.
func GetCodeExecutionResult(msg *genkit.Message) *CodeExecutionResult {
	for _, part := range msg.Content {
		if result := ToCodeExecutionResult(part); result != nil {
			return result
		}
	}
	return nil
}
