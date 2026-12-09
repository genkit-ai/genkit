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

package mcp

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/google/go-cmp/cmp"
	sdk "github.com/modelcontextprotocol/go-sdk/mcp"
)

// pngBytes is the start of a PNG file, enough for MIME sniffing.
var pngBytes = []byte("\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")

type echoArgs struct {
	Text string `json:"text"`
}

// newFixtureServer returns an SDK server with a tool for each kind of result
// the client handles, a prompt, and resources.
func newFixtureServer() *sdk.Server {
	s := sdk.NewServer(&sdk.Implementation{Name: "fixture", Version: "v1"}, &sdk.ServerOptions{
		Instructions: "Use echo to repeat text.",
		SubscribeHandler: func(context.Context, *sdk.SubscribeRequest) error {
			return nil
		},
		UnsubscribeHandler: func(context.Context, *sdk.UnsubscribeRequest) error {
			return nil
		},
	})
	sdk.AddTool(s, &sdk.Tool{Name: "echo", Description: "Repeats text."},
		func(ctx context.Context, req *sdk.CallToolRequest, in echoArgs) (*sdk.CallToolResult, any, error) {
			return &sdk.CallToolResult{Content: []sdk.Content{&sdk.TextContent{Text: "echo: " + in.Text}}}, nil, nil
		})
	sdk.AddTool(s, &sdk.Tool{Name: "image", Description: "Draws."},
		func(ctx context.Context, req *sdk.CallToolRequest, _ struct{}) (*sdk.CallToolResult, any, error) {
			return &sdk.CallToolResult{Content: []sdk.Content{
				&sdk.TextContent{Text: "a drawing"},
				&sdk.ImageContent{Data: pngBytes},
			}}, nil, nil
		})
	type weather struct {
		Temp int `json:"temp"`
	}
	sdk.AddTool(s, &sdk.Tool{Name: "weather", Description: "Reports the weather.", Annotations: &sdk.ToolAnnotations{ReadOnlyHint: true}},
		func(ctx context.Context, req *sdk.CallToolRequest, _ struct{}) (*sdk.CallToolResult, weather, error) {
			return nil, weather{Temp: 21}, nil
		})
	sdk.AddTool(s, &sdk.Tool{Name: "fail", Description: "Fails."},
		func(ctx context.Context, req *sdk.CallToolRequest, _ struct{}) (*sdk.CallToolResult, any, error) {
			return nil, nil, errors.New("no such city")
		})
	sdk.AddTool(s, &sdk.Tool{Name: "slow", Description: "Reports progress."},
		func(ctx context.Context, req *sdk.CallToolRequest, _ struct{}) (*sdk.CallToolResult, any, error) {
			for i := 1; i <= 2; i++ {
				if err := req.Session.NotifyProgress(ctx, &sdk.ProgressNotificationParams{
					ProgressToken: req.Params.GetProgressToken(), Progress: float64(i), Total: 2, Message: fmt.Sprintf("step %d", i),
				}); err != nil {
					return nil, nil, err
				}
			}
			// The client handles notifications apart from responses and
			// drops progress that comes after the result: give it time.
			time.Sleep(50 * time.Millisecond)
			return &sdk.CallToolResult{Content: []sdk.Content{&sdk.TextContent{Text: "done"}}}, nil, nil
		})
	sdk.AddTool(s, &sdk.Tool{Name: "ask", Description: "Asks the user's name."},
		func(ctx context.Context, req *sdk.CallToolRequest, _ struct{}) (*sdk.CallToolResult, any, error) {
			res, ok := req.Params.InputResponses["name"].(*sdk.ElicitResult)
			if !ok {
				return &sdk.CallToolResult{
					InputRequests: sdk.InputRequestMap{"name": &sdk.ElicitParams{
						Message: "What is your name?",
						RequestedSchema: map[string]any{
							"type":       "object",
							"properties": map[string]any{"name": map[string]any{"type": "string"}},
						},
					}},
					RequestState: "asked-once",
				}, nil, nil
			}
			if req.Params.RequestState != "asked-once" {
				return nil, nil, fmt.Errorf("request state %q was not passed back", req.Params.RequestState)
			}
			if res.Action != "accept" {
				return &sdk.CallToolResult{Content: []sdk.Content{&sdk.TextContent{Text: "user said " + res.Action}}}, nil, nil
			}
			return &sdk.CallToolResult{Content: []sdk.Content{&sdk.TextContent{Text: fmt.Sprintf("hello, %v", res.Content["name"])}}}, nil, nil
		})
	s.AddTool(&sdk.Tool{
		Name:        "dialect",
		Description: "Declares a JSON Schema dialect.",
		InputSchema: map[string]any{
			"$schema":    "https://json-schema.org/draft/2020-12/schema",
			"type":       "object",
			"properties": map[string]any{"n": map[string]any{"type": "integer"}},
		},
	}, func(ctx context.Context, req *sdk.CallToolRequest) (*sdk.CallToolResult, error) {
		return &sdk.CallToolResult{Content: []sdk.Content{&sdk.TextContent{Text: string(req.Params.Arguments)}}}, nil
	})

	s.AddPrompt(&sdk.Prompt{Name: "greet", Arguments: []*sdk.PromptArgument{{Name: "name", Required: true}}},
		func(ctx context.Context, req *sdk.GetPromptRequest) (*sdk.GetPromptResult, error) {
			return &sdk.GetPromptResult{Messages: []*sdk.PromptMessage{
				{Role: "user", Content: &sdk.TextContent{Text: "Greet " + req.Params.Arguments["name"]}},
				{Role: "user", Content: &sdk.ImageContent{Data: pngBytes, MIMEType: "image/png"}},
				{Role: "assistant", Content: &sdk.TextContent{Text: "Hello!"}},
			}}, nil
		})
	s.AddPrompt(&sdk.Prompt{Name: "ask-greet"},
		func(ctx context.Context, req *sdk.GetPromptRequest) (*sdk.GetPromptResult, error) {
			res, ok := req.Params.InputResponses["name"].(*sdk.ElicitResult)
			if !ok {
				return &sdk.GetPromptResult{InputRequests: sdk.InputRequestMap{"name": &sdk.ElicitParams{Message: "Whom to greet?"}}}, nil
			}
			return &sdk.GetPromptResult{Messages: []*sdk.PromptMessage{
				{Role: "user", Content: &sdk.TextContent{Text: fmt.Sprintf("Greet %v (%s)", res.Content["name"], res.Action)}},
			}}, nil
		})
	s.AddResource(&sdk.Resource{URI: "docs://readme", Name: "readme", MIMEType: "text/plain"},
		func(ctx context.Context, req *sdk.ReadResourceRequest) (*sdk.ReadResourceResult, error) {
			return &sdk.ReadResourceResult{Contents: []*sdk.ResourceContents{{URI: req.Params.URI, MIMEType: "text/plain", Text: "Read me."}}}, nil
		})
	s.AddResourceTemplate(&sdk.ResourceTemplate{URITemplate: "docs://pages/{id}", Name: "page"},
		func(ctx context.Context, req *sdk.ReadResourceRequest) (*sdk.ReadResourceResult, error) {
			return &sdk.ReadResourceResult{Contents: []*sdk.ResourceContents{{URI: req.Params.URI, Blob: pngBytes, MIMEType: "image/png"}}}, nil
		})
	return s
}

// transportFunc is a [Transport] made of a function.
type transportFunc func(context.Context) (sdk.Connection, error)

func (f transportFunc) Connect(ctx context.Context) (sdk.Connection, error) { return f(ctx) }

// serving returns a transport that connects to srv in memory, with a new
// session for each connection, and records the sessions.
func serving(t *testing.T, srv *sdk.Server) (Transport, func() []*sdk.ServerSession) {
	t.Helper()
	tr, sessions, _ := servingDroppable(t, srv)
	return tr, sessions
}

// servingDroppable serves srv over in-memory transports and returns a drop
// function that closes the i-th session's underlying transport connection
// directly, simulating an abrupt server exit. Closing the raw connection first
// also avoids a go-sdk v1.9.1 deadlock where ServerSession.Close races with an
// incoming subscriptions/listen request.
func servingDroppable(t *testing.T, srv *sdk.Server) (Transport, func() []*sdk.ServerSession, func(int)) {
	t.Helper()
	var (
		mu       sync.Mutex
		sessions []*sdk.ServerSession
		conns    []sdk.Connection
	)
	tr := transportFunc(func(ctx context.Context) (sdk.Connection, error) {
		ct, st := sdk.NewInMemoryTransports()
		var sconn sdk.Connection
		wrappedST := transportFunc(func(ctx context.Context) (sdk.Connection, error) {
			conn, err := st.Connect(ctx)
			sconn = conn
			return conn, err
		})
		ss, err := srv.Connect(ctx, wrappedST, nil)
		if err != nil {
			return nil, err
		}
		mu.Lock()
		sessions = append(sessions, ss)
		conns = append(conns, sconn)
		mu.Unlock()
		t.Cleanup(func() {
			if sconn != nil {
				_ = sconn.Close()
			}
			_ = ss.Close()
		})
		return ct.Connect(ctx)
	})
	getSessions := func() []*sdk.ServerSession {
		mu.Lock()
		defer mu.Unlock()
		return slices.Clone(sessions)
	}
	drop := func(i int) {
		t.Helper()
		mu.Lock()
		conn := conns[i]
		ss := sessions[i]
		mu.Unlock()
		if conn != nil {
			_ = conn.Close()
		}
		_ = ss.Close()
	}
	return tr, getSessions, drop
}

// connect connects to a fixture server.
func connect(t *testing.T, opts ...ClientOption) *Client {
	t.Helper()
	tr, _ := serving(t, newFixtureServer())
	c, err := Connect(context.Background(), "fx", tr, opts...)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	t.Cleanup(func() { c.Close() })
	return c
}

func toolNames(tools []genkit.AnyTool) []string {
	var names []string
	for _, t := range tools {
		names = append(names, t.Name())
	}
	slices.Sort(names)
	return names
}

func TestConnectErrors(t *testing.T) {
	ctx := context.Background()
	if _, err := Connect(ctx, "", Stdio("true")); err == nil {
		t.Error("Connect with no name succeeded")
	}
	if _, err := Connect(ctx, "x", nil); err == nil {
		t.Error("Connect with no transport succeeded")
	}
	failing := transportFunc(func(context.Context) (sdk.Connection, error) {
		return nil, errors.New("connection refused")
	})
	_, err := Connect(ctx, "down", failing)
	if err == nil || !strings.Contains(err.Error(), `server "down"`) || !strings.Contains(err.Error(), "connection refused") {
		t.Errorf("Connect error = %v, want it to name the server and the cause", err)
	}
}

func TestClientTools(t *testing.T) {
	ctx := context.Background()
	all := []string{"fx_ask", "fx_dialect", "fx_echo", "fx_fail", "fx_image", "fx_slow", "fx_weather"}
	tests := []struct {
		name string
		opts []ClientOption
		want []string
	}{
		{"default prefix", nil, all},
		{"no prefix", []ClientOption{WithToolPrefix("")}, []string{"ask", "dialect", "echo", "fail", "image", "slow", "weather"}},
		{"allow", []ClientOption{WithToolFilter(AllowTools("echo", "fail"))}, []string{"fx_echo", "fx_fail"}},
		{"filters combine", []ClientOption{WithToolFilter(AllowTools("echo", "fail")), WithToolFilter(DenyTools("fail"))}, []string{"fx_echo"}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			c := connect(t, tc.opts...)
			tools, err := c.Tools(ctx)
			if err != nil {
				t.Fatal(err)
			}
			if diff := cmp.Diff(tc.want, toolNames(tools)); diff != "" {
				t.Errorf("tool names (-want +got):\n%s", diff)
			}
		})
	}

	c := connect(t)
	selected, err := c.Select("echo", "weather").Tools(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if diff := cmp.Diff([]string{"fx_echo", "fx_weather"}, toolNames(selected)); diff != "" {
		t.Errorf("Select tool names (-want +got):\n%s", diff)
	}
}

func TestSafeToolName(t *testing.T) {
	long := strings.Repeat("a", 70)
	tests := []struct{ in, want string }{
		{"fs_read_file", "fs_read_file"},
		{"my server_get.thing/x", "my_server_get_thing_x"},
		{"9lives", "_9lives"},
		{"-x", "_-x"},
		{"", "_"},
	}
	for _, tc := range tests {
		if got := safeToolName(tc.in); got != tc.want {
			t.Errorf("safeToolName(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
	got := safeToolName(long)
	if len(got) != 64 || got == safeToolName(long+"b") {
		t.Errorf("safeToolName of a long name = %q (%d chars), want 64 chars and distinct from a similar name", got, len(got))
	}
}

func TestClientReconnects(t *testing.T) {
	ctx := context.Background()
	tr, sessions, drop := servingDroppable(t, newFixtureServer())
	c, err := Connect(ctx, "fx", tr)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	// The server drops the connection, as when a server process exits.
	drop(0)
	deadline := time.Now().Add(5 * time.Second)
	for {
		c.mu.Lock()
		lost := c.session == nil
		c.mu.Unlock()
		if lost {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("client did not notice the lost connection")
		}
		time.Sleep(10 * time.Millisecond)
	}

	tools, err := c.Tools(ctx)
	if err != nil {
		t.Fatalf("Tools after reconnect: %v", err)
	}
	if len(tools) == 0 {
		t.Error("Tools after reconnect returned no tools")
	}
	if n := len(sessions()); n != 2 {
		t.Errorf("server saw %d sessions, want 2", n)
	}

	if err := c.Close(); err != nil {
		t.Errorf("Close: %v", err)
	}
	if _, err := c.Tools(ctx); !errors.Is(err, ErrClosed) {
		t.Errorf("Tools after Close error = %v, want ErrClosed", err)
	}
}

// TestCloseDoesNotWaitForConnect pins that a connection attempt that hangs
// holds up neither Close nor a call whose context ends, and that the
// connection it makes after Close is closed.
func TestCloseDoesNotWaitForConnect(t *testing.T) {
	ctx := context.Background()
	tr, sessions := serving(t, newFixtureServer())
	entered, release := make(chan struct{}), make(chan struct{})
	slow := transportFunc(func(ctx context.Context) (sdk.Connection, error) {
		close(entered)
		<-release
		return tr.Connect(ctx)
	})
	c, err := NewClient("fx", slow)
	if err != nil {
		t.Fatal(err)
	}

	first := make(chan error, 1)
	go func() {
		_, err := c.Tools(ctx)
		first <- err
	}()
	<-entered

	short, cancel := context.WithTimeout(ctx, 10*time.Millisecond)
	defer cancel()
	waiting := make(chan error, 1)
	go func() {
		_, err := c.Tools(short)
		waiting <- err
	}()
	select {
	case err := <-waiting:
		if !errors.Is(err, context.DeadlineExceeded) {
			t.Errorf("Tools while connecting, with a short deadline: error = %v, want DeadlineExceeded", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("a call waited for the connection attempt past its deadline")
	}

	closed := make(chan error, 1)
	go func() { closed <- c.Close() }()
	select {
	case err := <-closed:
		if err != nil {
			t.Errorf("Close: %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Close waited for the connection attempt")
	}

	close(release)
	if err := <-first; !errors.Is(err, ErrClosed) {
		t.Errorf("Tools that started the attempt: error = %v, want ErrClosed", err)
	}
	waitFor(t, func() bool {
		ss := sessions()
		if len(ss) != 1 {
			return false
		}
		return ss[0].Ping(ctx, nil) != nil
	})
}

func TestClientInstructions(t *testing.T) {
	c := connect(t)
	got, err := c.Instructions(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if want := "Use echo to repeat text."; got != want {
		t.Errorf("Instructions() = %q, want %q", got, want)
	}
}

func TestRequestMeta(t *testing.T) {
	ctx := context.Background()
	srv := sdk.NewServer(&sdk.Implementation{Name: "meta", Version: "v1"}, nil)
	var got map[string]any
	sdk.AddTool(srv, &sdk.Tool{Name: "peek"}, func(ctx context.Context, req *sdk.CallToolRequest, _ struct{}) (*sdk.CallToolResult, any, error) {
		got = req.Params.Meta
		return &sdk.CallToolResult{Content: []sdk.Content{}}, nil, nil
	})
	tr, _ := serving(t, srv)
	type tenantKey struct{}
	c, err := Connect(ctx, "meta", tr, WithRequestMeta(func(ctx context.Context) map[string]any {
		return map[string]any{"tenant": ctx.Value(tenantKey{})}
	}))
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	tools, err := c.Tools(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := tools[0].RunRaw(context.WithValue(ctx, tenantKey{}, "acme"), map[string]any{}); err != nil {
		t.Fatal(err)
	}
	if got["tenant"] != "acme" {
		t.Errorf("_meta sent = %v, want tenant acme", got)
	}
}

// scriptedModel defines a model that calls toolName with input on its first
// turn and, once the tool answered, replies with the tool's output.
func scriptedModel(t *testing.T, g *genkit.Genkit, toolName string, input map[string]any) {
	t.Helper()
	genkit.DefineModel(g, "test/scripted", &genkit.ModelOptions{Supports: &genkit.ModelSupports{Tools: true, Multiturn: true}},
		func(ctx context.Context, req *genkit.ModelRequest, _ any, cb genkit.ModelStreamCallback) (*genkit.ModelResponse, error) {
			last := req.Messages[len(req.Messages)-1]
			if last.Role == genkit.RoleTool {
				tr := last.Content[0].ToolResponse
				if tr.Output == nil {
					return &genkit.ModelResponse{Message: genkit.NewModelTextMessage(contentText(tr.Content))}, nil
				}
				out := tr.Output
				b, _ := json.Marshal(out)
				if s, ok := out.(string); ok {
					return &genkit.ModelResponse{Message: genkit.NewModelTextMessage(s)}, nil
				}
				return &genkit.ModelResponse{Message: genkit.NewModelTextMessage(string(b))}, nil
			}
			var offered []string
			for _, d := range req.Tools {
				offered = append(offered, d.Name)
			}
			if !slices.Contains(offered, toolName) {
				return nil, fmt.Errorf("tool %q not offered to the model, got %v", toolName, offered)
			}
			return &genkit.ModelResponse{Message: genkit.NewModelMessage(genkit.NewToolRequestPart(&genkit.ToolRequest{Name: toolName, Ref: "r1", Input: input}))}, nil
		})
}

func TestGenerateWithClient(t *testing.T) {
	ctx := context.Background()
	g := genkit.MustInit(ctx)
	scriptedModel(t, g, "fx_echo", map[string]any{"text": "hi"})
	c := connect(t)

	got, err := genkit.GenerateText(ctx, g, genkit.WithModelName("test/scripted"), genkit.WithPrompt("say hi"), genkit.WithTools(c))
	if err != nil {
		t.Fatal(err)
	}
	if want := "echo: hi"; got != want {
		t.Errorf("GenerateText() = %q, want %q", got, want)
	}
}

// contentText returns the text of the text parts of a tool response's
// content.
func contentText(parts []*genkit.Part) string {
	var texts []string
	for _, p := range parts {
		if p.IsText() {
			texts = append(texts, p.Text)
		}
	}
	return strings.Join(texts, "\n")
}

// runText runs tool with input and returns the text of the content of its
// response.
func runText(ctx context.Context, tool genkit.AnyTool, input any) (string, error) {
	resp, err := tool.RunRawMultipart(ctx, input)
	if err != nil {
		return "", err
	}
	return contentText(resp.Content), nil
}

// waitFor waits up to five seconds for cond to hold.
func waitFor(t *testing.T, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatal("condition not met in time")
		}
		time.Sleep(10 * time.Millisecond)
	}
}

func TestClientDoesNotAdvertiseRoots(t *testing.T) {
	ctx := context.Background()
	tr, sessions := serving(t, newFixtureServer())
	c, err := Connect(ctx, "fx", tr)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	caps := sessions()[0].InitializeParams().Capabilities
	if caps != nil && (caps.RootsV2 != nil || caps.Roots.ListChanged) {
		t.Errorf("client advertised deprecated roots capability: %+v", caps)
	}
}

func TestSDKClientOptions(t *testing.T) {
	ctx := context.Background()
	tr, sessions := serving(t, newFixtureServer())
	c, err := Connect(ctx, "fx", tr, WithSDKClientOptions(func(o *sdk.ClientOptions) {
		o.Capabilities.AddExtension("io.example/ui", map[string]any{"version": "1"})
	}))
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	caps := sessions()[0].InitializeParams().Capabilities
	if caps == nil || caps.Extensions["io.example/ui"] == nil {
		t.Errorf("client extensions = %+v, want io.example/ui", caps)
	}
}

func TestNewClientLazyConnect(t *testing.T) {
	ctx := context.Background()
	tr, sessions := serving(t, newFixtureServer())
	c, err := NewClient("fx", tr)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	if n := len(sessions()); n != 0 {
		t.Fatalf("NewClient connected eagerly: %d sessions", n)
	}
	tools, err := c.Tools(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if len(tools) == 0 || len(sessions()) != 1 {
		t.Errorf("after Tools(): %d tools, %d sessions", len(tools), len(sessions()))
	}
}

func TestCloseCancelsInFlightConnect(t *testing.T) {
	ctx := context.Background()
	entered, canceled := make(chan struct{}), make(chan struct{})
	hanging := transportFunc(func(ctx context.Context) (sdk.Connection, error) {
		close(entered)
		<-ctx.Done()
		close(canceled)
		return nil, ctx.Err()
	})
	c, err := NewClient("hang", hanging)
	if err != nil {
		t.Fatal(err)
	}

	done := make(chan error, 1)
	go func() {
		_, err := c.Tools(ctx)
		done <- err
	}()
	<-entered

	if err := c.Close(); err != nil {
		t.Fatal(err)
	}
	select {
	case <-canceled:
	case <-time.After(2 * time.Second):
		t.Fatal("Close did not cancel the in-flight Connect context")
	}
	if err := <-done; !errors.Is(err, ErrClosed) {
		t.Errorf("Tools() error = %v, want ErrClosed", err)
	}
}

func TestHTTPDynamicHeadersAndToken(t *testing.T) {
	type authKey struct{}
	var (
		mu          sync.Mutex
		authHeaders []string
		tenantHdrs  []string
	)
	base := sdk.NewStreamableHTTPHandler(func(*http.Request) *sdk.Server { return newFixtureServer() }, &sdk.StreamableHTTPOptions{Stateless: true})
	hs := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		authHeaders = append(authHeaders, r.Header.Values("Authorization")...)
		if v := r.Header.Get("X-Tenant"); v != "" {
			tenantHdrs = append(tenantHdrs, v)
		}
		mu.Unlock()
		base.ServeHTTP(w, r)
	}))
	defer hs.Close()

	c, err := Connect(context.Background(), "fx", HTTP(hs.URL,
		WithBearerToken("static-tok"),
		WithBearerTokenFunc(func(ctx context.Context) (string, error) {
			if tok, ok := ctx.Value(authKey{}).(string); ok {
				return tok, nil
			}
			return "", nil
		}),
		WithHeaderFunc(func(ctx context.Context) (http.Header, error) {
			if tok, ok := ctx.Value(authKey{}).(string); ok {
				return http.Header{"X-Tenant": []string{"t-" + tok}}, nil
			}
			return nil, nil
		}),
		WithDisableStandaloneSSE(),
	))
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	tool, err := c.Tool(context.Background(), "echo")
	if err != nil {
		t.Fatal(err)
	}
	reqCtx := context.WithValue(context.Background(), authKey{}, "user42")
	if out, err := runText(reqCtx, tool, map[string]any{"text": "hi"}); err != nil || out != "echo: hi" {
		t.Fatalf("echo = %q, %v", out, err)
	}

	mu.Lock()
	defer mu.Unlock()
	if !slices.Contains(authHeaders, "Bearer user42") {
		t.Errorf("Authorization headers = %v, want Bearer user42", authHeaders)
	}
	if !slices.Contains(tenantHdrs, "t-user42") {
		t.Errorf("X-Tenant headers = %v, want t-user42", tenantHdrs)
	}
}

func TestStdioTransportBuilders(t *testing.T) {
	var buf bytes.Buffer
	base := Stdio("echo", "hello")
	derived := base.WithEnv("FOO", "bar").WithDir("/tmp").WithStderr(&buf)
	if len(base.env) != 0 || base.dir != "" {
		t.Errorf("base transport was mutated: env=%v dir=%q", base.env, base.dir)
	}
	if diff := cmp.Diff([]string{"FOO=bar"}, derived.env); diff != "" {
		t.Errorf("derived env (-want +got):\n%s", diff)
	}
	if derived.dir != "/tmp" || derived.stderr != &buf {
		t.Errorf("derived dir=%q stderr=%v", derived.dir, derived.stderr)
	}
}

func TestHeaderTransportCrossOriginRedirect(t *testing.T) {
	var (
		mu             sync.Mutex
		otherAuth      string
		otherAPIKey    string
		otherDynamic   string
		sameAuth       string
		sameAPIKey     string
		sameDynamic    string
		dynamicCalls   int
		tokenFuncCalls int
	)

	otherHost := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		otherAuth = r.Header.Get("Authorization")
		otherAPIKey = r.Header.Get("X-API-Key")
		otherDynamic = r.Header.Get("X-Tenant")
		mu.Unlock()
		w.WriteHeader(http.StatusOK)
	}))
	defer otherHost.Close()

	var originHost *httptest.Server
	originHost = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/redirect-other":
			http.Redirect(w, r, otherHost.URL+"/target", http.StatusFound)
		case "/redirect-same":
			http.Redirect(w, r, originHost.URL+"/same-target", http.StatusFound)
		case "/same-target":
			mu.Lock()
			sameAuth = r.Header.Get("Authorization")
			sameAPIKey = r.Header.Get("X-API-Key")
			sameDynamic = r.Header.Get("X-Tenant")
			mu.Unlock()
			w.WriteHeader(http.StatusOK)
		default:
			w.WriteHeader(http.StatusOK)
		}
	}))
	defer originHost.Close()

	opts := newHTTPOptions([]HTTPOption{
		WithHeader("X-API-Key", "secret-key"),
		WithBearerToken("static-tok"),
		WithHeaderFunc(func(context.Context) (http.Header, error) {
			mu.Lock()
			dynamicCalls++
			mu.Unlock()
			return http.Header{"X-Tenant": []string{"t-1"}}, nil
		}),
		WithBearerTokenFunc(func(context.Context) (string, error) {
			mu.Lock()
			tokenFuncCalls++
			mu.Unlock()
			return "dynamic-tok", nil
		}),
		// Allow cross-origin redirects explicitly to test headerTransport alone.
		WithHTTPClient(&http.Client{
			CheckRedirect: func(*http.Request, []*http.Request) error { return nil },
		}),
	})
	client := opts.httpClient(originHost.URL)

	resp, err := client.Get(originHost.URL + "/redirect-other")
	if err != nil {
		t.Fatalf("cross-origin redirect GET: %v", err)
	}
	resp.Body.Close()

	mu.Lock()
	if otherAuth != "" || otherAPIKey != "" || otherDynamic != "" {
		t.Errorf("cross-origin redirect leaked headers: auth=%q apiKey=%q tenant=%q", otherAuth, otherAPIKey, otherDynamic)
	}
	if dynamicCalls != 1 || tokenFuncCalls != 1 {
		t.Errorf("cross-origin redirect called dynamic hooks %d/%d times, want 1/1 (origin request only)", dynamicCalls, tokenFuncCalls)
	}
	mu.Unlock()

	resp, err = client.Get(originHost.URL + "/redirect-same")
	if err != nil {
		t.Fatalf("same-origin redirect GET: %v", err)
	}
	resp.Body.Close()

	mu.Lock()
	if sameAuth != "Bearer dynamic-tok" || sameAPIKey != "secret-key" || sameDynamic != "t-1" {
		t.Errorf("same-origin redirect missing headers: auth=%q apiKey=%q tenant=%q", sameAuth, sameAPIKey, sameDynamic)
	}
	mu.Unlock()

	// Verify scheme upgrade vs downgrade rules.
	mustParse := func(raw string) *url.URL {
		u, err := url.Parse(raw)
		if err != nil {
			t.Fatal(err)
		}
		return u
	}
	if !sameOrUpgradedOrigin(mustParse("http://example.com/mcp"), mustParse("https://EXAMPLE.COM:443/v2")) {
		t.Error("expected http:80 -> https:443 same-host upgrade to match")
	}
	if sameOrUpgradedOrigin(mustParse("https://example.com/mcp"), mustParse("http://example.com/mcp")) {
		t.Error("expected https -> http downgrade to be rejected")
	}
	if sameOrUpgradedOrigin(mustParse("https://example.com:8443/mcp"), mustParse("https://example.com:9443/mcp")) {
		t.Error("expected different port to be rejected")
	}
}
