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

package genkitx

import (
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"sync"
	"time"

	genkit "github.com/genkit-ai/genkit-go/v2"
	"github.com/genkit-ai/genkit-go/v2/action"
	actionx "github.com/genkit-ai/genkit-go/v2/action/exp"
	"github.com/genkit-ai/genkit-go/v2/internal/base"
	"github.com/genkit-ai/genkit-go/v2/status"
)

// AgentHandle is the untyped caller-side view of an agent: one turn, plus the
// snapshot lifecycle behind a detached one (read, follow, abort), addressed
// with the custom-state type fixed to [json.RawMessage]. It is how code that
// does not hold the defining [Agent] value calls an agent it knows only by
// name: orchestrators, middleware, and tools resolve one with [LookupAgent]
// (or the genkitx package's LookupAgent), and a typed owner hands one out
// with [Agent.Handle]. [NewRemoteAgent] builds one for an agent another
// process serves.
//
// A handle adds no capability over the agent it names; it only removes the
// wire plumbing (JSON marshaling, companion-action lookup and dispatch) that
// name-resolved callers would otherwise repeat. Custom state on every surface
// is [json.RawMessage]: unmarshal [SessionState.Custom] into the agent's own
// state type when the caller knows it.
//
// Reaching the agent is an [AgentTransport]'s job, so where the agent lives is
// not part of this surface.
type AgentHandle struct {
	name string
	// meta and desc are the agent's capability metadata (nil when unknown)
	// and description. They are static, so the handle holds them rather than
	// asking the transport on every call. For a handle over a registered
	// action they are resolved on first use rather than at construction:
	// deriving the metadata deep-copies the agent's state schema, which costs
	// more than a lookup itself, and most callers only run the agent. src is
	// the descriptor they come from, released once resolved.
	infoOnce  sync.Once
	meta      *AgentMetadata
	desc      string
	src       action.Any
	transport AgentTransport
}

// AgentTransport is how an [AgentHandle] reaches the agent it names. The
// handle owns the ergonomic surface and the argument validation that holds
// wherever the agent lives; a transport owns marshaling, dispatch, and the
// refusal an agent that lacks a capability earns. Build a handle over one
// with [NewAgentHandle].
//
// The methods mirror the agent's served routes (see genkithttp/exp's
// AgentRoutes) and take the wire types, so a field added to a request reaches
// every transport without a new method. Snapshot operations live in the
// optional [SnapshotTransport].
//
// Rules every implementation owes its callers:
//
//   - Errors are matched by status name ([status.Classified]), never by
//     sentinel identity. A transport that crosses a wire decodes a status name
//     and nothing else, so a sentinel subtype arrives as its parent status.
//   - A failure inside the agent resolves as a failed [AgentOutput] (with
//     [AgentOutput.Error]), not an error. An error means the call could not
//     reach the agent or produce an output.
//   - Run delivers chunks to cb in the order the agent sent them, from one
//     goroutine at a time, and never after it returns. An error from cb stops
//     the turn and Run returns it.
//   - Run is not idempotent: the agent may have started the turn when a call
//     fails, so a transport must never retry it.
//   - Run returns an output whenever it returns no error. The handle reports
//     a nil output as INTERNAL rather than pass it on.
//
// Capability metadata is not here. It is static, [AgentHandle] holds it
// directly, and a transport that had to fetch it could report no failure
// through a getter that returns one value. Whoever builds a transport supplies
// what it knows about the agent, and nil means unknown.
//
// Connect-style sessions are deliberately out of scope. [AgentHandle] exposes
// none, and a long-lived duplex stream is a different problem from
// request/response calls.
type AgentTransport interface {
	// Run delivers one turn and returns its final output. init carries the
	// session source and may be nil; cb receives the turn's stream chunks, each
	// an [AgentStreamChunk] as JSON, and may be nil.
	Run(ctx context.Context, input *AgentInput, init *AgentInit[json.RawMessage], cb func(context.Context, json.RawMessage) error) (*AgentOutput[json.RawMessage], error)
}

// SessionDeleteTransport is the optional part of an [AgentTransport] that can
// delete a session. Only an in-process transport offers it: deletion has no
// companion action, so nothing serves it over the wire. A handle whose
// transport lacks it refuses [AgentHandle.DeleteSession] with
// FAILED_PRECONDITION.
type SessionDeleteTransport interface {
	DeleteSession(ctx context.Context, sessionID string) (bool, error)
}

// SnapshotTransport is the optional part of an [AgentTransport] that reaches
// the agent's snapshot lifecycle. A handle whose transport lacks it refuses
// snapshot operations with FAILED_PRECONDITION. A method may also refuse with
// a status of its own, such as UNIMPLEMENTED for an operation the agent's
// server does not offer.
type SnapshotTransport interface {
	// GetSnapshot reads one snapshot, addressed either by its own ID or as a
	// session's latest.
	GetSnapshot(ctx context.Context, req *GetSnapshotRequest) (*SessionSnapshot[json.RawMessage], error)
	// WaitForSnapshot blocks until the snapshot req.SnapshotID names settles
	// and returns it, or returns it as it stands once the agent's wait limit
	// passes (see [WithMaxSnapshotWait]); [AgentHandle.WaitForSnapshot] then
	// asks again. req.SnapshotID is always set.
	WaitForSnapshot(ctx context.Context, req *GetSnapshotRequest) (*SessionSnapshot[json.RawMessage], error)
	// Abort stops the background work behind a pending snapshot and reports
	// the snapshot's status after the attempt.
	Abort(ctx context.Context, req *AgentAbortRequest) (*AgentAbortResponse, error)
}

// AgentHandleOptions describes the agent an [AgentHandle] reaches, for
// [NewAgentHandle].
type AgentHandleOptions struct {
	// Description is shown to callers that list agents, such as the agents
	// middleware.
	Description string
	// Metadata is the agent's capability metadata, or nil when it is unknown.
	// Callers treat nil as "ask the agent and see": a capability that is
	// present but false is a definite no.
	Metadata *AgentMetadata
}

// NewAgentHandle returns a handle to the agent named name that reaches it
// through t. It is for transport authors; [NewRemoteAgent] builds one for an
// agent that a Genkit app serves over HTTP. opts may be nil.
//
// The handle holds a copy of opts.Metadata. It panics if name is empty or t is
// nil.
func NewAgentHandle(name string, opts *AgentHandleOptions, t AgentTransport) *AgentHandle {
	if name == "" {
		panic("aix.NewAgentHandle: name is required")
	}
	if t == nil {
		panic(fmt.Sprintf("aix.NewAgentHandle: agent %q: transport is required", name))
	}
	h := &AgentHandle{name: name, transport: t}
	if opts != nil {
		h.desc = opts.Description
		h.meta = cloneAgentMetadata(opts.Metadata)
	}
	return h
}

// cloneAgentMetadata returns a copy of m that shares nothing mutable with it,
// or nil for nil.
func cloneAgentMetadata(m *AgentMetadata) *AgentMetadata {
	if m == nil {
		return nil
	}
	c := *m
	c.StateSchema = base.CloneSchema(c.StateSchema)
	return &c
}

// LookupAgent resolves the agent registered under name and returns its
// [AgentHandle], or nil when name resolves to no agent. It is the caller-side
// counterpart of [DefineAgent] and friends: definition hands back the typed
// [Agent], and a later caller that holds only the name recovers this untyped
// view, companion actions included. Callers holding a genkit instance should
// use the genkitx package's LookupAgent instead.
//
// Nil covers both misses, matching every other Lookup in the framework: no
// action under the agent key, and an action registered there that is not an
// agent. Neither is worth distinguishing to a caller, because the answer to
// both is the same and the caller knows the name it asked for. Guard the
// result, or call [AgentHandle.Run] and let its nil check report it.
func LookupAgent(g *genkit.Genkit, name string) *AgentHandle {
	run, ok := genkit.LookupAction(g, action.KeyFromName(action.TypeAgent, name)).(actionx.AnyBidiAction)
	if !ok {
		return nil
	}
	return &AgentHandle{
		name: name,
		src:  run,
		transport: &actionTransport{
			name:        name,
			run:         run,
			getSnapshot: genkit.LookupAction(g, action.KeyFromName(action.TypeAgentSnapshot, name)),
			wait:        genkit.LookupAction(g, action.KeyFromName(action.TypeAgentWait, name)),
			abort:       genkit.LookupAction(g, action.KeyFromName(action.TypeAgentAbort, name)),
		},
	}
}

// ListAgents returns the actions of all agents registered with g, sorted by
// name, for introspection. The list includes proxies for agents in other
// services (see [DefineRemoteAgent]), which call those services with this
// app's credentials.
func ListAgents(g *genkit.Genkit) []action.Any {
	agents := []action.Any{}
	for _, act := range genkit.ListActions(g) {
		if act.Desc().Type == action.TypeAgent {
			agents = append(agents, act)
		}
	}
	slices.SortFunc(agents, func(a, b action.Any) int {
		return strings.Compare(a.Name(), b.Name())
	})
	return agents
}

// Handle returns the agent's untyped caller-side view: the same surface
// [LookupAgent] builds for callers that hold only the agent's name. Use it to
// hand the agent to code written against [AgentHandle] (orchestration helpers,
// middleware) without exposing the typed [Agent]. It performs no registry
// lookup, so it also works for an unregistered agent (see [NewCustomAgent]).
func (a *Agent[State]) Handle() *AgentHandle {
	return &AgentHandle{
		name: a.Name(),
		src:  a,
		transport: &actionTransport{
			name: a.Name(),
			// The core action, as LookupAgent finds it in a registry, not the
			// Agent wrapper: registering the wrapper also registers the
			// companions, which Register registers on their own.
			run:         a.action,
			getSnapshot: a.getSnapshot,
			wait:        a.wait,
			abort:       a.abort,

			deleteSession: a.DeleteSession,
		},
	}
}

// agentMetadataOf extracts the [AgentMetadata] an agent's action descriptor
// carries under its "agent" metadata key, or nil when a is not an agent action
// or carries none. It handles both in-process descriptors (typed metadata) and
// descriptors decoded from JSON (map form), so [AgentHandle.Metadata] reads an
// agent's capabilities without knowing where the action came from.
//
// The returned value is a copy: mutating its fields, [AgentMetadata.StateSchema]
// and anything nested inside it included, does not affect the descriptor.
//
// A wire descriptor that does not decode reports as nil rather than partially.
// Every field here is a capability a caller gates on, and a zero value reads as
// a definite "no": an agent whose abortable field arrived mistyped would be
// refused background work it can do, and told why in terms that are not true.
// Absent metadata is the honest answer, and callers already treat it as
// "unknown" and fall back to asking the runtime.
func agentMetadataOf(a action.Any) *AgentMetadata {
	if a == nil {
		return nil
	}
	switch m := a.Desc().Metadata["agent"].(type) {
	case AgentMetadata:
		return cloneAgentMetadata(&m)
	case *AgentMetadata:
		return cloneAgentMetadata(m)
	case map[string]any:
		meta, err := base.MapToStruct[AgentMetadata](m)
		if err != nil {
			return nil
		}
		return &meta
	}
	return nil
}

// Name returns the agent's name.
func (h *AgentHandle) Name() string {
	if h == nil {
		return ""
	}
	return h.name
}

// Metadata returns the agent's capability metadata (who manages state, whether
// background work can be aborted), or nil when it is unknown: the agent's
// descriptor carries none or did not decode, or a remote agent was declared
// without it. The handle holds one copy, detached from the descriptor but
// shared across calls, so treat it as read-only.
func (h *AgentHandle) Metadata() *AgentMetadata {
	if h == nil {
		return nil
	}
	h.resolveInfo()
	return h.meta
}

// Description returns the agent's description, or "" when it has none.
func (h *AgentHandle) Description() string {
	if h == nil {
		return ""
	}
	h.resolveInfo()
	return h.desc
}

// Ref returns an [AgentRef] for the agent, carrying its name and description,
// the way [Agent.Ref] does for a typed agent.
func (h *AgentHandle) Ref() AgentRef {
	return AgentRef{Name: h.Name(), Description: h.Description()}
}

// resolveInfo derives the metadata and description from the descriptor the
// handle was built over, once. A handle built by [NewAgentHandle] has no
// descriptor and keeps what it was given.
func (h *AgentHandle) resolveInfo() {
	h.infoOnce.Do(func() {
		if h.src != nil {
			h.meta = agentMetadataOf(h.src)
			h.desc = h.src.Desc().Description
			h.src = nil
		}
	})
}

// Run starts a single-turn invocation with the given input and returns the
// final output, with custom state as raw JSON. It is [Agent.Run] for callers
// holding only the handle; the [InvocationOption] values instantiate at
// [json.RawMessage] (e.g. WithSessionID[json.RawMessage](id)).
//
// In-band failures (e.g. a failed turn) resolve as a failed [AgentOutput]
// rather than an error, exactly like [Agent.Run]; a non-nil error means the
// invocation never started (a rejected init payload) or could not run to a
// result.
func (h *AgentHandle) Run(ctx context.Context, input *AgentInput, opts ...InvocationOption[json.RawMessage]) (*AgentOutput[json.RawMessage], error) {
	if h == nil {
		return nil, nilHandleError("Run")
	}
	if input == nil {
		return nil, status.Errorf(status.ErrInvalidArgument, "agent %q: input must not be nil", h.name)
	}
	init, err := resolveInvocationInit(h.name, opts)
	if err != nil {
		return nil, err
	}
	// No stream callback: a handle reports a turn by its final output. The
	// transport takes one because a turn is streamed at that level whatever
	// carries it, so a streaming surface on the handle needs no new seam.
	return h.runTurn(ctx, input, init, nil)
}

// runTurn runs one turn on the transport, refusing the nil output a faulty
// transport could return without an error, so no caller dereferences it.
func (h *AgentHandle) runTurn(ctx context.Context, input *AgentInput, init *AgentInit[json.RawMessage], cb func(context.Context, json.RawMessage) error) (*AgentOutput[json.RawMessage], error) {
	out, err := h.transport.Run(ctx, input, init, cb)
	if err == nil && out == nil {
		return nil, status.Errorf(status.ErrInternal, "agent %q: the transport returned no output and no error", h.name)
	}
	return out, err
}

// RunText is [AgentHandle.Run] with a user text message as the input, the way
// [Agent.RunText] is for [Agent.Run].
func (h *AgentHandle) RunText(ctx context.Context, text string, opts ...InvocationOption[json.RawMessage]) (*AgentOutput[json.RawMessage], error) {
	if h == nil {
		return nil, nilHandleError("RunText")
	}
	return h.Run(ctx, &AgentInput{Message: genkit.NewUserTextMessage(text)}, opts...)
}

// RunDetached launches input as a detached (background) invocation and returns
// the task tracking it. It is [Agent.RunDetached] for callers holding only the
// handle, with the task's snapshots read as raw JSON: the input is delivered
// with [AgentInput.Detach] set whatever the caller set it to, a launch the
// agent cannot support (no session store, or one without [SnapshotSubscriber];
// check [AgentMetadata.Abortable] to pre-flight) fails with
// FAILED_PRECONDITION, and an invocation the agent settled before observing
// the detach yields a task over its committed snapshot.
//
// The rejection is decoded from the invocation's failed output, which keeps
// only the status name, so match it with [status.Of] rather than errors.Is.
func (h *AgentHandle) RunDetached(ctx context.Context, input *AgentInput, opts ...InvocationOption[json.RawMessage]) (*DetachedTask[json.RawMessage], error) {
	if h == nil {
		return nil, nilHandleError("RunDetached")
	}
	if input == nil {
		return nil, status.Errorf(status.ErrInvalidArgument, "agent %q: input must not be nil", h.name)
	}
	out, err := h.Run(ctx, detachedInput(input), opts...)
	if err != nil {
		return nil, err
	}
	return detachedTaskFrom(h.name, h, out)
}

// Task returns the task tracking a snapshot ID recorded earlier (e.g.
// by a prior process that called [AgentHandle.RunDetached]), with custom state
// as raw JSON. It performs no I/O and does not verify the snapshot exists; the
// first [DetachedTask.Poll] or [DetachedTask.Wait] surfaces NOT_FOUND for an
// unknown ID.
func (h *AgentHandle) Task(snapshotID string) *DetachedTask[json.RawMessage] {
	return &DetachedTask[json.RawMessage]{ops: h, snapshotID: snapshotID}
}

// nilHandleError is what a method reports on a nil receiver, so a caller that
// skipped the nil check after [LookupAgent] reads the cause rather than a
// panic. method names the caller.
func nilHandleError(method string) error {
	return status.Errorf(status.ErrInvalidArgument,
		"AgentHandle.%s: called on a nil handle; check that LookupAgent found the agent", method)
}

// GetSnapshot fetches a session snapshot by ID through the agent's getSnapshot
// companion action, so the read is shaped exactly as remote callers see it:
// the configured [WithStateTransform] applies and a stale-heartbeat pending
// row surfaces as [SnapshotStatusExpired]. It is [Agent.GetSnapshot] with
// custom state as raw JSON. Pass [WithMetadataOnly] to read the shaped
// metadata without loading the state.
//
// It returns FAILED_PRECONDITION ([ErrSessionStoreNotConfigured]) when the
// agent has no session store and INVALID_ARGUMENT when snapshotID is empty; a
// missing snapshot is NOT_FOUND.
func (h *AgentHandle) GetSnapshot(ctx context.Context, snapshotID string, opts ...SnapshotReadOption) (*SessionSnapshot[json.RawMessage], error) {
	if h == nil {
		return nil, nilHandleError("GetSnapshot")
	}
	if snapshotID == "" {
		return nil, status.Errorf(status.ErrInvalidArgument, "agent %q: GetSnapshot: snapshotID is required", h.name)
	}
	st, err := h.snapshotTransport("read")
	if err != nil {
		return nil, err
	}
	return st.GetSnapshot(ctx, resolveSnapshotRead(&GetSnapshotRequest{SnapshotID: snapshotID}, opts))
}

// WaitForSnapshot fetches a session snapshot by ID and blocks until it settles,
// through the agent's waitForSnapshot companion action, returning the terminal
// snapshot shaped exactly as [AgentHandle.GetSnapshot] shapes a read. An
// already-terminal snapshot returns at once. It is [Agent.WaitForSnapshot] with
// custom state as raw JSON, and it is how a caller that holds only actions
// follows a detached invocation: one dispatch per wait limit (see
// [WithMaxSnapshotWait]) rather than a read per tick. The action answers a
// request that outlives the limit with the snapshot as it stands, and the
// handle asks again until the snapshot settles or ctx ends. A long task spans
// many requests, so the handle also rides out a few consecutive transient
// failures (see [IsRetryableReadError]) before it gives up.
//
// A snapshot that failed, aborted, or expired is returned like any other, so a
// non-nil error means the wait itself could not proceed: reads failed past the
// wait's transient-retry budget, or ctx ended and its error is returned. Bound
// the wait with [context.WithTimeout], then call [AgentHandle.GetSnapshot] to
// learn where the task stands.
//
// It returns FAILED_PRECONDITION ([ErrSessionStoreNotConfigured]) when the
// agent has no session store and INVALID_ARGUMENT when snapshotID is empty; a
// missing snapshot is NOT_FOUND.
func (h *AgentHandle) WaitForSnapshot(ctx context.Context, snapshotID string) (*SessionSnapshot[json.RawMessage], error) {
	if h == nil {
		return nil, nilHandleError("WaitForSnapshot")
	}
	if snapshotID == "" {
		return nil, status.Errorf(status.ErrInvalidArgument, "agent %q: WaitForSnapshot: snapshotID is required", h.name)
	}
	st, err := h.snapshotTransport("follow")
	if err != nil {
		return nil, err
	}
	failures := 0
	for {
		start := time.Now()
		snap, err := st.WaitForSnapshot(ctx, &GetSnapshotRequest{SnapshotID: snapshotID})
		switch {
		case err == nil && snap.Status.Terminal():
			return snap, nil
		case err == nil:
			failures = 0
		case ctx.Err() != nil:
			return nil, ctx.Err()
		case !IsRetryableReadError(err) || failures >= snapshotWaitReadRetries:
			return nil, err
		default:
			failures++
		}
		// A transport that answers at once, such as a plain read, a server
		// that answers pending without waiting, or a failing one, must not
		// make this a hot loop.
		timer := time.NewTimer(max(0, waitReaskFloor-time.Since(start)))
		select {
		case <-ctx.Done():
			timer.Stop()
			return nil, ctx.Err()
		case <-timer.C:
		}
	}
}

// waitReaskFloor is the least time between the starts of two wait requests in
// [AgentHandle.WaitForSnapshot]. Package-level so tests can shorten it.
var waitReaskFloor = time.Second

// GetLatestSnapshot fetches a session's most recently created snapshot
// (whatever its status) through the agent's getSnapshot companion action, with
// the same shaping and the same [SnapshotReadOption] projections as
// [AgentHandle.GetSnapshot]. It is [Agent.GetLatestSnapshot] with custom state
// as raw JSON.
//
// It returns FAILED_PRECONDITION ([ErrSessionStoreNotConfigured]) when the
// agent has no session store and INVALID_ARGUMENT when sessionID is empty; an
// unknown session is NOT_FOUND.
func (h *AgentHandle) GetLatestSnapshot(ctx context.Context, sessionID string, opts ...SnapshotReadOption) (*SessionSnapshot[json.RawMessage], error) {
	if h == nil {
		return nil, nilHandleError("GetLatestSnapshot")
	}
	if sessionID == "" {
		return nil, status.Errorf(status.ErrInvalidArgument, "agent %q: GetLatestSnapshot: sessionID is required", h.name)
	}
	st, err := h.snapshotTransport("read")
	if err != nil {
		return nil, err
	}
	return st.GetSnapshot(ctx, resolveSnapshotRead(&GetSnapshotRequest{SessionID: sessionID}, opts))
}

// Abort asks the background work behind a pending snapshot to stop, through
// the agent's abort companion action, and returns the snapshot's status after
// the attempt: [SnapshotStatusAborting] when the row was pending or already
// aborting, or the existing terminal status (the abort was a no-op) when it
// had already settled. An aborting row settles once the worker's finalize
// stamps the state on, with how the work actually ended (see
// [SnapshotStatusAborting]). A missing snapshot is NOT_FOUND, matching the
// companion action remote callers use (unlike [Agent.Abort], which reports it
// as "").
//
// It returns FAILED_PRECONDITION when the agent has no session store
// ([ErrSessionStoreNotConfigured]) or the store cannot observe aborts (no
// [SnapshotSubscriber]; see [AgentMetadata.Abortable]), and INVALID_ARGUMENT
// when snapshotID is empty.
func (h *AgentHandle) Abort(ctx context.Context, snapshotID string) (SnapshotStatus, error) {
	if h == nil {
		return "", nilHandleError("Abort")
	}
	if snapshotID == "" {
		return "", status.Errorf(status.ErrInvalidArgument, "agent %q: Abort: snapshotID is required", h.name)
	}
	st, err := h.snapshotTransport("abort")
	if err != nil {
		return "", err
	}
	resp, err := st.Abort(ctx, &AgentAbortRequest{SnapshotID: snapshotID})
	if err != nil {
		return "", err
	}
	return resp.Status, nil
}

// DeleteSession permanently removes every persisted snapshot of a session, as
// [Agent.DeleteSession] does, and reports whether anything was removed. It
// works only on a handle for an agent in this process ([Agent.Handle]): the
// operation has no companion action on purpose, so a handle from [LookupAgent]
// or a remote one returns FAILED_PRECONDITION.
//
// It also returns FAILED_PRECONDITION when the agent has no session store or
// its store cannot delete, and INVALID_ARGUMENT when sessionID is empty.
func (h *AgentHandle) DeleteSession(ctx context.Context, sessionID string) (bool, error) {
	if h == nil {
		return false, nilHandleError("DeleteSession")
	}
	if sessionID == "" {
		return false, status.Errorf(status.ErrInvalidArgument, "agent %q: DeleteSession: sessionID is required", h.name)
	}
	dt, ok := h.transport.(SessionDeleteTransport)
	if !ok {
		return false, status.Errorf(status.ErrFailedPrecondition,
			"agent %q: its transport cannot delete a session", h.name)
	}
	return dt.DeleteSession(ctx, sessionID)
}

// snapshotTransport returns the handle's transport as a [SnapshotTransport],
// or the refusal for one that reaches no snapshot lifecycle. verb names what
// the caller wanted to do with a snapshot.
func (h *AgentHandle) snapshotTransport(verb string) (SnapshotTransport, error) {
	st, ok := h.transport.(SnapshotTransport)
	if !ok {
		return nil, status.Errorf(status.ErrFailedPrecondition,
			"agent %q: its transport cannot %s a snapshot", h.name, verb)
	}
	return st, nil
}

// --- In-process transport ---

// actionTransport reaches an agent through its registered actions, in this
// process. It is what [LookupAgent] and [Agent.Handle] build.
//
// A companion action is nil when the agent does not publish it, which an agent
// does only when it has a session store supporting that capability. Turning
// that into a refusal is the transport's job rather than the handle's: the
// handle cannot see an action, and a transport reaching a remote agent learns
// the same fact from a status the server sends back.
//
// Errors from here keep a live chain, so sentinel matching with errors.Is
// works, subtypes included ([ErrSnapshotNotFound] is a [status.ErrNotFound]).
// That is a property of running in-process, not of the seam. Callers written
// against [AgentHandle] match on status name, per [AgentTransport].
type actionTransport struct {
	name        string
	run         actionx.AnyBidiAction
	getSnapshot action.Any
	wait        action.Any
	abort       action.Any
	// deleteSession is set only for an in-process agent ([Agent.Handle]): no
	// companion action exists for deletion on purpose, so a handle that
	// reaches the agent through actions cannot delete a session.
	deleteSession func(ctx context.Context, sessionID string) (bool, error)
}

func (t *actionTransport) Run(ctx context.Context, input *AgentInput, init *AgentInit[json.RawMessage], cb func(context.Context, json.RawMessage) error) (*AgentOutput[json.RawMessage], error) {
	inputJSON, err := json.Marshal(input)
	if err != nil {
		return nil, fmt.Errorf("agent %q: marshal input: %w", t.name, err)
	}
	var initJSON json.RawMessage
	if init != nil {
		initJSON, err = json.Marshal(init)
		if err != nil {
			return nil, fmt.Errorf("agent %q: marshal init: %w", t.name, err)
		}
	}
	res, err := t.run.RunBidiJSON(ctx, inputJSON, cb, &actionx.BidiJSONOptions{Init: initJSON})
	if err != nil {
		return nil, err
	}
	var out AgentOutput[json.RawMessage]
	if err := json.Unmarshal(res.Output, &out); err != nil {
		return nil, fmt.Errorf("agent %q: unmarshal output: %w", t.name, err)
	}
	return &out, nil
}

func (t *actionTransport) GetSnapshot(ctx context.Context, lookup *GetSnapshotRequest) (*SessionSnapshot[json.RawMessage], error) {
	return t.snapshotVia(ctx, t.getSnapshot, "read", lookup)
}

func (t *actionTransport) WaitForSnapshot(ctx context.Context, req *GetSnapshotRequest) (*SessionSnapshot[json.RawMessage], error) {
	return t.snapshotVia(ctx, t.wait, "follow", req)
}

// snapshotVia dispatches req to act, one of the two companion actions that
// answer a [GetSnapshotRequest] with a [SessionSnapshot], and decodes the
// result. verb names what the caller wanted to do with the snapshot, for the
// message reporting an agent that keeps none.
func (t *actionTransport) snapshotVia(ctx context.Context, act action.Any, verb string, req *GetSnapshotRequest) (*SessionSnapshot[json.RawMessage], error) {
	if act == nil {
		// State what is known. A transport built by name binds each companion
		// by its own registry lookup, so a missing one means only that the
		// agent does not publish it; no session store is the usual cause, not
		// a fact this can check. The middleware relays this text to a model.
		return nil, status.Errorf(ErrSessionStoreNotConfigured,
			"agent %q publishes no action to %s a snapshot; an agent publishes one only when it has a session store",
			t.name, verb)
	}
	return callJSON[SessionSnapshot[json.RawMessage]](ctx, t.name, act, "snapshot", req)
}

func (t *actionTransport) Abort(ctx context.Context, req *AgentAbortRequest) (*AgentAbortResponse, error) {
	if t.abort == nil {
		// Two refusals, because the caller can act on the difference: no
		// snapshot action at all means no session store, while a store that
		// reads but cannot abort is one without SnapshotSubscriber.
		if t.getSnapshot == nil {
			return nil, status.Errorf(ErrSessionStoreNotConfigured,
				"agent %q publishes no action to abort background work; an agent publishes one only when it has a session store that can observe aborts",
				t.name)
		}
		return nil, status.Errorf(status.ErrFailedPrecondition,
			"agent %q: the session store does not support abort (it does not implement SnapshotSubscriber)", t.name)
	}
	return callJSON[AgentAbortResponse](ctx, t.name, t.abort, "abort", req)
}

// DeleteSession implements [SessionDeleteTransport].
func (t *actionTransport) DeleteSession(ctx context.Context, sessionID string) (bool, error) {
	if t.deleteSession == nil {
		return false, status.Errorf(status.ErrFailedPrecondition,
			"agent %q: deleting a session is not available through this handle: it is an in-process API with no companion action", t.name)
	}
	return t.deleteSession(ctx, sessionID)
}

// callJSON dispatches req to act, one of the agent's companion actions, and
// decodes the result into Resp. what names the exchange in the marshal and
// unmarshal errors; a dispatch error is returned as is, so its status stays
// matchable.
func callJSON[Resp any](ctx context.Context, agentName string, act action.Any, what string, req any) (*Resp, error) {
	reqJSON, err := json.Marshal(req)
	if err != nil {
		return nil, fmt.Errorf("agent %q: marshal %s request: %w", agentName, what, err)
	}
	raw, err := act.RunJSON(ctx, reqJSON, nil)
	if err != nil {
		return nil, err
	}
	var resp Resp
	if err := json.Unmarshal(raw.Output, &resp); err != nil {
		return nil, fmt.Errorf("agent %q: unmarshal %s response: %w", agentName, what, err)
	}
	return &resp, nil
}

// DetachedTask tracks a detached (background) agent invocation through its
// pending snapshot, with custom state typed as State: the agent's own state
// type for a task the typed [Agent] minted, [json.RawMessage] for one an
// [AgentHandle] minted. Obtain one from [Agent.RunDetached] or
// [AgentHandle.RunDetached] when launching, or rehydrate one from a recorded
// snapshot ID with [Agent.Task] or [AgentHandle.Task]; the two
// are equivalent, because the snapshot is the only state a task has.
type DetachedTask[State any] struct {
	ops        snapshotOps[State]
	snapshotID string
}

// snapshotOps is what a [DetachedTask] needs from the surface that minted it.
// The typed [Agent] and the untyped [AgentHandle] both publish these methods,
// so a task reads, waits, and aborts exactly as its origin would, differences
// included: through a handle, aborting a missing snapshot is NOT_FOUND, where
// [Agent.Abort] reports "".
type snapshotOps[State any] interface {
	GetSnapshot(ctx context.Context, snapshotID string, opts ...SnapshotReadOption) (*SessionSnapshot[State], error)
	WaitForSnapshot(ctx context.Context, snapshotID string) (*SessionSnapshot[State], error)
	Abort(ctx context.Context, snapshotID string) (SnapshotStatus, error)
}

var (
	_ snapshotOps[any]             = (*Agent[any])(nil)
	_ snapshotOps[json.RawMessage] = (*AgentHandle)(nil)
)

// detachedInput returns a copy of input with [AgentInput.Detach] set, whatever
// the caller set it to. The copy is shallow: the message and resume payloads
// are shared, not cloned, and nothing mutates them.
func detachedInput(input *AgentInput) *AgentInput {
	detached := *input
	detached.Detach = true
	return &detached
}

// detachedTaskFrom folds the output of an invocation delivered with
// [AgentInput.Detach] into the task tracking it, or the error saying why there
// is none. ops is the surface the task reads through, and name the agent's,
// for the messages.
//
// A detached finish is the expected outcome. A failed one is the runtime
// refusing the launch (no session store, or one that cannot observe aborts),
// surfaced as an error carrying the output's status. Anything else means the
// agent settled the invocation before the runtime observed the detach
// directive (nothing orders the intake reader ahead of an agent fn that never
// consumes its input): a committed turn's snapshot is the settled work's
// durable record, so the task tracks it and Poll and Wait resolve at once; with
// nothing recorded there is nothing to track.
func detachedTaskFrom[State any](name string, ops snapshotOps[State], out *AgentOutput[State]) (*DetachedTask[State], error) {
	switch out.FinishReason {
	case AgentFinishReasonDetached:
		return &DetachedTask[State]{ops: ops, snapshotID: out.SnapshotID}, nil
	case AgentFinishReasonFailed:
		var cause error = out.Error
		if out.Error == nil {
			cause = status.Errorf(status.ErrInternal, "launch failed without error detail")
		}
		return nil, fmt.Errorf("agent %q: background launch failed: %w", name, cause)
	default:
		if out.SnapshotID != "" {
			return &DetachedTask[State]{ops: ops, snapshotID: out.SnapshotID}, nil
		}
		return nil, status.Errorf(status.ErrFailedPrecondition,
			"agent %q: the invocation settled synchronously (finish reason %q, session %q) without recording a snapshot, so there is no background task to track",
			name, out.FinishReason, out.SessionID)
	}
}

// SnapshotID returns the ID of the snapshot tracking the task: pending while
// the background work runs, finalized in place when it settles. It is the
// task's durable identity; record it to pick the task up later with
// [Agent.Task] or [AgentHandle.Task].
func (t *DetachedTask[State]) SnapshotID() string { return t.snapshotID }

// Poll fetches the task's snapshot once, without waiting. The snapshot's
// Status says where the task stands: [SnapshotStatusPending] while the work
// runs, a terminal status once it settles (see [SnapshotStatus.Terminal]),
// including [SnapshotStatusExpired] when the worker stopped heartbeating and
// is presumed dead. A terminal snapshot carries the cumulative session state;
// a poll that only dispatches on where the task stands can pass
// [WithMetadataOnly] to skip that payload.
func (t *DetachedTask[State]) Poll(ctx context.Context, opts ...SnapshotReadOption) (*SessionSnapshot[State], error) {
	return t.ops.GetSnapshot(ctx, t.snapshotID, opts...)
}

// Wait blocks until the task settles and returns its terminal snapshot: the
// waiting happens next to the store that knows when the work finished, so the
// caller neither picks a cadence nor pays a read per tick. A task that failed,
// aborted, or expired still returns its snapshot rather than an error (inspect
// [SessionSnapshot.Status] and [SessionSnapshot.Error]), so a non-nil error
// means the wait itself could not proceed: reads failed past the wait's
// transient-retry budget, or ctx ended and its error is returned.
//
// Use [context.WithTimeout] to bound the wait; on the deadline the wait returns
// ctx's error, and [DetachedTask.Poll] then reports where the task stands.
func (t *DetachedTask[State]) Wait(ctx context.Context) (*SessionSnapshot[State], error) {
	return t.ops.WaitForSnapshot(ctx, t.snapshotID)
}

// Abort asks the task's background work to stop and returns the snapshot's
// status after the attempt, as [Agent.Abort] or [AgentHandle.Abort] reports it.
func (t *DetachedTask[State]) Abort(ctx context.Context) (SnapshotStatus, error) {
	return t.ops.Abort(ctx, t.snapshotID)
}
