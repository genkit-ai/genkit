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
	"fmt"
	"reflect"
	"time"

	"genkit.dev/genkit/v2/internal/base"
	"genkit.dev/genkit/v2/status"
)

// --- AgentOption ---

// AgentOption configures an agent at definition time. It is accepted by
// [DefineAgent], [DefineCustomAgent], [NewCustomAgent], and
// [DefinePromptAgent]. Typed options ([WithSessionStore], [WithStateTransform])
// validate at definition time that their State type matches the agent's and
// panic on a mismatch.
//
// Every AgentOption is also a [PromptAgentOption]: the shared options
// ([WithSessionStore], [WithStateTransform], [WithStreamTransform],
// [WithDescription], [WithMetadata], [WithMaxSnapshotWait]) configure all
// constructors. The converse does not hold: [WithNamedPrompt] is a
// [PromptAgentOption] only, so passing it to [DefineAgent] or
// [DefineCustomAgent] is a compile-time error.
type AgentOption interface {
	applyAgent(*rawAgentOptions) error
	applyPromptAgent(*rawPromptAgentOptions) error
}

// PromptAgentOption configures a prompt-backed agent defined via
// [DefinePromptAgent]. It is the wider set that additionally admits the
// prompt-source option [WithNamedPrompt]; every [AgentOption] satisfies it, so
// the shared agent options compose with [WithNamedPrompt] in a single variadic.
type PromptAgentOption interface {
	applyPromptAgent(*rawPromptAgentOptions) error
}

// StateTransform rewrites session state on its way out to a client: it is
// applied to the state returned by the getSnapshot companion action and to
// [AgentOutput.State] for client-managed agents, but not to state persisted in
// the store or passed to the agent function. Typical uses are PII redaction and
// stripping secrets.
//
// state is a fresh deep copy the transform owns. It returns the state to expose
// and a nil error, with two special outcomes:
//
//   - A nil state omits state from the response. This is an intentional,
//     successful outcome: the stored snapshot and the agent's own view keep the
//     data, only the outbound copy is dropped.
//   - A non-nil error fails closed: the operation being shaped aborts rather
//     than exposing anything. A snapshot read returns the error; the final
//     [AgentOutput] of an invocation resolves as a failed output carrying it.
//     Use it when redaction cannot be performed safely (e.g. an RBAC policy
//     lookup failed), where omitting (nil) would be a silent under-redaction
//     and returning raw state would leak. The error's status code (such as
//     PERMISSION_DENIED) propagates to the caller.
//
// ctx is the request or invocation context, carrying deadlines and values such
// as the caller's identity for RBAC-aware redaction.
type StateTransform[State any] = func(ctx context.Context, state *SessionState[State]) (*SessionState[State], error)

// StreamTransform rewrites an [AgentStreamChunk] on its way out to a client: it
// runs at the wire boundary on every chunk the runtime forwards (model chunks,
// artifacts, custom-state patches, and turn-end signals), after the chunk's
// in-process side effects have already been applied. So, like [StateTransform],
// it shapes only what the client sees, not session state, persisted snapshots,
// or anything passed to the agent function. It also leaves the final
// [AgentOutput] untouched; it is a stream-only hook. Typical uses are redacting
// streamed model tokens and stripping fields a client should not receive.
//
// chunk is a fresh deep copy the transform owns. It returns the chunk to
// forward and a nil error, with two special outcomes:
//
//   - A nil chunk drops it from the stream. This is an intentional, successful
//     outcome and is wire-only: the chunk's side effects (an artifact recorded
//     on the session) and the final [AgentOutput] keep the underlying data.
//     Dropping a chunk whose [AgentStreamChunk.TurnEnd] is set withholds the
//     turn-end signal a client uses to pace the conversation, so reshape such a
//     chunk rather than dropping it.
//   - A non-nil error fails closed: the whole invocation fails, so no unshaped
//     chunk reaches the client and the offending chunk's side effects do not
//     surface in the final output either. Use it when a chunk cannot be shaped
//     safely; a panic in the transform is treated the same way.
//
// ctx is the request context, carrying deadlines and values such as the
// caller's identity for RBAC-aware redaction.
//
// To redact custom state, prefer [WithStateTransform]: the runtime applies it
// before diffing, so the custom-patch stream stays internally consistent.
// Rewriting an [AgentStreamChunk.CustomPatch] delta here can desync a client
// that reconstructs custom state from the patch sequence.
type StreamTransform = func(ctx context.Context, chunk *AgentStreamChunk) (*AgentStreamChunk, error)

// rawAgentOptions is the untyped accumulator populated by [AgentOption] values
// before [resolveAgentOptions] extracts the typed [agentOptions].
type rawAgentOptions struct {
	stateType          reflect.Type // agent's State type; validated against typed options
	store              any          // verified SessionStore[State]
	transform          any          // verified StateTransform[State]
	streamTransform    StreamTransform
	description        string
	metadata           map[string]any
	maxSnapshotWait    time.Duration
	maxSnapshotWaitSet bool
}

type agentOptions[State any] struct {
	store           SessionStore[State]
	transform       StateTransform[State]
	streamTransform StreamTransform
	description     string
	metadata        map[string]any
	// maxSnapshotWait bounds one waitForSnapshot companion request; see
	// [WithMaxSnapshotWait]. Zero means the default.
	maxSnapshotWait time.Duration
}

func (o *rawAgentOptions) applyAgent(opts *rawAgentOptions) error {
	// Options merge last-wins: a later option of the same kind replaces an
	// earlier one, and an unset field leaves the accumulator alone.
	if o.streamTransform != nil {
		opts.streamTransform = o.streamTransform
	}
	if o.maxSnapshotWaitSet {
		if o.maxSnapshotWait <= 0 {
			return fmt.Errorf("snapshot wait limit must be positive, got %v (WithMaxSnapshotWait)", o.maxSnapshotWait)
		}
		opts.maxSnapshotWait = o.maxSnapshotWait
	}
	return nil
}

// applyPromptAgent lets a shared agent option also configure a prompt-backed
// agent: it merges the base fields into the prompt-agent accumulator's embedded
// rawAgentOptions. Implementing it is what makes every [AgentOption] usable
// wherever a [PromptAgentOption] is expected.
func (o *rawAgentOptions) applyPromptAgent(opts *rawPromptAgentOptions) error {
	return o.applyAgent(&opts.rawAgentOptions)
}

// rawPromptAgentOptions accumulates a [DefinePromptAgent] configuration: the
// shared agent options plus the optional prompt source.
type rawPromptAgentOptions struct {
	rawAgentOptions
	promptName  string // referenced prompt; "" resolves to the agent's own name
	promptInput any    // render input for the referenced prompt
	promptSet   bool   // WithNamedPrompt was used
}

type promptAgentOptions[State any] struct {
	agentOptions[State]
	promptName  string
	promptInput any
}

// applyPromptAgent merges the base agent options and the prompt source. It
// shadows the promoted [rawAgentOptions.applyPromptAgent] so a value carrying a
// prompt source contributes it in addition to the base fields.
func (o *rawPromptAgentOptions) applyPromptAgent(opts *rawPromptAgentOptions) error {
	if err := o.rawAgentOptions.applyAgent(&opts.rawAgentOptions); err != nil {
		return err
	}
	if o.promptSet {
		opts.promptName = o.promptName
		opts.promptInput = o.promptInput
	}
	return nil
}

func toTypedAgentOptions[State any](raw *rawAgentOptions) *agentOptions[State] {
	cfg := &agentOptions[State]{
		streamTransform: raw.streamTransform,
		description:     raw.description,
		metadata:        raw.metadata,
		maxSnapshotWait: raw.maxSnapshotWait,
	}
	if raw.store != nil {
		cfg.store = raw.store.(SessionStore[State])
	}
	if raw.transform != nil {
		cfg.transform = raw.transform.(StateTransform[State])
	}
	return cfg
}

func resolveAgentOptions[State any](opts []AgentOption) (*agentOptions[State], error) {
	raw := &rawAgentOptions{stateType: reflect.TypeFor[State]()}
	for _, opt := range opts {
		if base.IsNil(opt) {
			continue
		}
		if err := opt.applyAgent(raw); err != nil {
			return nil, err
		}
	}
	return toTypedAgentOptions[State](raw), nil
}

func resolvePromptAgentOptions[State any](opts []PromptAgentOption) (*promptAgentOptions[State], error) {
	raw := &rawPromptAgentOptions{rawAgentOptions: rawAgentOptions{stateType: reflect.TypeFor[State]()}}
	for _, opt := range opts {
		if base.IsNil(opt) {
			continue
		}
		if err := opt.applyPromptAgent(raw); err != nil {
			return nil, err
		}
	}
	return &promptAgentOptions[State]{
		agentOptions: *toTypedAgentOptions[State](&raw.rawAgentOptions),
		promptName:   raw.promptName,
		promptInput:  raw.promptInput,
	}, nil
}

type sessionStoreOption[State any] struct {
	store SessionStore[State]
}

func (o sessionStoreOption[State]) applyAgent(opts *rawAgentOptions) error {
	if got := reflect.TypeFor[State](); got != opts.stateType {
		return fmt.Errorf("session store state type %v does not match agent state type %v (WithSessionStore)", got, opts.stateType)
	}
	if !base.IsNil(o.store) {
		opts.store = o.store
	}
	return nil
}

func (o sessionStoreOption[State]) applyPromptAgent(opts *rawPromptAgentOptions) error {
	return o.applyAgent(&opts.rawAgentOptions)
}

// WithSessionStore sets the store for persisting snapshots. The store must
// implement [SnapshotReader] and [SnapshotWriter] at minimum. Detach
// support also requires [SnapshotSubscriber]; detach attempts on a store
// that lacks that interface are rejected at runtime. The store's State type
// must match the agent's, or the constructor panics.
func WithSessionStore[State any](store SessionStore[State]) AgentOption {
	return sessionStoreOption[State]{store: store}
}

type stateTransformOption[State any] struct {
	transform StateTransform[State]
}

func (o stateTransformOption[State]) applyAgent(opts *rawAgentOptions) error {
	if got := reflect.TypeFor[State](); got != opts.stateType {
		return fmt.Errorf("state transform state type %v does not match agent state type %v (WithStateTransform)", got, opts.stateType)
	}
	if o.transform != nil {
		opts.transform = o.transform
	}
	return nil
}

func (o stateTransformOption[State]) applyPromptAgent(opts *rawPromptAgentOptions) error {
	return o.applyAgent(&opts.rawAgentOptions)
}

// WithStateTransform registers a [StateTransform] applied to session state on
// its way out to a client (via the getSnapshot companion action or
// [AgentOutput.State]). Typical uses are PII redaction and stripping secrets.
// The transform's State type must match the agent's, or the constructor panics.
func WithStateTransform[State any](transform StateTransform[State]) AgentOption {
	return stateTransformOption[State]{transform: transform}
}

// WithStreamTransform registers a [StreamTransform] applied to every
// [AgentStreamChunk] on its way out to a client. Typical uses are redacting
// streamed model tokens and stripping fields a client should not receive; it is
// the stream-side counterpart to [WithStateTransform].
func WithStreamTransform(transform StreamTransform) AgentOption {
	return &rawAgentOptions{streamTransform: transform}
}

// WithDescription sets a human-readable description of the agent. For an
// agent defined in this process it is stored on the action descriptor (read
// back via [Agent.Desc] and shown in the Dev UI); for a remote agent
// ([NewRemoteAgent]) it is what [AgentHandle.Ref] and the registered agent's
// descriptor carry.
func WithDescription(description string) DescriptionOption {
	return descriptionOption(description)
}

// DescriptionOption is the option [WithDescription] returns: it describes an
// agent defined in this process (an [AgentOption]) or a remote one (a
// [RemoteAgentOption]).
type DescriptionOption interface {
	AgentOption
	RemoteAgentOption
}

type descriptionOption string

func (d descriptionOption) applyAgent(opts *rawAgentOptions) error {
	opts.description = string(d)
	return nil
}

func (d descriptionOption) applyPromptAgent(opts *rawPromptAgentOptions) error {
	return d.applyAgent(&opts.rawAgentOptions)
}

func (d descriptionOption) applyRemoteAgent(opts *remoteAgentOptions) {
	opts.description = string(d)
}

// WithMetadata attaches arbitrary metadata to the agent's action descriptor.
// Repeating this option replaces the metadata rather than merging it.
// Framework keys ("agent", "description", "bidi", and "remoteAgent") win over
// matching keys given here. For remote agents, this metadata applies to the
// action descriptor registered by [DefineRemoteAgent] and has no observable
// effect on an unregistered [NewRemoteAgent] handle.
func WithMetadata(metadata map[string]any) MetadataOption {
	return metadataOption(metadata)
}

// MetadataOption is the option [WithMetadata] returns: it attaches arbitrary
// metadata to an agent defined in this process (an [AgentOption]) or a remote
// one (a [RemoteAgentOption]).
type MetadataOption interface {
	AgentOption
	RemoteAgentOption
}

type metadataOption map[string]any

func (m metadataOption) applyAgent(opts *rawAgentOptions) error {
	if m != nil {
		opts.metadata = m
	}
	return nil
}

func (m metadataOption) applyPromptAgent(opts *rawPromptAgentOptions) error {
	return m.applyAgent(&opts.rawAgentOptions)
}

func (m metadataOption) applyRemoteAgent(opts *remoteAgentOptions) {
	if m != nil {
		opts.actionMetadata = m
	}
}

// WithMaxSnapshotWait bounds how long one request to the agent's
// waitForSnapshot companion action ([Agent.WaitForSnapshotAction]) holds. When
// d passes, the action returns the snapshot as it stands, still pending or
// aborting, and [AgentHandle.WaitForSnapshot] asks again, so its callers still
// get the settled snapshot. Keep d under the shortest request or idle timeout
// between clients and this server. d must be positive; without this option the
// limit is 25 seconds. A wait in process ([Agent.WaitForSnapshot]) is not
// limited.
func WithMaxSnapshotWait(d time.Duration) AgentOption {
	return &rawAgentOptions{maxSnapshotWait: d, maxSnapshotWaitSet: true}
}

// WithNamedPrompt points a [DefinePromptAgent] at the prompt registered under
// name, rendered with input on every turn (pass nil for the prompt's own
// default input). name need not match the agent's name, so a single registered
// prompt can back many agents with different inputs; pass "" to keep the
// default same-named lookup while still supplying a custom input.
//
// Without this option a prompt agent uses the prompt registered under its own
// name. This option lets a single registered prompt back many agents, each
// rendered with its own input, and composes with the other agent options in one
// variadic.
//
// input is rendered through the prompt once at definition time as a smoke
// check, so an input that fails the prompt's schema panics there rather than on
// the first invocation.
//
// This option applies only to [DefinePromptAgent]. Passing it to [DefineAgent]
// or [DefineCustomAgent] is a compile-time error.
func WithNamedPrompt(name string, input any) PromptAgentOption {
	return &rawPromptAgentOptions{promptName: name, promptInput: input, promptSet: true}
}

// --- InvocationOption ---

// InvocationOption configures an agent invocation (Connect, Run, RunText, or
// RunDetached).
type InvocationOption interface {
	applyInvocation(*rawInvocationOptions) error
}

type rawInvocationOptions struct {
	stateType  reflect.Type // agent's State type (or json.RawMessage for AgentHandle)
	state      any          // verified *SessionState[State]
	snapshotID string
	sessionID  string
	// sessionIDSet records that WithSessionID was used, independent of the
	// value: an empty session ID is rejected rather than silently ignored,
	// since it usually means an [AgentOutput.SessionID] from a client-managed
	// (storeless) invocation was piped through, and treating it as "no
	// option" would silently start a fresh conversation.
	sessionIDSet bool
}

// applyInvocation merges o into opts, last-wins per option. Mutual exclusivity
// (WithState versus WithSessionID/WithSnapshotID) is checked once, after all
// options are applied, in resolveInvocationInit.
func (o *rawInvocationOptions) applyInvocation(opts *rawInvocationOptions) error {
	if o.snapshotID != "" {
		opts.snapshotID = o.snapshotID
	}
	if o.sessionIDSet {
		if o.sessionID == "" {
			return status.Errorf(status.ErrInvalidArgument, "session ID is empty (WithSessionID); an empty AgentOutput.SessionID means the invocation had no session, check before resuming")
		}
		opts.sessionID = o.sessionID
		opts.sessionIDSet = true
	}
	return nil
}

type stateOption[State any] struct {
	state *SessionState[State]
}

func (o stateOption[State]) applyInvocation(opts *rawInvocationOptions) error {
	if got := reflect.TypeFor[State](); got != opts.stateType {
		return status.Errorf(status.ErrInvalidArgument, "state type %v does not match agent state type %v (WithState)", got, opts.stateType)
	}
	if o.state != nil {
		opts.state = o.state
	}
	return nil
}

// WithState sets the initial state for the invocation, for client-managed
// agents where the client sends state directly. The conversation's identity
// rides inside the state ([SessionState.SessionID]); the framework mints it on
// the first invocation and echoes it on the output, so resending the state
// keeps the identity. The state is deep-copied at the start, so the caller may
// reuse the object freely. Mutually exclusive with [WithSessionID] and
// [WithSnapshotID]. State must match the agent's State type (or
// [json.RawMessage] for [AgentHandle]), or the invocation fails with
// INVALID_ARGUMENT.
func WithState[State any](state *SessionState[State]) InvocationOption {
	return stateOption[State]{state: state}
}

// WithSnapshotID loads state from a persisted snapshot by ID.
// Use this for server-managed state where snapshots are stored.
// Combine with [WithSessionID] to assert which session the snapshot
// belongs to; a mismatch is rejected. Mutually exclusive with
// [WithState].
func WithSnapshotID(id string) InvocationOption {
	return &rawInvocationOptions{snapshotID: id}
}

// WithSessionID resumes the conversation with the given ID from its latest
// snapshot (see [SnapshotReader.GetLatestSnapshot]). Use it when the caller
// tracks the conversation rather than individual snapshots; the ID is assigned
// on the conversation's first invocation (see [AgentOutput.SessionID]) and
// stays stable across resumes.
//
// Valid only for server-managed agents, and so mutually exclusive with
// [WithState] (a client-managed conversation carries its identity inside the
// state). Combined with [WithSnapshotID], the snapshot picks the resume point
// and the session ID is validated against it.
//
// The resume is rejected only if the latest snapshot is pending, meaning a
// detached invocation is still writing to it: wait for it to finalize, or
// abort it. A failed or aborted tip resumes with what the last turn to finish
// committed, and an input with no payload of its own re-attempts from there.
// If history was forked, the most recently created
// branch wins; use [WithSnapshotID] for a specific branch. An empty ID is an
// error, not a no-op.
func WithSessionID(id string) InvocationOption {
	return &rawInvocationOptions{sessionID: id, sessionIDSet: true}
}

// resolveInvocationInit merges opts into the invocation's [AgentInit],
// enforcing state-type matching, the empty-session-ID check, and the
// mutual-exclusivity rules: WithState excludes both WithSessionID and
// WithSnapshotID (a client-managed conversation's identity rides inside the
// state itself), while WithSessionID and WithSnapshotID compose as an
// assertion. Shared by [Agent.Connect] and [AgentHandle.Run], so typed and
// untyped callers reject the same inputs with the same wording; name is the
// agent's, woven into the errors.
//
// It returns (nil, nil) when no option set anything: "no init" is decided
// here, next to the merge a new option must extend, so a caller-side field
// check cannot silently drop a future [AgentInit] field. A nil init runs the
// invocation with a fresh session, identical to a zero-valued one.
func resolveInvocationInit[State any](name string, opts []InvocationOption) (*AgentInit[State], error) {
	invOpts := &rawInvocationOptions{stateType: reflect.TypeFor[State]()}
	for _, opt := range opts {
		if base.IsNil(opt) {
			continue
		}
		if err := opt.applyInvocation(invOpts); err != nil {
			return nil, fmt.Errorf("Agent %q: %w", name, err)
		}
	}

	if invOpts.state != nil && invOpts.snapshotID != "" {
		return nil, status.Errorf(status.ErrInvalidArgument, "Agent %q: WithState and WithSnapshotID are mutually exclusive", name)
	}
	if invOpts.state != nil && invOpts.sessionIDSet {
		return nil, status.Errorf(status.ErrInvalidArgument, "Agent %q: WithState and WithSessionID are mutually exclusive; the conversation's identity rides inside the state (SessionState.SessionID)", name)
	}

	if invOpts.state == nil && invOpts.snapshotID == "" && !invOpts.sessionIDSet {
		return nil, nil
	}

	var state *SessionState[State]
	if invOpts.state != nil {
		state = invOpts.state.(*SessionState[State])
	}
	return &AgentInit[State]{
		SessionID:  invOpts.sessionID,
		SnapshotID: invOpts.snapshotID,
		State:      state,
	}, nil
}

// --- SnapshotReadOption ---

// SnapshotReadOption configures how a snapshot read projects its result. It
// applies to the reads that answer at once: [Agent.GetSnapshot],
// [Agent.GetLatestSnapshot], their [AgentHandle] twins, and [DetachedTask.Poll].
type SnapshotReadOption interface {
	applySnapshotRead(*GetSnapshotRequest)
}

type snapshotReadOptions struct {
	metadataOnly bool
}

func (o snapshotReadOptions) applySnapshotRead(req *GetSnapshotRequest) {
	if o.metadataOnly {
		req.MetadataOnly = true
	}
}

// WithMetadataOnly reads a snapshot's metadata only: the returned snapshot
// carries the shaped status, finish reason, parent, session, timestamps, and
// error, and its State is nil. The shaping is identical to a full read (status
// defaulting and heartbeat expiry need only the metadata), and a store that
// implements [SnapshotMetadataReader] answers without loading the state at
// all; any other store is read in full and the state dropped. Use it to
// dispatch on where a task stands without serializing a potentially large
// conversation history; the state transform does not run, exactly as on a
// full read of a stateless row.
func WithMetadataOnly() SnapshotReadOption {
	return snapshotReadOptions{metadataOnly: true}
}

// resolveSnapshotRead applies opts to req and returns it, for the handle
// methods that answer a read with one wire request.
func resolveSnapshotRead(req *GetSnapshotRequest, opts []SnapshotReadOption) *GetSnapshotRequest {
	for _, opt := range opts {
		if base.IsNil(opt) {
			continue
		}
		opt.applySnapshotRead(req)
	}
	return req
}
