package aigateway

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
)

const (
	// UIMessageStreamHeader is the response header expected by Vercel AI SDK DefaultChatTransport / React useChat.
	UIMessageStreamHeader = "x-vercel-ai-ui-message-stream"

	// UIMessageStreamVersion is the protocol version value for UIMessageStreamHeader.
	UIMessageStreamVersion = "v1"

	// UIMessageStreamDonePayload is the terminal SSE payload for Vercel AI SDK streams.
	UIMessageStreamDonePayload = "[DONE]"

	// UIMessageStreamDoneFrame is the terminal SSE wire frame ("data: [DONE]\n\n").
	UIMessageStreamDoneFrame = "data: [DONE]\n\n"
)

// ToolApprovalStatus tracks the lifecycle state of a destructive-tool approval request.
type ToolApprovalStatus string

const (
	ToolApprovalPending  ToolApprovalStatus = "pending"
	ToolApprovalApproved ToolApprovalStatus = "approved"
	ToolApprovalDenied   ToolApprovalStatus = "denied"
)

// ToolApprovalMetadata captures structured approval state for destructive tool invocations.
type ToolApprovalMetadata struct {
	ApprovalID string             `json:"approvalId"`
	ToolCallID string             `json:"toolCallId"`
	ToolName   string             `json:"toolName"`
	Status     ToolApprovalStatus `json:"status"`
	Reason     string             `json:"reason,omitempty"`
	DecidedBy  string             `json:"decidedBy,omitempty"`
}

// UIMessageChunk is a Vercel AI SDK UIMessage SSE stream event (x-vercel-ai-ui-message-stream: v1).
// Field names serialize in camelCase with kebab-case Type matching @ai-sdk/react useChat.
type UIMessageChunk struct {
	Type             string         `json:"type"`
	ID               string         `json:"id,omitempty"`
	MessageID        string         `json:"messageId,omitempty"`
	MessageMetadata  map[string]any `json:"messageMetadata,omitempty"`
	Delta            string         `json:"delta,omitempty"`
	ToolCallID       string         `json:"toolCallId,omitempty"`
	ToolName         string         `json:"toolName,omitempty"`
	InputTextDelta   string         `json:"inputTextDelta,omitempty"`
	Input            any            `json:"input,omitempty"`
	Output           any            `json:"output,omitempty"`
	ApprovalID       string         `json:"approvalId,omitempty"`
	Approved         *bool          `json:"approved,omitempty"`
	Reason           string         `json:"reason,omitempty"`
	ErrorText        string         `json:"errorText,omitempty"`
	FinishReason     string         `json:"finishReason,omitempty"`
	ProviderExecuted *bool          `json:"providerExecuted,omitempty"`
	Preliminary      *bool          `json:"preliminary,omitempty"`
}

// ToSSEFrame encodes the chunk as a single SSE wire frame ("data: {...}\n\n").
func (c UIMessageChunk) ToSSEFrame() string {
	var payload any = c
	switch c.Type {
	case "text-delta", "reasoning-delta":
		if c.Delta == "" {
			payload = struct {
				Type  string `json:"type"`
				ID    string `json:"id,omitempty"`
				Delta string `json:"delta"`
			}{
				Type:  c.Type,
				ID:    c.ID,
				Delta: "",
			}
		}
	case "error":
		if c.ErrorText == "" {
			payload = struct {
				Type      string `json:"type"`
				ErrorText string `json:"errorText"`
			}{
				Type:      c.Type,
				ErrorText: "",
			}
		}
	}
	b, err := json.Marshal(payload)
	if err != nil {
		return "data: {\"type\":\"error\",\"errorText\":\"Failed to serialize UI message chunk.\"}\n\n"
	}
	return "data: " + string(b) + "\n\n"
}

// FormatUIMessageSSEStream serializes chunks into a full Vercel AI SDK SSE payload
// terminated by "data: [DONE]\n\n".
func FormatUIMessageSSEStream(chunks []UIMessageChunk) string {
	var b strings.Builder
	for _, c := range chunks {
		b.WriteString(c.ToSSEFrame())
	}
	b.WriteString(UIMessageStreamDoneFrame)
	return b.String()
}

// WriteSSE streams StreamEvents over an http.ResponseWriter as standard Server-Sent Events
// (text/event-stream), flushing every chunk immediately and terminating with "data: [DONE]\n\n".
func WriteSSE(w http.ResponseWriter, events <-chan StreamEvent) error {
	h := w.Header()
	h.Set("Content-Type", "text/event-stream; charset=utf-8")
	h.Set("Cache-Control", "no-cache")
	h.Set("Connection", "keep-alive")
	h.Set("X-Accel-Buffering", "no")
	w.WriteHeader(http.StatusOK)

	flusher, canFlush := w.(http.Flusher)
	if canFlush {
		flusher.Flush()
	}

	for ev := range events {
		payload := sseEventWire{
			Type:         string(ev.Type),
			Delta:        ev.Delta,
			ToolCall:     ev.ToolCall,
			Usage:        ev.Usage,
			FinishReason: ev.FinishReason,
			Mocked:       ev.Mocked,
		}
		if ev.Err != nil {
			payload.Error = ev.Err.Error()
		}
		data, err := json.Marshal(payload)
		if err != nil {
			return err
		}
		if _, err := fmt.Fprintf(w, "event: %s\ndata: %s\n\n", ev.Type, data); err != nil {
			return err
		}
		if canFlush {
			flusher.Flush()
		}
	}

	if _, err := io.WriteString(w, UIMessageStreamDoneFrame); err != nil {
		return err
	}
	if canFlush {
		flusher.Flush()
	}
	return nil
}

type sseEventWire struct {
	Type         string      `json:"type"`
	Delta        string      `json:"delta,omitempty"`
	ToolCall     *ToolCall   `json:"toolCall,omitempty"`
	Usage        *TokenUsage `json:"usage,omitempty"`
	FinishReason string      `json:"finishReason,omitempty"`
	Error        string      `json:"error,omitempty"`
	Mocked       bool        `json:"mocked,omitempty"`
}

// WriteUIMessageSSE streams Vercel AI SDK UIMessageChunks over an http.ResponseWriter with
// x-vercel-ai-ui-message-stream: v1 headers and terminal data: [DONE] frame.
func WriteUIMessageSSE(w http.ResponseWriter, chunks <-chan UIMessageChunk) error {
	h := w.Header()
	h.Set("Content-Type", "text/event-stream; charset=utf-8")
	h.Set(UIMessageStreamHeader, UIMessageStreamVersion)
	h.Set("Cache-Control", "no-cache")
	h.Set("Connection", "keep-alive")
	h.Set("X-Accel-Buffering", "no")
	w.WriteHeader(http.StatusOK)

	flusher, canFlush := w.(http.Flusher)
	if canFlush {
		flusher.Flush()
	}

	for chunk := range chunks {
		if _, err := io.WriteString(w, chunk.ToSSEFrame()); err != nil {
			return err
		}
		if canFlush {
			flusher.Flush()
		}
	}

	if _, err := io.WriteString(w, UIMessageStreamDoneFrame); err != nil {
		return err
	}
	if canFlush {
		flusher.Flush()
	}
	return nil
}

type uiPartRef struct {
	kind string // "reasoning", "text", or "tool"
	id   string
}

// UIMessageAccumulator folds streamed UIMessageChunks into persistent UIMessage parts
// and destructive-tool approval metadata.
type UIMessageAccumulator struct {
	MessageID    string
	FinishReason string

	partOrder      []uiPartRef
	reasoningOrder []string
	reasoningBufs  map[string]*strings.Builder
	textOrder      []string
	textBufs       map[string]*strings.Builder
	toolOrder      []string
	tools          map[string]*accumulatedToolPart
	approvals      []ToolApprovalMetadata
}

type accumulatedToolPart struct {
	toolCallID        string
	toolName          string
	input             any
	output            any
	hasOutput         bool
	errorText         string
	denied            bool
	approvalID        string
	approvalResponded bool
	approvalApproved  bool
	approvalReason    string
}

// NewUIMessageAccumulator creates an empty UIMessageAccumulator.
func NewUIMessageAccumulator() *UIMessageAccumulator {
	return &UIMessageAccumulator{
		reasoningBufs: make(map[string]*strings.Builder),
		textBufs:      make(map[string]*strings.Builder),
		tools:         make(map[string]*accumulatedToolPart),
	}
}

// Push incorporates one UIMessageChunk into the accumulator.
func (a *UIMessageAccumulator) Push(chunk UIMessageChunk) {
	if a.reasoningBufs == nil {
		a.reasoningBufs = make(map[string]*strings.Builder)
	}
	if a.textBufs == nil {
		a.textBufs = make(map[string]*strings.Builder)
	}
	if a.tools == nil {
		a.tools = make(map[string]*accumulatedToolPart)
	}

	switch chunk.Type {
	case "start":
		if chunk.MessageID != "" {
			a.MessageID = chunk.MessageID
		}
	case "reasoning-start":
		if _, ok := a.reasoningBufs[chunk.ID]; !ok {
			a.partOrder = append(a.partOrder, uiPartRef{kind: "reasoning", id: chunk.ID})
			a.reasoningOrder = append(a.reasoningOrder, chunk.ID)
			a.reasoningBufs[chunk.ID] = &strings.Builder{}
		}
	case "reasoning-delta":
		buf, ok := a.reasoningBufs[chunk.ID]
		if !ok {
			a.partOrder = append(a.partOrder, uiPartRef{kind: "reasoning", id: chunk.ID})
			a.reasoningOrder = append(a.reasoningOrder, chunk.ID)
			buf = &strings.Builder{}
			a.reasoningBufs[chunk.ID] = buf
		}
		buf.WriteString(chunk.Delta)
	case "text-start":
		if _, ok := a.textBufs[chunk.ID]; !ok {
			a.partOrder = append(a.partOrder, uiPartRef{kind: "text", id: chunk.ID})
			a.textOrder = append(a.textOrder, chunk.ID)
			a.textBufs[chunk.ID] = &strings.Builder{}
		}
	case "text-delta":
		buf, ok := a.textBufs[chunk.ID]
		if !ok {
			a.partOrder = append(a.partOrder, uiPartRef{kind: "text", id: chunk.ID})
			a.textOrder = append(a.textOrder, chunk.ID)
			buf = &strings.Builder{}
			a.textBufs[chunk.ID] = buf
		}
		buf.WriteString(chunk.Delta)
	case "tool-input-available":
		if existing, ok := a.tools[chunk.ToolCallID]; ok {
			existing.toolName = chunk.ToolName
			existing.input = chunk.Input
		} else {
			a.partOrder = append(a.partOrder, uiPartRef{kind: "tool", id: chunk.ToolCallID})
			a.toolOrder = append(a.toolOrder, chunk.ToolCallID)
			a.tools[chunk.ToolCallID] = &accumulatedToolPart{
				toolCallID: chunk.ToolCallID,
				toolName:   chunk.ToolName,
				input:      chunk.Input,
			}
		}
	case "tool-approval-request":
		var toolName string
		if tool, ok := a.tools[chunk.ToolCallID]; ok {
			tool.approvalID = chunk.ApprovalID
			toolName = tool.toolName
		}
		a.approvals = append(a.approvals, ToolApprovalMetadata{
			ApprovalID: chunk.ApprovalID,
			ToolCallID: chunk.ToolCallID,
			ToolName:   toolName,
			Status:     ToolApprovalPending,
			Reason:     chunk.Reason,
		})
	case "tool-approval-response":
		approved := chunk.Approved != nil && *chunk.Approved
		for i := range a.approvals {
			if a.approvals[i].ApprovalID == chunk.ApprovalID {
				if approved {
					a.approvals[i].Status = ToolApprovalApproved
				} else {
					a.approvals[i].Status = ToolApprovalDenied
				}
				if chunk.Reason != "" {
					a.approvals[i].Reason = chunk.Reason
				}
				if tool, ok := a.tools[a.approvals[i].ToolCallID]; ok {
					tool.approvalResponded = true
					tool.approvalApproved = approved
					if chunk.Reason != "" {
						tool.approvalReason = chunk.Reason
					}
				}
				break
			}
		}
	case "tool-output-available":
		if tool, ok := a.tools[chunk.ToolCallID]; ok {
			tool.output = chunk.Output
			tool.hasOutput = true
		}
	case "tool-output-error":
		if tool, ok := a.tools[chunk.ToolCallID]; ok {
			tool.errorText = chunk.ErrorText
		}
	case "tool-output-denied":
		if tool, ok := a.tools[chunk.ToolCallID]; ok {
			tool.denied = true
		}
	case "finish":
		if chunk.FinishReason != "" {
			a.FinishReason = chunk.FinishReason
		}
	}
}

// ToUIParts returns Vercel AI SDK compatible UIMessage parts in original stream order ready for persistence.
func (a *UIMessageAccumulator) ToUIParts() []map[string]any {
	parts := make([]map[string]any, 0, len(a.partOrder))
	for _, ref := range a.partOrder {
		switch ref.kind {
		case "reasoning":
			if buf, ok := a.reasoningBufs[ref.id]; ok && buf.Len() > 0 {
				parts = append(parts, map[string]any{
					"type":  "reasoning",
					"text":  buf.String(),
					"state": "done",
				})
			}
		case "text":
			if buf, ok := a.textBufs[ref.id]; ok && buf.Len() > 0 {
				parts = append(parts, map[string]any{
					"type": "text",
					"text": buf.String(),
				})
			}
		case "tool":
			tool, ok := a.tools[ref.id]
			if !ok {
				continue
			}
			state := "input-available"
			switch {
			case tool.denied:
				state = "output-denied"
			case tool.errorText != "":
				state = "output-error"
			case tool.hasOutput:
				state = "output-available"
			case tool.approvalResponded:
				state = "approval-responded"
			case tool.approvalID != "":
				state = "approval-requested"
			}
			part := map[string]any{
				"type":       "tool-" + tool.toolName,
				"toolCallId": tool.toolCallID,
				"toolName":   tool.toolName,
				"state":      state,
				"input":      tool.input,
			}
			if tool.hasOutput {
				part["output"] = tool.output
			}
			if tool.errorText != "" {
				part["errorText"] = tool.errorText
			}
			if tool.approvalID != "" {
				approvalObj := map[string]any{"id": tool.approvalID}
				if tool.approvalResponded {
					approvalObj["approved"] = tool.approvalApproved
					if tool.approvalReason != "" {
						approvalObj["reason"] = tool.approvalReason
					}
				}
				part["approval"] = approvalObj
			}
			parts = append(parts, part)
		}
	}
	return parts
}

// Approvals returns accumulated destructive-tool approval metadata entries.
func (a *UIMessageAccumulator) Approvals() []ToolApprovalMetadata {
	out := make([]ToolApprovalMetadata, len(a.approvals))
	copy(out, a.approvals)
	return out
}
