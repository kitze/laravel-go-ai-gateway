package aigateway_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	laravel "go.laravel.com"
	"go.laravel.com/config"

	"github.com/kitze/laravel-go-ai-gateway"
)

func TestPrematureUpstreamEOFEmitsUnexpectedEOFError(t *testing.T) {
	t.Parallel()
	ctx := context.Background()

	cases := []struct {
		name     string
		provider aigateway.ProviderID
		body     string
	}{
		{
			name:     "openai_after_text",
			provider: aigateway.ProviderOpenAI,
			body:     "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n",
		},
		{
			name:     "openai_during_tool_call",
			provider: aigateway.ProviderOpenAI,
			body:     "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"function\":{\"name\":\"search\",\"arguments\":\"{\\\"q\\\":\\\"go\\\"}\"}}]}}]}\n\n",
		},
		{
			name:     "openai_empty",
			provider: aigateway.ProviderOpenAI,
			body:     "",
		},
		{
			name:     "anthropic_after_text",
			provider: aigateway.ProviderAnthropic,
			body:     "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":10}}}\n\nevent: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"half\"}}\n\n",
		},
		{
			name:     "anthropic_during_tool_call",
			provider: aigateway.ProviderAnthropic,
			body:     "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"tu1\",\"name\":\"run\",\"input\":{}}}\n\nevent: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"a\\\":1}\"}}\n\n",
		},
		{
			name:     "anthropic_empty",
			provider: aigateway.ProviderAnthropic,
			body:     "",
		},
		{
			name:     "gemini_after_text_no_finish_reason",
			provider: aigateway.ProviderGemini,
			body:     "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"half\"}]}}]}\n\n",
		},
		{
			name:     "gemini_after_tool_no_finish_reason",
			provider: aigateway.ProviderGemini,
			body:     "data: {\"candidates\":[{\"content\":{\"parts\":[{\"functionCall\":{\"name\":\"lookup\",\"args\":{\"id\":1}}}]}}]}\n\n",
		},
		{
			name:     "gemini_empty",
			provider: aigateway.ProviderGemini,
			body:     "",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = io.WriteString(w, tc.body)
			}))
			t.Cleanup(srv.Close)

			gw := aigateway.NewGateway(aigateway.Config{
				OpenAIAPIKey:     "sk-test",
				AnthropicAPIKey:  "sk-ant",
				GeminiAPIKey:     "gem-key",
				OpenAIBaseURL:    srv.URL,
				AnthropicBaseURL: srv.URL,
				GeminiBaseURL:    srv.URL,
			})

			evCh, err := gw.StreamChat(ctx, aigateway.ChatRequest{
				Provider: tc.provider,
				Messages: []aigateway.Message{aigateway.UserMessage("hi")},
			})
			if err != nil {
				t.Fatalf("StreamChat: %v", err)
			}

			var sawUnexpectedEOF, sawDone, sawOpenAITool bool
			for ev := range evCh {
				switch ev.Type {
				case aigateway.EventError:
					if errors.Is(ev.Err, io.ErrUnexpectedEOF) {
						sawUnexpectedEOF = true
					}
				case aigateway.EventDone:
					sawDone = true
				case aigateway.EventToolCall:
					if tc.provider != aigateway.ProviderGemini {
						sawOpenAITool = true
					}
				}
			}
			if !sawUnexpectedEOF {
				t.Fatalf("expected EventError wrapping io.ErrUnexpectedEOF")
			}
			if sawDone {
				t.Fatalf("unexpected EventDone on premature EOF")
			}
			if sawOpenAITool {
				t.Fatalf("unexpected pending tool finalization on premature EOF")
			}

			// StreamUIChunks must report finishReason=error rather than stop.
			uiCh, err := gw.StreamUIChunks(ctx, aigateway.ChatRequest{
				Provider: tc.provider,
				Messages: []aigateway.Message{aigateway.UserMessage("hi")},
			}, "msg_eof")
			if err != nil {
				t.Fatalf("StreamUIChunks: %v", err)
			}
			var sawUIErr bool
			var uiFinish string
			for ch := range uiCh {
				if ch.Type == "error" {
					sawUIErr = true
				}
				if ch.Type == "finish" {
					uiFinish = ch.FinishReason
				}
			}
			if !sawUIErr || uiFinish != "error" {
				t.Fatalf("StreamUIChunks premature EOF sawUIErr=%v finishReason=%q, want true/error", sawUIErr, uiFinish)
			}
		})
	}
}

func TestMalformedSSEJSONAbortsWithProviderAPIError(t *testing.T) {
	t.Parallel()
	ctx := context.Background()

	sse := strings.Join([]string{
		": keep-alive comment",
		"data: {\"choices\":[{\"delta\":{\"content\":\"before\"}}]}",
		"data: {broken-json",
		"data: {\"choices\":[{\"delta\":{\"content\":\"after\"}}]}",
		"data: [DONE]",
	}, "\n\n") + "\n\n"

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, sse)
	}))
	t.Cleanup(srv.Close)

	gw := aigateway.NewGateway(aigateway.Config{
		OpenAIAPIKey:  "sk-test",
		OpenAIBaseURL: srv.URL,
	})
	ch, err := gw.StreamChat(ctx, aigateway.ChatRequest{
		Provider: aigateway.ProviderOpenAI,
		Messages: []aigateway.Message{aigateway.UserMessage("hi")},
	})
	if err != nil {
		t.Fatalf("StreamChat: %v", err)
	}

	var texts []string
	var errCount int
	var sawDone bool
	for ev := range ch {
		switch ev.Type {
		case aigateway.EventTextDelta:
			texts = append(texts, ev.Delta)
		case aigateway.EventError:
			errCount++
			if !errors.Is(ev.Err, aigateway.ErrProviderAPI) {
				t.Fatalf("EventError = %v, want ErrProviderAPI", ev.Err)
			}
		case aigateway.EventDone:
			sawDone = true
		}
	}
	if !reflect.DeepEqual(texts, []string{"before"}) {
		t.Fatalf("texts = %v, want [before]", texts)
	}
	if errCount != 1 {
		t.Fatalf("errCount = %d, want 1", errCount)
	}
	if sawDone {
		t.Fatalf("expected no EventDone after malformed SSE JSON")
	}
}

func TestNonStreamingInvalidEnvelopesAndValidEdgeCases(t *testing.T) {
	t.Parallel()
	ctx := context.Background()

	invalidCases := []struct {
		name     string
		provider aigateway.ProviderID
		body     string
	}{
		{"openai_null", aigateway.ProviderOpenAI, `null`},
		{"openai_empty_obj", aigateway.ProviderOpenAI, `{}`},
		{"openai_200_error", aigateway.ProviderOpenAI, `{"error":{"message":"quota exceeded"}}`},
		{"openai_empty_choices", aigateway.ProviderOpenAI, `{"choices":[]}`},
		{"openai_missing_message", aigateway.ProviderOpenAI, `{"choices":[{"finish_reason":"stop"}]}`},
		{"openai_bad_message_type", aigateway.ProviderOpenAI, `{"choices":[{"message":"nope"}]}`},
		{"anthropic_null", aigateway.ProviderAnthropic, `null`},
		{"anthropic_empty_obj", aigateway.ProviderAnthropic, `{}`},
		{"anthropic_200_error", aigateway.ProviderAnthropic, `{"type":"error","error":{"type":"overloaded_error","message":"busy"}}`},
		{"anthropic_non_array_content", aigateway.ProviderAnthropic, `{"content":"wrong"}`},
		{"gemini_null", aigateway.ProviderGemini, `null`},
		{"gemini_empty_obj", aigateway.ProviderGemini, `{}`},
		{"gemini_200_error", aigateway.ProviderGemini, `{"error":{"code":429,"message":"rate limit"}}`},
		{"gemini_empty_candidates_no_feedback", aigateway.ProviderGemini, `{"candidates":[]}`},
	}

	for _, tc := range invalidCases {
		t.Run("invalid_"+tc.name, func(t *testing.T) {
			t.Parallel()
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, tc.body)
			}))
			t.Cleanup(srv.Close)

			gw := aigateway.NewGateway(aigateway.Config{
				OpenAIAPIKey:     "sk-test",
				AnthropicAPIKey:  "sk-ant",
				GeminiAPIKey:     "gem-key",
				OpenAIBaseURL:    srv.URL,
				AnthropicBaseURL: srv.URL,
				GeminiBaseURL:    srv.URL,
			})
			_, err := gw.Chat(ctx, aigateway.ChatRequest{
				Provider: tc.provider,
				Messages: []aigateway.Message{aigateway.UserMessage("hi")},
			})
			if !errors.Is(err, aigateway.ErrProviderAPI) {
				t.Fatalf("Chat(%s) err = %v, want ErrProviderAPI", tc.name, err)
			}
		})
	}

	validCases := []struct {
		name       string
		provider   aigateway.ProviderID
		body       string
		wantTools  int
		wantFinish string
		wantText   string
	}{
		{
			name:       "openai_tool_only_null_content",
			provider:   aigateway.ProviderOpenAI,
			body:       `{"choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"ping","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}`,
			wantTools:  1,
			wantFinish: "tool_calls",
		},
		{
			name:       "openai_refusal",
			provider:   aigateway.ProviderOpenAI,
			body:       `{"choices":[{"message":{"role":"assistant","content":null,"refusal":"cannot comply"},"finish_reason":"content_filter"}]}`,
			wantTools:  0,
			wantFinish: "content_filter",
		},
		{
			name:       "anthropic_tool_only",
			provider:   aigateway.ProviderAnthropic,
			body:       `{"id":"m1","content":[{"type":"tool_use","id":"tu1","name":"ping","input":{}}],"stop_reason":"tool_use"}`,
			wantTools:  1,
			wantFinish: "tool_use",
		},
		{
			name:       "gemini_tool_only_omitted_args",
			provider:   aigateway.ProviderGemini,
			body:       `{"candidates":[{"content":{"parts":[{"functionCall":{"name":"get_time"}}]},"finishReason":"STOP"}]}`,
			wantTools:  1,
			wantFinish: "STOP",
		},
		{
			name:       "gemini_prompt_blocked_no_candidates",
			provider:   aigateway.ProviderGemini,
			body:       `{"promptFeedback":{"blockReason":"SAFETY"}}`,
			wantTools:  0,
			wantFinish: "SAFETY",
		},
	}

	for _, tc := range validCases {
		t.Run("valid_"+tc.name, func(t *testing.T) {
			t.Parallel()
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, tc.body)
			}))
			t.Cleanup(srv.Close)

			gw := aigateway.NewGateway(aigateway.Config{
				OpenAIAPIKey:     "sk-test",
				AnthropicAPIKey:  "sk-ant",
				GeminiAPIKey:     "gem-key",
				OpenAIBaseURL:    srv.URL,
				AnthropicBaseURL: srv.URL,
				GeminiBaseURL:    srv.URL,
			})
			resp, err := gw.Chat(ctx, aigateway.ChatRequest{
				Provider: tc.provider,
				Messages: []aigateway.Message{aigateway.UserMessage("hi")},
			})
			if err != nil {
				t.Fatalf("Chat(%s) unexpected err: %v", tc.name, err)
			}
			if len(resp.ToolCalls) != tc.wantTools || resp.FinishReason != tc.wantFinish || resp.Text != tc.wantText {
				t.Fatalf("Chat(%s) = %+v", tc.name, resp)
			}
		})
	}
}

func TestStreamUIChunksInterleavedPartOrderAndIDs(t *testing.T) {
	t.Parallel()
	ctx := context.Background()

	// Anthropic stream with text A -> tool -> text B, plus alternating reasoning/text.
	interleavedToolSSE := strings.Join([]string{
		`data: {"type":"message_start","message":{"usage":{"input_tokens":5}}}`,
		`data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Before tool."}}`,
		`data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"tu1","name":"lookup","input":{}}}`,
		`data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"q\":\"go\"}"}}`,
		`data: {"type":"content_block_stop","index":1}`,
		`data: {"type":"content_block_delta","index":2,"delta":{"type":"text_delta","text":"After tool."}}`,
		`data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":10}}`,
		`data: {"type":"message_stop"}`,
	}, "\n\n") + "\n\n"

	alternatingSSE := strings.Join([]string{
		`data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"R1"}}`,
		`data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"T1"}}`,
		`data: {"type":"content_block_delta","index":2,"delta":{"type":"thinking_delta","thinking":"R2"}}`,
		`data: {"type":"content_block_delta","index":3,"delta":{"type":"text_delta","text":"T2"}}`,
		`data: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}`,
		`data: {"type":"message_stop"}`,
	}, "\n\n") + "\n\n"

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		if strings.HasPrefix(r.URL.Path, "/tool") {
			_, _ = io.WriteString(w, interleavedToolSSE)
		} else {
			_, _ = io.WriteString(w, alternatingSSE)
		}
	}))
	t.Cleanup(srv.Close)

	gwTool := aigateway.NewGateway(aigateway.Config{AnthropicAPIKey: "sk-ant", AnthropicBaseURL: srv.URL + "/tool"})
	ch1, err := gwTool.StreamUIChunks(ctx, aigateway.ChatRequest{
		Provider: aigateway.ProviderAnthropic,
		Messages: []aigateway.Message{aigateway.UserMessage("hi")},
	}, "m1")
	if err != nil {
		t.Fatalf("StreamUIChunks tool: %v", err)
	}
	acc1 := aigateway.NewUIMessageAccumulator()
	for c := range ch1 {
		acc1.Push(c)
	}
	parts1 := acc1.ToUIParts()
	if len(parts1) != 3 {
		t.Fatalf("expected 3 parts (text, tool, text), got %d: %+v", len(parts1), parts1)
	}
	if parts1[0]["type"] != "text" || parts1[0]["text"] != "Before tool." ||
		parts1[1]["type"] != "tool-lookup" ||
		parts1[2]["type"] != "text" || parts1[2]["text"] != "After tool." {
		t.Fatalf("parts order corrupted: %+v", parts1)
	}

	gwAlt := aigateway.NewGateway(aigateway.Config{AnthropicAPIKey: "sk-ant", AnthropicBaseURL: srv.URL + "/alt"})
	ch2, err := gwAlt.StreamUIChunks(ctx, aigateway.ChatRequest{
		Provider: aigateway.ProviderAnthropic,
		Messages: []aigateway.Message{aigateway.UserMessage("hi")},
	}, "m2")
	if err != nil {
		t.Fatalf("StreamUIChunks alt: %v", err)
	}
	acc2 := aigateway.NewUIMessageAccumulator()
	for c := range ch2 {
		acc2.Push(c)
	}
	parts2 := acc2.ToUIParts()
	if len(parts2) != 4 {
		t.Fatalf("expected 4 alternating parts, got %d: %+v", len(parts2), parts2)
	}
	if parts2[0]["type"] != "reasoning" || parts2[0]["text"] != "R1" ||
		parts2[1]["type"] != "text" || parts2[1]["text"] != "T1" ||
		parts2[2]["type"] != "reasoning" || parts2[2]["text"] != "R2" ||
		parts2[3]["type"] != "text" || parts2[3]["text"] != "T2" {
		t.Fatalf("alternating parts corrupted: %+v", parts2)
	}
}

func TestExplicitMaxTokensNeverSilentlyIncreased(t *testing.T) {
	t.Parallel()
	ctx := context.Background()

	small := uint32(256)
	// Direct payload builder must keep explicit MaxTokens intact.
	antPayload := aigateway.BuildProviderPayload(aigateway.ChatRequest{
		Provider:     aigateway.ProviderAnthropic,
		Model:        "claude-sonnet-4-20250514",
		Intelligence: aigateway.IntelligenceHigh,
		MaxTokens:    &small,
		Messages:     []aigateway.Message{aigateway.UserMessage("hi")},
	}, false)
	if antPayload["max_tokens"] != uint32(256) {
		t.Fatalf("Anthropic explicit max_tokens = %v, want 256", antPayload["max_tokens"])
	}

	// Omitted MaxTokens on Anthropic still auto-sizes above thinking budget.
	antDefault := aigateway.BuildProviderPayload(aigateway.ChatRequest{
		Provider:     aigateway.ProviderAnthropic,
		Model:        "claude-sonnet-4-20250514",
		Intelligence: aigateway.IntelligenceHigh,
		Messages:     []aigateway.Message{aigateway.UserMessage("hi")},
	}, false)
	if mt, _ := antDefault["max_tokens"].(uint32); mt <= 12000 {
		t.Fatalf("Anthropic omitted max_tokens = %v, want > 12000", antDefault["max_tokens"])
	}

	// Chat and StreamChat reject explicit MaxTokens <= thinking budget without hitting upstream.
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		hits.Add(1)
		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(srv.Close)

	gw := aigateway.NewGateway(aigateway.Config{
		AnthropicAPIKey:  "sk-ant",
		GeminiAPIKey:     "gem-key",
		AnthropicBaseURL: srv.URL,
		GeminiBaseURL:    srv.URL,
	})
	for _, provider := range []aigateway.ProviderID{aigateway.ProviderAnthropic, aigateway.ProviderGemini} {
		req := aigateway.ChatRequest{
			Provider:     provider,
			Intelligence: aigateway.IntelligenceHigh,
			MaxTokens:    &small,
			Messages:     []aigateway.Message{aigateway.UserMessage("hi")},
		}
		if _, err := gw.Chat(ctx, req); !errors.Is(err, aigateway.ErrInvalidRequest) {
			t.Fatalf("%s Chat explicit small MaxTokens err = %v, want ErrInvalidRequest", provider, err)
		}
		if _, err := gw.StreamChat(ctx, req); !errors.Is(err, aigateway.ErrInvalidRequest) {
			t.Fatalf("%s StreamChat explicit small MaxTokens err = %v, want ErrInvalidRequest", provider, err)
		}
	}
	zero := uint32(0)
	if _, err := gw.Chat(ctx, aigateway.ChatRequest{
		Provider:  aigateway.ProviderAnthropic,
		MaxTokens: &zero,
		Messages:  []aigateway.Message{aigateway.UserMessage("hi")},
	}); !errors.Is(err, aigateway.ErrInvalidRequest) {
		t.Fatalf("zero MaxTokens err = %v, want ErrInvalidRequest", err)
	}
	if hits.Load() != 0 {
		t.Fatalf("upstream server was hit %d times, want 0", hits.Load())
	}
}

func TestAnthropicExtendedThinkingToolContinuationRoundTrip(t *testing.T) {
	t.Parallel()
	ctx := context.Background()

	var capturedTurn2 map[string]any
	var turn atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		n := turn.Add(1)
		if body["stream"] == true {
			w.Header().Set("Content-Type", "text/event-stream")
			if n == 1 {
				sse := strings.Join([]string{
					`data: {"type":"message_start","message":{"usage":{"input_tokens":20}}}`,
					`data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}`,
					`data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Plan step 1."}}`,
					`data: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig_part1_"}}`,
					`data: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig_part2"}}`,
					`data: {"type":"content_block_stop","index":0}`,
					`data: {"type":"content_block_start","index":1,"content_block":{"type":"redacted_thinking","data":"opaque_redacted_blob"}}`,
					`data: {"type":"content_block_stop","index":1}`,
					`data: {"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_stream","name":"calc","input":{}}}`,
					`data: {"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"x\":42}"}}`,
					`data: {"type":"content_block_stop","index":2}`,
					`data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":30}}`,
					`data: {"type":"message_stop"}`,
				}, "\n\n") + "\n\n"
				_, _ = io.WriteString(w, sse)
				return
			}
			capturedTurn2 = body
			_, _ = io.WriteString(w, "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"42 confirmed\"}}\n\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\ndata: {\"type\":\"message_stop\"}\n\n")
			return
		}

		w.Header().Set("Content-Type", "application/json")
		if n == 1 {
			_, _ = io.WriteString(w, `{
				"id":"msg_1",
				"model":"claude-sonnet-4-20250514",
				"stop_reason":"tool_use",
				"content":[
					{"type":"thinking","thinking":"Thinking deeply","signature":"ErUB_signed_123"},
					{"type":"redacted_thinking","data":"EmwK_redacted_456"},
					{"type":"text","text":"Calling tool"},
					{"type":"tool_use","id":"toolu_1","name":"calc","input":{"x":7}}
				]
			}`)
			return
		}
		capturedTurn2 = body
		_, _ = io.WriteString(w, `{"id":"msg_2","stop_reason":"end_turn","content":[{"type":"text","text":"Done"}]}`)
	}))
	t.Cleanup(srv.Close)

	gw := aigateway.NewGateway(aigateway.Config{AnthropicAPIKey: "sk-ant", AnthropicBaseURL: srv.URL})

	// Non-streaming 2-turn round trip.
	resp1, err := gw.Chat(ctx, aigateway.ChatRequest{
		Provider:     aigateway.ProviderAnthropic,
		Model:        "claude-sonnet-4-20250514",
		Intelligence: aigateway.IntelligenceLow,
		Messages:     []aigateway.Message{aigateway.UserMessage("compute 7")},
	})
	if err != nil {
		t.Fatalf("Turn 1 Chat: %v", err)
	}
	if len(resp1.ContentBlocks) != 4 || resp1.ContentBlocks[0].Signature != "ErUB_signed_123" || resp1.ContentBlocks[1].Data != "EmwK_redacted_456" {
		t.Fatalf("Turn 1 ContentBlocks = %+v", resp1.ContentBlocks)
	}
	_, err = gw.Chat(ctx, aigateway.ChatRequest{
		Provider:     aigateway.ProviderAnthropic,
		Model:        "claude-sonnet-4-20250514",
		Intelligence: aigateway.IntelligenceLow,
		Messages: []aigateway.Message{
			aigateway.UserMessage("compute 7"),
			resp1.AssistantMessage(),
			aigateway.ToolResultMessage("toolu_1", "calc", `{"ok":true}`),
		},
	})
	if err != nil {
		t.Fatalf("Turn 2 Chat: %v", err)
	}
	msgs := capturedTurn2["messages"].([]any)
	asst := msgs[1].(map[string]any)
	blocks := asst["content"].([]any)
	if len(blocks) != 4 {
		t.Fatalf("Turn 2 assistant blocks len = %d, want 4: %+v", len(blocks), blocks)
	}
	if blocks[0].(map[string]any)["signature"] != "ErUB_signed_123" {
		t.Fatalf("Turn 2 thinking signature lost: %+v", blocks[0])
	}
	if blocks[1].(map[string]any)["type"] != "redacted_thinking" || blocks[1].(map[string]any)["data"] != "EmwK_redacted_456" {
		t.Fatalf("Turn 2 redacted_thinking lost: %+v", blocks[1])
	}

	// Streaming 2-turn round trip.
	turn.Store(0)
	capturedTurn2 = nil
	evCh, err := gw.StreamChat(ctx, aigateway.ChatRequest{
		Provider:     aigateway.ProviderAnthropic,
		Model:        "claude-sonnet-4-20250514",
		Intelligence: aigateway.IntelligenceLow,
		Messages:     []aigateway.Message{aigateway.UserMessage("compute 42")},
	})
	if err != nil {
		t.Fatalf("Stream Turn 1: %v", err)
	}
	var streamedBlocks []aigateway.ContentBlock
	for ev := range evCh {
		if ev.Type == aigateway.EventDone {
			streamedBlocks = ev.ContentBlocks
		}
	}
	if len(streamedBlocks) != 3 || streamedBlocks[0].Signature != "sig_part1_sig_part2" || streamedBlocks[1].Data != "opaque_redacted_blob" {
		t.Fatalf("Streamed ContentBlocks = %+v", streamedBlocks)
	}
	evCh2, err := gw.StreamChat(ctx, aigateway.ChatRequest{
		Provider:     aigateway.ProviderAnthropic,
		Model:        "claude-sonnet-4-20250514",
		Intelligence: aigateway.IntelligenceLow,
		Messages: []aigateway.Message{
			aigateway.UserMessage("compute 42"),
			{Role: aigateway.RoleAssistant, ContentBlocks: streamedBlocks},
			aigateway.ToolResultMessage("toolu_stream", "calc", `{"ok":true}`),
		},
	})
	if err != nil {
		t.Fatalf("Stream Turn 2: %v", err)
	}
	for range evCh2 {
	}
	sMsgs := capturedTurn2["messages"].([]any)
	sBlocks := sMsgs[1].(map[string]any)["content"].([]any)
	if len(sBlocks) != 3 || sBlocks[0].(map[string]any)["signature"] != "sig_part1_sig_part2" {
		t.Fatalf("Stream Turn 2 replayed blocks = %+v", sBlocks)
	}
}

func TestResolveChatStreamProviderModelParityForceMockAndShortCircuit(t *testing.T) {
	t.Parallel()
	ctx := context.Background()

	// 1. Parity across Resolve, Chat, and StreamChat: unavailable default falls back,
	//    whitespace model is trimmed, cross-provider model is replaced, alias normalized.
	var mu sync.Mutex
	var lastModel string
	var lastPath string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		mu.Lock()
		lastPath = r.URL.Path
		if m, _ := body["model"].(string); m != "" {
			lastModel = m
		}
		mu.Unlock()
		if body["stream"] == true {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, fmt.Sprintf(`{"model":%q,"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}`, lastModel))
	}))
	t.Cleanup(srv.Close)

	gw := aigateway.NewGateway(aigateway.Config{
		DefaultProvider: "anthropic", // unconfigured!
		OpenAIAPIKey:    "sk-openai",
		OpenAIBaseURL:   srv.URL,
	})

	parityCases := []struct {
		name         string
		provider     aigateway.ProviderID
		model        string
		wantProvider aigateway.ProviderID
		wantModel    string
	}{
		{
			name:         "unavailable_default_falls_back_to_openai",
			provider:     "",
			model:        "",
			wantProvider: aigateway.ProviderOpenAI,
			wantModel:    aigateway.DefaultModel(aigateway.ProviderOpenAI),
		},
		{
			name:         "whitespace_padded_model_trimmed",
			provider:     "",
			model:        "  gpt-5.4  ",
			wantProvider: aigateway.ProviderOpenAI,
			wantModel:    "gpt-5.4",
		},
		{
			name:         "cross_provider_model_replaced_on_fallback",
			provider:     "",
			model:        "claude-sonnet-4-20250514",
			wantProvider: aigateway.ProviderOpenAI,
			wantModel:    aigateway.DefaultModel(aigateway.ProviderOpenAI),
		},
	}

	for _, tc := range parityCases {
		t.Run(tc.name, func(t *testing.T) {
			resolved, err := gw.Resolve(ctx, "", aigateway.ProviderSelection{
				Provider: tc.provider,
				ModelID:  tc.model,
			})
			if err != nil {
				t.Fatalf("Resolve: %v", err)
			}
			if resolved.Provider != tc.wantProvider || resolved.ModelID != tc.wantModel {
				t.Fatalf("Resolve = (%s, %s), want (%s, %s)", resolved.Provider, resolved.ModelID, tc.wantProvider, tc.wantModel)
			}

			resp, err := gw.Chat(ctx, aigateway.ChatRequest{
				Provider: tc.provider,
				Model:    tc.model,
				Messages: []aigateway.Message{aigateway.UserMessage("hi")},
			})
			if err != nil {
				t.Fatalf("Chat: %v", err)
			}
			if resp.Provider != tc.wantProvider || resp.Model != tc.wantModel {
				t.Fatalf("Chat = (%s, %s), want (%s, %s)", resp.Provider, resp.Model, tc.wantProvider, tc.wantModel)
			}

			ch, err := gw.StreamChat(ctx, aigateway.ChatRequest{
				Provider: tc.provider,
				Model:    tc.model,
				Messages: []aigateway.Message{aigateway.UserMessage("hi")},
			})
			if err != nil {
				t.Fatalf("StreamChat: %v", err)
			}
			for range ch {
			}
			mu.Lock()
			gotModel, gotPath := lastModel, lastPath
			mu.Unlock()
			if gotModel != tc.wantModel || !strings.HasSuffix(gotPath, "/chat/completions") {
				t.Fatalf("StreamChat sent model=%q path=%q, want model=%q /chat/completions", gotModel, gotPath, tc.wantModel)
			}
		})
	}

	// 2. ForceMock never invokes resolver even when provider is omitted.
	var mockResolverCalls atomic.Int32
	failingCountingResolver := aigateway.KeyResolverFunc(func(context.Context, string, aigateway.ProviderID) (string, error) {
		mockResolverCalls.Add(1)
		return "", errors.New("resolver should never be called in ForceMock")
	})
	gwForceMock := aigateway.NewGateway(aigateway.Config{
		ForceMock:   true,
		KeyResolver: failingCountingResolver,
	})
	if resp, err := gwForceMock.Chat(ctx, aigateway.ChatRequest{Messages: []aigateway.Message{aigateway.UserMessage("offline")}}); err != nil || !resp.Mocked {
		t.Fatalf("ForceMock Chat = (%+v, %v)", resp, err)
	}
	mockStream, err := gwForceMock.StreamChat(ctx, aigateway.ChatRequest{Messages: []aigateway.Message{aigateway.UserMessage("offline")}})
	if err != nil {
		t.Fatalf("ForceMock StreamChat: %v", err)
	}
	for range mockStream {
	}
	if mockResolverCalls.Load() != 0 {
		t.Fatalf("ForceMock invoked resolver %d times, want 0", mockResolverCalls.Load())
	}

	// 3. Automatic provider selection short-circuits on first available provider (1 resolver call).
	var shortCalls atomic.Int32
	shortCircuitResolver := aigateway.KeyResolverFunc(func(_ context.Context, _ string, p aigateway.ProviderID) (string, error) {
		shortCalls.Add(1)
		if p == aigateway.ProviderOpenAI {
			return "sk-first", nil
		}
		return "", fmt.Errorf("unexpected lookup for %s", p)
	})
	gwShort := aigateway.NewGateway(aigateway.Config{
		KeyResolver:   shortCircuitResolver,
		OpenAIBaseURL: srv.URL,
	})
	if _, err := gwShort.Chat(ctx, aigateway.ChatRequest{Messages: []aigateway.Message{aigateway.UserMessage("hi")}}); err != nil {
		t.Fatalf("short-circuit Chat: %v", err)
	}
	if shortCalls.Load() != 1 {
		t.Fatalf("short-circuit Chat resolver calls = %d, want 1", shortCalls.Load())
	}
	shortCalls.Store(0)
	scStream, err := gwShort.StreamChat(ctx, aigateway.ChatRequest{Messages: []aigateway.Message{aigateway.UserMessage("hi")}})
	if err != nil {
		t.Fatalf("short-circuit StreamChat: %v", err)
	}
	for range scStream {
	}
	if shortCalls.Load() != 1 {
		t.Fatalf("short-circuit StreamChat resolver calls = %d, want 1", shortCalls.Load())
	}
}

func TestAnthropicMessageStopTerminatesPromptlyWithoutEOF(t *testing.T) {
	t.Parallel()
	ctx := context.Background()

	var upstreamClosed atomic.Bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)
		_, _ = io.WriteString(w, "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"done-ant\"}}\n\n")
		_, _ = io.WriteString(w, "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n")
		_, _ = io.WriteString(w, "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n")
		if flusher != nil {
			flusher.Flush()
		}
		select {
		case <-r.Context().Done():
			upstreamClosed.Store(true)
		case <-time.After(3 * time.Second):
		}
	}))
	t.Cleanup(srv.Close)

	gw := aigateway.NewGateway(aigateway.Config{AnthropicAPIKey: "sk-ant", AnthropicBaseURL: srv.URL})
	start := time.Now()
	ch, err := gw.StreamChat(ctx, aigateway.ChatRequest{
		Provider: aigateway.ProviderAnthropic,
		Messages: []aigateway.Message{aigateway.UserMessage("hi")},
	})
	if err != nil {
		t.Fatalf("StreamChat: %v", err)
	}
	var gotText string
	var sawDone bool
	for ev := range ch {
		if ev.Type == aigateway.EventTextDelta {
			gotText += ev.Delta
		}
		if ev.Type == aigateway.EventDone {
			sawDone = true
		}
	}
	if gotText != "done-ant" || !sawDone || time.Since(start) > 1500*time.Millisecond {
		t.Fatalf("Anthropic message_stop text=%q sawDone=%v elapsed=%v", gotText, sawDone, time.Since(start))
	}
	deadline := time.Now().Add(1500 * time.Millisecond)
	for !upstreamClosed.Load() && time.Now().Before(deadline) {
		time.Sleep(15 * time.Millisecond)
	}
	if !upstreamClosed.Load() {
		t.Fatalf("upstream Anthropic connection was not closed after message_stop")
	}
}

type errorAfterDataReadCloser struct {
	data []byte
	read bool
	err  error
}

func (r *errorAfterDataReadCloser) Read(p []byte) (int, error) {
	if !r.read {
		r.read = true
		n := copy(p, r.data)
		return n, nil
	}
	return 0, r.err
}
func (r *errorAfterDataReadCloser) Close() error { return nil }

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestScannerErrorDiscardsUnterminatedBufferedSSEData(t *testing.T) {
	t.Parallel()
	ctx := context.Background()

	client := &http.Client{
		Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
				Body: &errorAfterDataReadCloser{
					// Valid-looking data line without terminating blank line, followed by read error.
					data: []byte("data: {\"choices\":[{\"delta\":{\"content\":\"unterminated\"}}]}\n"),
					err:  errors.New("connection reset by peer"),
				},
			}, nil
		}),
	}

	gw := aigateway.NewGateway(aigateway.Config{
		OpenAIAPIKey: "sk-test",
		HTTPClient:   client,
	})
	ch, err := gw.StreamChat(ctx, aigateway.ChatRequest{
		Provider: aigateway.ProviderOpenAI,
		Messages: []aigateway.Message{aigateway.UserMessage("hi")},
	})
	if err != nil {
		t.Fatalf("StreamChat: %v", err)
	}
	var sawText, sawErr, sawDone bool
	for ev := range ch {
		switch ev.Type {
		case aigateway.EventTextDelta:
			sawText = true
		case aigateway.EventError:
			sawErr = errors.Is(ev.Err, aigateway.ErrHTTP)
		case aigateway.EventDone:
			sawDone = true
		}
	}
	if sawText {
		t.Fatalf("unterminated buffered SSE delta should NOT have been emitted on scanner error")
	}
	if !sawErr || sawDone {
		t.Fatalf("sawErr=%v sawDone=%v, want true/false", sawErr, sawDone)
	}
}

func TestInvalidToolArgumentSerializationFailsBeforeNetwork(t *testing.T) {
	t.Parallel()
	ctx := context.Background()

	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		hits.Add(1)
		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(srv.Close)

	gw := aigateway.NewGateway(aigateway.Config{
		OpenAIAPIKey:     "sk-test",
		AnthropicAPIKey:  "sk-ant",
		GeminiAPIKey:     "gem-key",
		OpenAIBaseURL:    srv.URL,
		AnthropicBaseURL: srv.URL,
		GeminiBaseURL:    srv.URL,
	})

	for _, provider := range []aigateway.ProviderID{aigateway.ProviderOpenAI, aigateway.ProviderAnthropic, aigateway.ProviderGemini} {
		req := aigateway.ChatRequest{
			Provider: provider,
			Messages: []aigateway.Message{
				aigateway.UserMessage("hi"),
				{
					Role: aigateway.RoleAssistant,
					ToolCalls: []aigateway.ToolCall{{
						ID:        "c1",
						Name:      "compute",
						Arguments: map[string]any{"bad": math.NaN()},
					}},
				},
			},
		}
		if _, err := gw.Chat(ctx, req); !errors.Is(err, aigateway.ErrInvalidRequest) {
			t.Fatalf("%s Chat NaN tool arg err = %v, want ErrInvalidRequest", provider, err)
		}
		if _, err := gw.StreamChat(ctx, req); !errors.Is(err, aigateway.ErrInvalidRequest) {
			t.Fatalf("%s StreamChat NaN tool arg err = %v, want ErrInvalidRequest", provider, err)
		}
	}
	if hits.Load() != 0 {
		t.Fatalf("server contacted %d times for invalid tool arguments, want 0", hits.Load())
	}
}

func TestStrictToolCallValidationAndAmbiguousParallelFragments(t *testing.T) {
	t.Parallel()
	ctx := context.Background()

	// Non-streaming malformed tool calls must fail with ErrProviderAPI.
	badNonStream := []struct {
		name     string
		provider aigateway.ProviderID
		body     string
	}{
		{"openai_missing_args", aigateway.ProviderOpenAI, `{"choices":[{"message":{"tool_calls":[{"id":"c1","function":{"name":"run"}}]},"finish_reason":"tool_calls"}]}`},
		{"openai_wrong_args_type", aigateway.ProviderOpenAI, `{"choices":[{"message":{"tool_calls":[{"id":"c1","function":{"name":"run","arguments":123}}]},"finish_reason":"tool_calls"}]}`},
		{"openai_empty_args_str", aigateway.ProviderOpenAI, `{"choices":[{"message":{"tool_calls":[{"id":"c1","function":{"name":"run","arguments":""}}]},"finish_reason":"tool_calls"}]}`},
		{"openai_missing_name", aigateway.ProviderOpenAI, `{"choices":[{"message":{"tool_calls":[{"id":"c1","function":{"name":"","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}`},
		{"anthropic_missing_input", aigateway.ProviderAnthropic, `{"content":[{"type":"tool_use","id":"tu1","name":"run"}]}`},
		{"anthropic_wrong_input_type", aigateway.ProviderAnthropic, `{"content":[{"type":"tool_use","id":"tu1","name":"run","input":"bad"}]}`},
		{"anthropic_missing_name", aigateway.ProviderAnthropic, `{"content":[{"type":"tool_use","id":"tu1","name":"","input":{}}]}`},
		{"gemini_missing_name", aigateway.ProviderGemini, `{"candidates":[{"content":{"parts":[{"functionCall":{"args":{}}}]}}]}`},
		{"gemini_wrong_args_type", aigateway.ProviderGemini, `{"candidates":[{"content":{"parts":[{"functionCall":{"name":"run","args":"bad"}}]}}]} `},
	}

	for _, tc := range badNonStream {
		t.Run("nonstream_"+tc.name, func(t *testing.T) {
			t.Parallel()
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, tc.body)
			}))
			t.Cleanup(srv.Close)
			gw := aigateway.NewGateway(aigateway.Config{
				OpenAIAPIKey: "sk", AnthropicAPIKey: "sk", GeminiAPIKey: "sk",
				OpenAIBaseURL: srv.URL, AnthropicBaseURL: srv.URL, GeminiBaseURL: srv.URL,
			})
			if _, err := gw.Chat(ctx, aigateway.ChatRequest{Provider: tc.provider, Messages: []aigateway.Message{aigateway.UserMessage("hi")}}); !errors.Is(err, aigateway.ErrProviderAPI) {
				t.Fatalf("%s err = %v, want ErrProviderAPI", tc.name, err)
			}
		})
	}

	// Streaming malformed / ambiguous tool calls must emit EventError (ErrProviderAPI) and NO EventDone.
	badStream := []struct {
		name     string
		provider aigateway.ProviderID
		body     string
	}{
		{
			name:     "openai_empty_tool_name",
			provider: aigateway.ProviderOpenAI,
			body:     "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"function\":{\"arguments\":\"{}\"}}]}}]}\n\ndata: [DONE]\n\n",
		},
		{
			name:     "openai_incomplete_empty_args",
			provider: aigateway.ProviderOpenAI,
			body:     "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"function\":{\"name\":\"run\",\"arguments\":\"\"}}]}}]}\n\ndata: [DONE]\n\n",
		},
		{
			name:     "openai_non_string_args",
			provider: aigateway.ProviderOpenAI,
			body:     "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"function\":{\"name\":\"run\",\"arguments\":42}}]}}]}\n\ndata: [DONE]\n\n",
		},
		{
			name:     "openai_ambiguous_parallel_continuation",
			provider: aigateway.ProviderOpenAI,
			body: strings.Join([]string{
				`data: {"choices":[{"delta":{"tool_calls":[{"id":"c1","function":{"name":"fnA","arguments":"{\"a\":"}}]}}]}`,
				`data: {"choices":[{"delta":{"tool_calls":[{"id":"c2","function":{"name":"fnB","arguments":"{\"b\":"}}]}}]}`,
				`data: {"choices":[{"delta":{"tool_calls":[{"function":{"arguments":"1}"}}]}}]}`,
				`data: [DONE]`,
			}, "\n\n") + "\n\n",
		},
		{
			name:     "anthropic_unclosed_tool_before_message_stop",
			provider: aigateway.ProviderAnthropic,
			body:     "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"tu1\",\"name\":\"run\",\"input\":{}}}\n\ndata: {\"type\":\"message_stop\"}\n\n",
		},
	}

	for _, tc := range badStream {
		t.Run("stream_"+tc.name, func(t *testing.T) {
			t.Parallel()
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = io.WriteString(w, tc.body)
			}))
			t.Cleanup(srv.Close)
			gw := aigateway.NewGateway(aigateway.Config{
				OpenAIAPIKey: "sk", AnthropicAPIKey: "sk", GeminiAPIKey: "sk",
				OpenAIBaseURL: srv.URL, AnthropicBaseURL: srv.URL, GeminiBaseURL: srv.URL,
			})
			ch, err := gw.StreamChat(ctx, aigateway.ChatRequest{Provider: tc.provider, Messages: []aigateway.Message{aigateway.UserMessage("hi")}})
			if err != nil {
				t.Fatalf("StreamChat: %v", err)
			}
			var sawErr, sawDone bool
			for ev := range ch {
				if ev.Type == aigateway.EventError && errors.Is(ev.Err, aigateway.ErrProviderAPI) {
					sawErr = true
				}
				if ev.Type == aigateway.EventDone {
					sawDone = true
				}
			}
			if !sawErr || sawDone {
				t.Fatalf("%s sawErr=%v sawDone=%v, want true/false", tc.name, sawErr, sawDone)
			}
		})
	}

	// Legitimate parameterless Anthropic streaming tool (input:{} in content_block_start, no input_json_delta).
	srvAntParamless := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, strings.Join([]string{
			`data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"tu_zero","name":"get_time","input":{}}}`,
			`data: {"type":"content_block_stop","index":0}`,
			`data: {"type":"message_delta","delta":{"stop_reason":"tool_use"}}`,
			`data: {"type":"message_stop"}`,
		}, "\n\n")+"\n\n")
	}))
	t.Cleanup(srvAntParamless.Close)
	gwAnt := aigateway.NewGateway(aigateway.Config{AnthropicAPIKey: "sk", AnthropicBaseURL: srvAntParamless.URL})
	ch, err := gwAnt.StreamChat(ctx, aigateway.ChatRequest{Provider: aigateway.ProviderAnthropic, Messages: []aigateway.Message{aigateway.UserMessage("time?")}})
	if err != nil {
		t.Fatalf("Anthropic parameterless StreamChat: %v", err)
	}
	var gotTool *aigateway.ToolCall
	var sawDone bool
	for ev := range ch {
		if ev.Type == aigateway.EventToolCall {
			gotTool = ev.ToolCall
		}
		if ev.Type == aigateway.EventDone {
			sawDone = true
		}
	}
	if !sawDone || gotTool == nil || gotTool.Name != "get_time" || len(gotTool.Arguments) != 0 {
		t.Fatalf("Anthropic parameterless tool = (%+v, sawDone=%v)", gotTool, sawDone)
	}
}

func TestJSONNumberPrecisionPreservedAbove2To53(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	const bigID = "9007199254740993" // 2^53 + 1; float64 rounds to 9007199254740992

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasPrefix(r.URL.Path, "/openai-ns"):
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"choices":[{"message":{"content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"get","arguments":"{\"id\":`+bigID+`}"}}]},"finish_reason":"tool_calls"}]}`)
		case strings.HasPrefix(r.URL.Path, "/openai-s"):
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"function\":{\"name\":\"get\",\"arguments\":\"{\\\"id\\\":"+bigID+"}\"}}]}}]}\n\ndata: [DONE]\n\n")
		case strings.HasPrefix(r.URL.Path, "/ant-ns"):
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"content":[{"type":"tool_use","id":"tu1","name":"get","input":{"id":`+bigID+`}}],"stop_reason":"tool_use"}`)
		case strings.HasPrefix(r.URL.Path, "/gem-ns"):
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"candidates":[{"content":{"parts":[{"functionCall":{"name":"get","args":{"id":`+bigID+`}}}]},"finishReason":"STOP"}]}`)
		}
	}))
	t.Cleanup(srv.Close)

	checkArgs := func(label string, args map[string]any) {
		t.Helper()
		b, err := json.Marshal(args)
		if err != nil {
			t.Fatalf("%s marshal: %v", label, err)
		}
		if !strings.Contains(string(b), bigID) {
			t.Fatalf("%s lost integer precision: got %s, want %s", label, b, bigID)
		}
	}

	gwOAI := aigateway.NewGateway(aigateway.Config{OpenAIAPIKey: "sk", OpenAIBaseURL: srv.URL + "/openai-ns"})
	respOAI, err := gwOAI.Chat(ctx, aigateway.ChatRequest{Provider: aigateway.ProviderOpenAI, Messages: []aigateway.Message{aigateway.UserMessage("hi")}})
	if err != nil || len(respOAI.ToolCalls) != 1 {
		t.Fatalf("OpenAI non-stream: resp=%+v err=%v", respOAI, err)
	}
	checkArgs("openai non-stream", respOAI.ToolCalls[0].Arguments)

	gwOAIS := aigateway.NewGateway(aigateway.Config{OpenAIAPIKey: "sk", OpenAIBaseURL: srv.URL + "/openai-s"})
	ch, err := gwOAIS.StreamChat(ctx, aigateway.ChatRequest{Provider: aigateway.ProviderOpenAI, Messages: []aigateway.Message{aigateway.UserMessage("hi")}})
	if err != nil {
		t.Fatalf("OpenAI stream: %v", err)
	}
	for ev := range ch {
		if ev.Type == aigateway.EventToolCall {
			checkArgs("openai stream", ev.ToolCall.Arguments)
		}
	}

	gwAnt := aigateway.NewGateway(aigateway.Config{AnthropicAPIKey: "sk", AnthropicBaseURL: srv.URL + "/ant-ns"})
	respAnt, err := gwAnt.Chat(ctx, aigateway.ChatRequest{Provider: aigateway.ProviderAnthropic, Messages: []aigateway.Message{aigateway.UserMessage("hi")}})
	if err != nil || len(respAnt.ToolCalls) != 1 {
		t.Fatalf("Anthropic non-stream: resp=%+v err=%v", respAnt, err)
	}
	checkArgs("anthropic non-stream", respAnt.ToolCalls[0].Arguments)

	gwGem := aigateway.NewGateway(aigateway.Config{GeminiAPIKey: "sk", GeminiBaseURL: srv.URL + "/gem-ns"})
	respGem, err := gwGem.Chat(ctx, aigateway.ChatRequest{Provider: aigateway.ProviderGemini, Messages: []aigateway.Message{aigateway.UserMessage("hi")}})
	if err != nil || len(respGem.ToolCalls) != 1 {
		t.Fatalf("Gemini non-stream: resp=%+v err=%v", respGem, err)
	}
	checkArgs("gemini non-stream", respGem.ToolCalls[0].Arguments)

	// Gemini tool result payload encoding must also preserve >2^53 integers.
	gemPayload := aigateway.BuildProviderPayload(aigateway.ChatRequest{
		Provider: aigateway.ProviderGemini,
		Model:    "gemini-2.5-flash-preview-05-20",
		Messages: []aigateway.Message{
			aigateway.UserMessage("hi"),
			aigateway.ToolResultMessage("c1", "get", `{"id":`+bigID+`}`),
		},
	}, false)
	encoded, err := json.Marshal(gemPayload)
	if err != nil || !strings.Contains(string(encoded), bigID) {
		t.Fatalf("Gemini tool result lost precision: %s (err=%v)", encoded, err)
	}
}

func TestGeminiStreamPromptBlockMapsToContentFilter(t *testing.T) {
	t.Parallel()
	ctx := context.Background()

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: {\"promptFeedback\":{\"blockReason\":\"PROHIBITED_CONTENT\"}}\n\n")
	}))
	t.Cleanup(srv.Close)

	gw := aigateway.NewGateway(aigateway.Config{GeminiAPIKey: "sk-gem", GeminiBaseURL: srv.URL})
	uiCh, err := gw.StreamUIChunks(ctx, aigateway.ChatRequest{
		Provider: aigateway.ProviderGemini,
		Messages: []aigateway.Message{aigateway.UserMessage("blocked")},
	}, "msg_blocked")
	if err != nil {
		t.Fatalf("StreamUIChunks: %v", err)
	}
	var finishReason string
	var sawErr bool
	for ch := range uiCh {
		if ch.Type == "error" {
			sawErr = true
		}
		if ch.Type == "finish" {
			finishReason = ch.FinishReason
		}
	}
	if sawErr || finishReason != "content-filter" {
		t.Fatalf("Gemini blocked stream sawErr=%v finishReason=%q, want false/content-filter", sawErr, finishReason)
	}
}

func TestStreamUIChunksCancellationNeverSynthesizesFinishStop(t *testing.T) {
	t.Parallel()

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)
		_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"first\"}}]}\n\n")
		if flusher != nil {
			flusher.Flush()
		}
		select {
		case <-r.Context().Done():
		case <-time.After(3 * time.Second):
		}
	}))
	t.Cleanup(srv.Close)

	gw := aigateway.NewGateway(aigateway.Config{OpenAIAPIKey: "sk-test", OpenAIBaseURL: srv.URL})

	for range 20 {
		ctx, cancel := context.WithCancel(context.Background())
		uiCh, err := gw.StreamUIChunks(ctx, aigateway.ChatRequest{
			Provider: aigateway.ProviderOpenAI,
			Messages: []aigateway.Message{aigateway.UserMessage("hi")},
		}, "msg_cancel")
		if err != nil {
			cancel()
			t.Fatalf("StreamUIChunks: %v", err)
		}
		var sawFinish bool
		for ch := range uiCh {
			if ch.Type == "text-delta" {
				cancel()
			}
			if ch.Type == "finish" {
				sawFinish = true
			}
		}
		cancel()
		if sawFinish {
			t.Fatalf("StreamUIChunks emitted finish chunk despite context cancellation")
		}
	}
}

func TestCatalogAdvertisedIntelligenceInvariant(t *testing.T) {
	t.Parallel()

	for _, entry := range aigateway.FullCatalog() {
		for _, m := range entry.Models {
			if !m.SupportsThinking {
				for _, lvl := range m.IntelligenceLevels {
					if lvl != aigateway.IntelligenceStandard {
						t.Errorf("model %s/%s has SupportsThinking=false but advertises non-standard level %q", m.Provider, m.ID, lvl)
					}
				}
				continue
			}

			basePayload := aigateway.BuildProviderPayload(aigateway.ChatRequest{
				Provider:     m.Provider,
				Model:        m.ID,
				Intelligence: aigateway.IntelligenceStandard,
				Messages:     []aigateway.Message{aigateway.UserMessage("hi")},
			}, false)
			baseJSON, _ := json.Marshal(basePayload)

			seenPayloads := make(map[string]aigateway.IntelligenceLevel)
			for _, lvl := range m.IntelligenceLevels {
				if lvl == aigateway.IntelligenceStandard {
					continue
				}
				opt := aigateway.ProviderOptionsForIntelligence(m.Provider, m.ID, lvl)
				if opt == nil {
					t.Errorf("model %s/%s advertises %q but ProviderOptionsForIntelligence returned nil", m.Provider, m.ID, lvl)
					continue
				}
				p := aigateway.BuildProviderPayload(aigateway.ChatRequest{
					Provider:     m.Provider,
					Model:        m.ID,
					Intelligence: lvl,
					Messages:     []aigateway.Message{aigateway.UserMessage("hi")},
				}, false)
				pj, _ := json.Marshal(p)
				if prev, dup := seenPayloads[string(pj)]; dup {
					t.Errorf("model %s/%s levels %q and %q produce identical payloads: %s", m.Provider, m.ID, prev, lvl, pj)
				}
				seenPayloads[string(pj)] = lvl
				if bytes.Equal(pj, baseJSON) && aigateway.ResolveIntelligence(m.Provider, m.ID, aigateway.IntelligenceStandard) == aigateway.IntelligenceStandard {
					t.Errorf("model %s/%s level %q produces identical payload to standard: %s", m.Provider, m.ID, lvl, pj)
				}
			}
		}
	}
}

func TestSingleImmutableSnapshotPerRequest(t *testing.T) {
	t.Parallel()
	ctx := context.Background()

	var hitsA, hitsB atomic.Int32
	srvA := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		hitsA.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"choices":[{"message":{"content":"from-A"},"finish_reason":"stop"}]}`)
	}))
	t.Cleanup(srvA.Close)

	srvB := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		hitsB.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"choices":[{"message":{"content":"from-B"},"finish_reason":"stop"}]}`)
	}))
	t.Cleanup(srvB.Close)

	var (
		resp    *aigateway.ChatResponse
		chatErr error
		wg      sync.WaitGroup
	)
	entered := make(chan struct{})
	release := make(chan struct{})
	var phase atomic.Int32
	gw := aigateway.New(func(cfg *aigateway.Config) {
		if phase.Load() == 0 {
			cfg.KeyResolver = aigateway.KeyResolverFunc(func(_ context.Context, _ string, p aigateway.ProviderID) (string, error) {
				if p == aigateway.ProviderOpenAI {
					close(entered)
					<-release
					return "sk-A", nil
				}
				return "", nil
			})
		}
	})
	env1 := config.NewEnv(map[string]string{
		"APP_ENV":         "testing",
		"APP_KEY":         "base64:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
		"OPENAI_BASE_URL": srvA.URL,
	})
	app1, err := laravel.New(laravel.Options{Config: config.FromEnv(env1), Env: env1, Packages: []laravel.Package{gw}})
	if err != nil {
		t.Fatalf("app1: %v", err)
	}
	t.Cleanup(func() { _ = app1.Close() })

	wg.Add(1)
	go func() {
		defer wg.Done()
		resp, chatErr = gw.Chat(ctx, aigateway.ChatRequest{
			Provider: aigateway.ProviderOpenAI,
			Messages: []aigateway.Message{aigateway.UserMessage("hi")},
		})
	}()

	<-entered
	phase.Store(1)
	env2 := config.NewEnv(map[string]string{
		"APP_ENV":         "testing",
		"APP_KEY":         "base64:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
		"OPENAI_API_KEY":  "sk-B",
		"OPENAI_BASE_URL": srvB.URL,
	})
	app2, err := laravel.New(laravel.Options{Config: config.FromEnv(env2), Env: env2, Packages: []laravel.Package{gw}})
	if err != nil {
		t.Fatalf("app2: %v", err)
	}
	t.Cleanup(func() { _ = app2.Close() })
	close(release)
	wg.Wait()

	if chatErr != nil {
		t.Fatalf("in-flight Chat err: %v", chatErr)
	}
	if resp.Text != "from-A" || hitsA.Load() != 1 || hitsB.Load() != 0 {
		t.Fatalf("in-flight request observed mixed snapshots: text=%q hitsA=%d hitsB=%d", resp.Text, hitsA.Load(), hitsB.Load())
	}

	// Subsequent request observes the new snapshot (srvB).
	respAfter, err := gw.Chat(ctx, aigateway.ChatRequest{
		Provider: aigateway.ProviderOpenAI,
		Messages: []aigateway.Message{aigateway.UserMessage("hi")},
	})
	if err != nil || respAfter.Text != "from-B" || hitsB.Load() != 1 {
		t.Fatalf("post-reconfig Chat = (%+v, %v), hitsB=%d", respAfter, err, hitsB.Load())
	}
}

func TestStaticKeyResolverWithKeyClearsExistingEntry(t *testing.T) {
	t.Parallel()
	ctx := context.Background()

	orig := aigateway.NewStaticKeyResolver(map[aigateway.ProviderID]string{
		aigateway.ProviderOpenAI:    "sk-openai",
		aigateway.ProviderAnthropic: "sk-ant",
	})
	cleared := orig.WithKey(aigateway.ProviderOpenAI, "")
	clearedWS := orig.WithKey(aigateway.ProviderOpenAI, "   ")

	if k, err := cleared.ResolveKey(ctx, "", aigateway.ProviderOpenAI); err != nil || k != "" {
		t.Fatalf("cleared OpenAI key = (%q, %v), want empty", k, err)
	}
	if k, err := clearedWS.ResolveKey(ctx, "", aigateway.ProviderOpenAI); err != nil || k != "" {
		t.Fatalf("clearedWS OpenAI key = (%q, %v), want empty", k, err)
	}
	if k, err := cleared.ResolveKey(ctx, "", aigateway.ProviderAnthropic); err != nil || k != "sk-ant" {
		t.Fatalf("cleared Anthropic key = (%q, %v), want sk-ant", k, err)
	}
	if k, err := orig.ResolveKey(ctx, "", aigateway.ProviderOpenAI); err != nil || k != "sk-openai" {
		t.Fatalf("original resolver mutated: (%q, %v)", k, err)
	}
}

func TestDefaultConfigAndConstructorMockParity(t *testing.T) {
	t.Parallel()
	ctx := context.Background()

	defCfg := aigateway.DefaultConfig()
	if !defCfg.MockWhenUnconfigured || defCfg.Timeout != aigateway.DefaultTimeout {
		t.Fatalf("DefaultConfig() = %+v", defCfg)
	}

	req := aigateway.ChatRequest{
		Provider: aigateway.ProviderOpenAI,
		Messages: []aigateway.Message{aigateway.UserMessage("hi")},
	}

	// DefaultConfig() matches Laravel Register default (mocks when unconfigured).
	gwStandaloneDef := aigateway.NewGateway(aigateway.DefaultConfig())
	r1, err := gwStandaloneDef.Chat(ctx, req)
	if err != nil || !r1.Mocked {
		t.Fatalf("NewGateway(DefaultConfig()) = (%+v, %v), want mocked", r1, err)
	}

	envDefault := config.NewEnv(map[string]string{
		"APP_ENV": "testing",
		"APP_KEY": "base64:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
	})
	appDef, err := laravel.New(laravel.Options{
		Config:   config.FromEnv(envDefault),
		Env:      envDefault,
		Packages: []laravel.Package{aigateway.New()},
	})
	if err != nil {
		t.Fatalf("appDef: %v", err)
	}
	t.Cleanup(func() { _ = appDef.Close() })
	r2, err := aigateway.From(appDef.Context(ctx)).Chat(ctx, req)
	if err != nil || !r2.Mocked {
		t.Fatalf("Laravel default Register = (%+v, %v), want mocked", r2, err)
	}

	// Explicitly disabled mock in both standalone and Laravel returns ErrMissingAPIKey.
	disabledCfg := aigateway.DefaultConfig()
	disabledCfg.MockWhenUnconfigured = false
	if _, err := aigateway.NewGateway(disabledCfg).Chat(ctx, req); !errors.Is(err, aigateway.ErrMissingAPIKey) {
		t.Fatalf("standalone disabled mock err = %v, want ErrMissingAPIKey", err)
	}

	envDisabled := config.NewEnv(map[string]string{
		"APP_ENV":                           "testing",
		"APP_KEY":                           "base64:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
		"AI_GATEWAY_MOCK_WHEN_UNCONFIGURED": "false",
	})
	appDis, err := laravel.New(laravel.Options{
		Config:   config.FromEnv(envDisabled),
		Env:      envDisabled,
		Packages: []laravel.Package{aigateway.New()},
	})
	if err != nil {
		t.Fatalf("appDis: %v", err)
	}
	t.Cleanup(func() { _ = appDis.Close() })
	if _, err := aigateway.From(appDis.Context(ctx)).Chat(ctx, req); !errors.Is(err, aigateway.ErrMissingAPIKey) {
		t.Fatalf("Laravel disabled mock err = %v, want ErrMissingAPIKey", err)
	}
}
