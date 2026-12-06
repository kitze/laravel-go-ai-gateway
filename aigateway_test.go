package aigateway_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	laravel "go.laravel.com"
	"go.laravel.com/config"
	"go.laravel.com/routing"
	"go.laravel.com/web"

	"github.com/kitze/laravel-go-ai-gateway"
)

func TestCatalogIntelligenceAndPayloadBuilders(t *testing.T) {
	t.Parallel()

	catalog := aigateway.FullCatalog()
	if len(catalog) != 6 {
		t.Fatalf("len(FullCatalog()) = %d, want 6", len(catalog))
	}
	if len(aigateway.ListModels()) < 15 {
		t.Fatalf("expected full curated model catalog, got %d", len(aigateway.ListModels()))
	}
	if got := aigateway.DefaultModel(aigateway.ProviderOpenAI); got != "gpt-5.4" {
		t.Fatalf("DefaultModel(openai) = %q, want gpt-5.4", got)
	}
	if p, err := aigateway.ParseProvider("llama"); err != nil || p != aigateway.ProviderGroq {
		t.Fatalf("ParseProvider(llama) = (%v, %v), want groq", p, err)
	}
	if p, err := aigateway.ParseProvider("vercel-ai-gateway"); err != nil || p != aigateway.ProviderVercel {
		t.Fatalf("ParseProvider(vercel-ai-gateway) = (%v, %v), want vercel", p, err)
	}

	groups := aigateway.GroupedModels(aigateway.ProviderOpenAI)
	if len(groups) == 0 || groups[0].Label != "Flagship" {
		t.Fatalf("unexpected OpenAI groups: %+v", groups)
	}

	if got := aigateway.FormatComposerModelLabel(aigateway.ProviderOpenAI, "gpt-5.4", aigateway.IntelligenceHigh); got != "5.4 Extra High" {
		t.Fatalf("FormatComposerModelLabel = %q, want %q", got, "5.4 Extra High")
	}
	if got := aigateway.FormatComposerModelLabel(aigateway.ProviderAnthropic, "claude-sonnet-4-20250514", aigateway.IntelligenceStandard); got != "Sonnet 4" {
		t.Fatalf("FormatComposerModelLabel anthropic = %q, want %q", got, "Sonnet 4")
	}

	// Clamping: gpt-5.4-nano only allows Standard; o3 clamps Standard -> Low.
	if got := aigateway.ResolveIntelligence(aigateway.ProviderOpenAI, "gpt-5.4-nano", aigateway.IntelligenceHigh); got != aigateway.IntelligenceStandard {
		t.Fatalf("clamped nano = %q, want standard", got)
	}
	if got := aigateway.ResolveIntelligence(aigateway.ProviderOpenAI, "o3", aigateway.IntelligenceStandard); got != aigateway.IntelligenceLow {
		t.Fatalf("clamped o3 = %q, want low", got)
	}

	// Non-reasoning OpenAI models must not emit reasoning_effort.
	if opt := aigateway.ProviderOptionsForIntelligence(aigateway.ProviderOpenAI, "gpt-4.1", aigateway.IntelligenceHigh); opt != nil {
		t.Fatalf("expected nil thinking options for gpt-4.1, got %+v", opt)
	}
	if opt := aigateway.ProviderOptionsForIntelligence(aigateway.ProviderAnthropic, "claude-sonnet-4-20250514", aigateway.IntelligenceHigh); opt == nil || opt.BudgetTokens != 12000 {
		t.Fatalf("unexpected anthropic thinking options: %+v", opt)
	}

	// Anthropic payload enforces max_tokens > budget_tokens.
	antPayload := aigateway.BuildProviderPayload(aigateway.ChatRequest{
		Provider:     aigateway.ProviderAnthropic,
		Model:        "claude-sonnet-4-20250514",
		Intelligence: aigateway.IntelligenceMedium,
		Messages:     []aigateway.Message{aigateway.UserMessage("hi")},
	}, false)
	thinkingObj, _ := antPayload["thinking"].(map[string]any)
	if thinkingObj["budget_tokens"] != uint32(6000) {
		t.Fatalf("anthropic thinking = %+v", thinkingObj)
	}
	if maxTok, _ := antPayload["max_tokens"].(uint32); maxTok <= 6000 {
		t.Fatalf("expected max_tokens > 6000, got %v", antPayload["max_tokens"])
	}
}

func TestKeyResolverBYOKPrecedenceAndRedaction(t *testing.T) {
	t.Parallel()
	ctx := context.Background()

	cfg := aigateway.Config{
		OpenAIAPIKey: "sk-env-openai",
		GroqAPIKey:   "gsk-env-groq",
	}
	if strings.Contains(fmt.Sprint(cfg), "sk-env-openai") || !strings.Contains(fmt.Sprint(cfg), "[REDACTED]") {
		t.Fatalf("Config.String failed redaction: %s", fmt.Sprint(cfg))
	}

	byok := aigateway.KeyResolverFunc(func(_ context.Context, userID string, provider aigateway.ProviderID) (string, error) {
		if userID == "user_1" && provider == aigateway.ProviderOpenAI {
			return "sk-byok-openai", nil
		}
		if userID == "user_1" && provider == aigateway.ProviderAnthropic {
			return "sk-byok-anthropic", nil
		}
		return "", nil
	})
	chained := aigateway.NewChainedKeyResolver(byok, aigateway.NewEnvKeyResolver(cfg))

	r1, err := aigateway.ResolveProvider(ctx, chained, cfg, "user_1", aigateway.ProviderSelection{
		Provider:     aigateway.ProviderOpenAI,
		Intelligence: aigateway.IntelligenceHigh,
	})
	if err != nil || r1.APIKey != "sk-byok-openai" || r1.ModelID != "gpt-5.4" {
		t.Fatalf("ResolveProvider user_1 = (%+v, %v)", r1, err)
	}
	if strings.Contains(fmt.Sprint(r1), "sk-byok-openai") {
		t.Fatalf("ResolvedProvider leaked APIKey in String()")
	}

	// user_2 falls back to env key and cannot see user_1's Anthropic key.
	r2, err := aigateway.ResolveProvider(ctx, chained, cfg, "user_2", aigateway.ProviderSelection{})
	if err != nil || r2.Provider != aigateway.ProviderOpenAI || r2.APIKey != "sk-env-openai" {
		t.Fatalf("ResolveProvider user_2 = (%+v, %v)", r2, err)
	}
	if _, err := aigateway.ResolveProvider(ctx, chained, cfg, "user_2", aigateway.ProviderSelection{Provider: aigateway.ProviderAnthropic}); !errors.Is(err, aigateway.ErrMissingAPIKey) {
		t.Fatalf("expected ErrMissingAPIKey, got %v", err)
	}

	configured, err := aigateway.ListConfiguredProviders(ctx, chained, "user_1")
	if err != nil || len(configured) != 3 {
		t.Fatalf("ListConfiguredProviders = (%v, %v)", configured, err)
	}
}

func TestDeterministicOfflineMockMode(t *testing.T) {
	t.Parallel()
	ctx := context.Background()

	gw := aigateway.NewGateway(aigateway.Config{
		MockWhenUnconfigured: true,
	})

	req := aigateway.ChatRequest{
		Provider:     aigateway.ProviderOpenAI,
		Model:        "gpt-5.4",
		Intelligence: aigateway.IntelligenceHigh,
		Messages:     []aigateway.Message{aigateway.UserMessage("Summarize Go concurrency")},
	}

	resp1, err := gw.Chat(ctx, req)
	if err != nil {
		t.Fatalf("Chat mock 1: %v", err)
	}
	resp2, err := gw.Chat(ctx, req)
	if err != nil {
		t.Fatalf("Chat mock 2: %v", err)
	}
	if !resp1.Mocked || resp1.Text != resp2.Text || resp1.Reasoning != resp2.Reasoning {
		t.Fatalf("mock mode not deterministic: resp1=%+v resp2=%+v", resp1, resp2)
	}
	if resp1.Usage == nil || resp1.Usage.TotalTokens == 0 {
		t.Fatalf("expected non-zero mock token usage, got %+v", resp1.Usage)
	}
	if resp1.Reasoning == "" {
		t.Fatalf("expected mock reasoning for high intelligence gpt-5.4")
	}

	// StreamChat deterministic chunks + WriteSSE helper.
	stream, err := gw.StreamChat(ctx, req)
	if err != nil {
		t.Fatalf("StreamChat mock: %v", err)
	}
	rec := httptest.NewRecorder()
	if err := aigateway.WriteSSE(rec, stream); err != nil {
		t.Fatalf("WriteSSE: %v", err)
	}
	body := rec.Body.String()
	if ct := rec.Header().Get("Content-Type"); !strings.Contains(ct, "text/event-stream") {
		t.Fatalf("Content-Type = %q", ct)
	}
	if !strings.Contains(body, "event: reasoning-delta") || !strings.Contains(body, "event: text-delta") || !strings.Contains(body, "event: usage") || !strings.HasSuffix(body, aigateway.UIMessageStreamDoneFrame) {
		t.Fatalf("unexpected WriteSSE output:\n%s", body)
	}

	// Strict mode (MockWhenUnconfigured: false) rejects missing key with ErrMissingAPIKey.
	strict := aigateway.NewGateway(aigateway.Config{MockWhenUnconfigured: false})
	if _, err := strict.Chat(ctx, req); !errors.Is(err, aigateway.ErrMissingAPIKey) {
		t.Fatalf("strict Chat err = %v, want ErrMissingAPIKey", err)
	}
}

func TestMultiProviderRealHTTPStreamingAndLaravelRoute(t *testing.T) {
	t.Parallel()

	openaiSSE := strings.Join([]string{
		`data: {"choices":[{"delta":{"reasoning_content":"Step 1. "}}]}`,
		`data: {"choices":[{"delta":{"content":"Hello "}}]}`,
		`data: {"choices":[{"delta":{"content":"Go!"}}]}`,
		`data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`,
		`data: [DONE]`,
	}, "\n\n") + "\n\n"

	anthropicSSE := strings.Join([]string{
		"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":14}}}",
		"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"Checking tool.\"}}",
		"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"Claude reply\"}}",
		"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":2,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"delete_user\"}}",
		"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"id\\\":\\\"u1\\\"}\"}}",
		"event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":2}",
		"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":22}}",
	}, "\n\n") + "\n\n"

	geminiBody := map[string]any{
		"candidates": []any{map[string]any{
			"content": map[string]any{
				"parts": []any{
					map[string]any{"thought": true, "text": "Thinking..."},
					map[string]any{"text": "Gemini answer!"},
				},
			},
			"finishReason": "STOP",
		}},
		"usageMetadata": map[string]any{
			"promptTokenCount":     8,
			"candidatesTokenCount": 12,
			"totalTokenCount":      20,
		},
	}

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasSuffix(r.URL.Path, "/chat/completions"):
			if !strings.HasPrefix(r.Header.Get("Authorization"), "Bearer ") {
				w.WriteHeader(http.StatusUnauthorized)
				return
			}
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte(openaiSSE))
		case strings.HasSuffix(r.URL.Path, "/messages"):
			if r.Header.Get("x-api-key") == "" {
				w.WriteHeader(http.StatusUnauthorized)
				return
			}
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte(anthropicSSE))
		case strings.Contains(r.URL.Path, ":generateContent"):
			if r.Header.Get("x-goog-api-key") == "" {
				w.WriteHeader(http.StatusUnauthorized)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(geminiBody)
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	t.Cleanup(srv.Close)

	env := config.NewEnv(map[string]string{
		"APP_ENV":           "testing",
		"APP_KEY":           "base64:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
		"OPENAI_API_KEY":    "sk-openai-test",
		"ANTHROPIC_API_KEY": "sk-ant-test",
		"GEMINI_API_KEY":    "gemini-test",
		"MISTRAL_API_KEY":   "mistral-test",
		"GROQ_API_KEY":      "groq-test",
		"AI_GATEWAY_API_KEY": "vercel-test",
		"OPENAI_BASE_URL":    srv.URL,
		"ANTHROPIC_BASE_URL": srv.URL,
		"GEMINI_BASE_URL":    srv.URL,
		"MISTRAL_BASE_URL":   srv.URL,
		"GROQ_BASE_URL":      srv.URL,
		"AI_GATEWAY_BASE_URL": srv.URL,
	})

	app, err := laravel.New(laravel.Options{
		Config:   config.FromEnv(env),
		Env:      env,
		Packages: []laravel.Package{aigateway.New()},
		Routes: laravel.Routes{
			API: func(route *routing.Router, _ *config.Config) {
				route.Post("/chat/stream", func(r *web.Request) *web.Response {
					gw := aigateway.From(r)
					resp, err := gw.StreamUIResponse(r, aigateway.ChatRequest{
						Provider:     aigateway.ProviderOpenAI,
						Model:        "gpt-5.4",
						Intelligence: aigateway.IntelligenceHigh,
						Messages:     []aigateway.Message{aigateway.UserMessage("Hi")},
					}, "msg_assistant_1")
					if err != nil {
						return web.Fail(err)
					}
					return resp
				})
			},
		},
	})
	if err != nil {
		t.Fatalf("laravel.New: %v", err)
	}
	t.Cleanup(func() { _ = app.Close() })

	ctx := app.Context(context.Background())
	gw := aigateway.From(ctx)

	// 1. Gemini non-streaming completion.
	gemResp, err := gw.Chat(ctx, aigateway.ChatRequest{
		Provider:     aigateway.ProviderGemini,
		Intelligence: aigateway.IntelligenceLow,
		Messages:     []aigateway.Message{aigateway.UserMessage("Hello Gemini")},
	})
	if err != nil {
		t.Fatalf("Gemini Chat: %v", err)
	}
	if gemResp.Text != "Gemini answer!" || gemResp.Reasoning != "Thinking..." || gemResp.Usage == nil || gemResp.Usage.TotalTokens != 20 {
		t.Fatalf("unexpected Gemini response: %+v", gemResp)
	}

	// 2. Anthropic SSE + destructive tool approval + UIMessageAccumulator.
	chunksCh, err := gw.StreamUIChunks(ctx, aigateway.ChatRequest{
		Provider:     aigateway.ProviderAnthropic,
		Intelligence: aigateway.IntelligenceMedium,
		Messages:     []aigateway.Message{aigateway.UserMessage("Delete user u1")},
		Tools: []aigateway.ToolDefinition{{
			Name:             "delete_user",
			Description:      "Delete user account",
			Parameters:       map[string]any{"type": "object"},
			RequiresApproval: true,
		}},
	}, "msg_ant_1")
	if err != nil {
		t.Fatalf("Anthropic StreamUIChunks: %v", err)
	}
	acc := aigateway.NewUIMessageAccumulator()
	var sawApproval bool
	for ch := range chunksCh {
		acc.Push(ch)
		if ch.Type == "tool-approval-request" && ch.ToolCallID == "toolu_1" {
			sawApproval = true
		}
	}
	if !sawApproval {
		t.Fatalf("expected tool-approval-request chunk for destructive tool")
	}
	parts := acc.ToUIParts()
	if len(parts) != 3 {
		t.Fatalf("expected reasoning + tool + text parts, got %d: %+v", len(parts), parts)
	}
	if len(acc.Approvals()) != 1 || acc.Approvals()[0].Status != aigateway.ToolApprovalPending {
		t.Fatalf("unexpected approvals: %+v", acc.Approvals())
	}

	// 3. Vercel AI Gateway, Mistral, and Groq OpenAI-compatible SSE streams.
	for _, provider := range []aigateway.ProviderID{aigateway.ProviderVercel, aigateway.ProviderMistral, aigateway.ProviderGroq} {
		evCh, err := gw.StreamChat(ctx, aigateway.ChatRequest{
			Provider: provider,
			Messages: []aigateway.Message{aigateway.UserMessage("ping")},
		})
		if err != nil {
			t.Fatalf("%s StreamChat: %v", provider, err)
		}
		var text strings.Builder
		for ev := range evCh {
			if ev.Type == aigateway.EventTextDelta {
				text.WriteString(ev.Delta)
			}
		}
		if text.String() != "Hello Go!" {
			t.Fatalf("%s streamed text = %q, want %q", provider, text.String(), "Hello Go!")
		}
	}

	// 4. End-to-end Laravel HTTP SSE route emits Vercel AI SDK headers + frames + [DONE].
	rec := httptest.NewRecorder()
	app.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/chat/stream", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("POST /api/chat/stream status = %d, body=%s", rec.Code, rec.Body.String())
	}
	if got := rec.Header().Get(aigateway.UIMessageStreamHeader); got != aigateway.UIMessageStreamVersion {
		t.Fatalf("%s = %q, want %q", aigateway.UIMessageStreamHeader, got, aigateway.UIMessageStreamVersion)
	}
	sseBody := rec.Body.String()
	for _, want := range []string{`"type":"reasoning-delta"`, `"type":"text-delta"`, `"delta":"Go!"`, `"type":"finish"`, aigateway.UIMessageStreamDoneFrame} {
		if !strings.Contains(sseBody, want) {
			t.Fatalf("missing %q in SSE body:\n%s", want, sseBody)
		}
	}
}
