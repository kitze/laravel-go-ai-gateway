package aigateway

import (
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"strings"
)

// KeyResolver resolves an API key for (userID, provider).
// Returning ("", nil) indicates no key is configured so chained resolvers can fall back cleanly.
type KeyResolver interface {
	ResolveKey(ctx context.Context, userID string, provider ProviderID) (string, error)
}

// KeyResolverFunc adapts a function to the KeyResolver interface, making it easy to wire
// usersecrets.Vault or any custom BYOK store into aigateway.
type KeyResolverFunc func(ctx context.Context, userID string, provider ProviderID) (string, error)

func (f KeyResolverFunc) ResolveKey(ctx context.Context, userID string, provider ProviderID) (string, error) {
	return f(ctx, userID, provider)
}

// EnvKeyResolver resolves provider API keys from a Config's environment fallback fields.
type EnvKeyResolver struct {
	cfg Config
}

// NewEnvKeyResolver creates an EnvKeyResolver from cfg.
func NewEnvKeyResolver(cfg Config) *EnvKeyResolver {
	return &EnvKeyResolver{cfg: cfg}
}

func (r *EnvKeyResolver) ResolveKey(_ context.Context, _ string, provider ProviderID) (string, error) {
	return r.cfg.EnvAPIKey(provider), nil
}

// StaticKeyResolver holds an immutable map of provider API keys for tests or preloaded maps.
type StaticKeyResolver struct {
	keys map[ProviderID]string
}

// NewStaticKeyResolver creates a StaticKeyResolver from an optional map of provider keys.
func NewStaticKeyResolver(keys map[ProviderID]string) *StaticKeyResolver {
	copied := make(map[ProviderID]string, len(keys))
	for k, v := range keys {
		if trimmed := strings.TrimSpace(v); trimmed != "" {
			copied[k] = trimmed
		}
	}
	return &StaticKeyResolver{keys: copied}
}

// WithKey returns a copy of r with provider set to key.
func (r *StaticKeyResolver) WithKey(provider ProviderID, key string) *StaticKeyResolver {
	if r == nil {
		return NewStaticKeyResolver(map[ProviderID]string{provider: key})
	}
	copied := make(map[ProviderID]string, len(r.keys)+1)
	for k, v := range r.keys {
		copied[k] = v
	}
	if trimmed := strings.TrimSpace(key); trimmed != "" {
		copied[provider] = trimmed
	} else {
		delete(copied, provider)
	}
	return &StaticKeyResolver{keys: copied}
}

func (r *StaticKeyResolver) ResolveKey(_ context.Context, _ string, provider ProviderID) (string, error) {
	if r == nil {
		return "", nil
	}
	return r.keys[provider], nil
}

// String redacts stored API keys.
func (r *StaticKeyResolver) String() string {
	if r == nil {
		return "StaticKeyResolver{configured:0}"
	}
	return fmt.Sprintf("StaticKeyResolver{configured:%d}", len(r.keys))
}

// LogValue redacts stored API keys for structured slog loggers.
func (r *StaticKeyResolver) LogValue() slog.Value {
	return slog.StringValue(r.String())
}

// ChainedKeyResolver checks Primary (typically a BYOK usersecrets.Vault) first and falls back
// to Fallback (typically EnvKeyResolver) when Primary returns an empty key.
type ChainedKeyResolver struct {
	Primary  KeyResolver
	Fallback KeyResolver
}

// NewChainedKeyResolver creates a ChainedKeyResolver.
func NewChainedKeyResolver(primary, fallback KeyResolver) *ChainedKeyResolver {
	return &ChainedKeyResolver{Primary: primary, Fallback: fallback}
}

func (r *ChainedKeyResolver) ResolveKey(ctx context.Context, userID string, provider ProviderID) (string, error) {
	if r.Primary != nil {
		key, err := r.Primary.ResolveKey(ctx, userID, provider)
		if err != nil {
			return "", err
		}
		if trimmed := strings.TrimSpace(key); trimmed != "" {
			return trimmed, nil
		}
	}
	if r.Fallback != nil {
		key, err := r.Fallback.ResolveKey(ctx, userID, provider)
		if err != nil {
			return "", err
		}
		return strings.TrimSpace(key), nil
	}
	return "", nil
}

// ProviderSelection specifies optional user/chat hints for provider & model resolution.
type ProviderSelection struct {
	Provider     ProviderID
	ModelID      string
	Intelligence IntelligenceLevel
}

// ResolvedProvider is a fully resolved provider, model, clamped intelligence level, and API key.
// String/GoString redact APIKey so credentials never leak in logs.
type ResolvedProvider struct {
	Provider     ProviderID
	ModelID      string
	Intelligence IntelligenceLevel
	APIKey       string
}

func (p ResolvedProvider) String() string {
	return fmt.Sprintf("ResolvedProvider{Provider:%s, ModelID:%s, Intelligence:%s, APIKey:[REDACTED]}",
		p.Provider, p.ModelID, p.Intelligence)
}

func (p ResolvedProvider) GoString() string { return p.String() }

// LogValue redacts APIKey for structured slog loggers (including slog.JSONHandler).
func (p ResolvedProvider) LogValue() slog.Value {
	return slog.StringValue(p.String())
}

// MarshalJSON redacts APIKey so structured JSON logs never leak credentials.
func (p ResolvedProvider) MarshalJSON() ([]byte, error) {
	redactedKey := ""
	if strings.TrimSpace(p.APIKey) != "" {
		redactedKey = "[REDACTED]"
	}
	return json.Marshal(struct {
		Provider     ProviderID        `json:"Provider"`
		ModelID      string            `json:"ModelID"`
		Intelligence IntelligenceLevel `json:"Intelligence"`
		APIKey       string            `json:"APIKey"`
	}{
		Provider:     p.Provider,
		ModelID:      p.ModelID,
		Intelligence: p.Intelligence,
		APIKey:       redactedKey,
	})
}

// ResolveProvider resolves an active provider, model, clamped intelligence, and API key.
//   - If selection.Provider is set, requires a key for that provider (otherwise returns ErrMissingAPIKey).
//   - If selection.Provider is empty, checks cfg.DefaultProvider first, then walks AllProviders in
//     priority order, returning the first configured provider (or ErrNoProviderConfigured).
func ResolveProvider(
	ctx context.Context,
	resolver KeyResolver,
	cfg Config,
	userID string,
	selection ProviderSelection,
) (ResolvedProvider, error) {
	if resolver == nil {
		resolver = NewEnvKeyResolver(cfg)
	}

	if strings.TrimSpace(string(selection.Provider)) != "" {
		provider, err := ParseProvider(string(selection.Provider))
		if err != nil {
			return ResolvedProvider{}, err
		}
		key, err := resolver.ResolveKey(ctx, userID, provider)
		if err != nil {
			return ResolvedProvider{}, &Error{Kind: ErrKindKeyResolver, Provider: provider, Message: "failed to resolve AI provider key: " + err.Error(), Err: err}
		}
		key = strings.TrimSpace(key)
		if key == "" {
			return ResolvedProvider{}, &Error{
				Kind:     ErrKindMissingAPIKey,
				Provider: provider,
				Message:  fmt.Sprintf("AI provider %q is missing an API key", provider),
			}
		}
		modelID := strings.TrimSpace(selection.ModelID)
		if modelID == "" {
			modelID = cfg.DefaultModelFor(provider)
		}
		intel := ResolveIntelligence(provider, modelID, selection.Intelligence)
		return ResolvedProvider{
			Provider:     provider,
			ModelID:      modelID,
			Intelligence: intel,
			APIKey:       key,
		}, nil
	}

	searchOrder := make([]ProviderID, 0, len(AllProviders))
	if strings.TrimSpace(cfg.DefaultProvider) != "" {
		def, err := ParseProvider(cfg.DefaultProvider)
		if err != nil {
			return ResolvedProvider{}, err
		}
		searchOrder = append(searchOrder, def)
	}
	for _, p := range AllProviders {
		found := false
		for _, existing := range searchOrder {
			if existing == p {
				found = true
				break
			}
		}
		if !found {
			searchOrder = append(searchOrder, p)
		}
	}

	for _, provider := range searchOrder {
		key, err := resolver.ResolveKey(ctx, userID, provider)
		if err != nil {
			return ResolvedProvider{}, &Error{Kind: ErrKindKeyResolver, Provider: provider, Message: "failed to resolve AI provider key: " + err.Error(), Err: err}
		}
		key = strings.TrimSpace(key)
		if key != "" {
			modelID := strings.TrimSpace(selection.ModelID)
			if modelID == "" || modelBelongsToOtherProvider(provider, modelID) {
				modelID = cfg.DefaultModelFor(provider)
			}
			intel := ResolveIntelligence(provider, modelID, selection.Intelligence)
			return ResolvedProvider{
				Provider:     provider,
				ModelID:      modelID,
				Intelligence: intel,
				APIKey:       key,
			}, nil
		}
	}

	return ResolvedProvider{}, &Error{
		Kind:    ErrKindNoProviderConfigured,
		Message: "no AI provider is configured",
	}
}

// ListConfiguredProviders returns every provider for which resolver currently yields a non-empty key.
func ListConfiguredProviders(ctx context.Context, resolver KeyResolver, userID string) ([]ProviderID, error) {
	if resolver == nil {
		return nil, nil
	}
	var out []ProviderID
	for _, p := range AllProviders {
		key, err := resolver.ResolveKey(ctx, userID, p)
		if err != nil {
			return nil, &Error{Kind: ErrKindKeyResolver, Message: "failed to resolve AI provider key: " + err.Error(), Err: err}
		}
		if strings.TrimSpace(key) != "" {
			out = append(out, p)
		}
	}
	return out, nil
}

func modelBelongsToOtherProvider(provider ProviderID, modelID string) bool {
	if _, ok := FindModel(provider, modelID); ok {
		return false
	}
	for _, other := range AllProviders {
		if other == provider {
			continue
		}
		if _, ok := FindModel(other, modelID); ok {
			return true
		}
	}
	return false
}
