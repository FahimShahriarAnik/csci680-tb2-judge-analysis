import re
def norm_model(m):
    base, _, prov = m.partition("@"); b = base.lower()
    for p in ["accounts/fireworks/models/", "moonshotai/", "openai/", "qwen/", "anthropic/", "google/", "deepseek-ai/", "zai-org/", "x-ai/", "minimax/", "minimaxai/"]:
        b = b.replace(p, "")
    b = re.sub(r"-20\d{6}$", "", b)
    b = b.replace("glm-4p6", "glm-4.6").replace("claude-opus-4.6", "claude-opus-4-6").replace("claude-4.5-sonnet", "claude-sonnet-4-5").replace("-instruct-fp8", "-instruct")
    return b
