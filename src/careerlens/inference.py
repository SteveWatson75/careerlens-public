
import json
from pathlib import Path

from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler
from mlx_lm.utils import (
    load_tokenizer as _load_mlx_tokenizer,
)

from careerlens.adapter import adapter_fingerprint


DEFAULT_MAX_OUTPUT_TOKENS = 512
DEFAULT_TEMPERATURE = 0.0


def load_tokenizer(model_path: Path):
    """Load only the tokenizer from a local model directory.

    Model weights are not loaded. Used by assessment preflight so token
    measurement and generation share the same formatting logic without
    paying the model load cost.
    """

    if not model_path.is_dir():
        raise FileNotFoundError(
            f"Local model not found: {model_path}"
        )

    return _load_mlx_tokenizer(model_path.resolve())


def format_chat_prompt(tokenizer, prompt: str) -> str:
    """Format a prompt exactly as LocalModel.respond does."""

    messages = [
        {"role": "user", "content": prompt}
    ]

    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def count_tokens(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text))


def read_context_limit(model_path: Path) -> int:
    """Read the configured model context limit (max_position_embeddings)."""

    config_path = Path(model_path) / "config.json"
    config = json.loads(
        config_path.read_text(encoding="utf-8")
    )

    limit = config.get("max_position_embeddings")
    if not isinstance(limit, int) or limit <= 0:
        raise ValueError(
            f"Invalid max_position_embeddings in {config_path.name}"
        )

    return limit


class LocalModel:
    def __init__(self, model_path: Path, adapter_dir: Path | None = None):
        if not model_path.is_dir():
            raise FileNotFoundError(
                f"Local model not found: {model_path}"
            )

        self.adapter_fingerprint = None
        if adapter_dir is None:
            self.model, self.tokenizer = load(str(model_path.resolve()))
        else:
            identity = adapter_fingerprint(adapter_dir)
            self.model, self.tokenizer = load(
                str(model_path.resolve()), adapter_path=str(adapter_dir.resolve())
            )
            if adapter_fingerprint(adapter_dir) != identity:
                raise ValueError('Adapter changed while loading; refusing the session')
            self.adapter_fingerprint = identity

    def respond(
        self,
        prompt: str,
        max_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
    ) -> str:
        if not prompt.strip():
            raise ValueError("Prompt must not be empty")

        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")

        if temperature < 0:
            raise ValueError("temperature must not be negative")

        formatted_prompt = format_chat_prompt(
            self.tokenizer, prompt
        )

        sampler = make_sampler(temp=temperature)

        return generate(
            self.model,
            self.tokenizer,
            prompt=formatted_prompt,
            max_tokens=max_tokens,
            sampler=sampler,
            verbose=False,
        )
