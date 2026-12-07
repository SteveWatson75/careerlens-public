
from unittest.mock import Mock, patch

import pytest

from careerlens.inference import LocalModel


@pytest.fixture
def local_model(tmp_path):
    model = Mock()
    tokenizer = Mock()

    tokenizer.apply_chat_template.return_value = (
        "Formatted prompt"
    )

    with patch(
        "careerlens.inference.load",
        return_value=(model, tokenizer),
    ) as mock_load:
        instance = LocalModel(tmp_path)

    return instance, mock_load


def test_missing_model_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        LocalModel(tmp_path / "missing")


def test_model_loaded_once(local_model):
    instance, mock_load = local_model

    with patch(
        "careerlens.inference.generate",
        return_value="Example response",
    ):
        instance.respond("First prompt")
        instance.respond("Second prompt")

    mock_load.assert_called_once()


def test_generate_response(local_model):
    instance, _ = local_model

    with patch(
        "careerlens.inference.generate",
        return_value="Example response",
    ) as mock_generate:
        result = instance.respond("Example prompt")

    assert result == "Example response"
    mock_generate.assert_called_once()

    assert mock_generate.call_args.kwargs[
        "max_tokens"
    ] == 512


def test_chat_template_applied(local_model):
    instance, _ = local_model

    with patch(
        "careerlens.inference.generate",
        return_value="Example response",
    ):
        instance.respond("Example prompt")

    instance.tokenizer.apply_chat_template.assert_called_once_with(
        [{"role": "user", "content": "Example prompt"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def test_reject_empty_prompt(local_model):
    instance, _ = local_model

    with pytest.raises(ValueError, match="empty"):
        instance.respond(" ")


def test_reject_invalid_token_limit(local_model):
    instance, _ = local_model

    with pytest.raises(ValueError, match="positive"):
        instance.respond("Example", max_tokens=0)


def test_reject_negative_temperature(local_model):
    instance, _ = local_model

    with pytest.raises(ValueError, match="negative"):
        instance.respond("Example", temperature=-1)

