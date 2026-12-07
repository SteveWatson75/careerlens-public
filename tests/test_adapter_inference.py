"""Synthetic C/D wiring and provenance tests; no weights or private datasets."""
import dataclasses
import json
import shutil
from pathlib import Path
from unittest.mock import patch

import pytest

from careerlens import cli, eval_runner
from careerlens.adapter import adapter_fingerprint, base_snapshot_fingerprint
from careerlens.inference import LocalModel
from test_eval_runner_retrieval import (
    FakeModel,
    FakePredict,
    FakeSessionFactory,
    FakeTokenizer,
    fake_count_tokens,
    make_project,
    read_manifest,
    valid_raw,
)


def safetensors_bytes(names):
    """Minimal valid safetensors header for synthetic fixtures."""
    header = {
        name: {'dtype': 'F32', 'shape': [1], 'data_offsets': [0, 4]}
        for name in names
    }
    payload = json.dumps(header).encode()
    return len(payload).to_bytes(8, 'little') + payload + b'\0\0\0\0'


@pytest.fixture
def project(tmp_path):
    paths = make_project(tmp_path)
    (paths.model_dir / 'model.safetensors').write_bytes(
        b'synthetic-base-weights'
    )
    return paths


@pytest.fixture
def adapter(tmp_path):
    directory = tmp_path / 'synthetic-adapter'
    directory.mkdir()
    (directory / 'adapter_config.json').write_text(
        json.dumps(
            {
                'fine_tune_type': 'lora',
                'num_layers': 4,
                'lora_parameters': {
                    'rank': 8,
                    'scale': 20,
                    'dropout': 0,
                },
            }
        )
    )
    (directory / 'adapters.safetensors').write_bytes(
        safetensors_bytes(
            ['model.layers.0.lora_a', 'model.layers.0.lora_b']
        )
    )
    return directory


def prepare(paths, directory, retrieval=False):
    return eval_runner.prepare_experiment(
        paths,
        'development',
        count_input_tokens=fake_count_tokens,
        context_limit=40960,
        adapter_dir=directory,
        retrieval_config=(
            eval_runner.BASE_RETRIEVAL_CONFIG if retrieval else None
        ),
    )


class TunedFactory(FakeSessionFactory):
    def __init__(self, predict, identity, base_identity):
        super().__init__(predict)
        self.identity = identity
        self.base_identity = base_identity

    def __call__(self):
        return dataclasses.replace(
            super().__call__(),
            adapter_identity=self.identity,
            base_snapshot_identity=self.base_identity,
        )


def execute(paths, prepared, predict=None):
    if predict is None:
        predict = FakePredict(
            [
                valid_raw(case.competency_id, 'insufficient_evidence')
                for case in prepared.cases
            ]
        )
    return eval_runner.run_experiment(
        paths,
        prepared,
        session_factory=TunedFactory(
            predict,
            prepared.adapter_identity,
            prepared.base_snapshot_identity,
        ),
        count_output_tokens=fake_count_tokens,
        input_tokens_basis='synthetic',
        output_tokens_basis='synthetic',
    )


def resume(paths, run_id, factory):
    return eval_runner.resume_experiment(
        paths,
        run_id,
        session_factory=factory,
        count_input_tokens=fake_count_tokens,
        count_output_tokens=fake_count_tokens,
        input_tokens_basis='synthetic',
        output_tokens_basis='synthetic',
    )


@pytest.mark.parametrize(
    'retrieval,configuration',
    [(False, 'tuned-full'), (True, 'tuned-retrieval')],
)
def test_tuned_paths_preserve_prompts_and_add_only_tuned_provenance(
    project, adapter, retrieval, configuration
):
    tuned = prepare(project, adapter, retrieval)
    base = eval_runner.prepare_experiment(
        project,
        'development',
        count_input_tokens=fake_count_tokens,
        context_limit=40960,
        retrieval_config=(
            eval_runner.BASE_RETRIEVAL_CONFIG if retrieval else None
        ),
    )
    assert [case.prompt for case in tuned.cases] == [
        case.prompt for case in base.cases
    ]
    assert tuned.experiment_configuration == configuration
    manifest = read_manifest(execute(project, tuned))
    assert manifest['adapter']['fingerprints'] == adapter_fingerprint(adapter)
    assert manifest['input_fingerprints']['adapter'] == adapter_fingerprint(
        adapter
    )
    assert manifest['input_fingerprints']['base_snapshot_sha256']
    assert manifest['generation']['max_output_tokens'] == 512


def test_base_manifest_records_no_adapter_provenance(project):
    prepared = eval_runner.prepare_experiment(
        project,
        'development',
        count_input_tokens=fake_count_tokens,
        context_limit=40960,
    )
    manifest = read_manifest(execute(project, prepared))
    assert 'adapter' not in manifest
    assert 'adapter' not in manifest['input_fingerprints']
    assert 'base_snapshot_sha256' not in manifest['input_fingerprints']


@pytest.mark.parametrize('which', ['adapter', 'base'])
def test_mutation_after_preparation_refuses_before_factory(
    project, adapter, which
):
    prepared = prepare(project, adapter)
    if which == 'adapter':
        target = adapter / 'adapters.safetensors'
        target.write_bytes(safetensors_bytes(['model.layers.0.lora_a']))
    else:
        target = project.model_dir / 'model.safetensors'
        target.write_bytes(b'changed-synthetic-weights')
    with pytest.raises(
        eval_runner.EvalExperimentError, match='fingerprint_mismatch'
    ):
        execute(project, prepared)
    assert not project.evaluations_dir.exists()


def test_resume_verifies_adapter_before_any_prediction(project, adapter):
    prepared = prepare(project, adapter)
    with pytest.raises(KeyboardInterrupt):
        execute(project, prepared, FakePredict([KeyboardInterrupt()]))
    run_dir = next(project.evaluations_dir.iterdir())
    config_path = adapter / 'adapter_config.json'
    config_path.write_text(config_path.read_text() + '\n')
    factory = FakeSessionFactory(FakePredict([]))
    with pytest.raises(
        eval_runner.EvalExperimentError, match='adapter_fingerprint_mismatch'
    ):
        resume(project, run_dir.name, factory)
    assert factory.calls == 0


def test_resume_restores_tuned_context_and_skips_completed_cases(
    project, adapter
):
    prepared = prepare(project, adapter, True)
    first = prepared.cases[0]
    with pytest.raises(KeyboardInterrupt):
        execute(
            project,
            prepared,
            FakePredict(
                [
                    valid_raw(first.competency_id, 'insufficient_evidence'),
                    KeyboardInterrupt(),
                ]
            ),
        )
    run_dir = next(project.evaluations_dir.iterdir())
    factory = TunedFactory(
        FakePredict(
            [
                valid_raw(case.competency_id, 'insufficient_evidence')
                for case in prepared.cases[1:]
            ]
        ),
        prepared.adapter_identity,
        prepared.base_snapshot_identity,
    )
    assert resume(project, run_dir.name, factory) == run_dir
    assert len(factory.predict.calls) == len(prepared.cases) - 1
    assert (
        read_manifest(run_dir)['experiment_configuration']
        == 'tuned-retrieval'
    )


def test_tuned_holdout_is_refused_before_dataset_reads(
    project, adapter, monkeypatch
):
    def forbidden(*args, **kwargs):
        raise AssertionError('dataset was accessed')

    monkeypatch.setattr(eval_runner, 'load_technology_scope', forbidden)
    with pytest.raises(
        eval_runner.EvalExperimentError, match='adapter_split_not_permitted'
    ):
        eval_runner.prepare_experiment(
            project,
            'holdout',
            count_input_tokens=fake_count_tokens,
            context_limit=40960,
            adapter_dir=adapter,
        )


def test_manifest_holdout_resume_is_refused_before_dataset_or_session(
    project, adapter, monkeypatch
):
    run = execute(project, prepare(project, adapter))
    manifest = read_manifest(run)
    manifest['split'] = 'holdout'
    (run / 'manifest.json').write_text(json.dumps(manifest))
    monkeypatch.setattr(
        eval_runner,
        'load_technology_scope',
        lambda *args: pytest.fail('dataset accessed'),
    )
    factory = FakeSessionFactory(FakePredict([]))
    with pytest.raises(
        eval_runner.EvalExperimentError, match='adapter_split_not_permitted'
    ):
        resume(project, run.name, factory)
    assert factory.calls == 0


def test_local_model_never_falls_back_when_adapter_loading_fails(
    project, adapter
):
    with patch(
        'careerlens.inference.load',
        side_effect=ValueError('bad tensor bytes'),
    ) as load:
        with pytest.raises(ValueError, match='bad tensor bytes'):
            LocalModel(project.model_dir, adapter_dir=adapter)
    load.assert_called_once_with(
        str(project.model_dir.resolve()),
        adapter_path=str(adapter.resolve()),
    )
    with patch('careerlens.inference.load') as load:
        with pytest.raises(ValueError):
            LocalModel(project.model_dir, adapter_dir=adapter / 'missing')
    load.assert_not_called()


def test_cli_binds_adapter_and_restores_it_on_resume(
    project, adapter, monkeypatch
):
    monkeypatch.setattr(cli, '_load_tokenizer', lambda p: FakeTokenizer())
    calls = []

    def loader(model_dir, adapter_dir):
        calls.append(adapter_dir)
        return FakeModel([KeyboardInterrupt()])

    monkeypatch.setattr(cli, '_load_model', loader)
    assert (
        cli.main(
            [
                'evaluate',
                '--split',
                'development',
                '--configuration',
                'tuned-full',
                '--adapter-dir',
                str(adapter),
            ],
            paths=project,
        )
        == 130
    )
    run = next(project.evaluations_dir.iterdir())
    responses = [
        valid_raw(case.competency_id, 'insufficient_evidence')
        for case in prepare(project, adapter).cases
    ]

    def resumed_loader(model_dir, adapter_dir):
        calls.append(adapter_dir)
        return FakeModel(responses)

    monkeypatch.setattr(cli, '_load_model', resumed_loader)
    assert cli.main(['evaluate', '--resume', run.name], paths=project) == 0
    assert calls == [adapter.resolve(), adapter.resolve()]
    assert (
        cli.main(
            ['evaluate', '--resume', run.name, '--adapter-dir', str(adapter)],
            paths=project,
        )
        == 2
    )


@pytest.mark.parametrize(
    'arguments',
    [
        ['--configuration', 'base-full', '--adapter-dir', 'unused'],
        ['--configuration', 'base-retrieval', '--adapter-dir', 'unused'],
        ['--configuration', 'tuned-full'],
        ['--configuration', 'tuned-retrieval'],
    ],
)
def test_cli_rejects_missing_or_inapplicable_adapter_before_tokenizer(
    project, monkeypatch, arguments
):
    monkeypatch.setattr(
        cli, '_load_tokenizer', lambda p: pytest.fail('tokenizer accessed')
    )
    assert (
        cli.main(
            ['evaluate', '--split', 'development', *arguments],
            paths=project,
        )
        == 2
    )


def test_tuned_runner_refuses_unattested_base_factory_before_prediction(
    project, adapter
):
    prepared = prepare(project, adapter)
    factory = FakeSessionFactory(FakePredict([]))
    with pytest.raises(
        eval_runner.EvalExperimentError, match='base_session_mismatch'
    ):
        eval_runner.run_experiment(
            project,
            prepared,
            session_factory=factory,
            count_output_tokens=fake_count_tokens,
            input_tokens_basis='synthetic',
            output_tokens_basis='synthetic',
        )
    assert factory.predict.calls == []


def test_tuned_runner_refuses_unattested_adapter_factory(project, adapter):
    prepared = prepare(project, adapter)
    factory = TunedFactory(
        FakePredict([]),
        {'adapter_config.json': 'other'},
        prepared.base_snapshot_identity,
    )
    with pytest.raises(
        eval_runner.EvalExperimentError, match='adapter_session_mismatch'
    ):
        eval_runner.run_experiment(
            project,
            prepared,
            session_factory=factory,
            count_output_tokens=fake_count_tokens,
            input_tokens_basis='synthetic',
            output_tokens_basis='synthetic',
        )
    assert factory.predict.calls == []


def test_base_runner_refuses_session_that_attests_an_adapter(project):
    prepared = eval_runner.prepare_experiment(
        project,
        'development',
        count_input_tokens=fake_count_tokens,
        context_limit=40960,
    )
    factory = TunedFactory(
        FakePredict([]), {'adapter_config.json': 'other'}, None
    )
    with pytest.raises(
        eval_runner.EvalExperimentError, match='unexpected_adapter'
    ):
        eval_runner.run_experiment(
            project,
            prepared,
            session_factory=factory,
            count_output_tokens=fake_count_tokens,
            input_tokens_basis='synthetic',
            output_tokens_basis='synthetic',
        )
    assert factory.predict.calls == []


def test_tuned_run_refuses_modified_retrieval_policy(project, adapter):
    prepared = prepare(project, adapter, True)
    changed = dataclasses.replace(
        prepared,
        retrieval_config=dataclasses.replace(
            eval_runner.BASE_RETRIEVAL_CONFIG, top_k=1
        ),
    )
    with pytest.raises(
        eval_runner.EvalExperimentError, match='retrieval_configuration_mismatch'
    ):
        execute(project, changed)


def test_cli_refuses_base_mutation_during_tuned_load(
    project, adapter, monkeypatch
):
    def mutate(model_dir, adapter_dir):
        (model_dir / 'model.safetensors').write_bytes(b'changed-during-load')
        return FakeModel([])

    monkeypatch.setattr(cli, '_load_model', mutate)
    factory = cli._open_prediction_session(project, adapter)
    with pytest.raises(ValueError, match='Base changed during'):
        factory()


def test_cli_refuses_adapter_mutation_during_tuned_load(
    project, adapter, monkeypatch
):
    def mutate(model_dir, adapter_dir):
        (adapter_dir / 'adapters.safetensors').write_bytes(
            safetensors_bytes(['model.layers.0.lora_a'])
        )
        return FakeModel([])

    monkeypatch.setattr(cli, '_load_model', mutate)
    factory = cli._open_prediction_session(project, adapter)
    with pytest.raises(ValueError, match='Adapter changed during'):
        factory()


def test_cli_refuses_adapter_mutation_after_factory_creation(
    project, adapter, monkeypatch
):
    monkeypatch.setattr(cli, '_load_model', lambda d, a: FakeModel([]))
    factory = cli._open_prediction_session(project, adapter)
    (adapter / 'adapters.safetensors').write_bytes(
        safetensors_bytes(['model.layers.0.lora_a'])
    )
    with pytest.raises(ValueError, match='Adapter changed before'):
        factory()


def test_public_run_refuses_tuned_holdout_before_inputs(
    project, adapter, monkeypatch
):
    prepared = dataclasses.replace(prepare(project, adapter), split='holdout')
    monkeypatch.setattr(
        eval_runner,
        'load_technology_scope',
        lambda *args: pytest.fail('dataset accessed'),
    )
    with pytest.raises(
        eval_runner.EvalExperimentError, match='adapter_split_not_permitted'
    ):
        execute(project, prepared)


def test_resume_refuses_changed_base_weights_before_factory(project, adapter):
    prepared = prepare(project, adapter)
    with pytest.raises(KeyboardInterrupt):
        execute(project, prepared, FakePredict([KeyboardInterrupt()]))
    run = next(project.evaluations_dir.iterdir())
    (project.model_dir / 'model.safetensors').write_bytes(
        b'changed-base-with-same-name'
    )
    factory = TunedFactory(
        FakePredict([]),
        prepared.adapter_identity,
        prepared.base_snapshot_identity,
    )
    with pytest.raises(
        eval_runner.EvalExperimentError, match='input_fingerprint_mismatch'
    ):
        resume(project, run.name, factory)
    assert factory.calls == 0


@pytest.mark.parametrize('configuration', ['tuned-full', 'tuned-retrieval'])
def test_cli_tuned_holdout_refused_before_tokenizer(
    project, adapter, configuration, monkeypatch
):
    monkeypatch.setattr(
        cli, '_load_tokenizer', lambda p: pytest.fail('tokenizer accessed')
    )
    assert (
        cli.main(
            [
                'evaluate',
                '--split',
                'holdout',
                '--configuration',
                configuration,
                '--adapter-dir',
                str(adapter),
            ],
            paths=project,
        )
        == 3
    )


def test_adapter_without_lora_tensors_is_refused(project, adapter):
    (adapter / 'adapters.safetensors').write_bytes(safetensors_bytes([]))
    with patch('careerlens.inference.load') as load:
        with pytest.raises(ValueError, match='no LoRA tensors'):
            LocalModel(project.model_dir, adapter_dir=adapter)
    load.assert_not_called()


def test_truncated_adapter_tensor_file_is_refused(project, adapter):
    (adapter / 'adapters.safetensors').write_bytes(b'not-a-header')
    with patch('careerlens.inference.load') as load:
        with pytest.raises(ValueError, match='tensor'):
            LocalModel(project.model_dir, adapter_dir=adapter)
    load.assert_not_called()


@pytest.mark.parametrize(
    'change',
    [
        {'num_layers': True},
        {'fine_tune_type': 'full'},
        {'lora_parameters': {'rank': 0, 'scale': 20, 'dropout': 0}},
        {'lora_parameters': {'rank': 8, 'scale': float('nan'), 'dropout': 0}},
        {'lora_parameters': {'rank': 8, 'scale': 20, 'dropout': 1}},
    ],
)
def test_invalid_adapter_configuration_fails_before_load(
    project, adapter, change
):
    path = adapter / 'adapter_config.json'
    config = json.loads(path.read_text())
    config.update(change)
    path.write_text(json.dumps(config))
    with patch('careerlens.inference.load') as load:
        with pytest.raises(ValueError):
            LocalModel(project.model_dir, adapter_dir=adapter)
    load.assert_not_called()


def test_resume_refuses_missing_adapter_with_stable_code(project, adapter):
    prepared = prepare(project, adapter)
    with pytest.raises(KeyboardInterrupt):
        execute(project, prepared, FakePredict([KeyboardInterrupt()]))
    run = next(project.evaluations_dir.iterdir())
    shutil.rmtree(adapter)
    factory = FakeSessionFactory(FakePredict([]))
    with pytest.raises(
        eval_runner.EvalExperimentError, match='adapter_unavailable'
    ):
        resume(project, run.name, factory)
    assert factory.calls == 0


def test_symlinked_base_weight_file_is_refused(project):
    weights = project.model_dir / 'model.safetensors'
    real = project.model_dir / 'real-weights.bin'
    weights.rename(real)
    weights.symlink_to(real.name)
    with pytest.raises(ValueError, match='symlink'):
        base_snapshot_fingerprint(project.model_dir)
