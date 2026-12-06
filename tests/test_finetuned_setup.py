"""Offline checkpoint installation and loading contracts; no private weights needed."""
import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import yaml

from scripts.setup_finetuned_model import install_checkpoint
from src.utils.checkpoint import (
    CHECKPOINT_FILES, checkpoint_spec, resolve_local_checkpoint_config, verify_checkpoint,
)

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / 'configs/idd_finetuned.yaml'
EVIDENCE = ROOT / 'benchmarks/idd_lite_finetuned_20261004'


@pytest.fixture
def package(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    # Real public metadata, generated weight bytes: no download or model inference.
    (source / 'config.json').write_bytes((EVIDENCE / 'model_config.json').read_bytes())
    (source / 'preprocessor_config.json').write_bytes((EVIDENCE / 'model_preprocessor_config.json').read_bytes())
    (source / 'model.safetensors').write_bytes(b'generated fixture, not real model weights')
    config = yaml.safe_load(PROFILE.read_text())
    config['segmentation']['model_name'] = '../installed/checkpoint'
    hashes = {name: hashlib.sha256((source / name).read_bytes()).hexdigest() for name in CHECKPOINT_FILES}
    config['segmentation']['checkpoint_sha256'] = hashes
    config_path = tmp_path / 'configs' / 'finetuned.yaml'
    config_path.parent.mkdir()
    config_path.write_text(yaml.safe_dump(config))
    return source, config_path, config


def test_profile_matches_published_checkpoint_and_evaluation_settings():
    from src.utils.runtime import validate_config
    config = validate_config(yaml.safe_load(PROFILE.read_text()))
    report = json.loads((EVIDENCE / 'official_val_result.json').read_text())
    seg = config['segmentation']
    assert seg['checkpoint_sha256'] == report['models']['segformer_local_files_sha256']
    for key in ('input_size', 'road_class_ids', 'frame_roi', 'roi_top_fraction', 'min_road_coverage'):
        assert seg[key] == report['configuration']['segmentation'][key]
    assert seg['local_files_only'] and not config['zero_shot']['enabled']
    assert config['system']['device'] == 'cpu'


def test_install_is_complete_idempotent_and_copies_only_inference_files(package):
    source, config_path, config = package
    (source / 'private_training_notes.txt').write_text('not part of the model')
    destination = install_checkpoint(source, config_path)
    assert {path.name for path in destination.iterdir()} == set(CHECKPOINT_FILES)
    assert verify_checkpoint(destination, config['segmentation']['checkpoint_sha256'])
    before = {path.name: path.stat().st_mtime_ns for path in destination.iterdir()}
    assert install_checkpoint(source, config_path) == destination
    assert install_checkpoint(destination, config_path) == destination
    assert before == {path.name: path.stat().st_mtime_ns for path in destination.iterdir()}


@pytest.mark.parametrize('name', CHECKPOINT_FILES)
@pytest.mark.parametrize('change', ['missing', 'corrupt'])
def test_setup_rejects_incomplete_or_changed_files_without_installing(package, name, change):
    source, config_path, config = package
    path = source / name
    if change == 'missing':
        path.unlink()
    else:
        path.write_bytes(b'wrong checkpoint')
    with pytest.raises((FileNotFoundError, ValueError), match='Missing checkpoint file|SHA-256 mismatch'):
        install_checkpoint(source, config_path)
    assert not checkpoint_spec(config, config_path)[0].exists()


def test_setup_never_overwrites_an_existing_bad_install(package):
    source, config_path, config = package
    destination = install_checkpoint(source, config_path)
    (destination / 'model.safetensors').write_bytes(b'preserve this failed install for inspection')
    with pytest.raises(ValueError, match='SHA-256 mismatch'):
        install_checkpoint(source, config_path)
    assert (destination / 'model.safetensors').read_bytes() == b'preserve this failed install for inspection'


def test_failed_copy_does_not_leave_a_partial_install(package):
    source, config_path, config = package
    with patch('scripts.setup_finetuned_model.shutil.copyfile', side_effect=OSError('disk full')):
        with pytest.raises(OSError, match='disk full'):
            install_checkpoint(source, config_path)
    destination = checkpoint_spec(config, config_path)[0]
    assert not destination.exists()
    assert not list(destination.parent.glob('.idd-checkpoint-*'))


def test_config_relative_paths_survive_different_cwd_and_temporary_configs(package, monkeypatch, tmp_path):
    source, config_path, config = package
    original = copy.deepcopy(config)
    destination = install_checkpoint(source, config_path)
    monkeypatch.chdir(tmp_path.parent)
    resolved = resolve_local_checkpoint_config(config, config_path)
    assert Path(resolved['segmentation']['model_name']) == destination
    assert config == original
    assert resolve_local_checkpoint_config(resolved, tmp_path / 'relocated.yaml') == resolved


@pytest.mark.parametrize('update', [
    {'local_files_only': 'true'}, {'local_files_only': False},
    {'checkpoint_sha256': {}}, {'model_name': ''},
    {'checkpoint_sha256': {name: '../not-a-hash' for name in CHECKPOINT_FILES}},
])
def test_bad_checkpoint_declarations_fail(package, update):
    _, config_path, config = package
    config['segmentation'].update(update)
    with pytest.raises(ValueError):
        checkpoint_spec(config, config_path)


@pytest.mark.parametrize('config', [None, [], {'segmentation': None}])
def test_non_mapping_config_reports_an_actionable_error(config):
    with pytest.raises(ValueError, match='mappings'):
        checkpoint_spec(config, PROFILE)


def test_existing_hub_config_is_unchanged():
    config = yaml.safe_load((ROOT / 'configs/cpu.yaml').read_text())
    assert resolve_local_checkpoint_config(config, ROOT / 'configs/cpu.yaml') is config


def test_missing_checkpoint_fails_before_any_model_initializes(package):
    from src.adas_pipeline_l4 import ADASPipelineL4
    _, config_path, _ = package
    with patch('src.adas_pipeline_l4.IndiaObjectDetector') as yolo, \
            patch('src.adas_pipeline_l4.SegFormerLaneDetector') as segformer:
        with pytest.raises(FileNotFoundError, match='setup_finetuned_model.py'):
            ADASPipelineL4(str(config_path))
        yolo.assert_not_called()
        segformer.assert_not_called()


def test_pipeline_passes_verified_path_class_and_offline_flag(package):
    from src.adas_pipeline_l4 import ADASPipelineL4
    source, config_path, _ = package
    destination = install_checkpoint(source, config_path)
    with patch('src.adas_pipeline_l4.IndiaObjectDetector'), \
            patch('src.adas_pipeline_l4.SegFormerLaneDetector') as segmentation:
        with ADASPipelineL4(str(config_path)) as pipeline:
            assert pipeline.owl_detector is None
            assert segmentation.call_args.kwargs['model_name'] == str(destination)
            assert segmentation.call_args.kwargs['road_class_ids'] == [1]
            assert segmentation.call_args.kwargs['local_files_only'] is True


def test_segformer_passes_local_files_only_to_both_transformers_loaders():
    from src.lane_detection.segformer_lane_detector import SegFormerLaneDetector
    with patch('src.lane_detection.segformer_lane_detector.SegformerImageProcessor') as processor, \
            patch('src.lane_detection.segformer_lane_detector.SegformerForSemanticSegmentation') as model:
        processor.from_pretrained.return_value.image_mean = [0.485, 0.456, 0.406]
        processor.from_pretrained.return_value.image_std = [0.229, 0.224, 0.225]
        model.from_pretrained.return_value.config.num_labels = 2
        SegFormerLaneDetector('/local/model', device='cpu', input_size=[512, 512],
                              road_class_ids=[1], local_files_only=True)
        processor.from_pretrained.assert_called_once_with('/local/model', local_files_only=True)
        model.from_pretrained.assert_called_once_with('/local/model', local_files_only=True)


def test_setup_cli_works_outside_repo_and_check_never_loads_models(package, tmp_path):
    source, config_path, _ = package
    command = [sys.executable, str(ROOT / 'scripts/setup_finetuned_model.py'), '--config', str(config_path)]
    installed = subprocess.run([*command, '--checkpoint', str(source)], cwd=tmp_path, capture_output=True, text=True)
    assert installed.returncode == 0, installed.stderr
    checked = subprocess.run([*command, '--check'], cwd=tmp_path, capture_output=True, text=True)
    assert checked.returncode == 0, checked.stderr
    assert json.loads(checked.stdout) == json.loads(installed.stdout)
    # Fixture weights cannot be loaded by Transformers: --check must only hash.
    assert json.loads(checked.stdout)['status'] == 'verified'


def test_setup_cli_missing_checkpoint_exits_nonzero_with_instructions(package, tmp_path):
    _, config_path, _ = package
    checked = subprocess.run([sys.executable, str(ROOT / 'scripts/setup_finetuned_model.py'),
                              '--config', str(config_path), '--check'], cwd=tmp_path,
                             capture_output=True, text=True)
    assert checked.returncode == 1
    assert 'setup_finetuned_model.py --checkpoint' in checked.stderr
    assert 'Traceback' not in checked.stderr


def test_evaluator_uses_the_same_verified_checkpoint(package, tmp_path):
    import cv2
    from argparse import Namespace
    from scripts.evaluate_accuracy import evaluate
    source, config_path, config = package
    destination = install_checkpoint(source, config_path)
    image = tmp_path / 'frame.png'
    labels = tmp_path / 'labels.png'
    cv2.imwrite(str(image), np.full((16, 24, 3), 100, np.uint8))
    cv2.imwrite(str(labels), np.ones((16, 24), np.uint8))
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'schema_version': 1, 'dataset': 'generated fixture', 'split': 'test',
        'label_schema': {'road_ids': [1], 'valid_ids': [0, 1], 'ignore_ids': [255]},
        'samples': [{'id': 'generated', 'image': image.name, 'mask': labels.name}]}))
    detector = MagicMock()
    detector.model.config._commit_hash = None
    detector.detect.return_value = {'lane_mask': np.full((16, 24), 255, np.uint8), 'road_status': 'observed'}
    output = tmp_path / 'result.json'
    with patch('src.lane_detection.segformer_lane_detector.SegFormerLaneDetector', return_value=detector) as model:
        evaluate(Namespace(manifest=manifest, config=config_path, device='cpu', threads=1, output=output))
    assert model.call_args.kwargs['local_files_only'] is True
    assert model.call_args.kwargs['model_name'] == str(destination)
    result = json.loads(output.read_text())
    assert result['models']['segformer_local_files_sha256'] == config['segmentation']['checkpoint_sha256']
    assert result['images'] == 1
