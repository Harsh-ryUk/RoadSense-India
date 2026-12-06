"""Install or check the published IDD Lite checkpoint; no ML imports until --smoke-test.

python scripts/setup_finetuned_model.py --checkpoint runs/drivable_run_stable_20261004/best
python scripts/setup_finetuned_model.py --check --smoke-test
"""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.checkpoint import CHECKPOINT_FILES, checkpoint_spec, verify_checkpoint

DEFAULT_CONFIG = ROOT / 'configs/idd_finetuned.yaml'


def install_checkpoint(source, config_path=DEFAULT_CONFIG):
    """Verify before copying; publish a complete directory without overwriting one."""
    config = yaml.safe_load(Path(config_path).read_text())
    spec = checkpoint_spec(config, config_path)
    if spec is None:
        raise ValueError('Setup requires a config with local_files_only: true and checkpoint_sha256')
    destination, expected = spec
    source = Path(source).expanduser().resolve()
    verify_checkpoint(source, expected)
    if destination.exists():
        verify_checkpoint(destination, expected)
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.idd-checkpoint-', dir=destination.parent) as staging:
        package = Path(staging) / 'checkpoint'
        package.mkdir()
        for name in CHECKPOINT_FILES:
            shutil.copyfile(source / name, package / name)
        verify_checkpoint(package, expected)
        package.rename(destination)
    return destination


def smoke_test(config_path, device):
    """Exercise the real pipeline on a generated frame; this measures no accuracy."""
    import cv2
    import numpy as np
    import torch
    from src.adas_pipeline_l4 import ADASPipelineL4

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    frame = np.full((360, 640, 3), 100, dtype=np.uint8)
    with ADASPipelineL4(str(config_path), device=device) as pipeline:
        output, metrics = pipeline.process_frame(frame)
        if output.shape != frame.shape or output.dtype != np.uint8:
            raise RuntimeError('Pipeline returned an invalid annotated frame')
        return {'status': 'passed', 'device': pipeline.device,
                'model_labels': pipeline.lane_detector.model.config.num_labels,
                'road_class_ids': list(pipeline.lane_detector.road_class_ids),
                'output_shape': list(output.shape), 'road_status': metrics['road_status'],
                'scope': 'Real model inference on a generated frame; no accuracy or benchmark claim'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--checkpoint', type=Path, help='Existing selected best/ directory to verify and install')
    action.add_argument('--check', action='store_true', help='Verify the installed files without copying')
    parser.add_argument('--smoke-test', action='store_true', help='Also load real models and process a generated frame')
    parser.add_argument('--device', default='cpu', help='Smoke-test device: cpu, auto, cuda or cuda:0')
    args = parser.parse_args(argv)
    try:
        config = yaml.safe_load(args.config.read_text())
        spec = checkpoint_spec(config, args.config)
        if spec is None:
            raise ValueError('Setup requires a config with local_files_only: true and checkpoint_sha256')
        destination, expected = spec
        if args.checkpoint is not None:
            install_checkpoint(args.checkpoint, args.config)
        report = {'status': 'verified', 'checkpoint': str(destination),
                  'files_sha256': verify_checkpoint(destination, expected)}
        if args.smoke_test:
            report['smoke_test'] = smoke_test(args.config, args.device)
        print(json.dumps(report, indent=2))
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        parser.exit(1, f'Setup failed: {error}\n')


if __name__ == '__main__':
    main()
