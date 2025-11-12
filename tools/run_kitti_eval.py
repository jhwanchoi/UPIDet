#!/usr/bin/env python
"""
Run KITTI official evaluation in a separate process (no PyTorch, only numba)
This avoids CUDA context conflicts between PyTorch and numba
"""
# Initialize numba CUDA FIRST, before any other imports
import numba
from numba import cuda

# Initialize CUDA context with numba
print("Initializing numba CUDA context...")
cuda.select_device(0)
print(f"✓ numba CUDA initialized on device 0")

import _init_path
import argparse
import pickle
from pathlib import Path

from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.utils import common_utils


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg_file', type=str, required=True)
    parser.add_argument('--result_pkl', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    args = parser.parse_args()

    # Load config
    cfg_from_yaml_file(args.cfg_file, cfg)

    # Create logger
    log_file = Path(args.output_dir) / 'log_kitti_eval.txt'
    logger = common_utils.create_logger(log_file, rank=0)

    logger.info('**********************Start KITTI Official Evaluation**********************')
    logger.info(f'Loading results from: {args.result_pkl}')

    # Load detection results
    with open(args.result_pkl, 'rb') as f:
        det_annos = pickle.load(f)

    logger.info(f'Loaded {len(det_annos)} detection results')

    # Build dataset (only for evaluation interface)
    test_set, _, _ = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=1,
        dist=False,
        workers=0,
        logger=logger,
        training=False
    )

    # Run KITTI official evaluation
    final_output_dir = Path(args.output_dir) / 'final_result' / 'data'
    final_output_dir.mkdir(parents=True, exist_ok=True)

    logger.info('Running KITTI official evaluation (this may take a minute)...')

    try:
        result_str, result_dict = test_set.evaluation(
            det_annos,
            cfg.CLASS_NAMES,
            eval_metric=cfg.MODEL.POST_PROCESSING.EVAL_METRIC,
            output_path=final_output_dir
        )
        logger.info('Evaluation completed successfully!')
        logger.info('\n' + result_str)
    except Exception as e:
        logger.error(f'Evaluation failed with exception: {e}')
        import traceback
        logger.error(traceback.format_exc())
        raise
    logger.info('**********************KITTI Evaluation Complete**********************')

    # Save result dict
    result_file = Path(args.output_dir) / 'kitti_eval_result.pkl'
    with open(result_file, 'wb') as f:
        pickle.dump(result_dict, f)

    logger.info(f'Result saved to: {result_file}')
    print('\n' + result_str)


if __name__ == '__main__':
    main()
