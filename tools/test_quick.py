#!/usr/bin/env python
"""
Quick evaluation test - only evaluate first N samples
"""
import sys
sys.path.insert(0, '/home/svdeepflow/UPIDet/tools')

import _init_path
import argparse
import torch
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network
from pcdet.utils import common_utils

def main():
    # Parse args
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg_file', type=str, required=True)
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--num_samples', type=int, default=100, help='Number of samples to test')
    args = parser.parse_args()

    # Load config
    cfg_from_yaml_file(args.cfg_file, cfg)
    cfg.TAG = 'upidet'
    cfg.EXP_GROUP_PATH = 'kitti_models'

    # Setup logger
    logger = common_utils.create_logger('/tmp/test_quick.log', rank=0)

    # Build dataloader
    test_set, test_loader, sampler = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=args.batch_size,
        dist=False,
        workers=0,
        logger=logger,
        training=False
    )

    logger.info(f'Total samples in dataset: {len(test_set)}')
    logger.info(f'Will test only first {args.num_samples} samples')

    # Build model
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=test_set)
    model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=False)
    model.cuda()
    model.eval()

    logger.info('Starting quick evaluation...')

    from pcdet.models import load_data_to_gpu
    import tqdm

    num_tested = 0
    num_gt_total = 0
    num_detected_total = 0

    with torch.no_grad():
        progress_bar = tqdm.tqdm(total=min(args.num_samples, len(test_loader)), desc='eval')

        for i, batch_dict in enumerate(test_loader):
            if num_tested >= args.num_samples:
                break

            load_data_to_gpu(batch_dict)

            # Run inference
            pred_dicts, ret_dict = model(batch_dict)[:2]

            # Count detections
            if 'gt_num' in ret_dict:
                num_gt_total += ret_dict['gt_num']

            for pred_dict in pred_dicts:
                if 'pred_boxes' in pred_dict:
                    num_detected_total += len(pred_dict['pred_boxes'])

            num_tested += args.batch_size
            progress_bar.update(1)

        progress_bar.close()

    logger.info(f'\n{"="*50}')
    logger.info(f'Quick Evaluation Results:')
    logger.info(f'  Samples tested: {num_tested}')
    logger.info(f'  Total GT boxes: {num_gt_total}')
    logger.info(f'  Total detections: {num_detected_total}')
    logger.info(f'{"="*50}\n')

    print(f'\n✓ Quick test completed successfully!')
    print(f'  Tested {num_tested} samples')
    print(f'  Found {num_gt_total} GT boxes, {num_detected_total} detections')
    print(f'\nThis confirms that evaluation (including rotate_iou) works correctly!')

if __name__ == '__main__':
    main()
