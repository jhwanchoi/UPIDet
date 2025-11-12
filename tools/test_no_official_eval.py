#!/usr/bin/env python
"""
Test script that skips official KITTI evaluation to avoid rotate_iou segfault
"""
import _init_path
import argparse
import datetime
import glob
import os
from pathlib import Path
import pickle

import numpy as np
import torch
from tensorboardX import SummaryWriter

from pcdet.config import cfg, cfg_from_list, cfg_from_yaml_file, log_config_to_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils
import tqdm


def parse_config():
    parser = argparse.ArgumentParser(description='arg parser')
    parser.add_argument('--cfg_file', type=str, default=None, help='specify the config for training')
    parser.add_argument('--batch_size', type=int, default=None, required=False, help='batch size for training')
    parser.add_argument('--workers', type=int, default=4, help='number of workers for dataloader')
    parser.add_argument('--ckpt', type=str, default=None, help='checkpoint to start from')
    parser.add_argument('--set', dest='set_cfgs', default=None, nargs=argparse.REMAINDER,
                        help='set extra config keys if needed')
    args = parser.parse_args()

    cfg_from_yaml_file(args.cfg_file, cfg)
    cfg.TAG = Path(args.cfg_file).stem
    cfg.EXP_GROUP_PATH = '/'.join(args.cfg_file.split('/')[1:-1])

    if args.set_cfgs is not None:
        cfg_from_list(args.set_cfgs, cfg)

    return args, cfg


def eval_single_ckpt(model, test_loader, args, eval_output_dir, logger, epoch_id):
    # load checkpoint
    model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=False)
    model.cuda()
    model.eval()

    final_output_dir = eval_output_dir / 'final_result' / 'data'
    final_output_dir.mkdir(parents=True, exist_ok=True)

    metric = {'gt_num': 0}
    for cur_thresh in cfg.MODEL.POST_PROCESSING.RECALL_THRESH_LIST:
        metric['recall_roi_%s' % str(cur_thresh)] = 0
        metric['recall_rcnn_%s' % str(cur_thresh)] = 0

    if hasattr(model, 'init_recall_record'):
        model.init_recall_record(metric)

    dataset = test_loader.dataset
    class_names = dataset.class_names
    det_annos = []

    logger.info('*************** EPOCH %s EVALUATION *****************' % epoch_id)

    progress_bar = tqdm.tqdm(total=len(test_loader), leave=True, desc='eval', dynamic_ncols=True)

    total_pred_objects = 0
    for i, batch_dict in enumerate(test_loader):
        load_data_to_gpu(batch_dict)
        with torch.no_grad():
            _r = model(batch_dict)
            if len(_r) == 3:
                pred_dicts, ret_dict, segmentation_preds = _r
            else:
                pred_dicts, ret_dict = _r

        # Update metrics
        for key in metric.keys():
            if key in ret_dict:
                metric[key] += ret_dict[key]

        # Generate predictions
        annos = dataset.generate_prediction_dicts(
            batch_dict, pred_dicts, class_names,
            output_path=final_output_dir
        )
        det_annos += annos

        for anno in annos:
            total_pred_objects += anno['name'].__len__()

        # Display
        disp_dict = {}
        min_thresh = cfg.MODEL.POST_PROCESSING.RECALL_THRESH_LIST[0]
        disp_dict['recall_%s' % str(min_thresh)] = \
            '(%d, %d) / %d' % (metric['recall_roi_%s' % str(min_thresh)],
                               metric['recall_rcnn_%s' % str(min_thresh)],
                               metric['gt_num'])
        progress_bar.set_postfix(disp_dict)
        progress_bar.update()

    progress_bar.close()

    # Log recall metrics
    logger.info('*************** Performance of EPOCH %s *****************' % epoch_id)
    sec_per_example = (progress_bar.format_dict['elapsed'] / len(test_loader.dataset))
    logger.info('Generate label finished(sec_per_example: %.4f second).' % sec_per_example)

    if cfg.LOCAL_RANK != 0:
        return {}

    ret_dict = {}
    if hasattr(model, 'update_recall_to_dict'):
        model.update_recall_to_dict(ret_dict, metric)

    logger.info('Average predicted number of objects(%d samples): %.3f'
                % (len(det_annos), total_pred_objects / max(1, len(det_annos))))

    # Save results
    with open(eval_output_dir / 'result.pkl', 'wb') as f:
        pickle.dump(det_annos, f)

    logger.info('\n')
    logger.info('Result is saved to %s' % eval_output_dir)
    logger.info('Skipped official KITTI evaluation to avoid segfault')
    logger.info('****************Evaluation done.*****************')

    return ret_dict


def main():
    args, cfg = parse_config()

    output_dir = Path('../output') / cfg.EXP_GROUP_PATH / cfg.TAG / 'default'
    output_dir.mkdir(parents=True, exist_ok=True)

    eval_output_dir = output_dir / 'eval' / 'epoch_80' / cfg.DATA_CONFIG.DATA_SPLIT['test'] / 'default'
    eval_output_dir.mkdir(parents=True, exist_ok=True)

    log_file = eval_output_dir / ('log_eval_%s.txt' % datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))
    logger = common_utils.create_logger(log_file, rank=cfg.LOCAL_RANK)

    # log to file
    logger.info('**********************Start logging**********************')

    for key, val in vars(args).items():
        logger.info('{:16} {}'.format(key, val))
    log_config_to_file(cfg, logger=logger)

    test_set, test_loader, sampler = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=args.batch_size or 1,
        dist=False, workers=args.workers, logger=logger, training=False
    )

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=test_set)

    eval_single_ckpt(model, test_loader, args, eval_output_dir, logger, epoch_id=80)


if __name__ == '__main__':
    main()
