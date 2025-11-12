import argparse
import glob
from pathlib import Path

try:
    import open3d
    from visual_utils import open3d_vis_utils as V
    OPEN3D_FLAG = True
except:
    import mayavi.mlab as mlab
    from visual_utils import visualize_utils as V
    OPEN3D_FLAG = False

import numpy as np
import torch
from skimage import io

from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import DatasetTemplate
from pcdet.datasets.kitti import kitti_utils
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import calibration_kitti, common_utils


class DemoDataset(DatasetTemplate):
    def __init__(self, dataset_cfg, class_names, training=True, root_path=None, logger=None, ext='.bin'):
        """
        Args:
            root_path: path to velodyne directory (e.g., data/kitti/training/velodyne)
            dataset_cfg:
            class_names:
            training:
            logger:
        """
        super().__init__(
            dataset_cfg=dataset_cfg, class_names=class_names, training=training, root_path=root_path, logger=logger
        )
        self.root_path = root_path
        self.ext = ext
        data_file_list = glob.glob(str(root_path / f'*{self.ext}')) if self.root_path.is_dir() else [self.root_path]

        data_file_list.sort()
        self.sample_file_list = data_file_list

        # Determine if we're in KITTI structure
        self.kitti_mode = 'velodyne' in str(root_path)
        if self.kitti_mode:
            # root_path is data/kitti/training/velodyne
            # we need data/kitti/training for image_2 and calib
            self.kitti_root = root_path.parent
            logger.info(f'KITTI mode enabled. Root: {self.kitti_root}')

    def __len__(self):
        return len(self.sample_file_list)

    def __getitem__(self, index):
        if self.ext == '.bin':
            points = np.fromfile(self.sample_file_list[index], dtype=np.float32).reshape(-1, 4)
        elif self.ext == '.npy':
            points = np.load(self.sample_file_list[index])
        else:
            raise NotImplementedError

        input_dict = {
            'points': points,
            'frame_id': index,
        }

        # Load image and calibration if in KITTI mode
        if self.kitti_mode:
            # Extract sample idx from filename (e.g., 000000.bin -> 000000)
            sample_idx = Path(self.sample_file_list[index]).stem

            # Load image
            img_file = self.kitti_root / 'image_2' / f'{sample_idx}.png'
            if img_file.exists():
                input_dict['images'] = io.imread(img_file)

            # Load calibration
            calib_file = self.kitti_root / 'calib' / f'{sample_idx}.txt'
            if calib_file.exists():
                calib = calibration_kitti.Calibration(calib_file)
                input_dict['calib'] = calib
                # Convert calibration to transformation matrices
                input_dict['trans_lidar_to_cam'], input_dict['trans_cam_to_img'] = kitti_utils.calib_to_matricies(calib)

        data_dict = self.prepare_data(data_dict=input_dict)
        return data_dict


def parse_config():
    parser = argparse.ArgumentParser(description='arg parser')
    parser.add_argument('--cfg_file', type=str, default='cfgs/kitti_models/second.yaml',
                        help='specify the config for demo')
    parser.add_argument('--data_path', type=str, default='demo_data',
                        help='specify the point cloud data file or directory')
    parser.add_argument('--ckpt', type=str, default=None, help='specify the pretrained model')
    parser.add_argument('--ext', type=str, default='.bin', help='specify the extension of your point cloud data file')
    parser.add_argument('--save_to_file', action='store_true', default=False, help='save results to file instead of visualizing')
    parser.add_argument('--output_dir', type=str, default='output/demo_results', help='output directory for results')
    parser.add_argument('--num_samples', type=int, default=1, help='number of samples to process')

    args = parser.parse_args()

    cfg_from_yaml_file(args.cfg_file, cfg)

    return args, cfg


def main():
    args, cfg = parse_config()
    logger = common_utils.create_logger()
    logger.info('-----------------Quick Demo of OpenPCDet-------------------------')
    demo_dataset = DemoDataset(
        dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, training=False,
        root_path=Path(args.data_path), ext=args.ext, logger=logger
    )
    logger.info(f'Total number of samples: \t{len(demo_dataset)}')

    # Create output directory if saving results
    if args.save_to_file:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f'Results will be saved to: {output_dir}')

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=demo_dataset)
    model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=True)
    model.cuda()
    model.eval()
    with torch.no_grad():
        for idx, data_dict in enumerate(demo_dataset):
            if idx >= args.num_samples:
                break

            logger.info(f'Processing sample index: \t{idx + 1}/{args.num_samples}')
            data_dict = demo_dataset.collate_batch([data_dict])
            load_data_to_gpu(data_dict)
            pred_dicts, recall_dicts, segmentation_preds = model.forward(data_dict)

            if args.save_to_file:
                # Save results to file
                result_file = output_dir / f'result_{idx:06d}.pkl'
                result_data = {
                    'points': data_dict['points'].cpu().numpy(),
                    'pred_boxes': pred_dicts[0]['pred_boxes'].cpu().numpy(),
                    'pred_scores': pred_dicts[0]['pred_scores'].cpu().numpy(),
                    'pred_labels': pred_dicts[0]['pred_labels'].cpu().numpy(),
                    'segmentation': segmentation_preds[0].cpu().numpy() if segmentation_preds is not None else None,
                }
                import pickle
                with open(result_file, 'wb') as f:
                    pickle.dump(result_data, f)
                logger.info(f'  Saved to: {result_file}')
                logger.info(f'  Detected {len(pred_dicts[0]["pred_boxes"])} objects')
            else:
                # Visualize
                V.draw_scenes(
                    points=data_dict['points'][:, 1:], ref_boxes=pred_dicts[0]['pred_boxes'],
                    ref_scores=pred_dicts[0]['pred_scores'], ref_labels=pred_dicts[0]['pred_labels']
                )

                if not OPEN3D_FLAG:
                    mlab.show(stop=True)

    logger.info('Demo done.')


if __name__ == '__main__':
    main()
