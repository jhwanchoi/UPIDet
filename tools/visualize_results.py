"""
Visualize saved demo results locally
Usage:
    python visualize_results.py --result_file result_000000.pkl
"""
import argparse
import pickle
import numpy as np

try:
    import open3d as o3d
    OPEN3D_FLAG = True
except ImportError:
    print("Open3D not found, trying matplotlib...")
    OPEN3D_FLAG = False
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D


def draw_box_3d(corners, color=(1, 0, 0)):
    """
    Draw 3D bounding box using Open3D
    Args:
        corners: (8, 3) array of box corners
        color: RGB color tuple
    Returns:
        lines: Open3D LineSet
    """
    # Define the 12 lines of the box (connecting the 8 corners)
    lines = [
        [0, 1], [1, 2], [2, 3], [3, 0],  # Bottom face
        [4, 5], [5, 6], [6, 7], [7, 4],  # Top face
        [0, 4], [1, 5], [2, 6], [3, 7],  # Vertical edges
    ]

    colors = [color for _ in range(len(lines))]

    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(corners)
    line_set.lines = o3d.utility.Vector2iVector(lines)
    line_set.colors = o3d.utility.Vector3dVector(colors)

    return line_set


def boxes_to_corners_3d(boxes):
    """
    Convert boxes to corners
    Args:
        boxes: (N, 7) [x, y, z, dx, dy, dz, heading]
    Returns:
        corners: (N, 8, 3)
    """
    N = boxes.shape[0]
    corners = np.zeros((N, 8, 3), dtype=np.float32)

    for i in range(N):
        x, y, z, dx, dy, dz, heading = boxes[i]

        # Create box in canonical space
        l, w, h = dx, dy, dz
        x_corners = [l/2, l/2, -l/2, -l/2, l/2, l/2, -l/2, -l/2]
        y_corners = [w/2, -w/2, -w/2, w/2, w/2, -w/2, -w/2, w/2]
        z_corners = [0, 0, 0, 0, h, h, h, h]

        # Rotate and translate
        corners_3d = np.vstack([x_corners, y_corners, z_corners])  # (3, 8)

        # Rotation matrix around z-axis
        rot_mat = np.array([
            [np.cos(heading), -np.sin(heading), 0],
            [np.sin(heading), np.cos(heading), 0],
            [0, 0, 1]
        ])

        corners_3d = rot_mat @ corners_3d  # (3, 8)
        corners_3d[0, :] += x
        corners_3d[1, :] += y
        corners_3d[2, :] += z

        corners[i] = corners_3d.T  # (8, 3)

    return corners


def visualize_with_open3d(points, boxes, scores, labels, class_names=['Car', 'Pedestrian', 'Cyclist']):
    """
    Visualize using Open3D
    """
    # Create point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points[:, :3])

    # Color points by intensity if available
    if points.shape[1] >= 4:
        intensity = points[:, 3]
        colors = np.tile(intensity.reshape(-1, 1), (1, 3))
        colors = np.clip(colors, 0, 1)
        pcd.colors = o3d.utility.Vector3dVector(colors)

    # Create bounding boxes
    geometries = [pcd]

    # Filter boxes by score threshold
    score_threshold = 0.3
    valid_mask = scores > score_threshold
    boxes = boxes[valid_mask]
    scores = scores[valid_mask]
    labels = labels[valid_mask]

    print(f"Displaying {len(boxes)} boxes with score > {score_threshold}")

    # Convert boxes to corners
    corners_3d = boxes_to_corners_3d(boxes)

    # Define colors for different classes
    colors = {
        0: (1, 0, 0),      # Car - Red
        1: (0, 1, 0),      # Pedestrian - Green
        2: (0, 0, 1),      # Cyclist - Blue
    }

    for i in range(len(boxes)):
        label = int(labels[i])
        score = scores[i]
        color = colors.get(label, (1, 1, 1))

        # Draw box
        line_set = draw_box_3d(corners_3d[i], color=color)
        geometries.append(line_set)

        class_name = class_names[label] if label < len(class_names) else f"Class_{label}"
        print(f"  Box {i}: {class_name} (score: {score:.2f})")

    # Visualize
    print("\nControls:")
    print("  - Mouse: Rotate view")
    print("  - Scroll: Zoom")
    print("  - Ctrl+Mouse: Pan")
    print("  - Q or ESC: Close window")

    o3d.visualization.draw_geometries(geometries, window_name="UPIDet Detection Results")


def visualize_with_matplotlib(points, boxes, scores, labels, class_names=['Car', 'Pedestrian', 'Cyclist']):
    """
    Visualize using matplotlib (fallback)
    """
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Plot point cloud
    ax.scatter(points[:, 0], points[:, 1], points[:, 2],
               c=points[:, 2], s=0.1, alpha=0.3, cmap='viridis')

    # Filter boxes by score threshold
    score_threshold = 0.3
    valid_mask = scores > score_threshold
    boxes = boxes[valid_mask]
    scores = scores[valid_mask]
    labels = labels[valid_mask]

    print(f"Displaying {len(boxes)} boxes with score > {score_threshold}")

    # Convert boxes to corners
    corners_3d = boxes_to_corners_3d(boxes)

    # Plot boxes
    colors = {0: 'r', 1: 'g', 2: 'b'}

    for i in range(len(boxes)):
        label = int(labels[i])
        score = scores[i]
        color = colors.get(label, 'w')
        corners = corners_3d[i]

        # Draw 12 edges of the box
        edges = [
            [0, 1], [1, 2], [2, 3], [3, 0],  # Bottom
            [4, 5], [5, 6], [6, 7], [7, 4],  # Top
            [0, 4], [1, 5], [2, 6], [3, 7],  # Vertical
        ]

        for edge in edges:
            points_edge = corners[edge]
            ax.plot3D(*points_edge.T, color=color, linewidth=2)

        class_name = class_names[label] if label < len(class_names) else f"Class_{label}"
        print(f"  Box {i}: {class_name} (score: {score:.2f})")

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('UPIDet Detection Results')

    plt.show()


def main():
    parser = argparse.ArgumentParser(description='Visualize saved detection results')
    parser.add_argument('--result_file', type=str, required=True, help='Path to result pkl file')
    parser.add_argument('--score_threshold', type=float, default=0.3, help='Score threshold for visualization')
    args = parser.parse_args()

    # Load results
    print(f"Loading results from: {args.result_file}")
    with open(args.result_file, 'rb') as f:
        result_data = pickle.load(f)

    points = result_data['points']
    pred_boxes = result_data['pred_boxes']
    pred_scores = result_data['pred_scores']
    pred_labels = result_data['pred_labels']

    # Remove batch dimension if present
    if len(points.shape) == 3:
        points = points[0]
    if len(pred_boxes.shape) == 3:
        pred_boxes = pred_boxes[0]
    if len(pred_scores.shape) == 2:
        pred_scores = pred_scores[0]
    if len(pred_labels.shape) == 2:
        pred_labels = pred_labels[0]

    # Remove the batch index column from points if present
    if points.shape[1] > 4:
        points = points[:, 1:]  # Remove batch index, keep (x, y, z, intensity)

    print(f"Points shape: {points.shape}")
    print(f"Boxes: {len(pred_boxes)}")
    print(f"Score range: [{pred_scores.min():.3f}, {pred_scores.max():.3f}]")

    class_names = ['Car', 'Pedestrian', 'Cyclist']

    # Visualize
    if OPEN3D_FLAG:
        visualize_with_open3d(points, pred_boxes, pred_scores, pred_labels, class_names)
    else:
        visualize_with_matplotlib(points, pred_boxes, pred_scores, pred_labels, class_names)


if __name__ == '__main__':
    main()
