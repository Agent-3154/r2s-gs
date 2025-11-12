import viser
import time
import torch
import open3d as o3d
import numpy as np
import einops
import trimesh
from pathlib import Path

from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.geometry import unproject_depth_map_to_point_map
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from dataclasses import dataclass


@dataclass
class VGGTPredictions:
    images: torch.Tensor
    pose_enc: torch.Tensor
    pose_enc_list: list[torch.Tensor]
    world_points: torch.Tensor
    world_points_conf: torch.Tensor
    depth: torch.Tensor
    depth_conf: torch.Tensor
    extrinsic: torch.Tensor
    intrinsic: torch.Tensor

    def cpu(self):
        return VGGTPredictions(
            images=self.images.cpu(),
            pose_enc=self.pose_enc.cpu(),
            pose_enc_list=[p.cpu() for p in self.pose_enc_list],
            world_points=self.world_points.cpu(),
            world_points_conf=self.world_points_conf.cpu(),
            depth=self.depth.cpu(),
            depth_conf=self.depth_conf.cpu(),
            extrinsic=self.extrinsic.cpu(),
            intrinsic=self.intrinsic.cpu(),
        )

    def squeeze(self):
        return VGGTPredictions(
            images=self.images.squeeze(0),
            pose_enc=self.pose_enc.squeeze(0),
            pose_enc_list=[p.squeeze(0) for p in self.pose_enc_list],
            world_points=self.world_points.squeeze(0),
            world_points_conf=self.world_points_conf.squeeze(0),
            depth=self.depth.squeeze(0),
            depth_conf=self.depth_conf.squeeze(0),
            extrinsic=self.extrinsic.squeeze(0),
            intrinsic=self.intrinsic.squeeze(0),
        )


@torch.no_grad()
def main():
    image_folder = "data/backpack/images"
    image_folder = "data/bridge/images"
    image_folder = Path(image_folder)
    image_names = list(image_folder.glob("*"))

    images = load_and_preprocess_images(image_names)
    print(f"Preprocessed images shape: {images.shape}")

    print("Loading model...")
    model = VGGT.from_pretrained("/ssd/cv/lab50/models")
    model.eval()
    model = model.to("cuda:0")

    print("Starting viser server...")
    server = viser.ViserServer(port=8080)

    start_time = time.time()
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        predictions = model(images.to("cuda:0"))
    
    print("Converting pose encoding to extrinsic and intrinsic matrices...")
    extrinsic, intrinsic = pose_encoding_to_extri_intri(predictions["pose_enc"], images.shape[-2:])
    predictions["extrinsic"] = extrinsic
    predictions["intrinsic"] = intrinsic
    predictions = VGGTPredictions(**predictions).cpu().squeeze()

    end_time = time.time()
    print(f"Time taken: {end_time - start_time} seconds")
    
    colors_flat = (einops.rearrange(images, "b c h w -> (b h w) c") * 255).to(torch.uint8)
    colors_flat = colors_flat.cpu().numpy()

    points_predicted = predictions.world_points.reshape(-1, 3)
    points_predicted_conf = predictions.world_points_conf.reshape(-1).cpu().numpy()
    scene_center_predicted = points_predicted.mean(0)
    points_centered_predicted = points_predicted - scene_center_predicted
    points_centered_predicted = points_centered_predicted.cpu().numpy()
    
    pcd_predicted = server.scene.add_point_cloud(
        "vggt/points_predicted",
        points_centered_predicted,
        colors_flat,
        point_size=0.001,
        point_shape="circle",
    )
    torch.save(points_centered_predicted, image_folder.parent / "points_centered_predicted.pth")

    points_unprojected = unproject_depth_map_to_point_map(
        predictions.depth,
        predictions.extrinsic,
        predictions.intrinsic
    ).reshape(-1, 3)
    points_unprojected_conf = predictions.depth_conf.reshape(-1).cpu().numpy()
    scene_center_unprojected = points_unprojected.mean(0)
    points_centered_unprojected = points_unprojected - scene_center_unprojected
    torch.save(points_centered_unprojected, image_folder.parent / "points_centered_unprojected.pth")

    pcd_unprojected = server.scene.add_point_cloud(
        "vggt/points_unprojected",
        points_centered_unprojected,
        colors_flat,
        point_size=0.001,
        point_shape="circle",
    )

    with server.gui.add_folder("VGGT points"):
        slider_predicted_points_confidence = server.gui.add_slider(
            "predicted points confidence threshold",
            min=0,
            max=100,
            step=0.1,
            initial_value=50,
        )

        slider_unprojected_points_confidence = server.gui.add_slider(
            "unprojected points confidence threshold",
            min=0,
            max=100,
            step=0.1,
            initial_value=50,
        )
        button_to_colmap = server.gui.add_button("to COLMAP", hint="Convert to COLMAP format")

        @slider_predicted_points_confidence.on_update
        def _(_):
            thres = slider_predicted_points_confidence.value
            mask = points_predicted_conf >= thres
            pcd_predicted.points = points_centered_predicted[mask]
            pcd_predicted.colors = colors_flat[mask]
        
        @slider_unprojected_points_confidence.on_update
        def _(_):
            thres = slider_unprojected_points_confidence.value
            mask = points_unprojected_conf >= thres
            pcd_unprojected.points = points_centered_unprojected[mask]
            pcd_unprojected.colors = colors_flat[mask]
        
        @button_to_colmap.on_click
        def _(_):
            from vggt.dependency.np_to_pycolmap import batch_np_matrix_to_pycolmap_wo_track
            from vggt.utils.helper import create_pixel_coordinate_grid

            points_3d = predictions.world_points.cpu().numpy()
            num_frames, height, width, _ = points_3d.shape
            mask = predictions.world_points_conf.cpu() > 0

            while mask.sum() > 100000:
                mask = mask & (torch.rand(mask.shape) < 0.9)
            print(f"sampled {mask.sum()}/{mask.numel()} points")
            mask = mask.numpy()
            
            # (S, H, W, 3), with x, y coordinates and frame indices
            points_xyf = create_pixel_coordinate_grid(num_frames, height, width)
            points_3d = points_3d[mask]
            points_xyf = points_xyf[mask]
            points_rgb = (einops.rearrange(images, "b c h w -> b h w c") * 255).to(torch.uint8)
            points_rgb = points_rgb.cpu().numpy()

            print(points_3d.shape, points_xyf.shape, points_rgb.shape)
            breakpoint()

            reconstruction = batch_np_matrix_to_pycolmap_wo_track(
                points_3d,
                points_xyf,
                points_rgb,
                extrinsic,
                intrinsic,
                (width, height),
                shared_camera=False,
                camera_type="PINHOLE",
            )
            sparse_folder = image_folder.parent / "sparse"
            sparse_folder.mkdir(parents=True, exist_ok=True)
            reconstruction.write(sparse_folder)
            trimesh.PointCloud(points_3d, colors=points_rgb).export(sparse_folder / "points.ply")
        

    while True:
        time.sleep(0.01)


if __name__ == "__main__":
    main()