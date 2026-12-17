import os
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import matplotlib.patches as patches
from typing import Optional, Tuple, Union

import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from munch import munchify
from colorama import Fore, Style
from torch.multiprocessing import Lock
from scipy.ndimage import binary_erosion
from multiprocessing.connection import Connection
import torch.multiprocessing as mp

from thirdparty.gaussian_splatting.utils.image_utils import psnr
from thirdparty.gaussian_splatting.utils.system_utils import mkdir_p
from thirdparty.gaussian_splatting.gaussian_renderer import render
from thirdparty.gaussian_splatting.utils.general_utils import (
    rotation_matrix_to_quaternion,
    quaternion_multiply,
)
from thirdparty.gaussian_splatting.scene.gaussian_model import GaussianModel
from thirdparty.gaussian_splatting.utils.graphics_utils import (
    getProjectionMatrix2,
    getWorld2View2,
)
from src.depth_video import DepthVideo
from src.utils.datasets import get_dataset, load_metric_depth, load_img_feature
from src.utils.common import as_intrinsics_matrix, setup_seed
from src.utils.Printer import Printer, FontColor
from src.utils.pose_utils import update_pose
from src.utils.slam_utils import (
    get_loss_mapping,
    get_loss_mapping_uncertainty,
    get_loss_tracking,
)
from src.utils.camera_utils import Camera
from src.utils.dyn_uncertainty import mapping_utils as map_utils
from src.utils.dyn_uncertainty.median_filter import MedianPool2d
from src.utils.plot_utils import create_gif_from_directory
from src.gui import gui_utils

class Mapper(object):
    """
    Mapper thread.

    """

    def __init__(
        self, slam, pipe: Connection, uncer_network: Optional[nn.Module] = None, 
        q_main2vis: Optional[mp.Queue] = None, q_vis2main: Optional[mp.Queue] = None
    ):
        # setup seed
        setup_seed(slam.cfg["setup_seed"])
        torch.autograd.set_detect_anomaly(False)

        self.config = slam.cfg
        self.printer: Printer = slam.printer
        self.pipe = pipe
        self.verbose = slam.verbose
        self.device = torch.device(self.config["device"])
        self.video: DepthVideo = slam.video

        # Set gaussian model
        self.model_params = munchify(self.config["mapping"]["model_params"])
        self.opt_params = munchify(self.config["mapping"]["opt_params"])
        self.pipeline_params = munchify(self.config["mapping"]["pipeline_params"])
        use_spherical_harmonics = self.config["mapping"]["Training"][
            "spherical_harmonics"
        ]
        self.model_params.sh_degree = 3 if use_spherical_harmonics else 0
        self.gaussians = GaussianModel(self.model_params.sh_degree, config=self.config)
        self.gaussians.init_lr(6.0)
        self.gaussians.training_setup(self.opt_params)

        # Set background color
        bg_color = [0, 0, 0]
        self.background = torch.tensor(
            bg_color, dtype=torch.float32, device=self.device
        )

        # Set hyperparams
        self._set_hyperparams()

        # Set frame reader (where we get the input dataset)
        self.frame_reader = get_dataset(self.config, device=self.device)
        self.intrinsics = as_intrinsics_matrix(self.frame_reader.get_intrinsic()).to(
            self.device
        )

        # Prepare projection matrix
        if self.config["mapping"]["full_resolution"]:
            intrinsic_full = self.frame_reader.get_intrinsic_full_resol()
            fx, fy, cx, cy = [intrinsic_full[i].item() for i in range(4)]
            W_out, H_out = self.frame_reader.W_out_full, self.frame_reader.H_out_full
        else:
            fx, fy, cx, cy = (
                self.frame_reader.fx,
                self.frame_reader.fy,
                self.frame_reader.cx,
                self.frame_reader.cy,
            )
            W_out, H_out = self.frame_reader.W_out, self.frame_reader.H_out

        projection_matrix = getProjectionMatrix2(
            znear=0.01,
            zfar=100.0,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            W=W_out,
            H=H_out,
        ).transpose(0, 1)
        self.projection_matrix = projection_matrix.to(device=self.device)

        # Setup for uncertainty-aware mapping
        self.vis_uncertainty_online = False
        self.uncer_params = munchify(self.config["mapping"]["uncertainty_params"])
        self.uncertainty_aware = self.uncer_params["activate"]
        if self.uncertainty_aware:
            self.uncer_network = uncer_network
            self.uncer_optimizer = torch.optim.Adam(
                self.uncer_network.parameters(),
                lr=self.uncer_params["lr"],
                weight_decay=self.uncer_params["weight_decay"],
            )

            self.vis_uncertainty_online = self.uncer_params["vis_uncertainty_online"]

        # Setup queue object for gui communication
        self.q_main2vis = q_main2vis
        self.q_vis2main = q_vis2main
        self.pause = False
        
        # Video writer for online showcase video streaming
        self.showcase_video_writer = None
        
        self.cameras = {}
        self.is_kf = {}

    def run(self):
        """
        Trigger mapping process, get estimated pose and depth from tracking process,
        send continue signal to tracking process when the mapping of the current frame finishes.
        """
        import time
        overall_start = time.time()
        wait_time = 0.0

        # Initialize list to keep track of Keyframes
        # In short, for any idx "i",
        # self.video.timestamp[video_idx[i]] = self.frame_idxs[i]
        self.frame_idxs = []  # the indices of keyframes in the original frame sequence
        self.video_idxs = []  # keyframe numbering (I sometimes call it kf_idx)

        while True:
            if self.config['gui']:
                if self.q_vis2main.empty():
                    if self.pause:
                        continue
                else:
                    data_vis2main = self.q_vis2main.get()
                    self.pause = data_vis2main.flag_pause
                    if self.pause:
                        self.printer.print("You have paused the process", FontColor.MAPPER)
                        continue
                    else:
                        self.printer.print("You have resume the process", FontColor.MAPPER)

            wait_start = time.time()
            frame_info = self.pipe.recv()
            wait_time += (time.time() - wait_start)
            frame_idx, video_idx = frame_info["timestamp"], frame_info["video_idx"]
            is_init, is_finished = frame_info["just_initialized"], frame_info["end"]

            if is_finished:
                self.printer.print("Done with Mapping and Tracking", FontColor.MAPPER)
                break

            if self.verbose:
                self.printer.print(f"\nMapping Frame {frame_idx} ...", FontColor.MAPPER)

            if is_init:
                self.printer.print("Initializing the mapping", FontColor.MAPPER)
                self.initialize_mapper(video_idx)
                self.pipe.send("continue")
                continue

            viewpoint, invalid = self._get_viewpoint(video_idx, frame_idx)

            if invalid:
                # Only happens when not using metric depth for tracking regularization
                self.printer.print("WARNING: Too few valid pixels from droid depth", FontColor.MAPPER)
                self.is_kf[video_idx] = False
                self.pipe.send("continue")
                continue  # too few valid pixels from droid depth
            
            # Update the map if depth/pose of any keyframe has been updated
            self._update_keyframes_from_frontend()
            self.frame_idxs.append(frame_idx)
            self.video_idxs.append(video_idx)

            # We need to render from the current pose to obtain the "n_touched" variable
            # which is used later on
            render_pkg = render(
                viewpoint, self.gaussians, self.pipeline_params, self.background
            )
            curr_visibility = (render_pkg["n_touched"] > 0).long()

            # Always create kf
            self.cameras[video_idx] = viewpoint
            self.current_window, _ = self._add_to_window(
                video_idx,
                curr_visibility,
                self.occ_aware_visibility,
                self.current_window,
            )
            self.is_kf[video_idx] = True
            self.depth_dict[video_idx] = torch.tensor(viewpoint.depth).to(self.device)
            self.frame_count_log[video_idx] = 0

            self.gaussians.extend_from_pcd_seq(
                viewpoint, kf_id=video_idx, init=False, depthmap=viewpoint.depth
            )

            opt_params = []
            for cam_idx in range(len(self.current_window)):
                if self.current_window[cam_idx] == 0:
                    # Do not add first frame for exposure optimization
                    continue
                viewpoint = self.cameras[self.current_window[cam_idx]]
                opt_params.append(
                    {
                        "params": [viewpoint.exposure_a],
                        "lr": 0.01,
                        "name": "exposure_a_{}".format(viewpoint.uid),
                    }
                )
                opt_params.append(
                    {
                        "params": [viewpoint.exposure_b],
                        "lr": 0.01,
                        "name": "exposure_b_{}".format(viewpoint.uid),
                    }
                )
            self.keyframe_optimizers = torch.optim.Adam(opt_params)

            with Lock():
                if self.config['fast_mode']:
                    # We are in fast mode,
                    # update map and uncertainty MLP every 4 key frames
                    if video_idx % 4 == 0:
                        gaussian_split = self.map_opt_online(
                            self.current_window, iters=self.mapping_itr_num
                        )
                    else:
                        self._update_occ_aware_visibility(self.current_window)
                else:
                    gaussian_split = self.map_opt_online(
                        self.current_window, iters=self.mapping_itr_num
                    )

                if gaussian_split:
                    # do one more iteration after densify and prune
                    self.map_opt_online(self.current_window, iters=1)
            torch.cuda.empty_cache()

            if self.config['gui']:
                self._send_to_gui(video_idx)

            # (Online video streaming has been removed in favor of a single post-refine offline pass)

            self.pipe.send("continue")

        self.active_time = (time.time() - overall_start) - wait_time

    """
    Utility functions
    """

    def _set_hyperparams(self):
        self.cameras_extent = 6.0
        mapping_config = self.config["mapping"]

        self.init_itr_num = mapping_config["Training"]["init_itr_num"]
        self.init_gaussian_update = mapping_config["Training"]["init_gaussian_update"]
        self.init_gaussian_reset = mapping_config["Training"]["init_gaussian_reset"]
        self.init_gaussian_th = mapping_config["Training"]["init_gaussian_th"]
        self.init_gaussian_extent = (
            self.cameras_extent * mapping_config["Training"]["init_gaussian_extent"]
        )
        self.mapping_itr_num = mapping_config["Training"]["mapping_itr_num"]
        self.gaussian_update_every = mapping_config["Training"]["gaussian_update_every"]
        self.gaussian_update_offset = mapping_config["Training"][
            "gaussian_update_offset"
        ]
        self.gaussian_th = mapping_config["Training"]["gaussian_th"]
        self.gaussian_extent = (
            self.cameras_extent * mapping_config["Training"]["gaussian_extent"]
        )
        self.gaussian_reset = mapping_config["Training"]["gaussian_reset"]
        self.size_threshold = mapping_config["Training"]["size_threshold"]
        self.window_size = mapping_config["Training"]["window_size"]

        self.save_dir = self.config["data"]["output"] + "/" + self.config["scene"]

        self.deform_gaussians = self.config["mapping"]["deform_gaussians"]
        self.online_plotting = self.config["mapping"]["online_plotting"]

    def _get_viewpoint(self, video_idx: int, frame_idx: int) -> Tuple[Camera, bool]:
        """
        Create and initialize a Camera object for a given frame.

        Args:
            video_idx (int): Index in the video class (keyframe idx).
            frame_idx (int): Index in the original frame sequences.

        Returns:
            Tuple[Camera, bool]: Initialized Camera object and an invalid flag.
        """
        # Load color image based on resolution configuration
        if self.config["mapping"]["full_resolution"]:
            color = (
                self.frame_reader.get_color_full_resol(frame_idx)
                .to(self.device)
                .squeeze()
            )
            load_feature_suffix = "full"
        else:
            color = self.frame_reader.get_color(frame_idx).to(self.device).squeeze()
            load_feature_suffix = ""

        # Load metric depth
        metric_depth = load_metric_depth(frame_idx, self.save_dir).to(self.device)

        # Load features if uncertainty-aware
        if self.uncertainty_aware:
            features = load_img_feature(
                frame_idx, self.save_dir, suffix=load_feature_suffix
            ).to(self.device)
        else:
            features = None

        # Get estimated depth and camera pose
        est_depth, est_w2c, invalid = self.get_w2c_and_depth(
            video_idx, frame_idx, metric_depth
        )

        # Prepare data dictionary for Camera initialization
        camera_data = {
            "idx": video_idx,
            "gt_color": color,
            "est_depth": est_depth.cpu().numpy(),
            "est_pose": est_w2c,
            "features": features,
        }

        # Initialize Camera object
        viewpoint = Camera.init_from_dataset(
            self.frame_reader,
            camera_data,
            self.projection_matrix,
            full_resol=self.config["mapping"]["full_resolution"],
        )

        # Update camera pose and compute gradient mask
        # The Camera class is based on MonoGS and
        # init_from_dataset function only updates the ground truth pose
        viewpoint.update_RT(viewpoint.R_gt, viewpoint.T_gt)
        viewpoint.compute_grad_mask(self.config)

        return viewpoint, invalid

    def _update_keyframes_from_frontend(self):
        """
        Update keyframe information based on the latest frontend data.
        This includes updating camera poses, depths, and mapping points (deform gaussians)
        for all keyframes.
        """
        for keyframe_idx, frame_idx in zip(self.video_idxs, self.frame_idxs):
            # Get updated pose and depth
            if self.video.metric_depth_reg:
                c2w_updated = self.video.get_pose(keyframe_idx, self.device)
                w2c_updated = torch.linalg.inv(c2w_updated)
                depth_updated = None
                invalid = False
            else:
                metric_depth = load_metric_depth(frame_idx, self.save_dir).to(
                    self.device
                )
                depth_updated, w2c_updated, invalid = self.get_w2c_and_depth(
                    keyframe_idx, frame_idx, metric_depth
                )

            # Get old pose
            w2c_old = torch.eye(4, device=self.device)
            w2c_old[:3, :3] = self.cameras[keyframe_idx].R
            w2c_old[:3, 3] = self.cameras[keyframe_idx].T

            pose_unchanged = torch.allclose(w2c_old, w2c_updated, atol=1e-6)
            if pose_unchanged and depth_updated is None:
                continue

            # Update camera
            self.cameras[keyframe_idx].update_RT(
                w2c_updated[:3, :3], w2c_updated[:3, 3]
            )
            if depth_updated is not None:
                self.cameras[keyframe_idx].depth = depth_updated.cpu().numpy()
                self.depth_dict[keyframe_idx] = depth_updated

            # Update viewpoint if it exists
            if self.is_kf[keyframe_idx]:
                self.cameras[keyframe_idx].update_RT(
                    w2c_updated[:3, :3], w2c_updated[:3, 3]
                )
                if depth_updated is not None:
                    self.cameras[keyframe_idx].depth = depth_updated.cpu().numpy()

            # Update mapping parameters
            if self.deform_gaussians and self.is_kf[keyframe_idx]:
                if invalid or depth_updated is None:
                    self._update_mapping_points(
                        keyframe_idx,
                        w2c_updated,
                        w2c_old,
                        depth_updated,
                        self.depth_dict[keyframe_idx],
                        method="rigid",
                    )
                else:
                    self._update_mapping_points(
                        keyframe_idx,
                        w2c_updated,
                        w2c_old,
                        depth_updated,
                        self.depth_dict[keyframe_idx],
                    )

    def _update_mapping_points(
        self, frame_idx, w2c, w2c_old, depth, depth_old, method=None
    ):
        """Refer to splat-slam"""
        if method == "rigid":
            # just move the points according to their SE(3) transformation without updating depth
            frame_idxs = (
                self.gaussians.unique_kfIDs
            )  # idx which anchored the set of points
            frame_mask = frame_idxs == frame_idx  # global variable
            if frame_mask.sum() == 0:
                return
            # Retrieve current set of points to be deformed
            # But first we need to retrieve all mean locations and clone them
            means = self.gaussians.get_xyz.detach()
            # Then move the points to their new location according to the new pose
            # The global transformation can be computed by composing the old pose
            # with the new pose
            transformation = torch.linalg.inv(torch.linalg.inv(w2c_old) @ w2c)
            pix_ones = torch.ones(frame_mask.sum(), 1).cuda().float()
            pts4 = torch.cat((means[frame_mask], pix_ones), dim=1)
            means[frame_mask] = (transformation @ pts4.T).T[:, :3]
            # put the new means back to the optimizer
            self.gaussians._xyz = self.gaussians.replace_tensor_to_optimizer(
                means, "xyz"
            )["xyz"]
            # transform the corresponding rotation matrices
            rots = self.gaussians.get_rotation.detach()
            # Convert transformation to quaternion
            transformation = rotation_matrix_to_quaternion(transformation.unsqueeze(0))
            rots[frame_mask] = quaternion_multiply(
                transformation.expand_as(rots[frame_mask]), rots[frame_mask]
            )

            with torch.no_grad():
                self.gaussians._rotation = self.gaussians.replace_tensor_to_optimizer(
                    rots, "rotation"
                )["rotation"]
        else:
            # Update pose and depth by projecting points into the pixel space to find updated correspondences.
            # This strategy also adjusts the scale of the gaussians to account for the distance change from the camera
            depth = depth.to(self.device)
            frame_idxs = (
                self.gaussians.unique_kfIDs
            )  # idx which anchored the set of points
            frame_mask = frame_idxs == frame_idx  # global variable
            if frame_mask.sum() == 0:
                return

            # Retrieve current set of points to be deformed
            means = self.gaussians.get_xyz.detach()[frame_mask]

            # Project the current means into the old camera to get the pixel locations
            pix_ones = torch.ones(means.shape[0], 1).cuda().float()
            pts4 = torch.cat((means, pix_ones), dim=1)
            pixel_locations = (self.intrinsics @ (w2c_old @ pts4.T)[:3, :]).T
            pixel_locations[:, 0] /= pixel_locations[:, 2]
            pixel_locations[:, 1] /= pixel_locations[:, 2]
            pixel_locations = pixel_locations[:, :2].long()
            height, width = depth.shape
            # Some pixels may project outside the viewing frustum.
            # Assign these pixels the depth of the closest border pixel
            pixel_locations[:, 0] = torch.clamp(
                pixel_locations[:, 0], min=0, max=width - 1
            )
            pixel_locations[:, 1] = torch.clamp(
                pixel_locations[:, 1], min=0, max=height - 1
            )

            # Extract the depth at those pixel locations from the new depth
            depth = depth[pixel_locations[:, 1], pixel_locations[:, 0]]
            depth_old = depth_old[pixel_locations[:, 1], pixel_locations[:, 0]]
            # Next, we can either move the points to the new pose and then adjust the
            # depth or the other way around.
            # Lets adjust the depth per point first
            # First we need to transform the global means into the old camera frame
            pix_ones = torch.ones(frame_mask.sum(), 1).cuda().float()
            pts4 = torch.cat((means, pix_ones), dim=1)
            means_cam = (w2c_old @ pts4.T).T[:, :3]

            rescale_scale = (1 + 1 / (means_cam[:, 2]) * (depth - depth_old)).unsqueeze(
                -1
            )  # shift
            # account for 0 depth values - then just do rigid deformation
            rigid_mask = torch.logical_or(depth == 0, depth_old == 0)
            rescale_scale[rigid_mask] = 1
            if (rescale_scale <= 0.0).sum() > 0:
                rescale_scale[rescale_scale <= 0.0] = 1

            rescale_mean = rescale_scale.repeat(1, 3)
            means_cam = rescale_mean * means_cam

            # Transform back means_cam to the world space
            pts4 = torch.cat((means_cam, pix_ones), dim=1)
            means = (torch.linalg.inv(w2c_old) @ pts4.T).T[:, :3]

            # Then move the points to their new location according to the new pose
            # The global transformation can be computed by composing the old pose
            # with the new pose
            transformation = torch.linalg.inv(torch.linalg.inv(w2c_old) @ w2c)
            pts4 = torch.cat((means, pix_ones), dim=1)
            means = (transformation @ pts4.T).T[:, :3]

            # reassign the new means of the frame mask to the self.gaussian object
            global_means = self.gaussians.get_xyz.detach()
            global_means[frame_mask] = means
            # print("mean nans: ", global_means.isnan().sum()/global_means.numel())
            self.gaussians._xyz = self.gaussians.replace_tensor_to_optimizer(
                global_means, "xyz"
            )["xyz"]

            # update the rotation of the gaussians
            rots = self.gaussians.get_rotation.detach()
            # Convert transformation to quaternion
            transformation = rotation_matrix_to_quaternion(transformation.unsqueeze(0))
            rots[frame_mask] = quaternion_multiply(
                transformation.expand_as(rots[frame_mask]), rots[frame_mask]
            )
            self.gaussians._rotation = self.gaussians.replace_tensor_to_optimizer(
                rots, "rotation"
            )["rotation"]

            # Update the scale of the Gaussians
            scales = self.gaussians._scaling.detach()
            scales[frame_mask] = scales[frame_mask] + torch.log(rescale_scale)
            self.gaussians._scaling = self.gaussians.replace_tensor_to_optimizer(
                scales, "scaling"
            )["scaling"]

    def _update_occ_aware_visibility(self, current_window):
        self.occ_aware_visibility = {}
        for kf_idx in current_window:
            viewpoint = self.cameras[kf_idx]
            render_pkg = render(
                viewpoint,
                self.gaussians,
                self.pipeline_params,
                self.background,
            )
            self.occ_aware_visibility[kf_idx] = (
                render_pkg["n_touched"] > 0
            ).long()

    def get_w2c_and_depth(self, video_idx, idx, mono_depth, print_info=False):
        est_frontend_depth, valid_depth_mask, c2w = self.video.get_depth_and_pose(
            video_idx, self.device
        )
        c2w = c2w.to(self.device)
        w2c = torch.linalg.inv(c2w)

        if self.video.metric_depth_reg:
            return est_frontend_depth, w2c, False

        # The following is only useful when no metric depth used for tracking regularization
        # Code is from Splat-SLAM
        if print_info:
            self.printer.print(
                f"valid depth number: {valid_depth_mask.sum().item()}, "
                f"valid depth ratio: {(valid_depth_mask.sum()/(valid_depth_mask.shape[0]*valid_depth_mask.shape[1])).item()}",
                FontColor.MAPPER
            )

        if valid_depth_mask.sum() < 100:
            invalid = True
            self.printer.print(
                f"Skip mapping frame {idx} at video idx {video_idx} because of not enough valid depth ({valid_depth_mask.sum()}).", FontColor.MAPPER
            )
        else:
            invalid = False

        est_frontend_depth[~valid_depth_mask] = 0
        if not invalid:
            mono_depth[mono_depth > 4 * mono_depth.mean()] = 0
            mono_depth = mono_depth.cpu().numpy()
            binary_image = (mono_depth > 0).astype(int)
            # Add padding around the binary_image to protect the borders
            iterations = 5
            padded_binary_image = np.pad(
                binary_image, pad_width=iterations, mode="constant", constant_values=1
            )
            structure = np.ones((3, 3), dtype=int)
            # Apply binary erosion with padding
            eroded_padded_image = binary_erosion(
                padded_binary_image, structure=structure, iterations=iterations
            )
            # Remove padding after erosion
            eroded_image = eroded_padded_image[
                iterations:-iterations, iterations:-iterations
            ]
            # set mono depth to zero at mask
            mono_depth[eroded_image == 0] = 0

            if (mono_depth == 0).sum() > 0:
                mono_depth = torch.from_numpy(
                    cv2.inpaint(
                        mono_depth,
                        (mono_depth == 0).astype(np.uint8),
                        inpaintRadius=3,
                        flags=cv2.INPAINT_NS,
                    )
                ).to(self.device)
            else:
                mono_depth = torch.from_numpy(mono_depth).to(self.device)

            valid_mask = (
                torch.from_numpy(eroded_image).to(self.device) * valid_depth_mask
            )  # new

            cur_wq = self.video.get_depth_scale_and_shift(
                video_idx, mono_depth, est_frontend_depth, valid_mask
            )
            mono_depth_wq = mono_depth * cur_wq[0] + cur_wq[1]

            est_frontend_depth[~valid_depth_mask] = mono_depth_wq[~valid_depth_mask]

        return est_frontend_depth, w2c, invalid

    def _add_to_window(
        self, cur_frame_idx, cur_frame_visibility_filter, occ_aware_visibility, window
    ):
        """Refer to MonoGS"""
        N_dont_touch = 2
        window = [cur_frame_idx] + window
        # remove frames which has little overlap with the current frame
        curr_frame = self.cameras[cur_frame_idx]
        to_remove = []
        removed_frame = None
        for i in range(N_dont_touch, len(window)):
            kf_idx = window[i]
            # szymkiewicz–simpson coefficient
            intersection = torch.logical_and(
                cur_frame_visibility_filter, occ_aware_visibility[kf_idx]
            ).count_nonzero()
            denom = min(
                cur_frame_visibility_filter.count_nonzero(),
                occ_aware_visibility[kf_idx].count_nonzero(),
            )
            point_ratio_2 = intersection / denom
            cut_off = (
                self.config["mapping"]["Training"]["kf_cutoff"]
                if "kf_cutoff" in self.config["mapping"]["Training"]
                else 0.4
            )
            if point_ratio_2 <= cut_off:
                to_remove.append(kf_idx)

        if to_remove:
            window.remove(to_remove[-1])
            removed_frame = to_remove[-1]
        kf_0_WC = torch.linalg.inv(getWorld2View2(curr_frame.R, curr_frame.T))

        if len(window) > self.window_size:
            # we need to find the keyframe to remove...
            inv_dist = []
            for i in range(N_dont_touch, len(window)):
                inv_dists = []
                kf_i_idx = window[i]
                kf_i = self.cameras[kf_i_idx]
                kf_i_CW = getWorld2View2(kf_i.R, kf_i.T)
                for j in range(N_dont_touch, len(window)):
                    if i == j:
                        continue
                    kf_j_idx = window[j]
                    kf_j = self.cameras[kf_j_idx]
                    kf_j_WC = torch.linalg.inv(getWorld2View2(kf_j.R, kf_j.T))
                    T_CiCj = kf_i_CW @ kf_j_WC
                    inv_dists.append(1.0 / (torch.norm(T_CiCj[0:3, 3]) + 1e-6).item())
                T_CiC0 = kf_i_CW @ kf_0_WC
                k = torch.sqrt(torch.norm(T_CiC0[0:3, 3])).item()
                inv_dist.append(k * sum(inv_dists))

            idx = np.argmax(inv_dist)
            removed_frame = window[N_dont_touch + idx]
            window.remove(removed_frame)

        return window, removed_frame
    
    def _send_to_gui(self, video_idx):
        """Send data to the GUI for visualization.
        """
        viewpoint = self.cameras[video_idx]
        keyframes = [self.cameras[kf_idx] for kf_idx in self.current_window]
        uncertainty_map = self.get_viewpoint_uncertainty_no_grad(viewpoint)
        uncertainty_map = uncertainty_map.cpu().squeeze(0).numpy()
        
        current_window_dict = {}
        current_window_dict[self.current_window[0]] = self.current_window[1:]
        keyframes = [self.cameras[kf_idx] for kf_idx in self.current_window]
        self.q_main2vis.put(
            gui_utils.GaussianPacket(
                current_frame=viewpoint,
                gaussians=self.gaussians,
                gtcolor=viewpoint.original_image.squeeze(),
                gtdepth=viewpoint.depth,
                keyframes=keyframes,
                kf_window=current_window_dict,
                uncertainty=uncertainty_map,
            )
        )


    def initialize_mapper(self, cur_video_idx):
        self.printer.print("Resetting the mapper", FontColor.MAPPER)

        self.iteration_count = 0
        self.iterations_after_densify_or_reset = 0
        self.occ_aware_visibility = {}
        self.frame_count_log = {}
        self.current_window = []
        self.keyframe_optimizers = None

        # Keys are video_idx and value is boolean.
        # This is only useful in ablation study of no depth-regularization
        self.is_kf = {}

        # Create dictionary which stores the depth maps from the previous iteration
        # This depth is used during map deformation if we have missing pixels
        self.depth_dict = {}

        # Dictionary of Camera objects at the frame index
        # self.cameras contains all cameras.
        self.cameras = {}

        # remove all gaussians
        self.gaussians.prune_points(self.gaussians.unique_kfIDs >= 0)

        opt_params = []

        for video_idx in range(cur_video_idx + 1):
            frame_idx = int(self.video.timestamp[video_idx])
            self.frame_idxs.append(frame_idx)
            self.video_idxs.append(video_idx)

            viewpoint, invalid = self._get_viewpoint(video_idx, frame_idx)
            # Dictionary of Camera objects at the frame index
            self.cameras[video_idx] = viewpoint

            if invalid:
                # Only happens when not using metric depth for tracking regularization
                self.printer.print("WARNING: Too few valid pixels from droid depth", FontColor.MAPPER)
                self.is_kf[video_idx] = False
                continue  # too few valid pixels from droid depth

            # update the dictionaries
            self.depth_dict[video_idx] = torch.tensor(viewpoint.depth).to(self.device)
            self.is_kf[video_idx] = True
            self.frame_count_log[video_idx] = 0

            self.gaussians.extend_from_pcd_seq(
                viewpoint, kf_id=video_idx, init=True, depthmap=viewpoint.depth
            )

            self.current_window.append(video_idx)

            # Do not add first frame for exposure optimization
            if video_idx != 0:
                opt_params.append(
                    {
                        "params": [viewpoint.exposure_a],
                        "lr": 0.01,
                        "name": "exposure_a_{}".format(viewpoint.uid),
                    }
                )
                opt_params.append(
                    {
                        "params": [viewpoint.exposure_b],
                        "lr": 0.01,
                        "name": "exposure_b_{}".format(viewpoint.uid),
                    }
                )
        self.keyframe_optimizers = torch.optim.Adam(opt_params)

        self.initialize_map_opt()
        # Only keep the recent <self.window_size> number of keyframes in the window
        self.current_window = self.current_window[-self.window_size :]

        if self.config['gui']:
            self._send_to_gui(cur_video_idx)

    def refine_pose_non_key_frame(
        self, frame_idx: int, w2c_init: torch.Tensor, features: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Optimize the pose for a non-key frame.

        Args:
            frame_idx (int): Camera index.
            w2c_init (torch.Tensor): Initial world-to-camera transformation.
            features (torch.Tensor, optional): Image features for uncertainty estimation.

        Returns:
            torch.Tensor: Refined world-to-camera transformation.
        """
        # We always use the downsampled image for tracking.
        # Full resolution only for the mapping even if it's activated.
        color = self.frame_reader.get_color(frame_idx).to(self.device).squeeze()

        data = {
            "idx": frame_idx,
            "gt_color": color.squeeze(),
            "est_depth": None,
            "est_pose": w2c_init,
            "features": features,
        }

        # Using uncertainty only when uncertainty-aware tracking is activated
        if self.video.uncertainty_aware:
            with torch.no_grad():
                uncer = self.uncer_network(features.to(color.device))
                uncer = torch.clip(uncer, min=0.1) + 1e-3
                uncer_resized = F.interpolate(
                    uncer.unsqueeze(0).unsqueeze(0),
                    size=color.shape[-2:],
                    mode="bilinear",
                ).squeeze()
                data_rate = 1 + 1 * map_utils.compute_bias_factor(
                    self.config["mapping"]["uncertainty_params"]["train_frac_fix"], 0.8
                )
                uncer_resized = (uncer_resized - 0.1) * data_rate + 0.1
        else:
            uncer_resized = None

        viewpoint = Camera.init_from_dataset(
            self.frame_reader,
            data,
            self.projection_matrix,
        )
        viewpoint.compute_grad_mask(self.config)
        viewpoint.update_RT(viewpoint.R_gt, viewpoint.T_gt)

        opt_params = [
            {
                "params": [viewpoint.cam_rot_delta],
                "lr": self.config["mapping"]["Training"]["lr"]["cam_rot_delta"],
                "name": f"rot_{viewpoint.uid}",
            },
            {
                "params": [viewpoint.cam_trans_delta],
                "lr": self.config["mapping"]["Training"]["lr"]["cam_trans_delta"],
                "name": f"trans_{viewpoint.uid}",
            },
            {
                "params": [viewpoint.exposure_a],
                "lr": 0.01,
                "name": f"exposure_a_{viewpoint.uid}",
            },
            {
                "params": [viewpoint.exposure_b],
                "lr": 0.01,
                "name": f"exposure_b_{viewpoint.uid}",
            },
        ]

        pose_optimizer = torch.optim.Adam(opt_params)
        tracking_itr_num = 100  # This number is taken from monoGS
        for _ in range(tracking_itr_num):
            render_pkg = render(
                viewpoint, self.gaussians, self.pipeline_params, self.background
            )
            image, depth, opacity = (
                render_pkg["render"],
                render_pkg["depth"],
                render_pkg["opacity"],
            )
            pose_optimizer.zero_grad()
            loss_tracking = get_loss_tracking(
                self.config["mapping"],
                image,
                depth,
                opacity,
                viewpoint,
                uncertainty=uncer_resized,
            )
            loss_tracking.backward()

            with torch.no_grad():
                pose_optimizer.step()
                converged = update_pose(viewpoint)

            if converged:
                break

        w2c_refined = torch.eye(4, device=viewpoint.R.device)
        w2c_refined[:3, :3] = viewpoint.R
        w2c_refined[:3, 3] = viewpoint.T

        return w2c_refined

    """
    Map Optimization functions (init, online, final_refine)
    """
    def initialize_map_opt(self):
        viewpoint_stack = []
        viewpoint_id_stack = []
        for kf_idx in self.current_window:
            viewpoint = self.cameras[kf_idx]
            viewpoint_stack.append(viewpoint)
            viewpoint_id_stack.append(kf_idx)

        for mapping_iteration in range(self.init_itr_num):
            self.iteration_count += 1
            self.iterations_after_densify_or_reset += 1
            # randomly select a viewpoint from the first K keyframes
            cam_idx = np.random.choice(range(len(viewpoint_stack)))
            viewpoint = viewpoint_stack[cam_idx]
            kf_idx = viewpoint_id_stack[cam_idx]

            render_pkg = render(
                viewpoint, self.gaussians, self.pipeline_params, self.background
            )
            (
                image,
                viewspace_point_tensor,
                visibility_filter,
                radii,
                depth,
                opacity,
                n_touched,
            ) = (
                render_pkg["render"],
                render_pkg["viewspace_points"],
                render_pkg["visibility_filter"],
                render_pkg["radii"],
                render_pkg["depth"],
                render_pkg["opacity"],
                render_pkg["n_touched"],
            )
            if not self.uncertainty_aware:
                loss_init = get_loss_mapping(
                    self.config["mapping"],
                    image,
                    depth,
                    viewpoint,
                    opacity,
                    initialization=True,
                )
            else:
                train_frac = self.uncer_params["train_frac_fix"]
                ssim_frac = self.uncer_params["train_frac_fix"]
                if self.config["mapping"]["full_resolution"]:
                    depth = F.interpolate(
                        depth.unsqueeze(0), viewpoint.depth.shape, mode="bicubic"
                    ).squeeze(0)
                current_uncertainty, loss_init = get_loss_mapping_uncertainty(
                    self.config["mapping"],
                    image,
                    depth,
                    viewpoint,
                    opacity,
                    self.uncer_network,
                    train_frac,
                    ssim_frac,
                    initialization=True,
                )

                stride = self.config["mapping"]["uncertainty_params"]["reg_stride"]
                feature_buffer = [
                    viewpoint.features[::stride, ::stride].to(device=image.device),
                ]
                uncer_buffer = [
                    current_uncertainty[::stride, ::stride].unsqueeze(-1),
                ]
                loss_init += self.config["mapping"]["uncertainty_params"][
                    "reg_mult"
                ] * map_utils.compute_dino_regularization_loss(
                    uncer_buffer, feature_buffer
                )

            scaling = self.gaussians.get_scaling
            isotropic_loss = torch.abs(scaling - scaling.mean(dim=1).view(-1, 1))
            loss_init += 10 * isotropic_loss.mean()

            loss_init.backward()

            with torch.no_grad():
                self.gaussians.max_radii2D[visibility_filter] = torch.max(
                    self.gaussians.max_radii2D[visibility_filter],
                    radii[visibility_filter],
                )
                self.gaussians.add_densification_stats(
                    viewspace_point_tensor, visibility_filter
                )
                if mapping_iteration % self.init_gaussian_update == 0:
                    self.gaussians.densify_and_prune(
                        self.opt_params.densify_grad_threshold,
                        self.init_gaussian_th,
                        self.init_gaussian_extent,
                        None,
                    )
                    self.iterations_after_densify_or_reset = 0

                if self.iteration_count == self.init_gaussian_reset:
                    self.gaussians.reset_opacity()
                    self.iterations_after_densify_or_reset = 0

                self.gaussians.optimizer.step()
                self.gaussians.optimizer.zero_grad(set_to_none=True)
                self.gaussians.update_learning_rate(self.iteration_count)
                self.keyframe_optimizers.step()
                self.keyframe_optimizers.zero_grad(set_to_none=True)
                if self.uncertainty_aware:
                    self.uncer_optimizer.step()
                    self.uncer_optimizer.zero_grad()

                self.frame_count_log[kf_idx] += 1

            self.occ_aware_visibility[kf_idx] = (n_touched > 0).long()
        self.printer.print("Initialized map", FontColor.MAPPER)

        # online plotting
        if self.online_plotting:
            plot_dir = self.save_dir + "/online_plots"
            suffix = "_init"
            for cur_idx in self.current_window:
                self.save_fig_everything(cur_idx, plot_dir, suffix)

        return render_pkg

    def map_opt_online(self, current_window, iters=1):
        if len(current_window) == 0:
            raise ValueError("No keyframes in the current window")

        # Online plot before optimization
        cur_idx = current_window[np.array(current_window).argmax()]
        if self.online_plotting:
            plot_dir = self.save_dir + "/online_plots"
            suffix = "_before_opt"
            self.save_fig_everything(cur_idx, plot_dir, suffix)

        viewpoint_stack, viewpoint_kf_idx_stack = [], []
        for kf_idx, viewpoint in self.cameras.items():
            if self.is_kf[kf_idx]:
                viewpoint_stack.append(viewpoint)
                viewpoint_kf_idx_stack.append(kf_idx)

        # We set the current frame to be chosen by prob at least 50%
        # and the rest frame evenly distribute the remaining prob
        cur_window_prob = 0.5
        prob = np.full(
            len(viewpoint_stack),
            (1 - cur_window_prob)
            * iters
            / (len(viewpoint_stack) - len(current_window)),
        )
        assert viewpoint_kf_idx_stack[-1] == cur_idx
        if len(current_window) <= len(viewpoint_stack) / 2.0:
            for view_idx in range(len(viewpoint_kf_idx_stack)):
                kf_idx = viewpoint_kf_idx_stack[view_idx]
                if kf_idx in current_window:
                    prob[view_idx] = cur_window_prob * iters / (len(current_window))
        prob /= prob.sum()

        for cur_iter in range(iters):
            self.iteration_count += 1
            self.iterations_after_densify_or_reset += 1

            loss_mapping = 0

            cam_idx = np.random.choice(np.arange(len(viewpoint_stack)), p=prob)
            viewpoint = viewpoint_stack[cam_idx]
            render_pkg = render(
                viewpoint, self.gaussians, self.pipeline_params, self.background
            )
            (
                image,
                viewspace_point_tensor,
                visibility_filter,
                radii,
                depth,
                opacity,
                n_touched,
            ) = (
                render_pkg["render"],
                render_pkg["viewspace_points"],
                render_pkg["visibility_filter"],
                render_pkg["radii"],
                render_pkg["depth"],
                render_pkg["opacity"],
                render_pkg["n_touched"],
            )

            if self.config["mapping"]["full_resolution"]:
                depth = F.interpolate(
                    depth.unsqueeze(0), viewpoint.depth.shape, mode="bicubic"
                ).squeeze(0)
            if not self.uncertainty_aware:
                loss_mapping += get_loss_mapping(
                    self.config["mapping"], image, depth, viewpoint, opacity
                )
            else:
                train_frac = self.uncer_params["train_frac_fix"]
                ssim_frac = self.uncer_params["train_frac_fix"]

                (
                    current_uncertainty,
                    current_loss_mapping,
                ) = get_loss_mapping_uncertainty(
                    self.config["mapping"],
                    (torch.exp(viewpoint.exposure_a)) * image + viewpoint.exposure_b,
                    depth,
                    viewpoint,
                    opacity,
                    self.uncer_network,
                    train_frac,
                    ssim_frac,
                    freeze_uncertainty_loss=self.iterations_after_densify_or_reset < 20,
                )
                loss_mapping += current_loss_mapping

                # Dino_regularization loss
                if self.iterations_after_densify_or_reset >= 20:
                    stride = self.config["mapping"]["uncertainty_params"]["reg_stride"]
                    reg_multi = self.config["mapping"]["uncertainty_params"]["reg_mult"]

                    viewpoint = viewpoint_stack[cam_idx]
                    feature_buffer = [
                        viewpoint_stack[reg_cam_idx].features.to(device=image.device)
                        for reg_cam_idx in range(
                            max(0, cam_idx - 2), min(len(viewpoint_stack), cam_idx + 3)
                        )
                    ]
                    feat_dim = feature_buffer[0].shape[-1]
                    feature_buffer = torch.stack(feature_buffer).view(-1, feat_dim)
                    num_samples = feature_buffer.shape[0] // (stride ** 4)
                    sampled_feature = feature_buffer[
                        torch.randperm(feature_buffer.shape[0])[:num_samples]
                    ].unsqueeze(0)
                    sampled_uncer = self.uncer_network(sampled_feature)
                    loss_mapping += (
                        reg_multi
                        * map_utils.compute_dino_regularization_loss(
                            sampled_uncer, sampled_feature
                        )
                    )

            scaling = self.gaussians.get_scaling
            isotropic_loss = torch.abs(scaling - scaling.mean(dim=1).view(-1, 1))
            loss_mapping += 10 * isotropic_loss.mean()

            loss_mapping.backward()
            gaussian_split = False
            # Deinsifying / Pruning Gaussians
            with torch.no_grad():
                if cur_iter == iters - 1:
                    self._update_occ_aware_visibility(current_window)

                self.gaussians.max_radii2D[visibility_filter] = torch.max(
                    self.gaussians.max_radii2D[visibility_filter],
                    radii[visibility_filter],
                )
                self.gaussians.add_densification_stats(
                    viewspace_point_tensor, visibility_filter
                )

                update_gaussian = (
                    self.iteration_count % self.gaussian_update_every
                    == self.gaussian_update_offset
                )
                if update_gaussian:
                    self.gaussians.densify_and_prune(
                        self.opt_params.densify_grad_threshold,
                        self.gaussian_th,
                        self.gaussian_extent,
                        self.size_threshold,
                    )
                    gaussian_split = True
                    self.iterations_after_densify_or_reset = 0
                    self.printer.print("Densify and prune the Gaussians", FontColor.MAPPER)

                ## Opacity reset
                if (self.iteration_count % self.gaussian_reset) == 0 and (
                    not update_gaussian
                ):
                    self.printer.print(
                        "Resetting the opacity of non-visible Gaussians",
                        FontColor.MAPPER,
                    )
                    self.gaussians.reset_opacity_nonvisible([visibility_filter])
                    gaussian_split = True
                    self.iterations_after_densify_or_reset = 0

                self.gaussians.optimizer.step()
                self.gaussians.optimizer.zero_grad(set_to_none=True)
                self.gaussians.update_learning_rate(self.iteration_count)
                self.keyframe_optimizers.step()
                self.keyframe_optimizers.zero_grad(set_to_none=True)
                if self.uncertainty_aware:
                    self.uncer_optimizer.step()
                    self.uncer_optimizer.zero_grad()

            self.frame_count_log[viewpoint_kf_idx_stack[cam_idx]] += 1

        # Online plotting
        if self.online_plotting:
            plot_dir = self.save_dir + "/online_plots"
            suffix = "_after_opt"
            self.save_fig_everything(cur_idx, plot_dir, suffix)

        # online plot the uncertainty mask
        if self.vis_uncertainty_online:
            self._vis_uncertainty_mask_all()
        return gaussian_split

    def final_refine(self, iters=26000):
        if not hasattr(self, 'cameras') or len(self.cameras) == 0:
            self.printer.print("WARNING: Mapper has no cameras. Skipping final refine.", FontColor.MAPPER)
            return

        self.printer.print("Starting final refinement", FontColor.MAPPER)

        # Do final update of depths and poses
        self._update_keyframes_from_frontend()

        random_viewpoint_stack, random_viewpoint_kf_idx_stack = [], []
        for kf_idx, viewpoint in self.cameras.items():
            if self.is_kf[kf_idx]:
                random_viewpoint_stack.append(viewpoint)
                random_viewpoint_kf_idx_stack.append(kf_idx)

        for _ in tqdm(range(iters)):
            self.iteration_count += 1
            self.iterations_after_densify_or_reset += 1

            loss_mapping = 0
            viewspace_point_tensor_acm = []
            visibility_filter_acm = []
            radii_acm = []
            n_touched_acm = []

            uncer_buffer, feature_buffer = [], []

            rand_idx = np.random.choice(range(len(random_viewpoint_stack)))
            random_viewpoint_kf_idxs = []

            viewpoint = random_viewpoint_stack[rand_idx]
            random_viewpoint_kf_idxs.append(random_viewpoint_kf_idx_stack[rand_idx])
            render_pkg = render(
                viewpoint, self.gaussians, self.pipeline_params, self.background
            )
            (
                image,
                viewspace_point_tensor,
                visibility_filter,
                radii,
                depth,
                opacity,
                n_touched,
            ) = (
                render_pkg["render"],
                render_pkg["viewspace_points"],
                render_pkg["visibility_filter"],
                render_pkg["radii"],
                render_pkg["depth"],
                render_pkg["opacity"],
                render_pkg["n_touched"],
            )
            if self.config["mapping"]["full_resolution"]:
                depth = F.interpolate(
                    depth.unsqueeze(0), viewpoint.depth.shape, mode="bicubic"
                ).squeeze(0)
            if not self.uncertainty_aware:
                loss_mapping += get_loss_mapping(
                    self.config["mapping"], image, depth, viewpoint, opacity
                )
            else:
                train_frac = self.uncer_params["train_frac_fix"]
                ssim_frac = self.uncer_params["train_frac_fix"]

                (
                    current_uncertainty,
                    loss_mapping_this_frame,
                ) = get_loss_mapping_uncertainty(
                    self.config["mapping"],
                    image,
                    depth,
                    viewpoint,
                    opacity,
                    self.uncer_network,
                    train_frac,
                    ssim_frac,
                    freeze_uncertainty_loss=self.iterations_after_densify_or_reset
                    < 200,
                )
                loss_mapping += loss_mapping_this_frame

                stride = self.config["mapping"]["uncertainty_params"]["reg_stride"]
                uncer_buffer.append(
                    current_uncertainty[::stride, ::stride].unsqueeze(-1)
                )
                feature_buffer.append(
                    viewpoint.features[::stride, ::stride].to(device=image.device)
                )

            if self.uncertainty_aware and self.iterations_after_densify_or_reset >= 200:
                stride = self.config["mapping"]["uncertainty_params"]["reg_stride"]
                reg_multi = self.config["mapping"]["uncertainty_params"]["reg_mult"]
                viewpoint = random_viewpoint_stack[rand_idx]
                feature_buffer = [
                    random_viewpoint_stack[reg_cam_idx].features.to(device=image.device)
                    for reg_cam_idx in range(
                        max(0, rand_idx - 2),
                        min(len(random_viewpoint_stack), rand_idx + 3),
                    )
                ]
                feat_dim = feature_buffer[0].shape[-1]
                feature_buffer = torch.stack(feature_buffer).view(-1, feat_dim)
                num_samples = feature_buffer.shape[0] // (stride ** 4)
                sampled_feature = feature_buffer[
                    torch.randperm(feature_buffer.shape[0])[:num_samples]
                ].unsqueeze(0)
                sampled_uncer = self.uncer_network(sampled_feature)
                loss_mapping += reg_multi * map_utils.compute_dino_regularization_loss(
                    sampled_uncer, sampled_feature
                )

            viewspace_point_tensor_acm.append(viewspace_point_tensor)
            visibility_filter_acm.append(visibility_filter)
            radii_acm.append(radii)
            n_touched_acm.append(n_touched)

            scaling = self.gaussians.get_scaling
            isotropic_loss = torch.abs(scaling - scaling.mean(dim=1).view(-1, 1))
            loss_mapping += 10 * isotropic_loss.mean()
            loss_mapping.backward()

            with torch.no_grad():
                self.gaussians.optimizer.step()
                self.gaussians.optimizer.zero_grad(set_to_none=True)
                self.gaussians.update_learning_rate(self.iteration_count)
                # Optimize the exposure compensation
                self.keyframe_optimizers.step()
                self.keyframe_optimizers.zero_grad(set_to_none=True)
                if self.uncertainty_aware:
                    self.uncer_optimizer.step()
                    self.uncer_optimizer.zero_grad()

            for kf_idx in random_viewpoint_kf_idxs:
                self.frame_count_log[kf_idx] += 1

        if self.vis_uncertainty_online:
            self._vis_uncertainty_mask_all(is_final=True)
        
        if self.config['gui']:
            self._send_to_gui(self.current_window[np.array(self.current_window).argmax()])

        self.printer.print("Final refinement done", FontColor.MAPPER)

    """
    Viusalization functions
    """

    @torch.no_grad()
    def _get_uncertainty_ssim_loss_vis(
        self, gt_image: torch.Tensor, rendered_img: torch.Tensor, opacity: torch.Tensor
    ) -> torch.Tensor:
        """
        Calculates and visualizes the SSIM-based uncertainty loss.
        Note that this is the Nerf-on-the-go version of SSIM. Only use this for visualization.

        Parameters:
        - gt_image (torch.Tensor): Ground truth image.
        - rendered_img (torch.Tensor): Rendered image from the model.
        - opacity (torch.Tensor): Opacity values for the rendered image.

        Returns:
        - torch.Tensor: Nerf-on-the-go version of SSIM-based uncertainty loss map (scaled).
        """
        ssim_frac = self.uncer_params["train_frac_fix"]
        l, c, s = map_utils.compute_ssim_components(
            gt_image,
            rendered_img,
            window_size=self.config["mapping"]["uncertainty_params"][
                "ssim_window_size"
            ],
        )
        ssim_loss = torch.clip(
            (100 + 900 * map_utils.compute_bias_factor(ssim_frac, 0.8))
            * (1 - l)
            * (1 - s)
            * (1 - c),
            max=5.0,
        )
        median_filter = MedianPool2d(
            kernel_size=self.config["mapping"]["uncertainty_params"][
                "ssim_median_filter_size"
            ],
            stride=1,
            padding=0,
            same=True,
        )
        ssim_loss = (
            median_filter(ssim_loss.unsqueeze(0).unsqueeze(0)).squeeze(0).squeeze(0)
        )
        opacity_th = self.config["mapping"]["uncertainty_params"][
            "opacity_th_for_uncer_loss"
        ]
        ssim_loss[opacity < opacity_th] = 0

        return ssim_loss

    @torch.no_grad()
    def get_viewpoint_uncertainty_no_grad(self, viewpoint: Camera) -> torch.Tensor:
        """
        Compute the uncertainty for a given viewpoint without gradient computation.
        """
        features = viewpoint.features.to(self.device)
        with Lock():
            uncertainty = self.uncer_network(features)

        # Process uncertainty values
        uncertainty = torch.clip(uncertainty, min=0.1) + 1e-3
        target_shape = (viewpoint.image_height, viewpoint.image_width)
        uncertainty_resized = map_utils.resample_tensor_to_shape(
            uncertainty, target_shape
        )

        # Apply data rate adjustment, the same as how we calculate the loss function
        train_frac = self.uncer_params["train_frac_fix"]
        data_rate = 1 + map_utils.compute_bias_factor(train_frac, 0.8)
        uncertainty_adjusted = (uncertainty_resized - 0.1) * data_rate + 0.1

        return uncertainty_adjusted ** 2

    @torch.no_grad()
    def save_fig_everything(
        self,
        keyframe_idx: int,
        plot_dir: str,
        suffix: str = "",
        depth_max: float = 10.0,
        metrics: dict = None,
        precomputed_render: dict = None,
    ):
        """
        Saves various visualizations for a specific keyframe.

        This function renders the scene from a given viewpoint, compares the rendered image
        and depth to ground truth, calculates quality metrics, and saves visualizations.
        If uncertainty-aware mode is enabled, it also includes uncertainty visualizations.

        Parameters:
        - keyframe_idx (int): Index of the keyframe to visualize.
        - plot_dir (str): Directory where the visualizations will be saved.
        - suffix (str, optional): Additional string to append to the saved filename. Defaults to "".
                                  The saved image will be named as "{keyframe_idx}{suffix}.png".
        - depth_max (float, optional): Maximum depth value for visualization. Defaults to 10.0.
        """
        viewpoint = self.cameras[keyframe_idx]
        if precomputed_render is None:
            render_pkg = render(
                viewpoint, self.gaussians, self.pipeline_params, self.background
            )
        else:
            render_pkg = precomputed_render
        (rendered_img, rendered_depth,) = (
            render_pkg["render"].detach(),
            render_pkg["depth"].detach(),
        )
        if self.config["mapping"]["full_resolution"]:
            rendered_depth = F.interpolate(
                rendered_depth.unsqueeze(0), viewpoint.depth.shape, mode="bicubic"
            ).squeeze(0)
        gt_image = viewpoint.original_image
        gt_depth = viewpoint.depth

        rendered_img = torch.clamp(rendered_img, 0.0, 1.0)
        gt = (gt_image.cpu().numpy().transpose((1, 2, 0)) * 255).astype(np.uint8)
        pred = (rendered_img.detach().cpu().numpy().transpose((1, 2, 0)) * 255).astype(
            np.uint8
        )
        gt = cv2.cvtColor(gt, cv2.COLOR_BGR2RGB)
        pred = cv2.cvtColor(pred, cv2.COLOR_BGR2RGB)
        mask = gt_image > 0
        psnr_score = psnr(
            (rendered_img[mask]).unsqueeze(0), (gt_image[mask]).unsqueeze(0)
        )
        diff_rgb=np.abs(gt - pred)
        diff_depth_l1 = torch.abs(rendered_depth.detach().cpu() - gt_depth)
        diff_depth_l1 = diff_depth_l1 * (gt_depth > 0)
        depth_l1 = diff_depth_l1.sum() / (gt_depth > 0).sum()
        diff_depth_l1 = diff_depth_l1.cpu().squeeze(0)

        if self.uncertainty_aware:
            # Add plotting 2x4 grid with additional figures for uncertainty
            # Estimated uncertainty map
            uncertainty_map = self.get_viewpoint_uncertainty_no_grad(viewpoint)
            uncertainty_map = uncertainty_map.cpu().squeeze(0)

            # SSIM loss
            opacity = render_pkg["opacity"].detach().squeeze()
            ssim_loss = self._get_uncertainty_ssim_loss_vis(
                gt_image, rendered_img, opacity
            )
            ssim_loss = ssim_loss.cpu().squeeze(0)
        else:
            # All white
            uncertainty_map = torch.ones_like(rendered_img)
            ssim_loss = torch.ones_like(rendered_img)

        # Make the plot
        # Determine Plot Aspect Ratio
        aspect_ratio = gt_image.shape[2] / gt_image.shape[1]
        fig_height = 8
        fig_width = 18 * aspect_ratio

        # Plot the Ground Truth RGB, Rendered RGB, Uncertainty, Metric Depth, and Rendered Depth
        fig, axs = plt.subplots(1, 5, figsize=(fig_width, fig_height))
        
        axs[0].imshow(gt_image.cpu().permute(1, 2, 0))
        axs[0].set_title("Ground Truth RGB", fontsize=16)
        
        axs[1].imshow(rendered_img.cpu().permute(1, 2, 0))
        if metrics is not None:
            psnr_val = metrics.get("psnr", 0.0)
            ssim_val = metrics.get("ssim", 0.0)
            lpips_val = metrics.get("lpips", 0.0)
            axs[1].set_title(
                f"Rendered RGB\nPSNR: {psnr_val:.2f}, SSIM: {ssim_val:.3f}, LPIPS: {lpips_val:.3f}",
                fontsize=12,
            )
        else:
            axs[1].set_title("Rendered RGB, PSNR: {:.2f}".format(psnr_score.item()), fontsize=16)
        
        axs[2].imshow(uncertainty_map, cmap='jet', vmin=0, vmax=5)
        axs[2].set_title("Uncertainty", fontsize=16)
        
        gt_depth_np = gt_depth.cpu().squeeze().numpy() if torch.is_tensor(gt_depth) else np.squeeze(gt_depth)
        axs[3].imshow(gt_depth_np, cmap='jet', vmin=0, vmax=depth_max)
        axs[3].set_title("Metric Depth", fontsize=16)
        
        rendered_depth_np = rendered_depth.cpu().squeeze().numpy()
        axs[4].imshow(rendered_depth_np, cmap='jet', vmin=0, vmax=depth_max)
        axs[4].set_title("Rendered Depth", fontsize=16)
        
        for j in range(5):
            axs[j].axis('off')
            axs[j].grid(False)

        frame_idx = int(self.video.timestamp[keyframe_idx])
        fig.suptitle(f"Key Frame idx ({keyframe_idx}), Frame idx ({frame_idx}), Plot{suffix}", y=0.95, fontsize=20)
        fig.tight_layout()

        os.makedirs(plot_dir, exist_ok=True)
        save_path = os.path.join(plot_dir, f"video_idx_{keyframe_idx}_kf_idx_{frame_idx}{suffix}.png")
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()

    def save_all_kf_figs(
        self,
        save_dir: str,
        iteration: Union[str, float] ="after_refine",
    ): 
        """
        Save figures for all keyframes in the specified directory.

        This function saves figures for each keyframe in the video sequence,
        creates a directory for plots, and generates a gif from the saved figures.

        Args:
            save_dir (str): The base directory where figures will be saved.
            iteration (Union[str, float]): A string or float representing the 
                                        iteration or stage of the process. 
                                        Default is "after_refine".
        """
        video_idxs = self.video_idxs
        
        if len(video_idxs) == 0:
            self.printer.print("WARNING: No keyframes available to save figures.", FontColor.MAPPER)
            return

        plot_dir = os.path.join(save_dir, "plots_" + iteration)
        mkdir_p(plot_dir)

        for kf_idx in video_idxs:
            self.save_fig_everything(kf_idx, plot_dir)
        # Create gif
        create_gif_from_directory(plot_dir, plot_dir + '/output.gif', duration=500, online=True)

    @torch.no_grad()
    def _vis_uncertainty_mask_all(self, n_rows=8, n_cols=8, is_final=False):
        """Used to inspect the uncertainty"""
        assert (
            n_rows % 2 == 0
        )  # one row for uncertainty, one for imgs, the other for uncertainty

        n_img = int(n_rows * n_cols / 2)
        if n_img >= len(self.cameras):
            keyframe_idxs = list(self.cameras.keys())
        else:
            keyframe_idxs = (
                list(self.cameras.keys())[:n_cols]
                + list(self.cameras.keys())[-(n_img - n_cols) :]
            )

        h = self.cameras[keyframe_idxs[0]].image_height
        w = self.cameras[keyframe_idxs[0]].image_width
        all_white = (np.ones((h, w, 3)) * 255).astype(np.uint8)

        aspect_ratio = w / h
        fig_height = 8
        fig_width = 8.5
        fig, axs = plt.subplots(
            n_rows,
            n_cols,
            figsize=(n_cols * fig_width * aspect_ratio, n_rows * fig_height),
        )
        for i in range(0, n_rows // 2):
            for j in range(n_cols):
                idx = i * n_cols + j
                if idx >= len(keyframe_idxs):
                    axs[2 * i, j].imshow(all_white)
                    axs[2 * i + 1, j].imshow(all_white)
                else:
                    viewpoint = self.cameras[keyframe_idxs[idx]]
                    rgb = viewpoint.original_image.cpu().permute(1, 2, 0).numpy()
                    rgb = (rgb * 255.0).astype(np.uint8)
                    uncer_resized = self.get_viewpoint_uncertainty_no_grad(viewpoint)
                    uncer_resized = uncer_resized.cpu().squeeze(0)

                    axs[2 * i, j].imshow(rgb)
                    if keyframe_idxs[idx] in self.current_window:
                        # used for highlight
                        rect = patches.Rectangle(
                            (0, 0),
                            1,
                            1,
                            linewidth=30,
                            edgecolor="red",
                            facecolor="none",
                            transform=axs[2 * i, j].transAxes,
                        )
                        axs[2 * i, j].add_patch(rect)
                    axs[2 * i + 1, j].imshow(
                        uncer_resized ** 2, cmap="jet", vmin=0, vmax=5
                    )
                    axs[2 * i + 1, j].grid(False)
                axs[2 * i, j].axis("off")
                axs[2 * i + 1, j].axis("off")

        fig.tight_layout()
        cur_idx = self.current_window[np.array(self.current_window).argmax()]
        os.makedirs(os.path.join(self.save_dir, "online_uncer"), exist_ok=True)
        if is_final:
            save_path = os.path.join(
                self.save_dir, "online_uncer", f"after_final_refine.png"
            )
        else:
            save_path = os.path.join(self.save_dir, "online_uncer", f"{cur_idx}.png")
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()

    @torch.no_grad()
    def generate_refined_showcase_video(
        self,
        traj_est=None,
        dino_feats=None,
        feat_extractor=None,
    ):
        """
        Generates a smooth 1920x1080 poster-ready showcase_video.mp4 after final
        refinement using the refined static 3DGS map, EMA-smoothed 3rd-person
        chase camera, top-down trajectory inset, and 3x2 synchronized dashboard.
        """
        import contextlib
        import math
        import re
        from thirdparty.gaussian_splatting.gaussian_renderer import render
        from thirdparty.gaussian_splatting.utils.graphics_utils import getProjectionMatrix2
        from src.utils.camera_utils import Camera
        from src.utils.mono_priors.img_feature_extractors import predict_img_features
        from src.utils.showcase_utils import (
            ACCENT_AMBER,
            ACCENT_TEAL,
            ChaseCameraSmoother,
            TopDownMiniMap,
            blend_uncertainty_overlay,
            colorize_depth_turbo,
            colorize_distractor_diff,
            compose_showcase_frame,
            compute_dashboard_layout,
            draw_3d_overlays,
        )

        if self.gaussians.get_xyz.shape[0] == 0 or len(self.video_idxs) == 0:
            self.printer.print("Skipping showcase video (empty map).", FontColor.MAPPER)
            return

        self.printer.print("Generating showcase video (Final Refined)...", FontColor.MAPPER)

        # 1. Build frame list and SE(3) c2w trajectory (full sequence if available, else keyframes)
        if traj_est is not None and len(traj_est) > 0:
            total_frames = min(len(traj_est), len(self.frame_reader))
            stride = 1 if total_frames <= 900 else max(2, int(math.ceil(total_frames / 900.0)))
            frame_list = list(range(0, total_frames, stride))
            if frame_list[-1] != total_frames - 1:
                frame_list.append(total_frames - 1)
            poses_c2w = np.asarray(traj_est[frame_list], dtype=np.float64)
            fps = 24 if len(frame_list) >= 48 else max(12, len(frame_list) // 3)
        else:
            kf_items = sorted(zip(self.video_idxs, self.frame_idxs), key=lambda x: int(x[1]))
            frame_list = [int(f) for _, f in kf_items]
            poses_c2w = np.stack(
                [self.video.get_pose(v, self.device).detach().cpu().numpy() for v, _ in kf_items],
                axis=0,
            ).astype(np.float64)
            total_frames = max(len(self.frame_reader), (frame_list[-1] + 1) if frame_list else 1)
            stride = 1
            fps = 10

        if len(frame_list) == 0:
            return

        # 2. Keyframe metadata sorted by timestamp
        kf_pairs = sorted(
            [(int(self.video.timestamp[v]), int(v)) for v in self.video_idxs],
            key=lambda x: x[0],
        )
        kf_ts_arr = np.array([p[0] for p in kf_pairs], dtype=np.int64)
        kf_vids = [p[1] for p in kf_pairs]
        kf_c2ws = [
            self.video.get_pose(v, self.device).detach().cpu().numpy().astype(np.float64)
            for v in kf_vids
        ]
        kf_frame_to_vid = {t: v for t, v in kf_pairs}
        kf_fracs = [float(t) / max(1, total_frames - 1) for t in kf_ts_arr]

        full_resol = bool(self.config["mapping"].get("full_resolution", False))

        def _load_gt_color(f_idx: int):
            if full_resol and hasattr(self.frame_reader, "get_color_full_resol"):
                c = self.frame_reader.get_color_full_resol(f_idx)
            else:
                c = self.frame_reader.get_color(f_idx)
            rgb = np.ascontiguousarray(
                (
                    np.clip(
                        c.squeeze(0).permute(1, 2, 0).contiguous().detach().cpu().numpy(),
                        0.0,
                        1.0,
                    )
                    * 255.0
                ).astype(np.uint8)
            )
            return c, rgb

        sample_c, _ = _load_gt_color(frame_list[0])
        H_ego, W_ego = int(sample_c.shape[-2]), int(sample_c.shape[-1])
        layout = compute_dashboard_layout(W_ego, H_ego, out_w=1920, out_h=1080)

        # 3. Reusable egocentric and wide chase-camera viewpoints
        init_w2c = torch.from_numpy(np.linalg.inv(poses_c2w[0])).float().to(self.device)
        ego_camera = Camera.init_from_dataset(
            self.frame_reader,
            {
                "idx": 0,
                "gt_color": None,
                "est_depth": None,
                "est_pose": init_w2c,
                "features": None,
            },
            self.projection_matrix,
            full_resol=full_resol,
        )
        ego_camera.update_RT(init_w2c[:3, :3], init_w2c[:3, 3])

        spec_w, spec_h = layout["spec_w"], layout["spec_h"]
        fovx_s = math.radians(72.0)
        fx_s = spec_w / (2.0 * math.tan(fovx_s * 0.5))
        fy_s = fx_s
        fovy_s = 2.0 * math.atan(spec_h / (2.0 * fy_s))
        cx_s, cy_s = spec_w * 0.5, spec_h * 0.5
        proj_s = getProjectionMatrix2(
            znear=0.01, zfar=200.0, fx=fx_s, fy=fy_s, cx=cx_s, cy=cy_s, W=spec_w, H=spec_h
        ).transpose(0, 1)
        spectator_camera = Camera(
            0, None, None, init_w2c, proj_s,
            fx_s, fy_s, cx_s, cy_s, fovx_s, fovy_s, spec_h, spec_w,
            features=None, device=self.device,
        )
        spectator_camera.update_RT(init_w2c[:3, :3], init_w2c[:3, 3])

        # 4. Sequence-locked [p2, p98] depth range
        sample_idxs = np.linspace(0, len(poses_c2w) - 1, min(16, len(poses_c2w)), dtype=int)
        depth_samples = []
        for si in sample_idxs:
            w2c_s = torch.from_numpy(np.linalg.inv(poses_c2w[si])).float().to(self.device)
            ego_camera.update_RT(w2c_s[:3, :3], w2c_s[:3, 3])
            d_pkg = render(ego_camera, self.gaussians, self.pipeline_params, self.background)
            if d_pkg is not None:
                d_np = d_pkg["depth"].detach().squeeze().cpu().numpy()
                valid_d = d_np[d_np > 1e-3]
                if valid_d.size > 0:
                    depth_samples.append(valid_d[:: max(1, valid_d.size // 4096)])
        if depth_samples:
            pooled_d = np.concatenate(depth_samples)
            d_min = max(0.05, float(np.percentile(pooled_d, 2)))
            d_max = max(d_min + 0.5, float(np.percentile(pooled_d, 98)))
        else:
            d_min, d_max = 0.2, 8.0

        data_rate = 1.0
        if self.uncertainty_aware:
            train_frac = self.uncer_params["train_frac_fix"]
            data_rate = 1.0 + map_utils.compute_bias_factor(train_frac, 0.8)

        uncer_lock = getattr(self.video, "uncer_lock", None) or contextlib.nullcontext()

        # Parse online FPS badge if fps_stats.txt was written
        fps_label = ""
        fps_stats_path = os.path.join(self.save_dir, "fps_stats.txt")
        if os.path.exists(fps_stats_path):
            try:
                with open(fps_stats_path, "r") as f_st:
                    m_fps = re.search(r"Overall FPS:\s*([0-9.]+)", f_st.read())
                if m_fps:
                    fps_label = f"Online: {float(m_fps.group(1)):.1f} FPS"
            except Exception:
                fps_label = ""

        # 5. Chase camera, minimap, and video writer
        chase = ChaseCameraSmoother(poses_c2w, stride=stride)
        minimap = TopDownMiniMap(poses_c2w[:, :3, 3], chase.world_up, size=184)

        self._showcase_final_path = os.path.join(self.save_dir, "showcase_video.mp4")
        self._showcase_raw_path = os.path.join(self.save_dir, "showcase_video_raw.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.showcase_video_writer = cv2.VideoWriter(
            self._showcase_raw_path, fourcc, fps, (layout["out_w"], layout["out_h"])
        )

        scene_name = str(self.config.get("scene", ""))
        num_gaussians = int(self.gaussians.get_xyz.shape[0])
        num_kfs = len(kf_pairs)
        cam_aspect = float(W_ego) / max(1.0, float(H_ego))
        last_bgr = None

        for step_i, (f_idx, c2w) in enumerate(
            tqdm(zip(frame_list, poses_c2w), total=len(frame_list), desc="Showcase Video")
        ):
            _, gt_rgb = _load_gt_color(f_idx)

            # Egocentric static 3DGS render (RGB + Depth)
            w2c_t = torch.from_numpy(np.linalg.inv(c2w)).float().to(self.device)
            ego_camera.update_RT(w2c_t[:3, :3], w2c_t[:3, 3])
            render_pkg = render(ego_camera, self.gaussians, self.pipeline_params, self.background)
            rend_rgb = np.ascontiguousarray(
                (
                    np.clip(
                        render_pkg["render"].detach().permute(1, 2, 0).contiguous().cpu().numpy(),
                        0.0,
                        1.0,
                    )
                    * 255.0
                ).astype(np.uint8)
            )
            rend_depth = render_pkg["depth"].detach().squeeze().cpu().numpy()

            # EMA-smoothed 3rd-person Chase Camera render + 3D overlays + minimap
            _, spec_w2c = chase.step(c2w)
            spec_w2c_t = torch.from_numpy(spec_w2c).float().to(self.device)
            spectator_camera.update_RT(spec_w2c_t[:3, :3], spec_w2c_t[:3, 3])
            spec_pkg = render(spectator_camera, self.gaussians, self.pipeline_params, self.background)
            spec_rgb = np.ascontiguousarray(
                (
                    np.clip(
                        spec_pkg["render"].detach().permute(1, 2, 0).contiguous().cpu().numpy(),
                        0.0,
                        1.0,
                    )
                    * 255.0
                ).astype(np.uint8)
            )

            past_kf_count = int(np.searchsorted(kf_ts_arr, f_idx, side="right"))
            draw_3d_overlays(
                spec_rgb, spec_w2c, fx_s, fy_s, cx_s, cy_s,
                poses_c2w[: step_i + 1, :3, 3],
                kf_c2ws[:past_kf_count],
                c2w, chase.frustum_scale, cam_aspect=cam_aspect,
            )
            minimap.draw(spec_rgb, step_i, c2w)

            # Unified [0, 1] dynamic rejection overlays (WildGS-SLAM shared MLP)
            if self.uncertainty_aware:
                features = None
                vid = kf_frame_to_vid.get(f_idx, None)
                if vid is not None:
                    if vid in self.cameras and self.cameras[vid].features is not None:
                        features = self.cameras[vid].features.to(self.device)
                    elif (
                        getattr(self.video, "dino_feats", None) is not None
                        and vid < self.video.dino_feats.shape[0]
                    ):
                        features = self.video.dino_feats[vid].to(self.device)
                if features is None and dino_feats is not None and f_idx < len(dino_feats):
                    features = dino_feats[f_idx].to(self.device)
                if features is None and feat_extractor is not None:
                    color_for_feat = self.frame_reader.get_color(f_idx)
                    features = predict_img_features(
                        feat_extractor, f_idx, color_for_feat,
                        self.config, self.device, save_feat=False,
                    )

                nearest_pos = int(np.clip(np.searchsorted(kf_ts_arr, f_idx), 0, len(kf_vids) - 1))
                if nearest_pos > 0 and abs(kf_ts_arr[nearest_pos - 1] - f_idx) < abs(
                    kf_ts_arr[nearest_pos] - f_idx
                ):
                    nearest_pos -= 1
                nearest_vid = kf_vids[nearest_pos]

                if features is not None and self.uncer_network is not None:
                    with uncer_lock:
                        out = self.uncer_network(features)
                    u_raw = out[0] if isinstance(out, tuple) else out
                    raw_m = torch.clamp(u_raw, min=0.1) + 1e-3
                    adj_m = (raw_m - 0.1) * data_rate + 0.1
                    w_map = torch.clamp(0.5 / (adj_m ** 2 + 1e-6), min=0.01, max=1.0)
                    u_map_rej = (1.0 - w_map).squeeze().detach().cpu().numpy()
                elif hasattr(self.video, "uncertainties_inv"):
                    w_map = self.video.uncertainties_inv[nearest_vid]
                    u_map_rej = (1.0 - w_map).squeeze().detach().cpu().numpy()
                else:
                    u_map_rej = np.zeros((H_ego, W_ego), dtype=np.float32)

                # In WildGS-SLAM, tracking BA weights come from the shared MLP's video.uncertainties_inv
                if hasattr(self.video, "uncertainties_inv"):
                    w_track = self.video.uncertainties_inv[nearest_vid]
                    u_track_rej = (1.0 - w_track).squeeze().detach().cpu().numpy()
                else:
                    u_track_rej = u_map_rej

                map_uncer_vis = blend_uncertainty_overlay(gt_rgb, u_map_rej)
                track_uncer_vis = blend_uncertainty_overlay(gt_rgb, u_track_rej)
            else:
                dim_placeholder = (gt_rgb.astype(np.float32) * 0.35).astype(np.uint8)
                map_uncer_vis = dim_placeholder
                track_uncer_vis = dim_placeholder

            depth_vis = colorize_depth_turbo(rend_depth, d_min, d_max)
            diff_vis = colorize_distractor_diff(gt_rgb, rend_rgb)

            tiles = [
                ("Input RGB (Dynamic Scene)", gt_rgb, (120, 180, 255)),
                ("Static 3DGS Reconstruction", rend_rgb, ACCENT_TEAL),
                (f"Rendered 3D Depth ({d_min:.1f}m - {d_max:.1f}m)", depth_vis, (90, 208, 255)),
                ("Removed Distractors (|Input - Static|)", diff_vis, ACCENT_AMBER),
                ("Mapping Uncertainty (Shared MLP)", map_uncer_vis, (255, 118, 92)),
                ("Tracking Uncertainty (BA Weight)", track_uncer_vis, (255, 168, 72)),
            ]

            composite_rgb = compose_showcase_frame(
                layout=layout,
                spec_rgb=spec_rgb,
                tiles=tiles,
                scene_name=scene_name,
                frame_idx=f_idx,
                total_frames=total_frames,
                kf_count=num_kfs,
                num_gaussians=num_gaussians,
                kf_fracs=kf_fracs,
                fps_label=fps_label,
            )
            last_bgr = cv2.cvtColor(composite_rgb, cv2.COLOR_RGB2BGR)
            self.showcase_video_writer.write(last_bgr)

        # Gentle 0.75s hold on final frame for looping poster monitors
        if last_bgr is not None:
            for _ in range(max(1, min(18, fps))):
                self.showcase_video_writer.write(last_bgr)

    def close_showcase_video(self):
        if self.showcase_video_writer is not None:
            self.showcase_video_writer.release()
            self.showcase_video_writer = None
            raw_path = getattr(self, "_showcase_raw_path", None)
            final_path = getattr(
                self, "_showcase_final_path", os.path.join(self.save_dir, "showcase_video.mp4")
            )
            if raw_path is not None:
                from src.utils.showcase_utils import finalize_mp4_h264

                finalize_mp4_h264(raw_path, final_path)
            self.printer.print(f"Showcase video saved to {final_path}", FontColor.MAPPER)

    @torch.no_grad()
    def eval_mapping_metrics(self, suffix="", plot_dir=None):
        import csv
        from thirdparty.gaussian_splatting.utils.loss_utils import ssim_masked

        step_name = f" ({suffix})" if suffix else ""
        self.printer.print(f"Evaluating Mapping Metrics{step_name}...", FontColor.INFO)

        if plot_dir is not None:
            from thirdparty.gaussian_splatting.utils.system_utils import mkdir_p
            mkdir_p(plot_dir)

        import lpips as lpips_lib
        cal_lpips = lpips_lib.LPIPS(net="alex", spatial=True).to(self.device)
        psnr_array, ssim_array, lpips_array = [], [], []
        masks_found = 0

        dataset_root = getattr(self.frame_reader, "input_folder", None) or self.config["data"]["input_folder"]
        if "ROOT_FOLDER_PLACEHOLDER" in dataset_root:
            dataset_root = dataset_root.replace(
                "ROOT_FOLDER_PLACEHOLDER", self.config["data"].get("root_folder", "")
            )
        mask_folder = os.path.join(dataset_root, "mask_final")
        full_resol = bool(self.config["mapping"].get("full_resolution", False))

        undist_maps = None
        distortion = getattr(self.frame_reader, "distortion", None)
        if distortion is not None:
            K_orig = np.eye(3, dtype=np.float64)
            K_orig[0, 0] = self.frame_reader.fx_orig
            K_orig[0, 2] = self.frame_reader.cx_orig
            K_orig[1, 1] = self.frame_reader.fy_orig
            K_orig[1, 2] = self.frame_reader.cy_orig
            undist_maps = {}

        for kf_idx in self.video_idxs:
            viewpoint = self.cameras[kf_idx]
            render_pkg = render(
                viewpoint, self.gaussians, self.pipeline_params, self.background
            )
            rendered_img = torch.clamp(render_pkg["render"].detach(), 0.0, 1.0)
            gt_image = viewpoint.original_image.to(self.device)
            H_gt, W_gt = int(gt_image.shape[1]), int(gt_image.shape[2])

            frame_idx = int(self.video.timestamp[kf_idx])
            mask = None
            if 0 <= frame_idx < len(self.frame_reader.color_paths):
                color_path = self.frame_reader.color_paths[frame_idx]
                mask_filename = os.path.splitext(os.path.basename(color_path))[0] + ".png"
                mask_path = os.path.join(mask_folder, mask_filename)

                if os.path.exists(mask_path):
                    loaded_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                    if loaded_mask is not None:
                        masks_found += 1
                        dyn = (loaded_mask > 0).astype(np.uint8) * 255

                        if undist_maps is not None:
                            mh, mw = dyn.shape[:2]
                            if (mw, mh) not in undist_maps:
                                undist_maps[(mw, mh)] = cv2.initUndistortRectifyMap(
                                    K_orig, distortion, None, K_orig, (mw, mh), cv2.CV_32FC1
                                )
                            map1, map2 = undist_maps[(mw, mh)]
                            dyn = cv2.remap(
                                dyn, map1, map2,
                                interpolation=cv2.INTER_NEAREST,
                                borderMode=cv2.BORDER_CONSTANT,
                                borderValue=0,
                            )

                        if not full_resol:
                            dyn = cv2.resize(
                                dyn,
                                (self.frame_reader.W_out_with_edge, self.frame_reader.H_out_with_edge),
                                interpolation=cv2.INTER_NEAREST,
                            )
                            if self.frame_reader.W_edge > 0:
                                ew = self.frame_reader.W_edge
                                dyn = dyn[:, ew:-ew]
                            if self.frame_reader.H_edge > 0:
                                eh = self.frame_reader.H_edge
                                dyn = dyn[eh:-eh, :]
                        else:
                            if getattr(self.frame_reader, "W_edge_full", 0) > 0:
                                ew = self.frame_reader.W_edge_full
                                dyn = dyn[:, ew:-ew]
                            if getattr(self.frame_reader, "H_edge_full", 0) > 0:
                                eh = self.frame_reader.H_edge_full
                                dyn = dyn[eh:-eh, :]

                        if dyn.shape != (H_gt, W_gt):
                            dyn = cv2.resize(dyn, (W_gt, H_gt), interpolation=cv2.INTER_NEAREST)

                        mask = torch.from_numpy(dyn == 0).to(device=self.device, dtype=torch.bool)

            if mask is None:
                mask = torch.ones((H_gt, W_gt), dtype=torch.bool, device=self.device)

            mask = mask & (gt_image.sum(dim=0) > 0)
            if mask.sum() == 0:
                continue

            mse_val = torch.mean((rendered_img[:, mask] - gt_image[:, mask]) ** 2).clamp(min=1e-10)
            psnr_score = (20.0 * torch.log10(1.0 / torch.sqrt(mse_val))).item()

            gt_eval = torch.where(mask.unsqueeze(0), gt_image, rendered_img)
            ssim_score = ssim_masked(rendered_img.unsqueeze(0), gt_eval.unsqueeze(0), mask)

            lpips_map = cal_lpips(
                rendered_img.unsqueeze(0) * 2.0 - 1.0,
                gt_eval.unsqueeze(0) * 2.0 - 1.0,
            )
            if lpips_map.shape[2:] != (H_gt, W_gt):
                lpips_map = F.interpolate(
                    lpips_map, size=(H_gt, W_gt), mode="bilinear", align_corners=False
                )
            lpips_score = lpips_map.squeeze()[mask].mean().item()

            psnr_array.append(psnr_score)
            ssim_array.append(ssim_score)
            lpips_array.append(lpips_score)

            if plot_dir is not None:
                metrics = {"psnr": psnr_score, "ssim": ssim_score, "lpips": lpips_score}
                self.save_fig_everything(kf_idx, plot_dir, metrics=metrics, precomputed_render=render_pkg)

        mean_psnr = float(np.mean(psnr_array)) if psnr_array else 0.0
        mean_ssim = float(np.mean(ssim_array)) if ssim_array else 0.0
        mean_lpips = float(np.mean(lpips_array)) if lpips_array else 0.0

        self.printer.print(
            f"Mapping{step_name} - Mean PSNR: {mean_psnr:.4f}, SSIM: {mean_ssim:.4f}, "
            f"LPIPS: {mean_lpips:.4f} (masked KFs: {masks_found}/{len(psnr_array)})",
            FontColor.INFO,
        )

        csv_name = f"mapping_metrics_{suffix}.csv" if suffix else "mapping_metrics.csv"
        with open(os.path.join(self.save_dir, csv_name), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["PSNR", "SSIM", "LPIPS"])
            writer.writerow([mean_psnr, mean_ssim, mean_lpips])

        if plot_dir is not None and os.path.isdir(plot_dir) and any(
            fn.endswith(".png") for fn in os.listdir(plot_dir)
        ):
            from src.utils.plot_utils import create_gif_from_directory
            create_gif_from_directory(plot_dir, plot_dir + "/output.gif", duration=300, online=True)