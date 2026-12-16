import os
import torch
import numpy as np
import time
from collections import OrderedDict
import torch.multiprocessing as mp
from munch import munchify

from src.modules.droid_net import DroidNet
from src.depth_video import DepthVideo
from src.trajectory_filler import PoseTrajectoryFiller
from src.utils.common import setup_seed, update_cam
from src.utils.Printer import Printer, FontColor
from src.utils.eval_traj import kf_traj_eval, full_traj_eval
from src.utils.datasets import BaseDataset
from src.tracker import Tracker
from src.mapper import Mapper
from src.backend import Backend
from src.utils.dyn_uncertainty.uncertainty_model import generate_uncertainty_mlp
from src.utils.datasets import RGB_NoPose
from src.gui import gui_utils, slam_gui
from thirdparty.gaussian_splatting.scene.gaussian_model import GaussianModel

class SLAM:
    def __init__(self, cfg, stream: BaseDataset):
        super(SLAM, self).__init__()
        self.cfg = cfg
        self.device = cfg["device"]
        self.verbose: bool = cfg["verbose"]
        self.logger = None
        self.save_dir = cfg["data"]["output"] + "/" + cfg["scene"]

        os.makedirs(self.save_dir, exist_ok=True)

        self.H, self.W, self.fx, self.fy, self.cx, self.cy = update_cam(cfg)

        self.droid_net: DroidNet = DroidNet()

        self.printer = Printer(
            len(stream)
        )  # use an additional process for printing all the info

        self.load_pretrained(cfg)
        self.droid_net.to(self.device).eval()
        self.droid_net.share_memory()

        self.num_running_thread = torch.zeros((1)).int()
        self.num_running_thread.share_memory_()
        self.all_trigered = torch.zeros((1)).int()
        self.all_trigered.share_memory_()

        # Shared cross-process runtime & VRAM counters for race-free fps_stats.txt reporting
        self.stat_track_active_s = mp.Value("d", 0.0)
        self.stat_track_alloc_mb = mp.Value("d", 0.0)
        self.stat_track_res_mb = mp.Value("d", 0.0)

        if self.cfg["mapping"]["uncertainty_params"]["activate"]:
            n_features = self.cfg["mapping"]["uncertainty_params"]["feature_dim"]
            self.uncer_network = generate_uncertainty_mlp(n_features)
            self.uncer_network.share_memory()
        else:
            self.uncer_network = None
            if self.cfg["tracking"]["uncertainty_params"]["activate"]:
                raise ValueError(
                    "uncertainty estimation cannot be activated on tracking while not on mapping"
                )

        self.video = DepthVideo(cfg, self.printer, uncer_network=self.uncer_network)
        self.ba = Backend(self.droid_net, self.video, self.cfg)

        # post processor - fill in poses for non-keyframes
        self.traj_filler = PoseTrajectoryFiller(
            cfg=cfg,
            net=self.droid_net,
            video=self.video,
            printer=self.printer,
            device=self.device,
        )

        self.tracker: Tracker = None
        self.mapper: Mapper = None
        self.stream = stream

    def load_pretrained(self, cfg):
        droid_pretrained = cfg["tracking"]["pretrained"]
        state_dict = OrderedDict(
            [
                (k.replace("module.", ""), v)
                for (k, v) in torch.load(droid_pretrained, weights_only=True).items()
            ]
        )
        state_dict["update.weight.2.weight"] = state_dict["update.weight.2.weight"][:2]
        state_dict["update.weight.2.bias"] = state_dict["update.weight.2.bias"][:2]
        state_dict["update.delta.2.weight"] = state_dict["update.delta.2.weight"][:2]
        state_dict["update.delta.2.bias"] = state_dict["update.delta.2.bias"][:2]
        self.droid_net.load_state_dict(state_dict)
        self.droid_net.eval()
        self.printer.print(
            f"Load droid pretrained checkpoint from {droid_pretrained}!", FontColor.INFO
        )

    def tracking(self, pipe):
        self.tracker = Tracker(self, pipe)
        self.printer.print("Tracking Triggered!", FontColor.TRACKER)
        self.all_trigered += 1

        os.makedirs(f"{self.save_dir}/mono_priors/depths", exist_ok=True)
        os.makedirs(f"{self.save_dir}/mono_priors/features", exist_ok=True)

        while self.all_trigered < self.num_running_thread:
            pass
        self.printer.print("Tracking Starts!", FontColor.TRACKER)
        self.printer.pbar_ready()
        
        start_time = time.time()
        self.tracker.run(self.stream)
        end_time = time.time()

        if self.stat_track_active_s.value <= 0.0:
            self.stat_track_active_s.value = float(
                getattr(self.tracker, "active_time", end_time - start_time)
            )
            self.stat_track_alloc_mb.value = float(
                torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)
            )
            self.stat_track_res_mb.value = float(
                torch.cuda.max_memory_reserved(self.device) / (1024 ** 2)
            )

        self.printer.print("Tracking Done!", FontColor.TRACKER)

    def mapping(self, pipe, q_main2vis, q_vis2main):
        if self.cfg["mapping"]["uncertainty_params"]["activate"]:
            self.mapper = Mapper(self, pipe, self.uncer_network, q_main2vis, q_vis2main)
        else:
            self.mapper = Mapper(self, pipe, None, q_main2vis, q_vis2main)
        self.printer.print("Mapping Triggered!", FontColor.MAPPER)

        self.all_trigered += 1
        setup_seed(self.cfg["setup_seed"])

        while self.all_trigered < self.num_running_thread:
            pass
        self.printer.print("Mapping Starts!", FontColor.MAPPER)
        
        start_time = time.time()
        self.mapper.run()
        end_time = time.time()

        n_frames = len(self.stream)
        n_kfs = max(1, len(self.mapper.video_idxs))

        track_time = self.stat_track_active_s.value
        track_fps = n_frames / track_time if track_time > 0 else 0.0
        track_ms_frame = (track_time * 1000.0) / max(1, n_frames)
        track_ms_kf = (track_time * 1000.0) / n_kfs if track_time > 0 else 0.0
        track_alloc_mb = self.stat_track_alloc_mb.value
        track_res_mb = self.stat_track_res_mb.value

        map_time = getattr(self.mapper, "active_time", end_time - start_time)
        map_fps = n_frames / map_time if map_time > 0 else 0.0
        map_ms_frame = (map_time * 1000.0) / max(1, n_frames)
        map_ms_kf = (map_time * 1000.0) / n_kfs if map_time > 0 else 0.0
        map_alloc_mb = torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)
        map_res_mb = torch.cuda.max_memory_reserved(self.device) / (1024 ** 2)

        # Whole online pipeline FPS BEFORE offline Final Global BA / final_refine / eval
        pipeline_time = end_time - start_time
        pipeline_fps = n_frames / pipeline_time if pipeline_time > 0 else 0.0
        pipeline_ms_frame = (pipeline_time * 1000.0) / max(1, n_frames)

        tot_alloc_mb = track_alloc_mb + map_alloc_mb
        tot_res_mb = track_res_mb + map_res_mb

        self.printer.print(
            f"Whole Pipeline Done! (Frames: {n_frames}, KFs: {n_kfs}, Time: {pipeline_time:.2f}s, "
            f"Overall FPS: {pipeline_fps:.2f}, Track: {track_ms_frame:.1f} ms/f, Map: {map_ms_frame:.1f} ms/f, "
            f"Combined Alloc VRAM: {tot_alloc_mb / 1024.0:.2f} GiB)",
            FontColor.MAPPER,
        )

        # Overwrite ("w") so stale stats from previous runs are never appended
        with open(f"{self.save_dir}/fps_stats.txt", "w") as f:
            f.write("=== Online SLAM Runtime & Memory Summary ===\n")
            f.write(f"Scene: {self.cfg.get('scene', 'unknown')}\n")
            f.write(f"Frames: {n_frames} | Keyframes: {n_kfs} | GUI: {self.cfg.get('gui', False)}\n")
            f.write("--------------------------------------------\n")
            f.write(f"Overall FPS: {pipeline_fps:.2f}\n")
            f.write(f"Overall Latency: {pipeline_ms_frame:.2f} ms/frame (Online Wall Time: {pipeline_time:.2f} s)\n")
            f.write(f"Tracking FPS: {track_fps:.2f} ({track_ms_frame:.2f} ms/frame, {track_ms_kf:.1f} ms/KF, Active Time: {track_time:.2f} s)\n")
            f.write(f"Mapping FPS: {map_fps:.2f} ({map_ms_frame:.2f} ms/frame, {map_ms_kf:.1f} ms/KF, Active Time: {map_time:.2f} s)\n")
            f.write("--------------------------------------------\n")
            f.write(f"Tracking Peak VRAM: {track_alloc_mb:.2f} MB ({track_alloc_mb / 1024.0:.2f} GiB) | Reserved: {track_res_mb:.2f} MB ({track_res_mb / 1024.0:.2f} GiB)\n")
            f.write(f"Mapping Peak VRAM: {map_alloc_mb:.2f} MB ({map_alloc_mb / 1024.0:.2f} GiB) | Reserved: {map_res_mb:.2f} MB ({map_res_mb / 1024.0:.2f} GiB)\n")
            f.write(f"Combined Peak Allocated VRAM: {tot_alloc_mb:.2f} MB ({tot_alloc_mb / 1024.0:.2f} GiB)\n")
            f.write(f"Combined Peak Reserved VRAM:  {tot_res_mb:.2f} MB ({tot_res_mb / 1024.0:.2f} GiB)\n")

        self.printer.print("Mapping Done!", FontColor.MAPPER)

        self.terminate()

    def backend(self):
        self.printer.print("Final Global BA Triggered!", FontColor.TRACKER)

        metric_depth_reg_activated = self.video.metric_depth_reg
        if metric_depth_reg_activated:
            self.video.metric_depth_reg = False

        self.ba = Backend(self.droid_net, self.video, self.cfg)
        torch.cuda.empty_cache()
        self.ba.dense_ba(7)
        torch.cuda.empty_cache()
        self.ba.dense_ba(12)
        self.printer.print("Final Global BA Done!", FontColor.TRACKER)

        if metric_depth_reg_activated:
            self.video.metric_depth_reg = True

    def terminate(self):
        """fill poses for non-keyframe images and evaluate"""

        if (
            self.cfg["tracking"]["backend"]["final_ba"]
            and self.cfg["mapping"]["eval_before_final_ba"]
        ):
            self.video.save_video(f"{self.save_dir}/video.npz")
            if not isinstance(self.stream, RGB_NoPose):
                try:
                    ate_statistics, global_scale, r_a, t_a = kf_traj_eval(
                        f"{self.save_dir}/video.npz",
                        f"{self.save_dir}/traj/before_final_ba",
                        "kf_traj",
                        self.stream,
                        self.logger,
                        self.printer,
                    )
                except Exception as e:
                    self.printer.print(e, FontColor.ERROR)

            self.mapper.save_all_kf_figs(
                self.save_dir,
                iteration="before_refine",
            )

        final_ba_time = 0.0
        if self.cfg["tracking"]["backend"]["final_ba"]:
            ba_start = time.time()
            self.backend()
            final_ba_time = time.time() - ba_start

        self.video.save_video(f"{self.save_dir}/video.npz")
        if not isinstance(self.stream, RGB_NoPose):
            try:
                ate_statistics, global_scale, r_a, t_a = kf_traj_eval(
                    f"{self.save_dir}/video.npz",
                    f"{self.save_dir}/traj",
                    "kf_traj",
                    self.stream,
                    self.logger,
                    self.printer,
                )
            except Exception as e:
                self.printer.print(e, FontColor.ERROR)

        masked_render_eval = self.cfg["mapping"].get("masked_render_eval", False)
        if not masked_render_eval and self.cfg["mapping"].get("eval_mapping_metrics", True):
            self.mapper.eval_mapping_metrics(suffix="before_refine")

        final_refine_time = 0.0
        if self.cfg["tracking"]["backend"]["final_ba"]:
            refine_start = time.time()
            self.mapper.final_refine(
                iters=self.cfg["mapping"]["final_refine_iters"]
            )  # this performs a set of optimizations with RGBD loss to correct
            final_refine_time = time.time() - refine_start

        offline_map_alloc_mb = torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)
        offline_map_res_mb = torch.cuda.max_memory_reserved(self.device) / (1024 ** 2)
        with open(f"{self.save_dir}/fps_stats.txt", "a") as f:
            f.write("=== Offline Post-Processing ===\n")
            f.write(f"Final Global BA Time: {final_ba_time:.2f} s\n")
            f.write(f"Final Refinement Time ({self.cfg['mapping']['final_refine_iters']} iters): {final_refine_time:.2f} s\n")
            f.write(f"Final Gaussians Count: {self.mapper.gaussians.get_xyz.shape[0]}\n")
            f.write(f"Post-Refine Mapper Peak VRAM: {offline_map_alloc_mb:.2f} MB ({offline_map_alloc_mb / 1024.0:.2f} GiB) | Reserved: {offline_map_res_mb:.2f} MB ({offline_map_res_mb / 1024.0:.2f} GiB)\n")

        # Evaluate the metrics
        if masked_render_eval:
            self.mapper.eval_mapping_metrics(
                suffix="after_refine",
                plot_dir=f"{self.save_dir}/plots_after_refine",
            )
        else:
            self.mapper.save_all_kf_figs(
                self.save_dir,
                iteration="after_refine",
            )
            if self.cfg["mapping"].get("eval_mapping_metrics", True):
                self.mapper.eval_mapping_metrics(suffix="after_refine")

        ## Not used, see head comments of the function
        # self._eval_depth_all(ate_statistics, global_scale, r_a, t_a)

        # Regenerate feature extractor for non-keyframes
        self.traj_filler.setup_feature_extractor()
        traj_eval_out = full_traj_eval(
            self.traj_filler,
            self.mapper,
            f"{self.save_dir}/traj",
            "full_traj",
            self.stream,
            self.logger,
            self.printer,
            fast_mode=self.cfg["fast_mode"],
        )
        traj_est_not_align = traj_eval_out[0] if traj_eval_out is not None else None
        dino_feats = (
            traj_eval_out[3]
            if (traj_eval_out is not None and len(traj_eval_out) > 3)
            else None
        )

        self.mapper.generate_refined_showcase_video(
            traj_est=traj_est_not_align,
            dino_feats=dino_feats,
            feat_extractor=getattr(self.traj_filler, "feat_extractor", None),
        )
        self.mapper.close_showcase_video()

        self.mapper.gaussians.save_ply(f"{self.save_dir}/final_gs.ply")

        if self.cfg["mapping"]["uncertainty_params"]["activate"]:
            torch.save(
                self.mapper.uncer_network.state_dict(),
                self.save_dir + "/uncertainty_mlp_weight.pth",
            )

        self.printer.print("Metrics Evaluation Done!", FontColor.EVAL)

    def _eval_depth_all(self, ate_statistics, global_scale, r_a, t_a):
        """From Splat-SLAM. Not used in WildGS-SLAM evaluation, but might be useful in the future."""
        # Evaluate depth error
        self.printer.print(
            "Evaluate sensor depth error with per frame alignment", FontColor.EVAL
        )
        depth_l1, depth_l1_max_4m, coverage = self.video.eval_depth_l1(
            f"{self.save_dir}/video.npz", self.stream
        )
        self.printer.print("Depth L1: " + str(depth_l1), FontColor.EVAL)
        self.printer.print("Depth L1 mask 4m: " + str(depth_l1_max_4m), FontColor.EVAL)
        self.printer.print("Average frame coverage: " + str(coverage), FontColor.EVAL)

        self.printer.print(
            "Evaluate sensor depth error with global alignment", FontColor.EVAL
        )
        depth_l1_g, depth_l1_max_4m_g, _ = self.video.eval_depth_l1(
            f"{self.save_dir}/video.npz", self.stream, global_scale
        )
        self.printer.print("Depth L1: " + str(depth_l1_g), FontColor.EVAL)
        self.printer.print(
            "Depth L1 mask 4m: " + str(depth_l1_max_4m_g), FontColor.EVAL
        )

        # save output data to dict
        # File path where you want to save the .txt file
        file_path = f"{self.save_dir}/depth_stats.txt"
        integers = {
            "depth_l1": depth_l1,
            "depth_l1_global_scale": depth_l1_g,
            "depth_l1_mask_4m": depth_l1_max_4m,
            "depth_l1_mask_4m_global_scale": depth_l1_max_4m_g,
            "Average frame coverage": coverage,  # How much of each frame uses depth from droid (the rest from Omnidata)
            "traj scaling": global_scale,
            "traj rotation": r_a,
            "traj translation": t_a,
            "traj stats": ate_statistics,
        }
        # Write to the file
        with open(file_path, "w") as file:
            for label, number in integers.items():
                file.write(f"{label}: {number}\n")

        self.printer.print(f"File saved as {file_path}", FontColor.EVAL)

    def run(self):
        m_pipe, t_pipe = mp.Pipe()

        q_main2vis = mp.Queue() if self.cfg['gui'] else None
        q_vis2main = mp.Queue() if self.cfg['gui'] else None

        processes = [
            mp.Process(target=self.tracking, args=(t_pipe,)),
            mp.Process(target=self.mapping, args=(m_pipe,q_main2vis,q_vis2main)),
        ]
        self.num_running_thread += len(processes)
        if self.cfg['gui']:
            self.num_running_thread += 1
        for p in processes:
            p.start()

        if self.cfg['gui']:
            pipeline_params = munchify(self.cfg["mapping"]["pipeline_params"])
            bg_color = [0, 0, 0]
            background = torch.tensor(
                bg_color, dtype=torch.float32, device=self.device
            )
            gaussians = GaussianModel(self.cfg['mapping']['model_params']['sh_degree'], config=self.cfg)

            params_gui = gui_utils.ParamsGUI(
                pipe=pipeline_params,
                background=background,
                gaussians=gaussians,
                q_main2vis=q_main2vis,
                q_vis2main=q_vis2main,
            )
            gui_process = mp.Process(target=slam_gui.run, args=(params_gui,))
            gui_process.start()
            self.all_trigered += 1


        for p in processes:
            p.join()

        self.printer.terminate()

        for process in mp.active_children():
            process.terminate()
            process.join()


def gen_pose_matrix(R, T):
    pose = np.eye(4)
    pose[0:3, 0:3] = R.cpu().numpy()
    pose[0:3, 3] = T.cpu().numpy()
    return pose
