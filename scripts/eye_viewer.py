"""
nerfstudio viewer with "jump to eye view" controls, for `cornea` and `cornea-splat` checkpoints.

The stock viewer can only snap to the dataset's training cameras, which for these captures are
all the one physical camera looking at the person. This adds an "Eye views" panel that puts you
where each eye was, looking back out at the scene, and starts every new browser tab there.

    python scripts/eye_viewer.py --load-config outputs/<experiment>/<method>/<timestamp>/config.yml --port 7008

Run from the repository root.
"""

from __future__ import annotations

import argparse
import math
import threading
import time
from pathlib import Path

import numpy as np

from nerfstudio.configs import base_config  # noqa: F401  (must be imported before `writer`: circular import)

from eyenerf.eye_views import eye_look_direction, eye_positions, silence_debug_dumps
from nerfstudio.utils import writer
from nerfstudio.utils.eval_utils import eval_setup
from nerfstudio.viewer.viewer import VISER_NERFSTUDIO_SCALE_RATIO, Viewer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--load-config", type=Path, required=True, help="config.yml of a finished or running run")
    parser.add_argument("--port", type=int, default=7008)
    parser.add_argument("--fov", type=float, default=90.0, help="field of view (degrees) used when jumping")
    args = parser.parse_args()

    # "inference" skips EyeNeRF's per-pixel cornea geometry, which needs ~10 GB of GPU memory
    # and is only used for training.
    config, pipeline, _, step = eval_setup(args.load_config, eval_num_rays_per_chunk=None, test_mode="inference")
    silence_debug_dumps(pipeline.model)
    config.vis = "viewer"
    config.viewer.websocket_port = args.port

    viewer = Viewer(
        config.viewer,
        log_filename=config.get_base_dir() / config.viewer.relative_log_filename,
        datapath=pipeline.datamanager.get_datapath(),
        pipeline=pipeline,
    )
    config.logging.local_writer.enable = False
    writer.setup_local_writer(config.logging, max_iter=config.max_num_iterations, banner_messages=viewer.viewer_info)
    viewer.init_scene(
        train_dataset=pipeline.datamanager.train_dataset,
        train_state="completed",
        eval_dataset=pipeline.datamanager.eval_dataset,
    )
    viewer.update_scene(step=step)

    views = eye_positions(pipeline.datamanager.get_datapath())
    labels = [label for label, _ in views]
    positions = {label: position for label, position in views}
    server = viewer.viser_server

    def jump(client, label: str) -> None:
        position = positions[label]
        target = position + eye_look_direction(position)
        with client.atomic():
            client.camera.up_direction = (0.0, 0.0, 1.0)
            client.camera.position = tuple(position * VISER_NERFSTUDIO_SCALE_RATIO)
            client.camera.look_at = tuple(target * VISER_NERFSTUDIO_SCALE_RATIO)
            client.camera.fov = math.radians(args.fov)

    with server.add_gui_folder("Eye views"):
        dropdown = server.add_gui_dropdown("Eye", options=labels, initial_value=labels[0])
        jump_button = server.add_gui_button("Jump to eye view")
        next_button = server.add_gui_button("Next eye")

    @jump_button.on_click
    def _(event) -> None:
        jump(event.client, dropdown.value)

    @next_button.on_click
    def _(event) -> None:
        dropdown.value = labels[(labels.index(dropdown.value) + 1) % len(labels)]
        jump(event.client, dropdown.value)

    @server.on_client_connect
    def _(client) -> None:
        def wait_and_jump() -> None:
            # The camera can only be moved once the browser has reported its initial pose.
            for _ in range(100):
                if client.camera.update_timestamp != 0.0:
                    time.sleep(0.3)
                    jump(client, dropdown.value)
                    return
                time.sleep(0.1)

        threading.Thread(target=wait_and_jump, daemon=True).start()

    mean_eye = np.mean([position for _, position in views], axis=0)
    print(f"Eye views ready ({len(views)} eyes, mean position {np.round(mean_eye, 3).tolist()} m)", flush=True)
    while True:
        time.sleep(0.01)


if __name__ == "__main__":
    main()
