"""
Calibrate device Front-Right-Down orientation.
"""

import spectacularAI
import numpy as np
import os
import json


def define_args(parser):
    parser.add_argument("sdk_recording_path", help="Path to the Spectacular AI SDK recording directory.")
    parser.add_argument(
        "--index",
        type=int,
        default=0,
        help="Camera index that is used for aligning the forward diretion. Default is 0."
    )
    parser.add_argument(
        "--skip_outputs",
        type=int,
        default=0,
        help="Optional: Number of VIO outputs to skip before displaying an image. Default is 0."
    )
    parser.add_argument(
        "--zoom",
        type=float,
        default=1.0,
        help="Optional: Zoom factor for the image selection window. E.g., 2.0 for 2x zoom. Default is 1.0."
    )
    parser.add_argument(
        '--no_confirm',
        action='store_true',
        help='Select double clicked target without confirmation')
    parser.add_argument(
        '--no_gravity',
        action='store_true',
        help='Do not use gravity to compute a Front-Right-Down IMU-to-output matrix and only compute IMU forward vector')
    return parser


def define_subparser(subparsers):
    sub = subparsers.add_parser('calibrate-frd', help=__doc__.strip())
    sub.set_defaults(func=calibrate_frd)
    return define_args(sub)


def draw_rectigle(img, pixel, color):
    import cv2
    x, y = pixel
    CROSSHAIR_SIZE = 15
    CENTER_GAP = 2
    cv2.line(img,
            (x, y - CROSSHAIR_SIZE),
            (x, y - CENTER_GAP),
            color, 1)
    cv2.line(img,
            (x, y + CENTER_GAP),
            (x, y + CROSSHAIR_SIZE),
            color, 1)
    cv2.line(img,
            (x - CROSSHAIR_SIZE, y),
            (x - CENTER_GAP, y),
            color, 1)
    cv2.line(img,
            (x + CENTER_GAP, y),
            (x + CROSSHAIR_SIZE, y),
            color, 1)


def load_frame(recording_path, camera_index, skip_frames, cam_calib):
    import cv2
    base_name = "data" if camera_index == 0 else f"data{camera_index + 1}"
    for suffix in ("ts", "mov", "avi", "mp4", "mkv"):
        video_path = os.path.join(recording_path, f"{base_name}.{suffix}")
        if os.path.isfile(video_path):
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open video file: {video_path}")
            frame = None
            for i in range(skip_frames + 1):
                ok, frame = cap.read()
                if not ok or frame is None:
                    cap.release()
                    raise RuntimeError(f"Video '{video_path}' ended after {i} frame(s).")
            cap.release()
            return frame

    bin_path = os.path.join(recording_path, f"{base_name}.bin")
    if os.path.isfile(bin_path):
        width, height, pixel_format = cam_calib.get("imageWidth"), cam_calib.get("imageHeight"), "gray"
        meta_path = bin_path + ".json"
        if os.path.isfile(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
                width = meta.get("width", width)
                height = meta.get("height", height)
                pixel_format = meta.get("pixelFormat", pixel_format)
        fmt = {"gray": (1, np.uint8, 1), "gray16le": (2, np.uint16, 1), "rgb24": (3, np.uint8, 3), "rgb32": (4, np.uint8, 4)}
        bpp, dtype, ch = fmt[pixel_format]
        frame_bytes = width * height * bpp
        with open(bin_path, "rb") as f:
            f.seek(skip_frames * frame_bytes)
            raw = f.read(frame_bytes)
        arr = np.frombuffer(raw, dtype=dtype)
        if ch == 1:
            img = arr.reshape((height, width))
            return (img >> 8).astype(np.uint8) if dtype == np.uint16 else img
        img = arr.reshape((height, width, ch))
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR if ch == 3 else cv2.COLOR_RGBA2BGR)

    frames_dir = os.path.join(recording_path, f"frames{camera_index + 1}")
    if os.path.isdir(frames_dir):
        files = sorted(f for f in os.listdir(frames_dir) if f.lower().endswith((".png", ".jpg", ".jpeg")))
        return cv2.imread(os.path.join(frames_dir, files[skip_frames]), cv2.IMREAD_UNCHANGED)

    raise FileNotFoundError(f"No video file or frames folder found for camera {camera_index} in '{recording_path}'.")


def estimate_gravity_down_imu(recording_path, calibration_json):
    samples = []
    with open(os.path.join(recording_path, "data.jsonl")) as f:
        for line in f:
            if "accelerometer" not in line: continue
            try:
                sensor = json.loads(line).get("sensor")
            except json.JSONDecodeError:
                continue
            if sensor is not None and sensor.get("type") == "accelerometer":
                samples.append(sensor["values"])
    if not samples:
        raise RuntimeError("No accelerometer samples found in data.jsonl.")
    acc = np.asarray(samples, dtype=np.float64)
    if np.linalg.norm(np.std(acc, axis=0)) > 0.5:
        print("Warning: High accelerometer variance; ensure the device was stationary during recording.")
    mean_acc = np.mean(acc, axis=0)
    bias = calibration_json.get("accelerometer", {}).get("additiveBias")
    if bias is not None:
        mean_acc = mean_acc - np.asarray(bias, dtype=np.float64)
    return -mean_acc / np.linalg.norm(mean_acc)


class RayApp:
    def __init__(self, args):
        self.args = args
        self.index = args.index
        with open(os.path.join(args.sdk_recording_path, 'calibration.json')) as f:
            self.calibration_json = json.load(f)
        num_cams =  len(self.calibration_json['cameras'])
        if (self.index >= num_cams): raise Exception(f"Too large camera index {self.index}, must be between 0 and {num_cams - 1} (inclusive).")
        self.imuToCam = np.array(self.calibration_json['cameras'][args.index]['imuToCamera'])

    def run(self):
        import cv2

        cam_calib = self.calibration_json['cameras'][self.index]
        image = load_frame(self.args.sdk_recording_path, self.index, self.args.skip_outputs, cam_calib)
        if image is None:
            print("No frame")
            return

        # --- Get Pixel from User Click (with zoom) ---
        zoom_factor = self.args.zoom
        if zoom_factor < 0.1:
            print("Warning: Zoom factor is very small, clamping to 0.1.")
            zoom_factor = 0.1

        if zoom_factor != 1.0:
            display_image = cv2.resize(image, None, fx=zoom_factor, fy=zoom_factor, interpolation=cv2.INTER_LINEAR)
        else:
            display_image = image

        if display_image.ndim == 2:
            display_image = cv2.cvtColor(display_image, cv2.COLOR_GRAY2BGR)

        window_name = "Double-click target. Press SPACE to confirm selection. Use W, A, S, D keys to fine tune target."
        cv2.namedWindow(window_name)
        clicked_point = None
        hover_point = None
        def mouse_callback(event, x, y, *args, **kwargs):
            nonlocal clicked_point, hover_point
            if event == cv2.EVENT_LBUTTONDBLCLK:
                clicked_point = (x, y)
            elif event == cv2.EVENT_MOUSEMOVE:
                hover_point = (x, y)
        cv2.setMouseCallback(window_name, mouse_callback)

        print("Please double-click on a point in the image to select it. Press SPACE to confirm selection. Use W, A, S, D keys to fine tune target.")
        self.original_point = None
        selected_point = None
        while True:
            temp_img = display_image.copy()
            if hover_point: draw_rectigle(temp_img, hover_point, (0, 20, 225))
            if selected_point: draw_rectigle(temp_img, selected_point, (20, 225, 0))

            # 4. Update the image to be displayed
            cv2.imshow(window_name, temp_img)

            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord("q"):
                return
            elif key == ord("w") and selected_point: clicked_point = (selected_point[0], selected_point[1] - 1)
            elif key == ord("a") and selected_point: clicked_point = (selected_point[0] - 1, selected_point[1])
            elif key == ord("s") and selected_point: clicked_point = (selected_point[0], selected_point[1] + 1)
            elif key == ord("d") and selected_point: clicked_point = (selected_point[0] + 1, selected_point[1])
            elif key != 0xFF:
                if not self.args.no_confirm and self.original_point is not None:
                    break
            if clicked_point is not None:
                x, y = clicked_point
                selected_point = (x, y)
                self.original_point = (x / zoom_factor, y / zoom_factor)
                clicked_point = None

        if self.original_point is None:
            print("No point was selected. Exiting.")
            return

        main_camera = spectacularAI.calibration.Camera(cam_calib, width=image.shape[1], height=image.shape[0])
        ray = main_camera.pixelToRay(*self.original_point)
        if ray is None:
            print("pixelToRay failed (outside valid FoV?)")
            return

        camToImu = self.imuToCam[:3,:3].transpose()
        self.rayImu = camToImu @ ray

        if not self.args.no_gravity:
            downVectorImu = estimate_gravity_down_imu(self.args.sdk_recording_path, self.calibration_json)
            rightVectorImu = np.cross(downVectorImu, self.rayImu)
            forwardVectorImu = np.cross(rightVectorImu, downVectorImu)

            self.frd = np.eye(4)
            self.frd[:3,:3] = np.hstack([v[:, np.newaxis] / np.linalg.norm(v) for v in [forwardVectorImu, rightVectorImu, downVectorImu]]).transpose()
            self.rayImu = self.frd[0, :3]

        self.displayResults()

    def displayResults(self):
        print("\n" + "="*45)
        print("Camera ray in World coordinates")
        print("="*45)
        print(f"Original pixel coordinates: {self.original_point}")
        print(f"Ray direction (IMU): {np.array2string(self.rayImu, precision=4)}")
        print("="*45)
        print('Updated calibration.json:\n')
        self.calibration_json['imuForward'] = self.rayImu.tolist()
        if not self.args.no_gravity:
            self.calibration_json['imuToOutput'] = self.frd.tolist()
        print(json.dumps(self.calibration_json, indent=2))


def calibrate_frd(args):
    app = RayApp(args)
    app.run()


if __name__ == '__main__':
    def parse_args():
        import argparse
        parser = argparse.ArgumentParser(description=__doc__.strip())
        parser = define_args(parser)
        return parser.parse_args()

    calibrate_frd(parse_args())
