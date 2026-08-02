"""Route 2: cropped face + ordinary IP-Adapter + extracted OpenPose map."""

from ip_adapter_controlnet_common import run


if __name__ == "__main__":
    run(use_face_crop=True, route_name="cropped_face_controlnet")
