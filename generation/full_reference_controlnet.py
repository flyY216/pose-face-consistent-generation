"""Route 3: full reference image + ordinary IP-Adapter + extracted OpenPose map."""

from ip_adapter_controlnet_common import run


if __name__ == "__main__":
    run(use_face_crop=False, route_name="full_reference_controlnet")
