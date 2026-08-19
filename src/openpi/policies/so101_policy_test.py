import numpy as np
import pytest

from openpi.models import model as _model
from openpi.models import pi0_config
from openpi.policies import so101_policy


def _make_input(base_image: np.ndarray, wrist_image: np.ndarray) -> dict:
    return {
        "observation/state": np.arange(so101_policy.SO101_ACTION_DIM, dtype=np.float32),
        "observation/image": base_image,
        "observation/wrist_image": wrist_image,
    }


def test_pi0_inputs_convert_uint8_hwc_images():
    base_image = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
    wrist_image = np.flip(base_image, axis=1).copy()
    data = _make_input(base_image, wrist_image)

    result = so101_policy.SO101Inputs(model_type=_model.ModelType.PI0)(data)

    assert set(result["image"]) == {"base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"}
    assert np.array_equal(result["image"]["base_0_rgb"], base_image)
    assert np.array_equal(result["image"]["left_wrist_0_rgb"], wrist_image)
    assert np.array_equal(result["image"]["right_wrist_0_rgb"], np.zeros_like(base_image))
    assert result["image_mask"] == {
        "base_0_rgb": np.True_,
        "left_wrist_0_rgb": np.True_,
        "right_wrist_0_rgb": np.False_,
    }
    assert np.array_equal(result["state"], data["observation/state"])


def test_pi05_inputs_use_pi0_schema():
    image = np.zeros((4, 5, 3), dtype=np.uint8)
    model_type = pi0_config.Pi0Config(pi05=True).model_type

    result = so101_policy.SO101Inputs(model_type=model_type)(_make_input(image, image))

    assert set(result["image"]) == {"base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"}
    assert result["image_mask"]["right_wrist_0_rgb"] == np.False_


def test_inputs_convert_float_chw_images_to_uint8_hwc():
    base_image = np.linspace(0.0, 1.0, 3 * 2 * 4, dtype=np.float32).reshape(3, 2, 4)
    wrist_image = np.flip(base_image, axis=2).copy()

    result = so101_policy.SO101Inputs(model_type=_model.ModelType.PI0)(_make_input(base_image, wrist_image))

    expected_base = (255 * base_image).astype(np.uint8).transpose(1, 2, 0)
    expected_wrist = (255 * wrist_image).astype(np.uint8).transpose(1, 2, 0)
    assert result["image"]["base_0_rgb"].shape == (2, 4, 3)
    assert result["image"]["base_0_rgb"].dtype == np.uint8
    assert np.array_equal(result["image"]["base_0_rgb"], expected_base)
    assert np.array_equal(result["image"]["left_wrist_0_rgb"], expected_wrist)


def test_inputs_forward_prompt():
    image = np.zeros((4, 5, 3), dtype=np.uint8)
    data = _make_input(image, image)
    data["prompt"] = "Pick up the cube."

    result = so101_policy.SO101Inputs(model_type=_model.ModelType.PI0)(data)

    assert result["prompt"] == data["prompt"]


def test_inputs_forward_actions():
    image = np.zeros((4, 5, 3), dtype=np.uint8)
    data = _make_input(image, image)
    data["actions"] = np.arange(3 * so101_policy.SO101_ACTION_DIM, dtype=np.float32).reshape(3, -1)

    result = so101_policy.SO101Inputs(model_type=_model.ModelType.PI0)(data)

    assert result["actions"] is data["actions"]


def test_outputs_slice_actions_to_six_dimensions_with_leading_dimensions():
    actions = np.arange(2 * 3 * 10, dtype=np.float32).reshape(2, 3, 10)

    result = so101_policy.SO101Outputs()({"actions": actions})

    assert result["actions"].shape == (2, 3, so101_policy.SO101_ACTION_DIM)
    assert np.array_equal(result["actions"], actions[..., : so101_policy.SO101_ACTION_DIM])


def test_inputs_reject_pi0_fast():
    with pytest.raises(ValueError, match=r"SO-101 currently supports only pi0 and pi0\.5 models"):
        so101_policy.SO101Inputs(model_type=_model.ModelType.PI0_FAST)
