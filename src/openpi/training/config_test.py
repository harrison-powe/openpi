import pathlib

import numpy as np
import pytest

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.models import pi0_config
from openpi.models import tokenizer as _tokenizer
from openpi.training import config as _config


@pytest.fixture(autouse=True)
def _stub_tokenizer(monkeypatch):
    monkeypatch.setattr(_tokenizer, "PaligemmaTokenizer", lambda _: object())


def _create_data_config(
    factory: _config.LeRobotSO101DataConfig | None = None,
    model_config: pi0_config.Pi0Config | None = None,
) -> _config.DataConfig:
    return (factory or _config.LeRobotSO101DataConfig()).create(
        pathlib.Path("unused_assets"), model_config or pi0_config.Pi0Config()
    )


def _policy_input(actions: np.ndarray) -> dict:
    image = np.zeros((4, 5, 3), dtype=np.uint8)
    return {
        "observation/state": np.array([1, 2, 3, 4, 5, 60], dtype=np.float32),
        "observation/image": image,
        "observation/wrist_image": image,
        "actions": actions,
        "prompt": "Move the cube.",
    }


def test_so101_data_config_default_repack():
    scene = np.full((4, 5, 3), 1, dtype=np.uint8)
    wrist = np.full((4, 5, 3), 2, dtype=np.uint8)
    state = np.arange(6, dtype=np.float32)
    actions = np.arange(12, dtype=np.float32).reshape(2, 6)
    prompt = "Pick up the cube."

    data_config = _create_data_config()
    result = _transforms.compose(data_config.repack_transforms.inputs)(
        {
            "observation.images.scene": scene,
            "observation.images.wrist": wrist,
            "observation.state": state,
            "action": actions,
            "prompt": prompt,
        }
    )

    assert np.array_equal(result["observation/image"], scene)
    assert np.array_equal(result["observation/wrist_image"], wrist)
    assert np.array_equal(result["observation/state"], state)
    assert np.array_equal(result["actions"], actions)
    assert result["prompt"] == prompt


def test_so101_data_config_custom_repack():
    custom_repack = _transforms.Group(
        inputs=[
            _transforms.RepackTransform(
                {
                    "observation/image": "observation.images.overhead",
                    "observation/wrist_image": "observation.images.hand",
                    "observation/state": "observation.state",
                    "actions": "action",
                    "prompt": "prompt",
                }
            )
        ]
    )
    overhead = np.full((4, 5, 3), 3, dtype=np.uint8)
    hand = np.full((4, 5, 3), 4, dtype=np.uint8)

    data_config = _create_data_config(_config.LeRobotSO101DataConfig(repack_transforms=custom_repack))
    result = _transforms.compose(data_config.repack_transforms.inputs)(
        {
            "observation.images.overhead": overhead,
            "observation.images.hand": hand,
            "observation.state": np.zeros(6, dtype=np.float32),
            "action": np.zeros((2, 6), dtype=np.float32),
            "prompt": "Move the cube.",
        }
    )

    assert data_config.repack_transforms is custom_repack
    assert np.array_equal(result["observation/image"], overhead)
    assert np.array_equal(result["observation/wrist_image"], hand)


def test_so101_data_config_applies_delta_actions_by_default():
    absolute_actions = np.array(
        [[2, 4, 6, 8, 10, 70], [0, 1, 2, 3, 4, 80]],
        dtype=np.float32,
    )
    data_config = _create_data_config()

    transformed = _transforms.compose(data_config.data_transforms.inputs)(_policy_input(absolute_actions.copy()))

    expected_deltas = np.array(
        [[1, 2, 3, 4, 5, 70], [-1, -1, -1, -1, -1, 80]],
        dtype=np.float32,
    )
    assert np.array_equal(transformed["actions"], expected_deltas)
    restored = _transforms.compose(data_config.data_transforms.outputs)(
        {"state": transformed["state"], "actions": transformed["actions"].copy()}
    )
    assert np.array_equal(restored["actions"], absolute_actions)


def test_so101_data_config_can_disable_delta_actions():
    absolute_actions = np.array(
        [[2, 4, 6, 8, 10, 70], [0, 1, 2, 3, 4, 80]],
        dtype=np.float32,
    )
    data_config = _create_data_config(_config.LeRobotSO101DataConfig(use_delta_joint_actions=False))

    assert not any(isinstance(transform, _transforms.DeltaActions) for transform in data_config.data_transforms.inputs)
    assert not any(
        isinstance(transform, _transforms.AbsoluteActions) for transform in data_config.data_transforms.outputs
    )
    transformed = _transforms.compose(data_config.data_transforms.inputs)(_policy_input(absolute_actions.copy()))
    assert np.array_equal(transformed["actions"], absolute_actions)


def test_so101_data_config_action_sequence_key_is_overridable():
    assert _create_data_config().action_sequence_keys == ("action",)

    data_config = _create_data_config(
        _config.LeRobotSO101DataConfig(action_sequence_keys=("command",)),
    )
    assert data_config.action_sequence_keys == ("command",)


def test_so101_data_config_preserves_prompt_from_task():
    data_config = _create_data_config(
        _config.LeRobotSO101DataConfig(base_config=_config.DataConfig(prompt_from_task=True))
    )

    assert data_config.prompt_from_task is True


@pytest.mark.parametrize(
    ("model_config", "expected_model_type", "expected_quantile_norm"),
    [
        (pi0_config.Pi0Config(), _model.ModelType.PI0, False),
        (pi0_config.Pi0Config(pi05=True), _model.ModelType.PI05, True),
    ],
)
def test_so101_data_config_resolves_model_type_and_normalization(
    model_config, expected_model_type, expected_quantile_norm
):
    data_config = _create_data_config(model_config=model_config)

    assert data_config.data_transforms.inputs[0].model_type == expected_model_type
    assert data_config.use_quantile_norm is expected_quantile_norm


def test_so101_data_config_has_no_repo_default():
    data_config = _create_data_config()

    assert data_config.repo_id is None
    assert data_config.asset_id is None


@pytest.mark.parametrize("config_name", ["pi0_so101_cube_lora", "pi05_so101_cube_lora"])
def test_so101_harrison_config_names_resolve(config_name):
    assert _config.get_config(config_name).name == config_name
