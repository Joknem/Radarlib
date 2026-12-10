"""采集检查点的显式状态编码与配置身份，不保存可执行对象或 pickle。"""

import base64
import hashlib
import math
from collections.abc import Mapping
from dataclasses import fields, is_dataclass

import numpy as np


def encode_state(value):
    """将有界状态编码成自包含 JSON；数组保留 dtype、shape 和逐字节内容。"""
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "biufc":
            raise TypeError("检查点只支持布尔、整数、浮点和复数数组")
        data = np.ascontiguousarray(value).tobytes()
        return {
            "type": "array",
            "dtype": value.dtype.str,
            "shape": list(value.shape),
            "base64": base64.b64encode(data).decode("ascii"),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    if isinstance(value, Mapping):
        if not all(isinstance(k, str) for k in value):
            raise TypeError("检查点状态字典键必须为字符串")
        return {"type": "mapping", "items": {k: encode_state(v) for k, v in value.items()}}
    if isinstance(value, (tuple, list)):
        return {
            "type": "tuple" if isinstance(value, tuple) else "list",
            "items": [encode_state(v) for v in value],
        }
    if isinstance(value, complex):
        return {"type": "complex", "real": value.real, "imag": value.imag}
    if isinstance(value, np.generic):
        return encode_state(value.item())
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"检查点不能隐式保存 {type(value).__name__} 对象")


def decode_state(value):
    """验证二进制长度与摘要后还原状态；不导入用户模块。"""
    if not isinstance(value, dict):
        return value
    kind = value.get("type")
    if kind == "array":
        dtype, shape = np.dtype(value["dtype"]), value["shape"]
        if (
            dtype.kind not in "biufc"
            or not isinstance(shape, list)
            or any(type(n) is not int or n < 0 for n in shape)
        ):
            raise ValueError("检查点数组 dtype 或 shape 无效")
        data = base64.b64decode(value["base64"], validate=True)
        if (
            len(data) != math.prod(shape) * dtype.itemsize
            or hashlib.sha256(data).hexdigest() != value["sha256"]
        ):
            raise ValueError("检查点数组长度或摘要不一致")
        return np.frombuffer(data, dtype=dtype).reshape(shape).copy()
    if kind == "mapping":
        return {k: decode_state(v) for k, v in value["items"].items()}
    if kind in {"tuple", "list"}:
        items = [decode_state(v) for v in value["items"]]
        return tuple(items) if kind == "tuple" else items
    if kind == "complex":
        return complex(value["real"], value["imag"])
    raise ValueError("不支持的检查点状态编码")


def configuration_identity(value):
    """固定物理配置；自定义对象必须显式声明身份，不能仅凭类名认作相同。"""
    from .frontend_stream import _hash_value

    name = f"{type(value).__module__}:{type(value).__qualname__}"
    if isinstance(value, np.ndarray):
        return {"array_sha256": _hash_value(value)}
    if isinstance(value, Mapping):
        return {str(k): configuration_identity(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [configuration_identity(v) for v in value]
    if isinstance(value, np.generic):
        return configuration_identity(value.item())
    if isinstance(value, complex):
        return {"complex": configuration_identity([value.real, value.imag])}
    if isinstance(value, float) and value.is_integer():
        # JSON 经浏览器往返会把 1.0 写成 1；物理配置按相同实数认作同一身份。
        # 协议版本/计数的类型校验仍由各入口单独执行，数组 dtype 仍进入摘要。
        return int(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    provider = getattr(value, "checkpoint_identity", None)
    if callable(provider):
        return {"type": name, "identity": configuration_identity(provider())}
    if is_dataclass(value):
        return {
            "type": name,
            "fields": {
                f.name: configuration_identity(getattr(value, f.name)) for f in fields(value)
            },
        }
    raise ValueError(f"自定义物理对象 {name} 需要 checkpoint_identity 才能直接恢复")


def pack_block(block):
    """保存 CPI 尚未消费的距离像，包括来源证据和全部实际坐标。"""
    from .io import block_metadata

    return {
        "metadata": block_metadata(block),
        **{
            name: getattr(block, name)
            for name in ("data", "validity", "range_axis_m", "pulse_times_s")
        },
    }


def unpack_block(value):
    """复用距离像协议验证恢复余量，不在这里生成或推断任何 IQ。"""
    from .data import ChannelDescriptor, RangeProfileBlock

    meta = dict(value["metadata"])
    meta["channels"] = tuple(ChannelDescriptor(**v) for v in meta["channels"])
    return RangeProfileBlock(
        **meta, **{k: value[k] for k in ("data", "validity", "range_axis_m", "pulse_times_s")}
    )
