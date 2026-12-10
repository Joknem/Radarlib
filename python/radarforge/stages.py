"""无状态节点的生命周期与可序列化身份。"""

from collections.abc import Mapping
from dataclasses import fields, is_dataclass

import numpy as np


class StatelessStage:
    """无状态节点的公共生命周期；每次运行无需隐藏全局状态。"""

    def describe(self):
        """声明实现与版本。"""

        def serial(value):
            if isinstance(value, complex):
                return [value.real, value.imag]
            if is_dataclass(value):
                return {field.name: serial(getattr(value, field.name)) for field in fields(value)}
            if isinstance(value, Mapping):
                return {key: serial(v) for key, v in value.items()}
            if isinstance(value, (tuple, list, np.ndarray)):
                return [serial(v) for v in value]
            return value.item() if isinstance(value, np.generic) else value

        return {
            "implementation": f"{type(self).__module__}:{type(self).__qualname__}",
            "version": "1",
            "stateful": False,
            "parameters": serial(self) if is_dataclass(self) else {},
        }

    def prepare(self, context):
        """无状态节点无需分配状态。"""
        return None

    def finish(self, state, context):
        """无状态节点无需结束处理。"""
