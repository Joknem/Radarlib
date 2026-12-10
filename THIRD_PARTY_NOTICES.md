# 第三方内容与署名

项目自有源码采用 [MIT 许可证](LICENSE)。第三方内容保留各自的版权与许可声明。

## Marine Systems Simulator 船舶响应数据

`python/radarforge/vessel_data/` 中的 `supply_capytaine.npz`、
`s175_capytaine.npz` 和 `s175_shipx.npz` 提取自
[Thor I. Fossen 的 Marine Systems Simulator](https://github.com/cybergalactic/MSS/tree/5c11c7eb2fe30f929d5828f59b0b28bbfe08896b)，
固定上游提交为 `5c11c7eb2fe30f929d5828f59b0b28bbfe08896b`。

上游版权声明为 `Copyright (c) 2004 Thor I. Fossen`，采用 MIT 许可证，原文保存在
[LICENSE-MSS.txt](python/radarforge/vessel_data/LICENSE-MSS.txt)，并随 Python 包分发。
本项目将原始 MAT 表中的复数运动 RAO 转换为 NPZ，同时转换频率单位和坐标约定。
原始文件摘要、数据路径、处理方法和适用范围见 [海况与船体运动文档](docs/sea-state.md)。

## 外部依赖

Python 与 Rust 依赖分别由 `uv.lock` 和 `Cargo.lock` 固定，各依赖沿用自身的许可证。
Plotly.js 由所安装的 Plotly Python 包提供，本项目不将其源码拷贝到仓库。
