# q2m3：量子经典混合 QM/MM 模拟框架

[English](README.md) | [简体中文](README_CN.md)

<p align="center">
  <img src="doc/source/_static/logo.svg" alt="q2m3 logo" width="360">
</p>

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Documentation](https://github.com/yjmaxpayne/q2m3/actions/workflows/docs.yml/badge.svg)](https://github.com/yjmaxpayne/q2m3/actions/workflows/docs.yml)
[![Docs](https://img.shields.io/badge/docs-latest-blue)](https://yjmaxpayne.github.io/q2m3/zh_CN/)
[![codecov](https://codecov.io/gh/yjmaxpayne/q2m3/graph/badge.svg)](https://codecov.io/gh/yjmaxpayne/q2m3)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20114945.svg)](https://doi.org/10.5281/zenodo.20114945)
[![PennyLane](https://img.shields.io/badge/PennyLane-%3E%3D0.44.0-01A982)](https://pennylane.ai/)
[![Catalyst](https://img.shields.io/badge/Catalyst-%3E%3D0.14.0-01A982)](https://github.com/PennyLaneAI/catalyst)
[![PySCF](https://img.shields.io/badge/PySCF-%3E%3D2.0.0-blue)](https://pyscf.org/)

> **v0.5.0 更新亮点**
>
> - 自洽嵌入 SQD：`q2m3.sqd.run_sqd_embedded` 在 MM 环境中求解 SQD 活性空间，迭代至 QM 密度与环境响应自洽。
>   `model="point_charge"` 使用固定 MM 电荷，`model="pe"` 经 cppe 使用极化嵌入（PE）。QM 区可以包含多个分子。
> - SQD 蒙特卡洛支持 PE：`SQDSolvationConfig` 接受 `model`、`frame` 与 `solvent`。
>   `q2m3.solvation.ensemble` 把独立种子合并为系综统计。
> - 环境模型：新模块 `q2m3.environment` 描述溶剂物种、放置的分子与 PE 参数。包内附带一组 LGPL-3.0 的 PE 水参数。
> - 标定示例：吡啶与一个水分子（S66 #18，HF/6-31G\*）中，PE 回收超分子弛豫能的 0.675，点电荷回收 0.118。
>   见 [`pe_water_calibration.py`](examples/sqd/pe_water_calibration.py)。
> - 尚未发布，仅源码检出可用：`run_sqd_embedded` 可选密度拟合，嵌入结果可以按带版本的 JSON 写出和读回。
>
> 全部结果均为经典模拟。已知限制见 [SQD 指南](https://yjmaxpayne.github.io/q2m3/zh_CN/user-guide/sqd.html)。

q2m3 是量子经典混合 QM/MM（量子力学 / 分子力学）研究框架。
它将 PySCF 分子模型连接到 PennyLane 量子算法和资源估计。

项目目前处于 alpha 概念验证阶段。
现有小体系检查不足以证明其具备生产级化学精度。
解释结果前，请阅读各示例的适用条件。

## 安装

q2m3 要求 Python 3.11+。
使用库时，请在虚拟环境中安装：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install q2m3
```

运行示例时，请使用源码仓库和 [uv](https://docs.astral.sh/uv/getting-started/installation/)：

```bash
git clone https://github.com/yjmaxpayne/q2m3.git
cd q2m3
uv sync
```

各示例指南列出了可选依赖和运行命令。

SQD 工作流的极化嵌入（PE）需要两个可选 extra：

```bash
uv sync --frozen --extra sqd --extra pe
```

## 示例与文档

请从[示例指南](examples/README_CN.md)开始。
各章节说明输入、输出和科学边界。

| 主题 | 指南 |
| --- | --- |
| 量子相位估计（QPE） | [QPE 示例](examples/qpe/README.md) |
| 基于采样的量子对角化（SQD） | [SQD 示例](examples/sqd/README.md) |
| QM/MM 与溶剂化 | [QM/MM 示例](examples/qmmm/README.md) |
| 片段相互作用 | [片段示例](examples/fragments/README_CN.md) |
| 量子资源估计 | [资源示例](examples/resources/README.md) |
| 编译与运行成本 | [性能示例](examples/performance/README.md) |

[文档站点](https://yjmaxpayne.github.io/q2m3/zh_CN/)提供教程、模型假设和 API 参考。

## 开发、引用与许可证

[开发指南](doc/source/development.rst)列出了测试、代码检查和文档构建命令。
请遵循[贡献约定](doc/source/development.rst#contribution-notes)。
不要提交生成的输出文件。

研究工作应引用实际使用的版本。
[CITATION.cff](CITATION.cff)提供引用元数据。
q2m3 采用 [MIT 许可证](LICENSE)。
`src/q2m3/data/` 中的第三方数据保留各自的许可证，详见[该目录的 README](src/q2m3/data/README.md)。
