<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="brand/wordmark-dark.svg">
  <img alt="OlympicBench" src="brand/wordmark-light.svg" width="375">
</picture>

<h3>OlympicBench: Can Agents Win Olympic Events?</h3>

<p>智能体能赢下奥运项目吗？</p>

19 个奥运项目，一台仿真的 Unitree G1 人形机器人。编程智能体编写控制器；<br>每项成绩按对应的赛道或模拟计分标准换算。

<p>
<a href="https://olympicbench.com"><img alt="Website: olympicbench.com" src="https://img.shields.io/badge/website-olympicbench.com-005EFF"></a>
<a href="https://olympicbench.com/watch/"><img alt="Watch replays" src="https://img.shields.io/badge/watch-replays-FF0000"></a>
<a href="https://mujoco.org"><img alt="Physics: MuJoCo" src="https://img.shields.io/badge/physics-MuJoCo-000000"></a>
<a href="https://hub.harborframework.com/orgs/olympicbench/datasets/OlympicBench"><img alt="Harbor Hub: olympicbench/OlympicBench" src="https://img.shields.io/badge/Harbor%20Hub-olympicbench%2FOlympicBench-0FA911"></a>
<a href="harbor.md"><img alt="19 Harbor tasks" src="https://img.shields.io/badge/Harbor-19%20tasks-FFDB00"></a>
</p>

[快速开始](#快速开始) · [排行榜](#排行榜) · [回放](#观看回放) · [项目](events.md) · [策略与评测](https://olympicbench.com/policy/) · [文档](README.md) · [网站](https://olympicbench.com) · [引用](#引用) · [English](../README.md)

</div>

<p align="center">
<a href="https://olympicbench.com/watch/"><img src="replay/gallery/hero_sprint.jpg" alt="转播回放器中的 100 米短跑" width="100%"></a>
<br><sub>转播回放器中的 100 米短跑 · <a href="https://olympicbench.com/watch/">打开回放器</a> · <a href="replays.md">查看已有回放</a></sub>
</p>

OlympicBench（未发布开发版 `1.4.0.dev0`）是一个面向**编程智能体**的 3D 全身人形机器人物理基准，基于 MuJoCo 和 43 自由度的 Unitree G1 构建。智能体为 19 个项目（15 夏季 + 4 冬季）编写 Python 控制器（`SubmittedPolicy`），所有项目均打包为 [Harbor 任务](harbor.md)，在 5 个种子上评分并以项目目标值为基准校准（1000 分）。详见[中文指南](guide.zh-CN.md)和[全部 19 个项目](events.md)。

## 排行榜

> 以下为 v1 历史榜单，表中的纪录指旧版模拟项目的 1000 分目标。仓库中的 80 份回放不能复现完整五种子成绩。详见[回放核对](leaderboard.md)和[新版基线复测](SCORING.md)。下文 Harbor 和 PyPI 命令对应已发布版本，本地开发版请在仓库根目录运行 `pip install -e .`。

前沿编程智能体为 13 个 v1 项目各编写了一个控制器。历史榜单沿用原判分规则，五次均须通过完整性检查，至少三次有效且最佳成绩达到 650 分才能通过。**Elo (0–100%)** 为 Bradley-Terry 评分对 1500 分场均水平的期望胜率（[公式与分项成绩](leaderboard.md)）。

| 模型 | 通过 | 旧版基准纪录 | 金牌 | 银牌 | 铜牌 | 十项全能 (10) | 全能总分 (13) | Elo (0–100%) | 精彩回放 |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :--- |
| GPT 6.1 Sol | 9/13 | 1 | 7 | 1 | 0 | 6247.6 | 8059.4 | 57.3% | [链球 18.72m](https://olympicbench.com/watch/#e=hammer_throw&r=replays/hammer_throw/gpt-6.1-sol_reasoning_high__s0.olyr) |
| GPT 6.3 Astra | 9/13 | 0 | 6 | 3 | 0 | 5617.8 | 7455.3 | 53.5% | — |
| GPT 6 Astra | 8/13 | 1 | 6 | 1 | 0 | 5368.4 | 7176.4 | 53.9% | [链球 17.01m](https://olympicbench.com/watch/#e=hammer_throw&r=replays/hammer_throw/gpt-6-astra_reasoning_high__s0.olyr) |
| Gemini 4 Neon | 7/13 | 0 | 7 | 0 | 0 | 4573.4 | 6412.9 | 51.7% | [跳高 1.44m](https://olympicbench.com/watch/#e=high_jump&r=replays/high_jump/gemini-4-neon_reasoning_high__s0.olyr) |
| GPT 6.2 Astra | 4/13 | 0 | 2 | 2 | 0 | 2424.2 | 3360.9 | 34.8% | — |
| Gemini 4 Carbon | 2/13 | 0 | 1 | 1 | 0 | 0.0 | 1663.8 | 26.8% | [场地自行车 6.90s](https://olympicbench.com/watch/#e=cycling&r=replays/cycling/gemini-4-carbon_reasoning_high__s404.olyr) |
| Reference policy | 13/13 | 0 | 13 | 0 | 0 | 8915.6 | 11512.5 | 72.6% | [链球 14.82m](https://olympicbench.com/watch/#e=hammer_throw&r=replays/hammer_throw/reference_oracle__s0.olyr) |

各项目成绩见 [leaderboard.md](leaderboard.md)；交互式 Waffle/Pareto 图表与数据导出见 [olympicbench.com/leaderboard](https://olympicbench.com/leaderboard/)。

## 快速开始

使用 Harbor 和 Docker 跑一次跳远参考策略。

```sh
uv tool install harbor
harbor run -t olympicbench/olympics-long-jump@v1 --agent oracle
```

要让智能体跑完 19 个任务，使用 `harbor run -d olympicbench/OlympicBench@v1 --agent <agent> --model <model>`。[Harbor Hub](https://hub.harborframework.com/orgs/olympicbench/datasets/OlympicBench) · [数据集清单](../harbor_tasks/dataset.toml)

也可以安装 Python CLI，在本机验证内置跳远基线。[PyPI](https://pypi.org/project/olympicbench/)

```sh
pip install olympicbench
olympics list
olympics verify --event long_jump
```

使用 `olympics eval --event long_jump --policy path/to/policy.py:SubmittedPolicy --isolated` 评测自己的策略。环境要求、源码开发、无头渲染、Docker 与真实传感器困难模式见完整指南。[中文指南](guide.zh-CN.md#快速开始) · [英文指南](quickstart.md)

## 计分

当前开发版保留五次仿真，**一次有效成绩达到银牌线即可通过**（`reward = 1`）。五次都要通过物理完整性检查。任何一次违反完整性要求，即使另一次拿到金牌，整项也不通过。

铜牌 400 分、银牌 650 分、金牌 850 分、项目目标 1000 分，最高 1200 分。计时项目合法完赛至少 351 分。金牌与目标差距较大时，金牌以上使用对数曲线。评估稳定性时，可以同时比较最佳分、五次均分和有效达银次数。详见[计分规则](scoring-rules.md)和[19 个项目的基线校准](SCORING.md)。

## 观看回放

在 [olympicbench.com/watch](https://olympicbench.com/watch/) 的 WebGPU 转播回放器中同场对比最初的四个模型和参考策略（[全部回放链接](replays.md)），或使用仓库内置的 80 个 `.olyr` 回放文件（`web/public/replays/`）在本地启动：

```sh
cd web && npm ci && npm run dev    # http://127.0.0.1:5301/
```

## 贡献

欢迎贡献新项目、策略、分数和回放：见 [CONTRIBUTING.md](../CONTRIBUTING.md) 或提交 [GitHub issue](https://github.com/reacher-z/OlympicBench/issues)。

## 引用

```bibtex
@misc{olympicbench2026,
  title  = {OlympicBench: Can Agents Win Olympic Events?},
  author = {{OlympicBench contributors}},
  year   = {2026},
  url    = {https://github.com/reacher-z/OlympicBench}
}
```

GitHub 的 “Cite this repository” 按钮读取的是 [CITATION.cff](../CITATION.cff) 中的同一条目。

## 许可证

代码：[Apache License 2.0](../LICENSE)。`assets/menagerie/unitree_g1/` 中的 Unitree G1 模型文件：BSD-3-Clause（[LICENSE](../assets/menagerie/unitree_g1/LICENSE)）。第三方网页资源：[web/ASSETS.md](../web/ASSETS.md)。

## Star History

<a href="https://star-history.com/#reacher-z/OlympicBench&Date"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=reacher-z/OlympicBench&type=Date&theme=dark">
  <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=reacher-z/OlympicBench&type=Date" width="600">
</picture></a>
