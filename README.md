# single-arm-joint-assembly-planner

单臂 Panthera-HT 的**装配顺序 × 初始桌面布局 × 抓取联合搜索**。在离散候选位置和抓取下，求执行时间（关节时间下界）最短的方案，再用 cuRobo 规划和网格碰撞检查验证。

主线是 [`lattice_joint/`](lattice_joint/README.md)，默认入口：

```bash
python -X utf8 -m lattice_joint.run --model castle10 --quiet
```

## 方法：时空冲突搜索 STC（2026-11-22 起的主线）

从问题里观察到四条性质，并逐条用上：

| 性质 | 怎么用 |
|---|---|
| ① 可行顺序很少，构成一张窄的状态网（frame6：720 个排列 → 48 个顺序、17 个状态） | 顺序不枚举，在状态网上做动态规划 |
| ② 不同顺序经过同一个已装集合时，装配体一样 | “装 p 会不会碰到已装零件”每条箭头只查一次，所有顺序共用 |
| ③ 执行时间是相邻两步之和，两步之间只靠“上一件的抓取”相连（空中移动按关节直线下界计） | 动态规划状态取（已装集合，上一件，上一件的抓取），顺序、位置、抓取一次求出 |
| ④ 桌上零件之间的冲突只发生在两件之间，而且很少 | 先忽略它求下界，只对出现的冲突分枝 |

搜索流程（布局在外，顺序在内）：
1. 每个节点 = 每个零件允许用的（位置，抓取）集合 + 一组先后规矩。节点内先不管桌面冲突，做一次动态规划，得到完整方案和下界 f。
2. 检查方案：桌上两个零件占地重叠，或后装的零件躺在桌上挡住先装零件的取件 / 装配。
3. 有冲突就只为这一对零件加规矩，分成互不重叠的子节点：占地冲突分两支（谁让开）；挡路冲突分三支（挡路的先装 / 挡路的换位置 / 被挡的换选项）。各自重新动态规划。
4. 节点按 f 从小到大取；第一个无冲突的方案就是最优。

IK 目录也换成了重排流程：装配侧 IK → 抓取表 + S/G/A → 装配侧网格检查 → 接近方向预筛 → 取件侧 IK → 取件侧网格检查，把与桌面位置无关的检查都放到最贵的取件 IK 之前。

详细说明、各阶段代码和对比见 [lattice_joint/README.md](lattice_joint/README.md)。

## 结果

从空缓存运行默认入口（含 IK 目录、S/G/A、网格检查、搜索、运动验证；不含抓取生成），与之前主线（按需 IK 目录 + 欧氏代价状态网逆向搜索）对比：

| 模型 | 全流程 | 其中搜索 | 验证后执行时间 |
|---|---|---|---|
| castle10（10 件） | 1345.7 → 341.6 s（22.4 → 5.7 min，−75%） | 948.5 → 84.4 s（快 11.2 倍） | 29.12 → 21.67 s（−25.6%） |
| triangular_frame8（8 件） | 317.9 → 196.8 s（−38%） | 9.6 → 1.3 s | 20.93 → 17.65 s（−15.7%） |
| triangular_frame6（6 件） | 226.6 → 151.7 s（−33%） | 3.1 → 0.5 s | 15.52 → 13.39 s（−13.7%） |

执行时间 = cuRobo 规划 + 网格检查验证通过的方案时长。环境是 RTX 5060 笔记本 GPU（8 GB）。汇报材料：[docs/STC_时空冲突搜索_4页.pptx](docs/STC_时空冲突搜索_4页.pptx)，图和画图脚本在 [docs/figures/](docs/figures)。

## 目录

```
lattice_joint/  主线：IK 目录（merged/catalogue.py）、状态网、时空冲突搜索（time_search.py、conflict_search.py）、验证、回放
                之前的主线原位保留：search.py + prices.py（--search lattice）、merged/ik_lazy.py（--catalogue lazy）
joint_search/   主线复用的场景问题、IK 工具、执行验证器（problem / screen / expand / validate / wrs_check）
lazy_cost/      场景、碰撞检查器、TOPP 计时、cuRobo 路径规划
curobo_bridge/  cuRobo 接口和 Panthera 模型
asmcore/        接触、静力平衡、顺序质量（从 WRS2 取出，不依赖 wrs）
adapters/       与 wrs 耦合的接口层
jbls/  tasks/   早期建模工具；重新生成场景模型时要用
scenes/         场景：triangular_frame6、triangular_frame8、benchmarks（castle10、vision10、dougong10、twin10、rack10、rack10_tall、viaduct10）
experiments/    spacetime_conflict（STC 原型与对比）、ik_pipeline（IK 目录实验）、baselines（先定顺序再排布局）、
                bls_all_orders_20261031（只保留主线仍调用的 sga_orders.py、run.py）
wrs/  sealp/    第三方基础代码（只上传 Panthera 需要的模型数据）
docs/           设计文档、图、结果、汇报材料；项目早期说明在 docs/PROJECT_HISTORY.md
tests/          测试
```

`wrs/`、`sealp/` 和各研究包都是平级顶层包，要从仓库根目录运行。历史实验和旧 beam 搜索脚本只保存在本机 `archive/`（不上传）。

## 环境

已验证的环境：Windows 11、Python 3.11、NVIDIA GPU、PyTorch 2.11（CUDA 12.8）。

1. 安装 PyTorch 和 cuRobo（cuRobo 不在 `requirements.txt` 里，需要按其说明单独安装）。
2. 安装其余依赖：

```bash
pip install -r requirements.txt
```

`wrs` 固定使用 `trimesh==5.0.0`。不要把 WRS2 的同名 `wrs` 包装进同一环境。

## 运行

```bash
python -X utf8 -m lattice_joint.run --model castle10 --quiet                                    # 新主线（默认）
python -X utf8 -m lattice_joint.run --model castle10 --quiet --catalogue lazy --search lattice  # 之前的主线
python -X utf8 -m lattice_joint.run_with_replay --model castle10                               # 全流程 + 导出装配动画 html
```

`--model` 可以是 `triangular_frame6`（默认）、`triangular_frame8`、`castle10`、`vision10`、`twin10` 等。结果写到 `lattice_joint/_output/after/<model>.json`，缓存在 `lattice_joint/_cache/merged/`，可用 `--cache-dir`、`--output-dir` 改。时间搜索下 JSON 里的 `U`、`root` 单位是秒。

基准模型（`scenes/benchmarks`）的底座原点在厚度中心，默认装配中心会自动把 z 设为半个底座厚度。手动传 `--goal-pos` 时 z 要用同样的值，否则装配体会陷进桌面。

已有运行结果的装配动画：`python -X utf8 experiments/spacetime_conflict/replay_default.py <运行目录> <model>`（三角框架也可用）。

## 当前状态与局限

- **最优是相对关节直线下界的**：空中移动不算绕路，真实执行比下界多 4.8%（frame6、frame8）到 7.3%（castle10）。下一步是用真实 cuRobo 时间做外循环。
- **规模**：castle10 搜索 84 s 中约 85% 在动态规划；候选位置增多时搜索时间增长明显，零件更多、状态网更宽的模型还没测。
- 每个桌面位置只保留 8 个抓取，最优是在这些抓取下的最优；还没做敏感性实验。
- `experiments/baselines` 的对比是旧筛选下跑的，需要用当前代码重跑。
- `tests/` 里有 2 个已知失败：`test_vendored_panthera_fk_ik_and_collision` 和 `test_quality_search_runs_on_cpu`，整理之前就存在。

## 来源和许可

- `wrs/`、`sealp/`：来自 `wrs-sealp-assemble`（MIT）。说明见 [docs/WRS_FOUNDATION.md](docs/WRS_FOUNDATION.md)。
- `asmcore/`：来自 WRS2-assembly-planner。
- 第三方许可证在 [`third_party_licenses/`](third_party_licenses)。
