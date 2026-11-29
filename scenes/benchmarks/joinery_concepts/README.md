# 两种十零件榫卯概念

仅建模与可视化，未运行机器人实验。两种模型均为 10 个可动件 + 1 个固定底座。

- 方案一 castle10：城堡柱头交叉槽、两方向梁端半搭接、开窗托板和双脚连接件。
- 方案二 dougong10：两根立柱、两斗座、两级交叉托臂、开窗承梁、翼形压顶；原创斗拱风格，不是传统建筑测绘复刻。
- viewer.html：离线可旋转预览，可切换方案、爆炸图、零件高亮及示意装配步骤。
- ../castle10/ 与 ../dougong10/：presentation.png、局部米制 STL、整体毫米 STL、毫米制着色 GLB、model.json、geometry_report.json。
- 两个同名 Python 文件：参数化模型源代码；joinery_preview.py：导出和可视化脚本。

## 边界

基础检查覆盖封闭网格、单体连通、正体积、最终状态无穿透、声明支撑的水平接触面存在。没有计算抓取、IK、稳定性、插入轨迹或可行顺序数量。预览中的步骤只是设计示意，不是验证通过的装配顺序。没有改变现有主线搜索逻辑。

运行：`python -B -X utf8 -m scenes.benchmarks.joinery_preview`。

castle10 的节点参考 Castle Joint：https://www.bobswoodstuff.com/store/p/castle-joint-plans 。整架参考：https://allflavorworkshop.com/castle-joint-outdoor-coffee-table-with-herringbone-pattern/ 。实际尺寸、开窗、中央托板和顶部连接件为原创设计。
