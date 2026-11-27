# WT/TC/ET分割预算对照与完整val80统计

- [五例可视化索引](01_五例分割可视化索引.md)：15张三行总图＋45张单区域图，均含GT与0/1/3/5。
- [浏览器图片筛选页](图片浏览.html)：按病例及提示类型筛选。
- [15页合并PDF](五例_三种提示_WT_TC_ET_0_1_3_5.pdf)。
- [完整80例Dice结果](02_val80整体Dice结果.md)：主表joint，附ED/ET/NCR独立轨迹，含配对变化和病例计数。
- [整体均值曲线](figures/val80_joint_mean_Dice.png)。

科学图展示分割前景（WT/TC/ET），颜色不代表FN/FP。主条件沿用原五例表的joint；点/框5个标注，点＋框5轮/10标注。当前是GT模拟人工提示，未混用自动提示网络结果。

完整80例、三种提示、四预算共960张joint NIfTI已重新读取、独立重算；原实验不修改、不重推理。所有原始输入、结果来源哈希与核验见 `verification.json`，详细表在 `tables/`。

复现：

```bash
env MPLCONFIGDIR=/tmp/brats_region_budget_mpl /database2/chujingyi_env/nninteractive/bin/python source/generate_regions_and_val80.py
```
