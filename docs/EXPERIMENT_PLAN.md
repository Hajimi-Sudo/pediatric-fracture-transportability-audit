# Experiment Plan

## Phase 0：数据可用性与诚信审计

- 保存每个来源的 DOI、版本、下载日期、许可证和校验值。
- 建立 `dataset -> patient -> study -> image` 层级索引。
- 检查完全重复、近重复、左右翻转、裁剪及派生图像。
- 建立标签映射表，并由两轮规则审查确认“急性骨折”含义。

## Phase 1：两数据集 Pilot（≤2 GPU-hours）

- 首选 FracAtlas 与 OrthoFrac-XR。
- 冻结特征线性分类器或 ResNet-18，最多 5 epoch。
- 患者/检查级拆分，锁定阈值后外部测试。
- 输出 AUROC、AUPRC、ECE、Brier、校准曲线、风险—覆盖率曲线。
- 按 `briefs/directions/direction_A/EVALUATION.md` 的阈值作 Keep/Revise/Kill。

## Phase 2：完整研究

- 纳入 GRAZPEDWRI-DX，建立儿科腕部专门分析。
- 预设两种基线：ResNet-18 与 ConvNeXt-Tiny（或同等级公开预训练模型）。
- 主分析不做架构搜索；超参数仅由训练域验证集决定。
- 外部测试集在模型锁定前保持不可见。
- 进行温度缩放、等距/保序校准及无校准比较。
- 进行固定覆盖率和固定灵敏度决策分析。

## 统计计划

- 患者/检查级 bootstrap 2,000 次获得 95% CI。
- AUROC 比较使用配对 bootstrap；二分类错误比较使用配对方法。
- 校准报告 Brier、ECE、calibration-in-the-large 与 slope。
- 亚组结果同时报告样本量和 CI，不只报告点估计。
- 多亚组分析采用 FDR 控制或明确标为探索性。

## 完整研究的停止条件

- 无法构造至少两个临床含义一致且患者独立的域；
- 外部有效样本不足 300；
- 数据许可证不允许预定分析或结果复现；
- 研究贡献退化为已发表跨数据集工作的直接复现。

