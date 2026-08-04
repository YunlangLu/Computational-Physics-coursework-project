# Breit-Wigner 共振峰拟合与高能物理数据分析

高能物理实验 $e^+e^-$ 湮灭过程扫描数据处理项目。基于 Breit-Wigner 相对论线型与一阶线性本底模型，结合最小二乘法（Least Squares）、泊松最大似然估计（Poisson MLE）与马尔可夫链蒙特卡洛（MCMC）采样，提取 $s$-沟道矢量共振态的物理参数（质量 $M$ 与全衰变宽度 $\Gamma$）。

## 目录结构

- `final_exam_breit_wigner.ipynb`: 主分析 Jupyter Notebook（包含完整推导、数据分析与可视化）
- `breit_wigner_fit.py`: 核心计算模块（截面模型、损失函数、优化器及绘图接口）
- `breit_wigner_scan_data.csv`: 截面扫描实验伪数据
- `final_exam_breit_wigner.html`: 导出的 HTML 格式完整分析报告
- `breit_wigner_fit_result.png`: 出版级拟合图及残差 Pull 分析图
- `mcmc_corner_plot.png`: MCMC 参数后验概率分布及二维关联 Corner 图

## 运行环境与依赖

建议使用 Python 3.10+ 环境，依赖库如下：

```bash
pip install numpy scipy matplotlib pandas emcee corner iminuit jupyter
```

## 运行方式

1. **直接运行 Jupyter Notebook**:
   ```bash
   jupyter notebook final_exam_breit_wigner.ipynb
   ```

2. **命令行运行 Python 核心脚本**:
   ```bash
   python breit_wigner_fit.py
   ```

3. **导出 HTML 报告**:
   ```bash
   jupyter nbconvert --to html --execute final_exam_breit_wigner.ipynb
   ```

## 主要物理结论摘要

- **粒子质量 $M$**: $3.09759 \pm 0.00056 \text{ GeV}$
- **全衰变宽度 $\Gamma$**: $0.08477 \pm 0.00176 \text{ GeV}$ ($84.8 \pm 1.8 \text{ MeV}$)
- **峰值信号截面 $\sigma_0$**: $916.48 \pm 15.28 \text{ pb}$
- **拟合优度**: $\chi^2 / \text{ndf} = 22.40 / 38 = 0.590$ ($p\text{-value} = 0.9792$)
