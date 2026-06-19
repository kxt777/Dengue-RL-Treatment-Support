# 项目清理报告

原资料目录已整理为 `dengue-rl-thesis`，仅保留“基于强化学习的登革热治疗支持决策模型研究”所需内容。

## 保留内容

- `paper/`：论文 LaTeX 源文件及最终 PDF。
- `slides/`：答辩源文件、PDF、Beamer 样式和图片资源。
- `code/`：数据分析、病理建模、风险分析、Q-learning 和参数敏感性分析代码。
- `figures/`：论文与答辩使用的图表。
- `refs/`：BibTeX 数据库、参考文献样式和引用网址清单。

两份候选论文 PDF 内容不同。根目录版本修改时间更新，因此已按清理指南保存为 `paper/thesis.pdf`。

## 删除内容

- 无关论文、学校流程材料、教师评语和查重报告。
- 重复文件、模板压缩包及模板目录。
- LaTeX 编译辅助文件和 Python 缓存。
- 原 VS Code 配置及旧目录结构。

## 验证结果

- `paper/thesis.tex` 通过 XeLaTeX 隔离编译测试，生成 71 页测试文档，无致命错误。
- `slides/defense_ppt.tex` 通过 XeLaTeX 隔离编译测试，生成 32 页测试文档，无致命错误。
- 测试输出已移除，项目内未残留编译缓存。

## 最终结构

```text
dengue-rl-thesis/
├── .gitignore
├── README.md
├── CLEANUP_REPORT.md
├── paper/
├── slides/
├── code/
├── figures/
└── refs/
```
