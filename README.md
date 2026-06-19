# 基于强化学习的登革热治疗支持决策模型研究

本仓库包含毕业论文源文件及 PDF、答辩演示文稿、实验代码、论文图表和参考文献。

## 目录

- `paper/`：论文 LaTeX 源文件和最终 PDF。
- `slides/`：答辩演示文稿、PDF、Beamer 样式和图片资源。
- `code/`：数据分析、病理建模、风险分析、MDP/Q-learning 和参数敏感性分析代码。
- `figures/`：论文与答辩使用的图表。
- `refs/`：BibTeX 数据库、参考文献样式和引用网址清单。

## 编译

论文应在 `paper` 目录中编译：

```powershell
cd paper
xelatex thesis.tex
bibtex thesis
xelatex thesis.tex
xelatex thesis.tex
```

答辩演示文稿应在 `slides` 目录中编译：

```powershell
cd slides
xelatex defense_ppt.tex
```
