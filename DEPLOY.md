# 部署到 GitHub Pages

站点已经做好，放在 `github-pages/` 目录里。**我没有你的 GitHub 凭证，需要你自己执行下面的命令。**

---

## 方式一：网页上传（最简单，不用装 Git）

1. 打开 https://github.com/new
2. 仓库名填 **`tactile-anticipation`**，选 **Public**，**不要**勾选 "Add a README"
3. 创建后点 **"uploading an existing file"**
4. 把 `github-pages/` 目录下**所有内容**拖进去（包括 assets、code、docs、paper 文件夹）
5. 提交

然后：
6. 进入 **Settings → Pages**
7. Source 选 **Deploy from a branch**，Branch 选 **main**，目录选 **/ (root)**
8. 保存，等 1–2 分钟

访问地址：**https://1978248780a.github.io/tactile-anticipation/**

---

## 方式二：命令行（如果装了 Git）

```bash
cd github-pages

git init
git add .
git commit -m "Project page: tactile anticipation horizon"
git branch -M main
git remote add origin https://github.com/1978248780a/tactile-anticipation.git
git push -u origin main
```

然后在 GitHub 仓库的 **Settings → Pages** 里把 Branch 设成 `main` / `/ (root)`。

---

## 目录说明

```
github-pages/
├── index.html          ← 项目主页（自带样式，无外部依赖）
├── README.md           ← 仓库首页说明
├── assets/
│   ├── paper.pdf       ← 论文 PDF（主页"Paper"按钮指向这里）
│   ├── fig_horizon.png ← 主图
│   └── ...
├── code/               ← 全部复现脚本
├── paper/              ← LaTeX 源
└── docs/               ← 实验日志、投稿材料
```

---

## 主页包含什么

| 区块 | 内容 |
|---|---|
| 标题区 | 题目、作者、单位、链接按钮 |
| TL;DR | 42 ms，一句话说清 |
| 四个数字卡片 | 42ms / 1903 试验 / 4.2ms / 513 事件 |
| Why measure this | 为什么这个问题重要 |
| Results | 视界主图 + 三张结果表 |
| How it was measured | 任务、两个数据集、测量方法 |
| 三个坑 | 抬升太快 / IK 滞后 / 接触覆盖率 |
| Citation | BibTeX |

**样式是内联的**，不依赖任何外部库，断网也能正常显示。

---

## 上线后建议改的

1. **`index.html` 里的 "Code" 按钮** 现在指向你的 GitHub 个人主页，可以改成具体仓库地址
2. **单位英文名**：现在写的是 `Shenzhen Loop Area Institute`，如果叶老师有指定的官方译名，改 `index.html` 和 `README.md` 两处
3. 如果之后论文挂了 arXiv，把主页的 "Paper (PDF)" 链接改成 arXiv 地址

---

## 部署后检查

- 打开网页，确认主图正常显示（`assets/fig_horizon.png`）
- 点 "Paper (PDF)" 能下载论文
- 手机上打开看排版是否正常（主页做了响应式）
