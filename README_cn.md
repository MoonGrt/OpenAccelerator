**简体中文 | [English](README.md)**
<div id="top"></div>

[![Contributors][contributors-shield]][contributors-url]
[![Forks][forks-shield]][forks-url]
[![Stargazers][stars-shield]][stars-url]
[![Issues][issues-shield]][issues-url]
[![License][license-shield]][license-url]



<!-- PROJECT LOGO -->
<br />
<div align="center">
    <a href="https://github.com/MoonGrt/OpenAccelerator">
    <img src="docs/images/logo.png" alt="Logo" width="80" height="80">
    </a>
<h3 align="center">OpenAccelerator</h3>
    <p align="center">
    面向硬件实现的卷积神经网络（CNN）实现与配套仿真工具，包含 Scala 源码、Verilog 测试平台与示例数据。
    <br />
    <a href="https://github.com/MoonGrt/OpenAccelerator"><strong>浏览文档 »</strong></a>
    <br />
    <a href="https://github.com/MoonGrt/OpenAccelerator">查看 Demo</a>
    ·
    <a href="https://github.com/MoonGrt/OpenAccelerator/issues">反馈 Bug</a>
    ·
    <a href="https://github.com/MoonGrt/OpenAccelerator/issues">请求新功能</a>
    </p>
</div>



<!-- CONTENTS -->
<details open>
  <summary>目录</summary>
  <ol>
    <li><a href="#文件树">文件树</a></li>
    <li>
      <a href="#关于本项目">关于本项目</a>
      <ul>
      </ul>
    </li>
    <li><a href="#贡献">贡献</a></li>
    <li><a href="#许可证">许可证</a></li>
    <li><a href="#联系我们">联系我们</a></li>
    <li><a href="#致谢">致谢</a></li>
  </ol>
</details>





<!-- 文件树 -->
## 文件树

```
└─ Project
  ├─ build.sbt
  ├─ build.sc
  ├─ LICENSE
  ├─ /docs/
  │ ├─ CNN.md
  │ └─ LeNet5_README.md
  ├─ /src/
  │ ├─ /main/
  │ │ └─ /scala/
  │ │   ├─ /cnn/
  │ │   │ ├─ LeNet5.scala
  │ │   │ └─ /Component/
  │ │   │   ├─ Convolution.scala
  │ │   │   ├─ FullConnection.scala
  │ │   │   ├─ Matrix.scala
  │ │   │   ├─ MaxPool.scala
  │ │   │   ├─ ReLU.scala
  │ │   │   └─ SystolicArray.scala
  │ │   ├─ /misc/
  │ │   │ ├─ Max.scala
  │ │   │ ├─ MemTools.scala
  │ │   │ └─ StreamMap.scala
  │ │   └─ /soc/
  │ └─ /test/
  └─ /test/
    ├─ /project/
    │ └─ /tang_primer/
    └─ /software/
      └─ /cybewithcnn/
        ├─ linker.ld
        ├─ Makefile
        ├─ /libs/
        └─ /src/

```



<!-- 关于本项目 -->
## 关于本项目

### 概览

OpenAccelerator 是一个用于研究和验证硬件加速 CNN 的仓库。项目包含 Scala（SBT）工程、Verilog RTL 测试平台、权重与示例数据，可用于：

- 在 Scala 环境中原型化 CNN 数据流并与 Verilog 模块集成
- 使用提供的测试平台和示例向量做端到端仿真
- 评估权重和内存布局以支持 FPGA/ASIC 加速器设计

### 主要特性

- 基于 Scala 的工程结构，源码位于 `src/main/scala/` 下
- Verilog 测试平台与二进制内存文件位于 `rtl/` 下
- `test/LeNet5/` 中包含用于验证的 notebook、数据集与权重
- 文档位于 `docs/`，包含示例和图片

### 快速开始

先决条件：

- Java（建议 OpenJDK 8/11/17）
- sbt（Scala Build Tool）
- 若要运行 Verilog 测试平台：ModelSim、iverilog 等 Verilog 仿真器（可选）

构建 Scala 项目：

```bash
sbt compile
```

运行 Scala 测试：

```bash
sbt test
```

运行 Verilog 测试平台（可选）：

- 使用 `rtl/LeNet5TestBench.v` 和 `rtl/` 下的二进制内存文件在你的仿真器中运行。主要文件：

  - `LeNet5TestBench.v` — 顶层 Verilog 测试平台
  - `LeNet5TestBench.v_toplevel_inputMem.bin` — 输入图像内存
  - `LeNet5TestBench.v_toplevel_convWMem.bin` — 卷积层权重
  - `LeNet5TestBench.v_toplevel_fcWMem.bin` — 全连接层权重

更多示例和说明请参阅 `docs/` 和 `test/LeNet5/`。

### 仓库结构（简要）

- `src/main/scala/` — Scala 源代码（cnn、misc、soc）
- `rtl/` — Verilog 测试平台与内存镜像
- `docs/` — 文档和图片
- `test/LeNet5/` — Notebook、数据集与验证脚本
- `project/`、`target/` — SBT 项目配置与构建产物


<!-- 路线图 -->
## 路线图

- [ ] CNN
  - Convolution; MaxPooling; ReLU; FullyConnected;
  - Nets: LeNet5;
  - TODO: CORDIC; Residual Connections; PE Systolic Array;
- [ ] Transformer
  - TODO: Multi-Head Attention; Positional Encoding;

到 [open issues](https://github.com/MoonGrt/OpenAccelerator/issues) 页查看所有请求的功能 （以及已知的问题）。

<p align="right">(<a href="#top">顶部</a>)</p>



<!-- 贡献 -->
## 贡献

贡献让开源社区成为了一个非常适合学习、互相激励和创新的地方。你所做出的任何贡献都是**受人尊敬**的。

如果你有好的建议，请复刻（fork）本仓库并且创建一个拉取请求（pull request）。你也可以简单地创建一个议题（issue），并且添加标签「enhancement」。不要忘记给项目点一个 star！再次感谢！

1. 复刻（Fork）本项目
2. 创建你的 Feature 分支 (`git checkout -b feature/AmazingFeature`)
3. 提交你的变更 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到该分支 (`git push origin feature/AmazingFeature`)
5. 创建一个拉取请求（Pull Request）
<p align="right">(<a href="#top">top</a>)</p>



<!-- 许可证 -->
## 许可证

根据 MIT 许可证分发。打开 [LICENSE](LICENSE) 查看更多内容。
<p align="right">(<a href="#top">top</a>)</p>



<!-- 联系我们 -->
## 联系我们

MoonGrt - 1561145394@qq.com
Project Link: [MoonGrt/OpenAccelerator](https://github.com/MoonGrt/OpenAccelerator)

<p align="right">(<a href="#top">top</a>)</p>



<!-- 致谢 -->
## 致谢

* [Choose an Open Source License](https://choosealicense.com)
* [GitHub Emoji Cheat Sheet](https://www.webpagefx.com/tools/emoji-cheat-sheet)
* [Malven's Flexbox Cheatsheet](https://flexbox.malven.co/)
* [Malven's Grid Cheatsheet](https://grid.malven.co/)
* [Img Shields](https://shields.io)
* [GitHub Pages](https://pages.github.com)
* [Font Awesome](https://fontawesome.com)
* [React Icons](https://react-icons.github.io/react-icons/search)
<p align="right">(<a href="#top">top</a>)</p>




<!-- MARKDOWN LINKS & IMAGES -->
<!-- https://www.markdownguide.org/basic-syntax/#reference-style-links -->
[contributors-shield]: https://img.shields.io/github/contributors/MoonGrt/OpenAccelerator.svg?style=for-the-badge
[contributors-url]: https://github.com/MoonGrt/OpenAccelerator/graphs/contributors
[forks-shield]: https://img.shields.io/github/forks/MoonGrt/OpenAccelerator.svg?style=for-the-badge
[forks-url]: https://github.com/MoonGrt/OpenAccelerator/network/members
[stars-shield]: https://img.shields.io/github/stars/MoonGrt/OpenAccelerator.svg?style=for-the-badge
[stars-url]: https://github.com/MoonGrt/OpenAccelerator/stargazers
[issues-shield]: https://img.shields.io/github/issues/MoonGrt/OpenAccelerator.svg?style=for-the-badge
[issues-url]: https://github.com/MoonGrt/OpenAccelerator/issues
[license-shield]: https://img.shields.io/github/license/MoonGrt/OpenAccelerator.svg?style=for-the-badge
[license-url]: https://github.com/MoonGrt/OpenAccelerator/blob/master/LICENSE

