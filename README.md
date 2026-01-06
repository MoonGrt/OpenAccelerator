**English | [简体中文](README_cn.md)**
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
    A compact, hardware-oriented implementation of convolutional neural networks (CNNs) and supporting tools for simulation and FPGA/HDL integration.
    <br />
    <a href="https://github.com/MoonGrt/OpenAccelerator"><strong>Explore the docs »</strong></a>
    <br />
    <a href="https://github.com/MoonGrt/OpenAccelerator">View Demo</a>
    ·
    <a href="https://github.com/MoonGrt/OpenAccelerator/issues">Report Bug</a>
    ·
    <a href="https://github.com/MoonGrt/OpenAccelerator/issues">Request Feature</a>
    </p>
</div>



<!-- CONTENTS -->
<details open>
  <summary>Contents</summary>
  <ol>
    <li><a href="#file-tree">File Tree</a></li>
    <li>
      <a href="#about-the-project">About The Project</a>
      <ul>
      </ul>
    </li>
    <li><a href="#contributing">Contributing</a></li>
    <li><a href="#license">License</a></li>
    <li><a href="#contact">Contact</a></li>
    <li><a href="#acknowledgments">Acknowledgments</a></li>
  </ol>
</details>



<!-- FILE TREE -->
## File Tree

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



<!-- ABOUT THE PROJECT -->
## About The Project

### Overview

OpenAccelerator is a research / tooling repository that contains Scala sources, HDL testbenches, weights and dataset examples for building and evaluating CNNs on hardware (FPGA/ASIC) and software simulators. The project mixes Scala (SBT) code, Verilog RTL, scripts and example data to exercise convolution, pooling and fully-connected layers.

This repository is aimed at developers and researchers who want to:

- prototype CNN dataflow in Scala and generate or integrate with Verilog modules
- simulate CNNs end-to-end using included testbenches and example vectors
- evaluate resource/weight layouts for hardware accelerators

### Key features

- Scala-based project structure (SBT) with example modules under `src/main/scala`
- Verilog testbenches and binary memory images under `rtl/` and `LeNet5TestBench.*`
- Example dataset and weights in `test/LeNet5/` to reproduce experiments
- Documentation and notebooks in `docs/` and `test/LeNet5/`

### Quick start

Prerequisites

- Java (OpenJDK 8/11/17 recommended)
- sbt (Scala Build Tool)
- Verilog simulator (optional) such as ModelSim/iverilog for running HDL testbenches

Build the Scala project

1. From the repository root run:

   sbt compile

Run tests (Scala)

   sbt test

Run/inspect Verilog testbench (optional)

- The `rtl/LeNet5TestBench.v` and accompanying binary memory images in `rtl/` can be run in your HDL simulator. Files include:

  - `LeNet5TestBench.v` — top-level Verilog testbench
  - `LeNet5TestBench.v_toplevel_inputMem.bin` — input image memory
  - `LeNet5TestBench.v_toplevel_convWMem.bin` — convolution weights
  - `LeNet5TestBench.v_toplevel_fcWMem.bin` — fully-connected weights

Refer to `docs/` for more detailed instructions and examples.

### Repository layout

Top-level important folders:

- `src/main/scala/` — Scala sources (cnn, misc, soc)
- `rtl/` — Verilog testbench and memory images
- `docs/` — documentation and images
- `test/LeNet5/` — notebooks and datasets for verification
- `project/` and `target/` — SBT project files and build artifacts


<!-- ROADMAP -->
## Roadmap

- [ ] CNN
  - Convolution; MaxPooling; ReLU; FullyConnected;
  - Nets: LeNet5;
  - TODO: CORDIC; Residual Connections; PE Systolic Array;
- [ ] Transformer
  - TODO: Multi-Head Attention; Positional Encoding;

See the [open issues](https://github.com/MoonGrt/OpenAccelerator/issues) for a full list of proposed features (and known issues).

<p align="right">(<a href="#top">back to top</a>)</p>


<!-- CONTRIBUTING -->
## Contributing

Contributions are what make the open source community such an amazing place to learn, inspire, and create. Any contributions you make are **greatly appreciated**.

If you have a suggestion that would make this better, please fork the repo and create a pull request. You can also simply open an issue with the tag "enhancement".
Don't forget to give the project a star! Thanks again!

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request
<p align="right">(<a href="#top">top</a>)</p>



<!-- LICENSE -->
## License

Distributed under the MIT License. See `LICENSE` for more information.
<p align="right">(<a href="#top">top</a>)</p>



<!-- CONTACT -->
## Contact

MoonGrt - 1561145394@qq.com
Project Link: [MoonGrt/OpenAccelerator](https://github.com/MoonGrt/OpenAccelerator)
<p align="right">(<a href="#top">top</a>)</p>



<!-- ACKNOWLEDGMENTS -->
## Acknowledgments

Use this space to list resources you find helpful and would like to give credit to. I've included a few of my favorites to kick things off!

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
