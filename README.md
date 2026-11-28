# imgsense

Version: V1.0

English | [中文](#中文)

## English

A command-line image classifier written in C++17. It trains a model from labelled example images, then classifies new images into one of the trained types or reports that it is not sure.

### Build

Only a C++17 compiler is required. PNG/JPEG decoding uses the bundled `stb_image.h`.

CMake on any platform (Windows, Linux, macOS):

```
cmake -S . -B build
cmake --build build -j
```

Build verified with MSVC 14.51 on Windows and GCC 11.4 on Linux; macOS has not been tested.

### Usage

Train a model (answers are typed interactively):

```
imgsense train model.bin
Types: 3

Name Of Type 1: 苹果
Image Files Of Type 1: train/apple1.png|train/apple2.jpg|train/apple3.png

Name Of Type 2: 橙子
Image Files Of Type 2: train/orange1.png|train/orange2.png

Name Of Type 3: 香蕉
Image Files Of Type 3: train/banana1.jpg|train/banana2.jpg
```

Image paths may contain spaces. Separate several paths with `|`. PNG and JPEG are supported.

Classify an image:

```
imgsense test model.bin photo.jpg
苹果: 87%
橙子: 12%
香蕉: 1%

Final Type: 苹果
```

The optional third argument is the confidence threshold, an integer from 10 to 90, default 67:

```
imgsense test model.bin photo.jpg 80
```

If the best score is below the threshold, the last line is `Final Type: I am not sure`.

`imgsense help` prints the usage; `imgsense version` prints the version.

### Model file

The model is a binary file with the magic `IMGSNS10`. It stores the class names (UTF-8), per-dimension normalization values, Fisher weights, class centroids and the within-class spread. All numbers are stored little-endian, so a model can be copied between machines with different byte order. The file is written by `train` and read by `test`; it is not intended to be edited by hand. Changing the feature set requires retraining.

### Limitations

The classifier uses hand-crafted colour, layout and gradient features. A few images per class are enough for clean, controlled pictures, but accuracy drops on real photographs with varied backgrounds, lighting or watermarks. It is not a replacement for a trained convolutional network.

### License

MIT. See `LICENSE.txt`.

## 中文

一个用 C++17 编写的命令行图像分类工具。它从带标签的示例图片训练模型，然后把新图片归入已训练的某个类别，或给出不确定的结果。

### 构建

只需要 C++17 编译器。PNG/JPEG 解码使用随源码分发的 `stb_image.h`。

任意平台（Windows、Linux、macOS）使用 CMake：

```
cmake -S . -B build
cmake --build build -j
```

已在 Windows 上的 MSVC 14.51 与 Linux 上的 GCC 11.4 验证构建；macOS 未测试。

### 用法

训练模型（按提示逐行输入）：

```
imgsense train model.bin
Types: 3

Name Of Type 1: 苹果
Image Files Of Type 1: train/apple1.png|train/apple2.jpg|train/apple3.png

Name Of Type 2: 橙子
Image Files Of Type 2: train/orange1.png|train/orange2.png

Name Of Type 3: 香蕉
Image Files Of Type 3: train/banana1.jpg|train/banana2.jpg
```

图片路径可以包含空格。多个路径用 `|` 分隔。支持 PNG 与 JPEG。

识别图片：

```
imgsense test model.bin photo.jpg
苹果: 87%
橙子: 12%
香蕉: 1%

Final Type: 苹果
```

可选的第三个参数是置信度阈值，取 10 到 90 的整数，默认 67：

```
imgsense test model.bin photo.jpg 80
```

如果最高得分低于阈值，最后一行是 `Final Type: I am not sure`。

`imgsense help` 打印用法；`imgsense version` 打印版本号。

### 模型文件

模型是二进制文件，magic 为 `IMGSNS10`。文件保存类别名（UTF-8）、逐维归一化参数、Fisher 权重、各类质心与类内离散度。所有数值按小端存放，因此模型可以在字节序不同的机器之间复制。文件由 `train` 写入、`test` 读取，不应手工修改。特征维度变化后必须重新训练。

### 限制

分类器使用手工设计的颜色、布局与梯度特征。每类少量图片即可处理干净、受控的图片，但面对背景、光照或水印多变的真实照片时准确率会下降。它不能替代训练好的卷积网络。

### 许可证

MIT，见 `LICENSE.txt`。
