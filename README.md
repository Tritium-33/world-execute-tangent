# 相切　／　world.execute(me);

构成主义程序动画　·　03′27.47″　·　12,448 帧　·　60 fps

起初，它为我算出一条刚好相切的红线。<br>
后来，它把整个宇宙造在了我的圆心上。

[完整预览](WE-08-preview.mp4)　·　[4K 母版和 1080p 下载](https://github.com/Tritium-33/world-execute-tangent/releases/tag/v1.0.0)　·　[导演分镜](分镜.md)　·　[视频简介](视频简介.txt)

**02:28 至 02:42 含连续明暗闪烁。** 可通过[十二次执行的静帧](WE-08-XII.jpg)和[正侧对照](WE-08-parallax.jpg)单独查看。

[![最后一声](WE-08-cosmos.jpg)](WE-08-cosmos.png)

**第一次执行，世界选定了它的圆心。** 往后的十一声里，六个球面和五种正多面体包住白环。等两侧数完，最后一块红色叶片合上。到乐曲快结束时，摄影机才退到足够远的地方。原来最外面的球就是另一个世界的起点。

[八秒递归循环](WE-08-order.mp4)　·　[从正面绕到侧面](WE-08-parallax.mp4)　·　[封口前的十二次曝光](WE-08-XII.jpg)

## 先看一次，再看它怎样做出决定

把仓库克隆到本地，或下载仓库 ZIP 后解压。双击 [审片.html](审片.html)，可离线观看完整的 720p 版本并操作小模型，无需起服务器。可从 [Release](https://github.com/Tritium-33/world-execute-tangent/releases/tag/v1.0.0) 下载更高画质的影片，保持文件名放在页面旁边，重新打开即可。网页内可单独开关英文像素字幕。

方向键 ← → 逐帧移动，空格控制播放，F 切换全屏。时间码末两位是帧，60 帧为一秒。进度条下的菜单可以跳转、循环当前段落。

| 入口 | 操作 |
|---|---|
| 数学显影 | 任选一格，沿着点集、旋转和投影看到螺旋城。点「两个 e」在 00:51:29 和 02:41:48 之间切换。看右下的开口。 |
| 动作回看 | 点「前后对照」，切换模型第一次猜错的动作与最后一次空场预测。 |
| 十二次执行 | 点任一重音定格。点「封闭」和「绕到侧面」，拖动滑杆，从侧面看仍在发光的白环。 |
| 曲末 | 在「十二次执行」中点「曲末」定格，点「无限递归」沿同一圆心每八秒退远一重。滑杆右方显示相对倍率。 |
| 双终端 | 左窗改写手势和监督信号。右窗显示前馈神经元、注意力与预测。窄屏上两窗排在影片下方。 |

| 版本 | 用途 |
|---|---|
| [3840 × 2160 无字幕](https://github.com/Tritium-33/world-execute-tangent/releases/download/v1.0.0/WE-08-4K.mp4) | 60 fps 母版，可在本地审片页切换到 4K。 |
| [1920 × 1080 英文像素字幕](https://github.com/Tritium-33/world-execute-tangent/releases/download/v1.0.0/WE-08.mp4) | 字幕已经压进画面，适合直接播放。 |
| [1920 × 1080 无字幕](https://github.com/Tritium-33/world-execute-tangent/releases/download/v1.0.0/WE-08-clean.mp4) | 审片页优先读取这份影片。 |
| [1280 × 720 无字幕](WE-08-preview.mp4) | 随仓库提供，时间轴与母版一致。 |

[整片十二帧](WE-08-story.jpg)　·　[动作对照](WE-08-trace.jpg)　·　[数学显影](WE-08-motif.jpg)　·　[开口](WE-08-e.png)　·　[封口](WE-08-seal.png)

## 同一段手势，两个训练结果

点「双终端」，再点「初始权重」。保持五个动作不变，连续按六次 LEAVE。回到初始权重，再连续按六次 STAY。两次实验唯一的区别是系统给同一动作贴了什么标签。

| 预测留下的概率 | 初始 | 第一次 | 第三次 | 第六次 |
|---|---:|---:|---:|---:|
| 按白环的选择记为 LEAVE | 56.73% | 48.64% | 23.28% | 1.51% |
| 按拦截的结果记为 STAY | 56.73% | 64.58% | 86.34% | 99.46% |

即便错误地学了六次，离开仍有约 0.54% 的可能。点击「屏蔽 LEAVE」后，原始预测还在，但允许输出的结果只剩 STAY。影片把这两件事分开演了。机器学到了偏好，又另外关上出口。

点手势可以改掉那次停顿。点「看注意力」可在三个头与前馈激活之间轮换。「续写一步」从八个符号中取概率最高的一项，移出窗口最早的符号，把预测放到尾部。此时上方保留原手势的二选一概率，下方 NEXT 显示最新上下文的两个高分符号。实验只在本页内存里进行。点「跟随影片」即可回到记录，影片本身不会改变。

## 哪些来自模型

手势 Transformer 有 **9,992 个参数**，两层，每层三个注意力头，每头八维，每层前馈网络有 48 个隐单元。词表包含起始符、五个动作和两个选择。模型预测离散动作，无法进行自然语言对话。所有训练输入均由合成序列产生。

影片使用 390 步预训练中的 40 份观测记录，以及六次错误监督前后的七套权重。神经元的数值、旋转向量、注意力和概率来自前向计算。浏览器在本地用这些权重推理并做梯度更新。主片的终端回放同一批数据，计数段也在回放那六次更新。

红线的主动性、误记的制度、屏蔽离开的规则与结局由作者设定。机位、构件厚度和色彩为叙事服务。数值会经过尺度变换，例如把微弱的注意力展开成肉眼能辨认的日冕叶片。

## 从源码重建

仓库内有预览和两份交互短片。独立的 `WE-08-source.zip` 只包含程序、模型数据、谱带、英文字幕、播放器、剧照与说明。重建画面无需训练或联网取图。自行重建有声版本时请提供本地音轨。

本次使用 Windows、Python 3.13.5、支持 OpenGL 4.3 和 4 倍多重采样的显卡。FFmpeg 由 imageio-ffmpeg 提供。字体从系统字体目录或本地 `fonts` 读取，包括 `arial.ttf`、`arialbd.ttf`、`bahnschrift.ttf`、`impact.ttf`、`consolab.ttf` 和 `GOTHICB.TTF`。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B check.py --occlusion
.\.venv\Scripts\python.exe -B movie.py study -w 480 -n 3 -s 2 -m 2 58.4 74.81 81.55 111.19 116.24 189.53 247.36 281.43 350.223 445.82 446.15 447.93
```

试算图见 `work/study.jpg`。参数末尾为绝对拍数，换算关系为 `t = 0.166 + beat × 60 / 130` 秒。以下示例使用与本版起点一致、时长至少 207.47 秒的本地 AAC 音轨 `score.m4a`。省略 `--audio` 只生成无声画面。下面的命令会更新同名输出。

```powershell
.\.venv\Scripts\python.exe -B -u master.py --audio score.m4a
.\.venv\Scripts\python.exe -B -u edition.py
.\.venv\Scripts\python.exe -B -u parallax.py
.\.venv\Scripts\python.exe -B -u check.py WE-08-4K.mp4 --reference score.m4a
.\.venv\Scripts\python.exe -B -u check.py WE-08-clean.mp4 --reference score.m4a
.\.venv\Scripts\python.exe -B -u check.py WE-08.mp4 --reference score.m4a
.\.venv\Scripts\python.exe -B -u check.py WE-08-preview.mp4 --reference score.m4a
.\.venv\Scripts\python.exe -B -u delivery.py --pack
```

本版采用 `master.py` 分两卷渲染。第 7,920 帧是第二卷的第一帧。可分开执行 `--only first`、`--only last` 和 `--only join --audio score.m4a`。母版使用 H.264、BT.709 和 4 倍多重采样。每帧另有 1、2 或 4 个运动采样，取决于段落。

只看一小段，可执行 `python -B export.py --from-sec 161 --to-sec 167 --draft --file study.mp4`。宽度应取 64 的倍数。`edition.py` 的 `--only` 可选 `hd`、`preview`、`sheets` 或 `reels`。只复查模型与曲线，可运行不带参数的 `check.py`。装有 Node.js 的机器可直接运行 `python -B verify_js.py` 核对浏览器计算与原始张量。

`delivery.py` 核对本地有声版本的帧数、剧照和链接，比对四个长片的音频包。`--pack` 会额外生成源码压缩包。只打包工程可用 `--pack-only`。

### 工程索引

| 用途 | 文件 |
|---|---|
| 分段、机位、字体、几何、光效 | `movie.py`、`dynamics.py`、`studio.py`、`stage.py`、`typography.py`、`light.glsl` |
| 光标、手势、倾斜活字与早期预测 | `syntax.py`、`birth.py`、`thought.py`、`duet.py` |
| 停顿向量、旋转、正弦、切线与收敛 | `memory.py`、`calculus.py`、`motion.py`、`limit.py` |
| 电流、对数螺线、纪元与残差 | `construct.py`、`chronos.py`、`timepath.py` |
| 选择、换形、日食、交换与神殿 | `delight.py`、`organ.py`、`spectrum.py`、`gnomon.py`、`meridian.py`、`portico.py`、`choice.py`、`absence.py` |
| 局部显影的计算场与双终端 | `plates.py`、`compute.py`、`ledger.py`、`emissions.py` |
| 井架、五种正多面体、遮挡和递归 | `cathedral.py`、`kepler.py`、`orrery.py`、`relief.py`、`lock.py`、`echo.py` |
| 深度对照和轨道摄影机 | `anatomy.py`、`parallax.py` |
| 训练、数据、播放器与模型复核 | `train.py`、`pack_data.py`、`审片.html`、`decoder.js`、`booth.js`、`verify_js.py` |
| 字幕、母版、发行文件与核验 | `titles.py`、`score.py`、`master.py`、`export.py`、`edition.py`、`check.py`、`delivery.py` |

如需重训，在工程副本中安装本次使用的 PyTorch 2.13.0 CPU 版，依次运行 `train.py`、`pack_data.py`、`verify_js.py`。前两个脚本会覆盖各自生成的数据。起点和训练数据生成种子固定，改动种子可能改变关键动作。修改英文像素字后运行 `titles.py` 重新生成 `caption-data.js` 与 `optical.ass`。只有需要重算猫须的 32 个频带时，才需要在 `work/sound.m4a` 提供对应音轨并执行 `spectrum.py`。

### 参考

音乐信息见[视频简介](视频简介.txt)。视觉叙事参考了[聊天窗口版](https://www.bilibili.com/video/BV1xCai6aE9g/)和 [Astra 6.3 自制 PV](https://www.bilibili.com/video/BV1ecywzxEMm/)。日食参考《一颗名叫太阳的星星》的黑盘和光冠关系。嵌套构造借用了[开普勒模型中的相切关系](https://etheritage.ethz.ch/2009/07/31/johannes-kepler-mysterium-cosmographicum-tuebingen-1596/?lang=en)。画面由本工程的几何、材质和字体程序生成。
