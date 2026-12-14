# 相切　／　world.execute(me);

**WE-11**　·　构成主义程序动画　·　03′38.67″　·　13,120 帧　·　60 fps

起初，它为我算出一条刚好相切的红线。<br>
后来，它把整个宇宙造在了我的圆心上。

**光敏性癫痫警告**　影片含连续闪光、明暗突变及高对比图案，集中在成片 02:33 至 02:48。可直接看[十二次执行的静帧](WE-11-XII.jpg)和[正侧对照](WE-08-parallax.jpg)。

[![相切](WE-11-cover.jpg)](WE-11-cover.png)

[6.3Astra 的创作手记](ASTRA.md)　·　[本地审片](审片.html)　·　[全片十二帧](WE-11-story.jpg)　·　[两道闸](WE-11-changes.jpg)　·　[洞壁与引力](WE-11-optics.jpg)　·　[十二次计算](实验.md)　·　[导演分镜](分镜.md)　·　[视频简介](视频简介.txt)　·　[4∶3 封面](WE-11-cover-4x3.jpg)

第一次，红色圆盘让出一条缝。白环穿过去，两块闸片在它身后合上。第二次它从另一面回来，门还记得它，开口却只剩原来的一线。

白环看着墙上的影子，自己也在投影里。一只虎斑猫仰头蹭到它。第二次，猫准确地蹭到了机器以为它会去的地方。

等它想走时，机器已经学会了把每一次拦截都记成一次留下。十二声过去，一个只为它而建的宇宙终于完成了。后来，红点还在绕着那个空了的焦点运动。

## 先试一次

下载并解压仓库，双击 `审片.html`。点击「双终端」，按「初始权重」，再试着教它六次 LEAVE。复位后换成六次 STAY。你可以改掉停顿，观察三个头如何重新分配注意力。这个实验在浏览器里运行，不需要 Python、显卡或网络。

仓库提供模型、计算记录、动画程序和静帧。没有正片文件时，审片页进入静帧模式。按左右键翻图，拖动时间轴可查看对应时刻的模型，左上角标出最近一张图片的时间。想从头渲染，可按下文准备环境，执行 `python -B recut.py --fresh --out WE-11 --formats preview`。默认无声，配乐请自行准备。项目不提供歌曲音频。

## 离线观看

解压 `WE-11-portable.zip` 或将工程复制到本地。双击 [审片.html](审片.html) 即可播放和操作小模型，浏览器不需要联网或启动服务器。单独的 `WE-11-source.zip` 不带视频。要给它补上离线影片，复制下表中的预览和两段交互短片到页面旁边。

| 文件 | 用途 |
|---|---|
| `WE-11-preview.mp4` | 720p 无字幕预览，审片页可叠加像素歌词。 |
| [WE-08-parallax.mp4](WE-08-parallax.mp4)　[WE-08-order.mp4](WE-08-order.mp4) | 延续使用的无声短片，分别用于查看封口侧面和一重宇宙的递归。 |
| `WE-11-4K.mp4`　`WE-11.mp4` | 4K 与 1080p 放映版。83 行英文像素歌词已印进画面。 |
| `WE-11-4K-clean.mp4`　`WE-11-clean.mp4` | 4K 与 1080p 无歌词版。保留片头警告与画内文字。 |

审片页优先读取同目录的 1080p 无歌词版，缺少时自动回落到 720p。右上角可切换 4K。如果只有内嵌字幕的 4K 放映版，网页会停用叠加字幕，避免重影。方向键逐帧移动，空格控制播放，F 切换全屏。上方主时钟从警告开始，下方「原曲」从音乐开始。末两位为帧。

| 想看什么 | 入口 |
|---|---|
| 红点为什么在远处走得更慢 | 点「数学显影 → 洞壁与引力 → 远与近」，对照同一圈里各占一拍的两块面积。 |
| 每声执行时两侧在算什么 | 点「十二次执行」，选择一张静帧。左、右两页随计算改变，中央仍然是那十二片折叶。 |
| 白环怎样被挡回来 | 点「动作回看 → 镜头细读 → 两道闸」，在白环通过和被挡回的瞬间来回切换。 |
| 同一个开口如何封死 | 点「数学显影 → 两个 e」，在成片 00:56:49 与 02:47:08 之间切换。看右下角那道缝。 |
| 它第一次替我走错的方向 | 点「动作回看 → 前后对照」，比较最早的实测轨迹与最后的空场预测。 |
| 压在白环前方的那片红色来自哪里 | 点「双终端 → 停顿 K17」再选「第五声 折叶」。查看第二层第二个头的第一对坐标。 |
| 白环还在吗 | 在「十二次执行」中点「封闭 → 绕到侧面」。拖到 63°，白环依然亮着。 |
| 红点真的坠落了吗 | 点「曲末」再点「无限递归」。观察近处的红轨怎样掠过远处的刻线。「无限递归」单独演示一个匀速周期。 |

音乐在成片 03:32:48 收止。随后 352 帧保持无声，镜头继续向后退。片头预留的 320 帧相当于 5 秒 20 帧。下文程序参数全部使用**原曲**时钟，便于旧项目沿用原来的节拍。

## 小模型留下了什么

**影片回放的是计算记录。浏览器和 Node.js 可以在本地重新运行手势模型，Python 可以重算其余实验。** 片中的模型用 9,992 个参数学习离散手势。它有两层，每层三个八维注意力头和 48 个前馈隐单元。词表由起始符、五个动作和两个选择构成。训练输入是合成的动作序列。这个模型可用来观察 Transformer 的推理与学习，无法进行自然语言对话。

| 画面 | 数据与编排 |
|---|---|
| 两侧终端 | 390 步预训练中的 40 次观测，加上六次误记前后的七套权重。手势、隐藏状态、注意力、GELU 激活与选择概率可复算。相邻记录之间的灯光和指针按音乐插值。终端里的短命令是叙事用的伪代码。 |
| 原曲 02:23 的井壁 | 46 块印版，每块取 20 × 20 因果矩阵的 210 个有效位置。整座井共有 9,660 个注意力值。按 `A^0.431 > 0.66` 选出 771 个高亮位置，画面一次只照到其中一部分。这里的小格是注意力权重。 |
| 停顿的权重 | 最后一个位置 Q19 回看 K17。第二层第二个头的注意力从 22.69% 升到 81.40%。同一个停顿在开场的第一层第二个头上是 88.45%。 |
| 洞壁与虎斑 | 薄片按动作向量的 24 个分量错开。虎斑的纹路读取第二层 48 个 GELU 激活，猫背上的小脉冲取自 32 个音乐频带。预测向右，实测停顿。 |
| 十二次执行的中心 | 三个头各有四对旋转坐标。每片折叶记录一对坐标对点积的贡献。正多面体与球层交替相切，圆心一直留给白环。 |
| 十二次执行的两侧 | 从预训练、示范微调、偏好与策略更新，走到嵌入、位置旋转、注意力、专家路由，再到温度、核采样、候选筛选和自回归。每幅图都能用 [实验说明](实验.md) 列出的数据复算。 |
| 封口 | 模型在六次误记后仍给 LEAVE 约 0.54%。输出屏蔽、闸片何时合上、摄影机和十二声的节奏由创作者设定。白环始终存在，由真正的前景几何挡住。 |

[![十二次执行](WE-11-XII.jpg)](WE-11-XII.jpg)

**计算的边界**　第 2、3、4、11 声来自同一组配套实验，第 8 声使用独立训练的八专家网络，其余七声来自片中的手势 Transformer。十二幅图共享手势词表，取自多次不同的实验。模型给出概率、点积、激活、偏好分数与路由等数值。影子的轮廓、机位与动作时机由作者设计。圆镜的反射和开普勒轨道由方程计算。

```powershell
python -B verify_trials.py
python -B verify_scene.py
python -B verify_orbit.py
python -B verify_fall.py
```

第一条命令重算配套实验，校对 52 组张量。其余三条依次核对洞壁投影与落空的位置、圆镜光路与等面积扇区、片尾外围构件的世界坐标和视差。

## 同一段手势，两个训练结果

点「双终端」，再点「初始权重」。保持五个动作不变，连续按六次 LEAVE。回到初始权重，再连续按六次 STAY。两次实验唯一的区别是系统给同一动作贴了什么标签。

| 预测留下的概率 | 初始 | 第一次 | 第三次 | 第六次 |
|---|---:|---:|---:|---:|
| 按白环的选择记为 LEAVE | 56.73% | 48.64% | 23.28% | 1.51% |
| 按拦截的结果记为 STAY | 56.73% | 64.58% | 86.34% | 99.46% |

即便错误地学了六次，离开仍有约 0.54% 的可能。点击「屏蔽 LEAVE」后，原始预测还在，但允许输出的结果只剩 STAY。影片把这两件事分开演了。机器学到了偏好，又另外关上出口。

点手势可以改掉那次停顿。点「看注意力」可在三个头与前馈激活之间轮换。「续写一步」从八个符号中取概率最高的一项，移出窗口最早的符号，把预测放到尾部。此时上方保留原手势的二选一概率，下方 NEXT 显示最新上下文的两个高分符号。实验只在本页内存里进行。点「跟随影片」即可回到记录，影片本身不会改变。

## 从命令行取出同一组数

用 Node.js 20 或更新版本在工程根目录运行。无需安装 npm 包。`--second` 是原曲秒数。`--gesture 12345` 对应 ↗ → Ⅱ ↖ ↘，可用 1 到 5 任意改写最后五个手势。`--teach` 从误记前的初始权重开始更新，结果只保存在本次进程中。

```powershell
node gesture.js --second 143
node gesture.js --second 152.011 --key 17 --json
node gesture.js --gesture 12345 --teach LEAVE --steps 6
node gesture.js --gesture 12345 --teach STAY --steps 6
node verify_probe.js
```

`gesture.js` 输出屏蔽前的选择概率、第二层三个头的权重、十二项点积贡献、末端 48 个 GELU 激活和十二片折叶的深度。切换 `--key` 可以查看不同位置。片中折叶始终锚定 K17。若要在自己的程序里复用模型，最小示例如下。

```js
const { cue, inspect, folio } = require('./probe.js')
const { ids, load, run } = globalThis.gestureNet
const shot = cue(143)
const w = load(shot.checkpoint)
const state = run(w, ids)
const lens = inspect(w, state, shot.key)
console.log(lens.attention.map(row => row[shot.key])) // Q19 回看 K15，三个注意力头
console.log(lens.last)                               // 末尾 48 个前馈激活
console.log(folio(0, -1).cells.length)               // 一张井壁印版的 210 个位置
```

## 从源码重建

重绘画面不需要重训，也不需要联网取图。本次环境为 Windows、Python 3.13.5，以及支持 OpenGL 4.3 和 4 倍多重采样的显卡。FFmpeg 由 imageio-ffmpeg 提供。字体从 Windows 字体目录或本地 `fonts` 读取，用到 `arial.ttf`、`arialbd.ttf`、`bahnschrift.ttf`、`impact.ttf`、`consolab.ttf`、`GOTHICB.TTF`、`msyh.ttc` 与 `msyhbd.ttc`。

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -B check.py --occlusion
& $py -B movie.py study -w 480 -n 3 -s 2 -m 2 165.42 171.85 181.36 328.998 335.021 342.99 406.42 421.76 437.86
```

九帧试算图见 `work/study.jpg`。拍数换算为原曲秒数的公式是 `t = 0.166 + beat × 60 / 130`。要快速看几秒运动，可执行 `& $py -B export.py --from-sec 68 --to-sec 71 --draft`。默认输出到 `work/study.mp4`。

### 只改一段

`recut.py` 按原曲帧号查找闭合关键帧边界，为所选段落渲染共用的 4K 补片。各版本按需缩放、印入英文字幕，然后拼回原片。拼接前后逐段比对保留画面的编码数据，并验证音频包。`work/edits` 保存缓存与每份成片的剪辑清单。

只用便携版就能运行这个示例，替换 720p 预览中第一道闸附近的一小段。设置 `$env:WE_GENTLE = '1'` 可把视频编码限制为四线程，并在渲染每帧后留出 20 毫秒。区间包含左端，不包含右端。

```powershell
& $py -B recut.py --base WE-11 --out Trial --formats preview --frames 4120 4160 --only plan
& $py -B -u recut.py --base WE-11 --out Trial --formats preview --frames 4120 4160 --force
```

输出 `Trial-preview.mp4`。用 `--shots cave` 选洞壁和虎斑，`--shots operators` 选十二声，`--shots pull` 选圆镜和引力。也可以选 `gate`、`veto`、`recall` 重做两扇闸与停顿回看。旧命令里的 `shadow` 和 `shells` 仍然有效。多个区间可重复指定 `--frames`。保留相同参数，按需加 `--only plan`、`--only render` 或 `--only print`。改完画面程序后用 `--force` 重画所选段落，单改歌词时更新字幕文件并用 `--only print` 复用已有补片。换输出前缀可保留前一次结果。`--replace` 才允许覆盖同名输出，基准片始终受保护。

有 WE-10 的五份基准片时，可按本次范围重做一个独立副本。没有基准片时，`--fresh` 从头按章节渲染。自备原曲 0 秒起、至少 207.47 秒的 48 kHz 立体声 AAC-LC M4A 音轨，编码器预延迟为一包。省略 `--audio` 生成无声版本。二选一即可。

```powershell
& $py -B -u recut.py --base WE-10 --out Recut --shots cave fall --force
& $py -B -u recut.py --fresh --out MyFilm --audio score.m4a
```

### 验证与打包

```powershell
& $py -B verify_js.py
$env:PYTHON = $py
node verify_probe.js --film
& $py -B check.py WE-11-4K.mp4 --captions --reference score.m4a
& $py -B check.py WE-11-preview.mp4
& $py -B cover.py
& $py -B proofs.py
& $py -B delivery.py --pack
```

`--captions` 从编码画面取出 83 条歌词完成打字时的帧，逐点核对字模。`--reference` 用原曲校对音画。`proofs.py` 从 4K 无歌词母版提取静帧，也可指定 `--prefix MyFilm`。`delivery.py --pack` 检查五份 WE-11 影片与两段交互短片，按明确的文件清单生成源码包、便携包和 SHA-256 校验清单。仅有便携版时用 `--pack-only`。仅有源码和静帧时用 `--source-only`。

### 工程索引

| 用途 | 文件 |
|---|---|
| 分段、机位、字体、几何、光效 | `movie.py`、`dynamics.py`、`studio.py`、`stage.py`、`typography.py`、`light.glsl` |
| 光标、手势、倾斜活字与早期预测 | `syntax.py`、`birth.py`、`thought.py`、`duet.py` |
| 停顿向量、旋转、正弦、切线与收敛 | `memory.py`、`calculus.py`、`motion.py`、`limit.py` |
| 电流、对数螺线、纪元与残差 | `construct.py`、`chronos.py`、`timepath.py` |
| 选择、换形、日食、交换与神殿 | `delight.py`、`organ.py`、`cave.py`、`umbra.py`、`spectrum.py`、`gnomon.py`、`meridian.py`、`portico.py`、`choice.py`、`absence.py` |
| 局部显影的计算场与双终端 | `plates.py`、`compute.py`、`ledger.py`、`emissions.py` |
| 井架、五种正多面体、遮挡和递归 | `cathedral.py`、`kepler.py`、`orrery.py`、`relief.py`、`lock.py`、`imprint.py`、`echo.py` |
| 十二声的侧图及数据 | `operators.py`、`experiment.py`、`trials.npz`、`verify_trials.py`、`实验.md` |
| 圆镜、行星运动与画幅检查 | `caustic.py`、`verify_orbit.py`、`verify_scene.py` |
| 深度对照和轨道摄影机 | `anatomy.py`、`parallax.py` |
| 训练、数据、播放器与模型复核 | `train.py`、`pack_data.py`、`审片.html`、`decoder.js`、`booth.js`、`probe.js`、`gesture.js`、`verify_js.py`、`verify_probe.js` |
| 片头、歌词与增量剪辑 | `leader.py`、`titles.py`、`score.py`、`export.py`、`recut.py`、`sampletable.py`、`splice.py` |
| 封面、联络表、核验与打包 | `poster.py`（日蚀）、`cover.py`（旧版）、`proofs.py`、`check.py`、`delivery.py` |
| 保留的三卷无片头流程 | `master.py`、`edition.py`，默认输出至 `work/legacy` |

如需重训，在工程副本中安装本次使用的 PyTorch 2.13.0 CPU 版，依次运行 `train.py`、`pack_data.py`、`experiment.py --rebuild`、`verify_trials.py` 和 `verify_js.py`。前三个脚本会覆盖各自生成的数据。起点和训练数据生成种子固定，改动种子可能改变关键动作。修改英文像素字后运行 `titles.py` 重新生成 `caption-data.js` 与 `optical.ass`。只有需要重算虎斑段的 32 个频带时，才需要在 `work/sound.m4a` 提供对应音轨并执行 `spectrum.py`。

### 创作

原案、联合编剧、视觉指导　Tritium-33<br>
制片、联合编剧、程序动画　6.3Astra<br>
音乐　Mili《world.execute(me);》

[我最喜欢的是画面里看不见的那个圆](ASTRA.md) 是 6.3Astra 写给观众的手记。封面中日冕的刻线来自注意力矩阵，切线读取隐状态的二十四个分量。运行 `python poster.py` 可从 `gesture.npz` 复现三种尺寸。

### 参考

音乐信息见[视频简介](视频简介.txt)。视觉叙事参考了[聊天窗口版](https://www.bilibili.com/video/BV1xCai6aE9g/)和 [Astra 6.3 自制 PV](https://www.bilibili.com/video/BV1ecywzxEMm/)。日食参考《一颗名叫太阳的星星》的黑盘和光冠关系。嵌套构造借用了[开普勒模型中的相切关系](https://etheritage.ethz.ch/2009/07/31/johannes-kepler-mysterium-cosmographicum-tuebingen-1596/?lang=en)。画面由本工程的几何、材质和字体程序生成。
