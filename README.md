# JazzEvent10M · R11

用一个手写权重的 Transformer 生成原创钢琴 MIDI。可以直接听第一遍，也可以让第二遍程序重写旋律和伴奏，再按相同拍位对照。

本仓库只发布最终版 [JazzEvent10M-R11.pt](JazzEvent10M-R11.pt)，共 **一个权重文件**，约 40 MB。推理和第二遍演奏都在本地运行，无需联网、GPU、DAW 或钢琴插件。仓库不含音频、音色、外部乐谱和训练数据。

## 生成 MIDI

建议使用 Python 3.11 至 3.13 和独立虚拟环境。如果已经下载并解压了仓库，请进入解压目录，从第三行开始执行。

```bash
git clone https://github.com/justConf1ict/JazzEvent10M.git
cd JazzEvent10M
python -m pip install -r requirements.txt
python -m blue --verify
python -m blue --seed 42862
```

每次运行产生一个新的 `takes/<时间>-R11-<种子>/` 文件夹。打开其中的 `Raw.mid` 或 `Piano.mid`，在同一架钢琴上试听。要检查一步步的生成过程，用浏览器打开同一目录的 `Sequence.html`。

| 文件 | 内容 |
|---|---|
| `Raw.mid` | 第一遍事件直接编码成 MIDI，包含模型给出的速度、力度、微时差、表情和踏板 |
| `Piano.mid` | 第二遍演奏。保留和弦、速度和 CC11，重新组织主题、声部、时值、力度与踏板 |
| `Piano.raw.json`、`Piano.json` | 两遍的规范事件，按小节和拍位对照 |
| `Transformer.npy`、`Sequence.json` | 第一遍的 FP32 输出矩阵、各列含义、输入参数和文件校验值 |
| `01-Transformer.csv`、`02-Piano.csv`、`03-Sampling.csv` | 两遍事件和第一遍采样记录 |
| `Piano.audit.json` | 第二遍的分段、主题和交错节奏决策 |

只要第一遍时用 `--raw-only`。省略 `--seed` 会从系统随机源取得一个新种子，生成后可从 `Sequence.json` 取回。

```bash
python -m blue --raw-only --seed 42862
python -m blue
python -m blue --seed 23 --tonic D --bpm 82 --bars 12 --no-trace
python -m blue --help
```

默认配置是 E♭ 大调、3/4 拍、基准 89 BPM，目标长度 39 小节。长度由模型生成的 EOS 决定。可用 `--bars` 指定 5 至 72 小节的目标，用 `--bpm` 指定 42 至 240 的基准速度。`--no-trace` 跳过 HTML、CSV 和 NPY。用 `--out` 指定一个尚不存在的文件夹，程序会保留已有结果。

## 一份权重如何分工

| 文件内部的键 | 存储的 FP32 数值 | 用途 |
|---|---:|---|
| `core` | 10,018,392 | 自回归 Transformer |
| `head` | 603 | 第二遍的主题回忆、音高、节奏和触键参数 |
| `region` | 603 | 同一演奏头的局部副本。第 48 至 78 拍之间对上内声的力度投影逐渐增加混合比例 |

主网络有 10 层、4 个注意力头、256 维残差流与 832 维前馈层。每次预测读取 9 个离散编号、173 个状态量、与各历史位置之间的 25 个关系量。每一步输出 624 个数，其中 11 个是动作分数，9 个是时间推进分数，20 个是连续控制量，144 个是和弦分数，440 个是五个声部的琴键分数。一个事件可能是触键、时间推进、和弦、速度、表情、踏板或结束。

第一遍仍需种子采样及 MIDI 编码，包括 960 PPQ 取整、曲首边界、同键重击前松键和结尾踏板归零。第二遍由独立的 Python 音乐算法和两组小参数完成。`--raw-only` 不实例化演奏头，也不调用编排程序。

这些数值来自结构化构造和直接编辑，没有训练、微调、预训练权重或数据拟合。存储的标量数远大于独立手工决策数，局部副本也只有选中的一行用于力度控制。手写规则会产生固定的风格偏好，不能据此推断模型掌握了真实钢琴家的表演。

## 看代码和手动调参

- [网络前向计算](blue/network.py)、[输入状态](blue/observe.py)、[事件采样](blue/generate.py) 和 [MIDI 编码](blue/midi.py) 组成第一遍。
- [主题与节奏](blue/theme.py)、[演奏头](blue/counterpoint_heads.py) 和 [伴奏与踏板](blue/pocket.py) 组成第二遍。
- [数值构造](blue/author.py)、[权重编辑](blue/studio.py) 和 [最终版的手调步骤与理由](blue/recipe.json) 记录权重来源。

安装可选依赖后，以下命令会在内存中从头构造 R11，并对照 [release.json](release.json) 中的张量指纹。重建过程不读权重文件，也不写入新权重。

```bash
python -m pip install -r requirements-author.txt
python -m blue.rebuild
```

想试一个单参数改动时，把下方内容保存为 `touch.json`。它将第一遍右手旋律力度的输出偏置下调 5。

```json
{"core": [["shift", "vel_line", -5]]}
```

```bash
python -m blue --seed 42862 --edits touch.json
```

修改只发生在内存副本。输出目录中的 `ManualPatch.json` 列出变化的坐标、修改前后的值和指纹。用同一种子去掉 `--edits` 即可回到原参数。采样是自回归的，局部权重改动可能传递到之后的事件。

## 复现与测试

```bash
python -m unittest discover -v
```

参考运行使用 Windows、Python 3.13.3、单线程 CPU、PyTorch 2.11.0、NumPy 2.4.2、Mido 1.3.3。重建另用 SciPy 1.17.1。跨平台或数值库的浮点差异可能改变抽样边界。测试中的参考 MIDI 使用严格的逐字节校验。

| 种子 42862 | 触键 | MIDI 长度 |
|---|---:|---:|
| 第一遍，输出矩阵为 765 × 624 | 300 | 79.22 秒 |
| 第二遍演奏 | 324 | 78.12 秒 |

SHA-256 校验值见 [release.json](release.json)。
