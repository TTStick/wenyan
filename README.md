<div align="center">

# 温言

**一个帮你说出「自己想要的样子」的输入法**

风格由你定义 · 建议只是建议 · 模型跑在你手机里

[![License](https://img.shields.io/badge/license-GPL--3.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Android%2010%2B-3ddc84.svg)](#跑起来)
[![Engine](https://img.shields.io/badge/engine-llama.cpp-orange.svg)](https://github.com/ggml-org/llama.cpp)
[![Model](https://img.shields.io/badge/model-Qwen3.5--0.8B-8a5cf6.svg)](#三个在实现上不太一样的决定)
[![Status](https://img.shields.io/badge/status-开发中-yellow.svg)](#现在到哪一步了)

</div>

---

## 这件事从哪里来

我们不是不会说话。

是**打出来的那句话，常常不像自己**。

「不行」两个字打得很顺，可你心里想说的是「这个我可能做不到诶，抱歉啦」。
「你怎么又这样」发出去之后，会想「我其实想说的是我有点难过」。
还有人正在学一种新的说话方式——不是学别人，是慢慢靠近心里那个自己；每句话都要临时想语气，真的很累。

市面上的输入法也在猜你想说什么。但它们猜的是「你过去怎么打字」，不是「你想成为什么样的人」。
云端输入法还有另一个问题：它得先把你的话传出去。

**温言想做的，是把「你想怎么说话」交给你自己定义，然后在你打字的时候，安静地托你一把。**

## 它做的三件小事

1. **写下你说话的样子** —— 几张「风格卡」：一句描述、几个你喜欢的句子、几组「原句 → 你想说的样子」、六个语气刻度。
2. **打字时给建议** —— 键盘候选栏上方出现一条：联想、补全、**整句改写**、全文润色。点一下才上屏，不点就什么都不发生。
3. **慢慢变得像你** —— 说出偏离风格的话时轻轻提醒一句「这么说？」；你每次采纳的改写会被记下来，下次它更愿意照你自己的说法写。

<div align="center">

| 你说话的样子 | 键盘里 | 教它怎么说 |
| :---: | :---: | :---: |
| <img src="docs/images/ui-cards.png" width="260" /> | <img src="docs/images/ui-keyboard.png" width="260" /> | <img src="docs/images/ui-editor.png" width="260" /> |
| 挑一张，键盘就照着它给建议 | 句末停下，给两句更柔和的说法 | 改写对比讲道理有用得多 |

</div>

## 一张风格卡里有什么

```json
{
  "name": "温软",
  "description": "说话轻轻的，真心关心对方，不着急，偶尔撒一点娇但不过分",
  "examples": ["今天有点累啦，我早点睡就好～", "你们别担心，我有好好吃饭"],
  "pairs": [
    { "from": "不行", "to": "这个我可能做不到诶，抱歉啦" },
    { "from": "快点", "to": "你方便的时候快一点点就好啦" }
  ],
  "dials": { "gentle": 0.8, "formal": 0.2, "particles": 0.6, "emoji": 0.3 },
  "avoid": ["命令句", "反问句"],
  "banned": []
}
```

其中最重要的是 **`pairs`（改写对）**。

「多照顾对方感受」这种描述，小模型很难照着做；但「`快点` → `你方便的时候快一点点就好啦`」这种成对的例子，它一次就能学会。**教它说法，比教它道理有用。**

还有一档叫**改变力度**：温和（只换语气词）/ 明显（该提醒时提醒）/ 激进（大胆换成她想说的样子）。

## 三个在实现上不太一样的决定

**① 全部跑在手机里。**
0.8B 的 Qwen3.5，Q4_K_M 量化，占 1.5 GB 内存。不联网，不传你的字。

**② 风格提示词常驻缓存，只算你新打的字。**
每张卡 × 每个任务，渲染成一份真实的对话提示词，前缀算一次 KV 就存着；请求来了复制一份前缀，只算新输入。
三个候选靠**并行采样**一次算完，不是算三遍。

**③ 数字、时间、链接不许改。**
模型天生爱把「18:30」改写成「下午六点半」，甚至直接弄丢。温言的做法是：生成后核对原文里的记号，**丢了就不给你这条建议**——宁可这次没有，也不能给一个把时间说错的句子。

## 一次「句末改写」发生了什么

```mermaid
sequenceDiagram
    autonumber
    participant U as 你
    participant K as 键盘（温言建议条）
    participant E as 引擎（手机里）
    participant M as Qwen3.5-0.8B

    U->>K: 打出「今天有点累。」
    Note over K: 停顿 600 ms，取光标前最后一句
    K->>E: run(task=rewrite_last, style=wenrou)
    E->>E: 复制这张卡的前缀缓存（约 800 token 的 KV）
    E->>M: 只算这一句 + 并行采样 3 条
    M-->>E: 三条候选（流式）
    E->>E: 截断到一句 · 查禁词 · 核对数字时间
    E-->>K: done(items, 耗时)
    K-->>U: 「改写　今天有点累，能陪我坐一会儿吗？」
```

真机上一次大约 **0.6 秒**；联想更快，约 0.2 秒。

## 教说法，不要教道理

这是做这个项目里最意外的一课。我们想让模型把命令句改成「先说自己的情况，再提出请求」：

| 做法 | 「快点给我发过来」的结果 |
|---|---|
| 0.8B + 详细指令 | 「马上给你发过来嘛～」（主客颠倒了） |
| 2B + 详细指令 | 「我有点急啦，你能帮我拿一下东西吗」（结构对，内容跑偏） |
| 0.8B + **一组改写对** | 「我这边有点急，你快点发我嘛」 ✅ |

小模型不会从道理推导说话方式，但非常擅长照着例子走。
所以温言把「示例」当教材：内置改写对、你自己写的改写对、以及**你采纳过的说法**（会记进卡里，最多 20 条）。

## 实测数字（Xiaomi 17 Ultra，8 Elite Gen 5）

| 任务 | 引擎耗时 | 端到端 |
|---|---|---|
| 联想（3 个候选） | 150–240 ms | 150–240 ms |
| 补全 | 130–205 ms | 130–205 ms |
| 句末改写（3 个候选） | 550–1020 ms | 550–1020 ms |
| 全文润色 | 345 ms | 347 ms |

- 冷启动到可用约 15 秒（模型加载），当前卡的前缀预热约 14 秒，之后一直是上面的数字
- 连续 100 秒压测：CPU 最高 49.6 °C，延迟没有漂移
- 后端对比：Adreno 840 的 OpenCL **比优化过的 CPU 慢一倍**（小模型被逐 op 调度拖累）；2B 上互有胜负，但 GPU 省 2.5 GB 内存
- 编译选项比模型大小更影响首字延迟：补上 `dotprod/i8mm` 后前缀预填充快了 3 倍

## 目录

```
docs/        产品构想、技术调研、方案与路线图、试驾与评测记录、真机实测
  images/    README 用的界面截图
engine/      温言引擎（C++，链接 llama.cpp）
  src/       风格卡、提示词前缀缓存、并行采样、护栏、TCP 服务
  styles/    内置风格卡（温软 / 职场·温和专业 / 温柔而坚定）
  eval/      评测用例
tools/       引擎客户端、评测对比、真机起停与压测脚本
ime/         输入法 App（CyIME 的衍生分支，GPL-3.0）
models/      模型文件（不入库）
refs/        参考仓库（llama.cpp 等，不入库）
```

## 跑起来

### 引擎（macOS 上先跑通）

```bash
cmake -S engine -B engine/build-macos \
  -DWENYAN_LLAMA_DIR=$PWD/refs/llama.cpp -DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build-macos -j 8
python3 tools/wenyan_client.py --model models/Qwen3.5-0.8B-Q4_K_M.gguf --demo
```

### 引擎（Android，优化版）

```bash
NDK=$HOME/Library/Android/sdk/ndk/29.0.14206865
cmake -S engine -B engine/build-android-opt \
  -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS="-march=armv8.7a+fp16+dotprod+i8mm -fvectorize -ffp-contract=fast" \
  -DCMAKE_CXX_FLAGS="-march=armv8.7a+fp16+dotprod+i8mm -fvectorize -ffp-contract=fast" \
  -DCMAKE_C_FLAGS_RELEASE="-O3 -DNDEBUG -fomit-frame-pointer" \
  -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG -fomit-frame-pointer" \
  -DWENYAN_LLAMA_DIR=$PWD/refs/llama.cpp \
  -DGGML_NATIVE=OFF -DGGML_CPU_REPACK=ON -DGGML_OPENMP=OFF \
  -DCMAKE_EXE_LINKER_FLAGS="-s"
cmake --build engine/build-android-opt -j 8
```

> `-march` 那一行不能省：不加就没有 dotprod/i8mm，前缀预填充会慢三倍。`GGML_OPENMP=OFF` 也是必须的，NDK 的 `libomp.so` 在手机上不存在。

### 输入法 App

App 仓库在 [wenyan-ime](https://github.com/TTStick/wenyan-ime)。

```bash
cd ime
echo "sdk.dir=$HOME/Library/Android/sdk" > local.properties
/opt/homebrew/bin/python3.12 -I scripts/prepare-bundled-models.py --models ochwpro   # 首次
./gradlew :app:assembleDebug
adb install -r app/build/outputs/apk/debug/CyIME-*-arm64-v8a.apk
adb shell ime enable com.cyletix.cyime/com.kingzcheung.xime.service.XimeInputMethodService
adb shell ime set    com.cyletix.cyime/com.kingzcheung.xime.service.XimeInputMethodService
```

引擎会在编译时自动作为 `libwenyan_engine.so` 打进 APK；打开「设置 › 温言」启动引擎、导入 `.gguf` 模型即可，不需要 adb 起服务。

## 现在到哪一步了

| 阶段 | 状态 |
|---|---|
| 输入法底座（CyIME）编译、部署、键盘 | ✅ |
| 引擎原型：风格卡、前缀缓存、并行采样、护栏 | ✅ |
| 键盘建议条：联想 / 补全 / 句末改写 / 整句替换 | ✅ |
| 风格卡编辑页、试运行页、改变力度 | ✅ |
| 全文润色面板 | ✅ |
| 主动提醒、学到的说法、成长统计 | ✅ |
| 隐私门禁（密码框、隐身模式、非中文） | ✅ |
| OpenCL / 温控实测 | ✅（结论：交互继续用 CPU） |
| NPU（Hexagon）、2B 路由、模型下载分发、动作条 UI | ⏳ |

**已知的限制**

- 改写类建议对「没教过的说法」不稳，这是 0.8B 的能力边界；下一步做任务微调或多模型路由。
- 段落润色偏保守，大多只动标点——安全，但提升有限。
- 键盘 UI 仍带着上游 CyIME 的图标与主题资源，对外分发二进制前会换成自己的。

## 许可

- 本仓库（引擎、工具、文档）：GPL-3.0，见 [LICENSE](LICENSE)
- 输入法 App：衍生自 [CyIME](https://github.com/Cyletix/CyIME)，按 GPL-3.0 开源，保留上游历史与许可证
- 依赖：llama.cpp（MIT）、librime（BSD-3-Clause），均未内置进本仓库

## 致谢

- [CyIME](https://github.com/Cyletix/CyIME) / [Xime](https://github.com/ximeiorg/Xime)：输入法底座、词库与键盘
- [llama.cpp](https://github.com/ggml-org/llama.cpp)：端侧推理
- [Qwen](https://github.com/QwenLM)：Qwen3.5 系列模型

---

<div align="center">
<sub>慢慢说，也是一种说得好。</sub>
</div>
