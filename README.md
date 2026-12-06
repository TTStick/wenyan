# 温言 · 温柔的输入法

一个按你自己想要的方式帮你说话的端侧 AI 输入法。风格由你定义，模型跑在你手机里，建议只是建议。

## 目录

```
docs/        产品构想、技术调研、方案与路线图、试驾与评测记录
engine/      温言引擎（C++，链接 llama.cpp）：风格卡、提示词前缀缓存、并行采样、护栏
  src/       引擎源码
  styles/    风格卡示例（温软 / 职场·温和专业 / 温柔而坚定）
  eval/      评测用例
ime/        输入法 App（CyIME 的 fork，Android，Kotlin + Compose + librime）
tools/      引擎客户端与评测对比脚本
models/     模型文件（不入库）
refs/       参考仓库（llama.cpp 等，不入库）
shots/      调试截图（不入库）
```

## 构建

### 引擎（macOS）

```bash
cmake -S engine -B engine/build-macos \
  -DWENYAN_LLAMA_DIR=$PWD/refs/llama.cpp -DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build-macos -j 8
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

`-march` 那一行不能省：不加的话没有 dotprod/i8mm，前缀预填充要慢三倍。`GGML_OPENMP=OFF` 也是必须的，
NDK 的 `libomp.so` 在手机上不存在。

### 打包进 App（新）

引擎编好后会在 `:app:assembleDebug` 时自动打进 APK（`libwenyan_engine.so`），
App 里「设置 › 温言」可以启动引擎、导入模型（选 `.gguf`）。这样不用 adb 也能跑。
开发期仍然可以用下面的 adb 方式，两者共用 8799 端口，谁先起来就用谁。

### 真机部署（开发期）

```bash
tools/device_engine.sh start     # 推到 /data/local/tmp/wenyan/，用 --tcp 8799 起引擎
tools/device_engine.sh log
adb forward tcp:8799 tcp:8799
python3 tools/wenyan_client.py --tcp 8799 --demo
```

### 引擎（macOS 试跑）

```bash
python3 tools/wenyan_client.py --model models/Qwen3.5-0.8B-Q4_K_M.gguf --demo --trace
```

### 输入法 App

需要 JDK 21（Gradle 守护进程）、NDK 29.0.14206865、SDK CMake 3.22.1。

```bash
cd ime
echo "sdk.dir=$HOME/Library/Android/sdk" > local.properties
# 首次需要下载手写模型字表（缺字门禁要它），macOS 自带 python3 太旧，用 3.11+：
/opt/homebrew/bin/python3.12 -I scripts/prepare-bundled-models.py --models ochwpro
./gradlew :app:assembleDebug
adb install -r app/build/outputs/apk/debug/CyIME-*-arm64-v8a.apk
adb shell ime enable com.cyletix.cyime/com.kingzcheung.xime.service.XimeInputMethodService
adb shell ime set    com.cyletix.cyime/com.kingzcheung.xime.service.XimeInputMethodService
```

## 仓库

- 本仓库：<https://github.com/TTStick/wenyan>（引擎、风格卡、文档、工具）
- 输入法 App：<https://github.com/TTStick/wenyan-ime>（CyIME 的衍生分支，GPL-3.0）

## 许可

- 本仓库（引擎、工具、文档）：GPL-3.0，见 [LICENSE](LICENSE)
- 输入法 App：衍生自 [CyIME](https://github.com/Cyletix/CyIME)，按 GPL-3.0 开源，保留上游历史与许可证
- 依赖：llama.cpp（MIT）、librime（BSD-3-Clause），均未内置进本仓库

如果以后要做 iOS 版或闭源分发，`engine/` 的版权在自己手上，可以单独改成宽松许可——但输入法 App 那部分必须继续遵循 GPL。
