#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

#include <ggml-backend.h>

#include "engine.h"
#include "server.h"

namespace {

void usage(const char * argv0) {
    fprintf(stderr,
            "温言引擎 %s\n"
            "\n"
            "用法：%s --model <模型.gguf> [选项]\n"
            "\n"
            "  --model, -m <路径>    GGUF 模型文件\n"
            "  --styles <目录>       风格卡目录，里面的 .json 会在启动时载入（默认 styles）\n"
            "  --stdio               从标准输入读请求、往标准输出写事件（默认）\n"
            "  --socket, -s <路径>   改为监听 Unix 域套接字\n"
            "  --tcp <端口>          改为监听 127.0.0.1 的 TCP 端口（Android 上推荐）\n"
            "  --ctx <n>             缓存容量，单位 token（默认 32768）\n"
            "  --threads, -t <n>     计算线程数（默认 8）\n"
            "  --ngl <n>             放到 GPU 的层数（默认全部）\n"
            "  --trace               往标准错误输出每个请求的耗时和 token 数\n"
            "  --no-warmup           启动后不预热各风格卡的前缀（跑分时用）\n",
            wenyan::Engine::version(), argv0);
}

}  // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    std::string styles_dir = "styles";
    std::string socket_path;
    int tcp_port = 0;
    bool stdio = true;
    bool trace = false;
    bool warmup = true;
    int n_ctx = 32768;
    int n_threads = 8;
    int ngl = 99;

    for (int i = 1; i < argc; ++i) {
        const char * a = argv[i];
        auto next = [&](const char * what) -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "%s 后面要跟参数\n", what);
                exit(1);
            }
            return argv[++i];
        };
        if (std::strcmp(a, "--model") == 0 || std::strcmp(a, "-m") == 0) {
            model_path = next(a);
        } else if (std::strcmp(a, "--styles") == 0) {
            styles_dir = next(a);
        } else if (std::strcmp(a, "--stdio") == 0) {
            stdio = true;
        } else if (std::strcmp(a, "--socket") == 0 || std::strcmp(a, "-s") == 0) {
            socket_path = next(a);
            stdio = false;
        } else if (std::strcmp(a, "--tcp") == 0) {
            tcp_port = std::atoi(next(a));
            stdio = false;
        } else if (std::strcmp(a, "--ctx") == 0) {
            n_ctx = std::atoi(next(a));
        } else if (std::strcmp(a, "--threads") == 0 || std::strcmp(a, "-t") == 0) {
            n_threads = std::atoi(next(a));
        } else if (std::strcmp(a, "--ngl") == 0) {
            ngl = std::atoi(next(a));
        } else if (std::strcmp(a, "--trace") == 0) {
            trace = true;
        } else if (std::strcmp(a, "--no-warmup") == 0) {
            warmup = false;
        } else if (std::strcmp(a, "-h") == 0 || std::strcmp(a, "--help") == 0) {
            usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "不认识的参数：%s\n\n", a);
            usage(argv[0]);
            return 1;
        }
    }

    if (model_path.empty()) {
        usage(argv[0]);
        return 1;
    }

    // 只报错；--trace 时把 info 也放出来（模型有没有真放上 GPU 就看这几行）。
    bool * log_info = new bool(trace);
    llama_log_set([](enum ggml_log_level level, const char * text, void * user) {
        const bool want_info = user != nullptr && *static_cast<bool *>(user);
        if (level >= GGML_LOG_LEVEL_ERROR || (want_info && level == GGML_LOG_LEVEL_INFO)) {
            fprintf(stderr, "%s", text);
        }
    }, log_info);
    llama_backend_init();

    wenyan::Engine engine(trace);
    if (!engine.load_model(model_path, n_ctx, n_threads, ngl)) {
        fprintf(stderr, "模型加载失败：%s\n", model_path.c_str());
        return 1;
    }
    fprintf(stderr, "[engine] 模型：%s\n", engine.stats()["model"].get<std::string>().c_str());
    engine.load_styles_dir(styles_dir);
    fprintf(stderr, "[engine] 风格卡：");
    for (const auto & id : engine.style_ids()) {
        fprintf(stderr, " %s", id.c_str());
    }
    if (trace) {
        // 有哪些后端、哪些设备，一眼看到（CPU / OpenCL / Hexagon）。
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            fprintf(stderr, "[engine] 设备 %zu：%s（%s）\n", i, ggml_backend_dev_name(dev),
                    ggml_backend_dev_description(dev));
        }
    }
    fprintf(stderr, "\n[engine] 就绪，等待请求\n");
    if (warmup) {
        // 只热第一张卡（App 会把当前选中的卡放在最前面）：三张卡全热要好几十秒，
        // 换卡时 App 会再发一次 warmup，那时再算新的就行。
        const auto ids = engine.style_ids();
        if (!ids.empty()) {
            engine.start_warmup({ids.front()}, {});
        }
    }

    wenyan::ServerConfig cfg;
    cfg.stdio = stdio;
    cfg.socket_path = socket_path;
    cfg.tcp_port = tcp_port;
    return wenyan::run_server(engine, cfg);
}
