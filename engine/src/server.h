#pragma once

#include <string>

#include "engine.h"

namespace wenyan {

struct ServerConfig {
    bool stdio = true;        // true：从标准输入读请求、往标准输出写事件（本机调试）
    std::string socket_path;  // stdio 为 false 时监听的 Unix 域套接字路径
};

// 阻塞运行，直到标准输入关闭（stdio 模式）或进程被结束（socket 模式）。返回进程退出码。
int run_server(Engine & engine, const ServerConfig & cfg);

}  // namespace wenyan
