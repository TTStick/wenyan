#pragma once

#include <string>

#include "engine.h"

namespace wenyan {

struct ServerConfig {
    bool stdio = true;        // true：从标准输入读请求、往标准输出写事件（本机调试）
    std::string socket_path;  // 监听 Unix 域套接字（本机 / 有权限的目录）
    int tcp_port = 0;         // 监听 127.0.0.1 的 TCP 端口（Android 上 App 访问不到 shell 的套接字时用这个）
};

// 阻塞运行，直到标准输入关闭（stdio 模式）或进程被结束（socket 模式）。返回进程退出码。
int run_server(Engine & engine, const ServerConfig & cfg);

}  // namespace wenyan
