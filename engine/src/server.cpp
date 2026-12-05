#include "server.h"

#include <atomic>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <unordered_map>

#include <netinet/in.h>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

namespace wenyan {

namespace {

struct Conn {
    uint64_t id = 0;
    int fd_in = -1;
    int fd_out = -1;
    std::mutex write_mu;
};

std::string trim(const std::string & s) {
    size_t b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) {
        return "";
    }
    size_t e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

std::string cancel_key(uint64_t conn_id, const json & req) {
    const json id = req.contains("id") ? req.at("id") : json(0);
    return std::to_string(conn_id) + ":" + id.dump();
}

bool write_all(int fd, const std::string & data) {
    size_t done = 0;
    while (done < data.size()) {
        ssize_t n = ::write(fd, data.data() + done, data.size() - done);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        done += (size_t) n;
    }
    return true;
}

// 一个工作线程按顺序跑请求；每个连接一个读线程，所以生成过程中也能收到取消。
class Server {
public:
    explicit Server(Engine & engine) : engine_(engine) {}

    void serve_stdio() {
        auto conn = std::make_shared<Conn>();
        conn->id = next_conn_++;
        conn->fd_in = STDIN_FILENO;
        conn->fd_out = STDOUT_FILENO;
        std::thread reader_thread([this, conn] {
            reader(conn);
            stop();
        });
        worker();
        reader_thread.join();
    }

    int serve_socket(const std::string & path) {
        ::unlink(path.c_str());
        const int lfd = ::socket(AF_UNIX, SOCK_STREAM, 0);
        if (lfd < 0) {
            perror("socket");
            return 1;
        }
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        if (path.size() >= sizeof(addr.sun_path)) {
            fprintf(stderr, "套接字路径太长：%s\n", path.c_str());
            return 1;
        }
        std::strncpy(addr.sun_path, path.c_str(), sizeof(addr.sun_path) - 1);
        if (::bind(lfd, (sockaddr *) &addr, sizeof(addr)) < 0 || ::listen(lfd, 8) < 0) {
            perror("bind/listen");
            return 1;
        }
        // 开发期：让输入法 App（另一个用户）也能连上来。
        ::chmod(path.c_str(), 0666);
        fprintf(stderr, "[server] 监听 %s\n", path.c_str());

        std::thread acceptor([this, lfd] {
            while (!stopping_.load()) {
                int cfd = ::accept(lfd, nullptr, nullptr);
                if (cfd < 0) {
                    if (errno == EINTR) {
                        continue;
                    }
                    break;
                }
                auto conn = std::make_shared<Conn>();
                conn->id = next_conn_++;
                conn->fd_in = cfd;
                conn->fd_out = cfd;
                fprintf(stderr, "[server] 连接 #%llu 已建立\n", (unsigned long long) conn->id);
                std::thread([this, conn] {
                    reader(conn);
                    fprintf(stderr, "[server] 连接 #%llu 已断开\n", (unsigned long long) conn->id);
                }).detach();
            }
        });
        worker();
        stopping_.store(true);
        ::shutdown(lfd, SHUT_RDWR);
        ::close(lfd);
        acceptor.join();
        ::unlink(path.c_str());
        return 0;
    }

    int serve_tcp(int port) {
        const int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (lfd < 0) {
            perror("socket");
            return 1;
        }
        int one = 1;
        ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = htons((uint16_t) port);
        if (::bind(lfd, (sockaddr *) &addr, sizeof(addr)) < 0 || ::listen(lfd, 8) < 0) {
            perror("bind/listen");
            return 1;
        }
        fprintf(stderr, "[server] 监听 127.0.0.1:%d\n", port);

        std::thread acceptor([this, lfd] {
            while (!stopping_.load()) {
                int cfd = ::accept(lfd, nullptr, nullptr);
                if (cfd < 0) {
                    if (errno == EINTR) {
                        continue;
                    }
                    break;
                }
                auto conn = std::make_shared<Conn>();
                conn->id = next_conn_++;
                conn->fd_in = cfd;
                conn->fd_out = cfd;
                fprintf(stderr, "[server] 连接 #%llu 已建立\n", (unsigned long long) conn->id);
                std::thread([this, conn] {
                    reader(conn);
                    fprintf(stderr, "[server] 连接 #%llu 已断开\n", (unsigned long long) conn->id);
                }).detach();
            }
        });
        worker();
        stopping_.store(true);
        ::shutdown(lfd, SHUT_RDWR);
        ::close(lfd);
        acceptor.join();
        return 0;
    }

private:
    void stop() {
        stopping_.store(true);
        cv_.notify_all();
    }

    void reader(const std::shared_ptr<Conn> & conn) {
        std::string buf;
        char tmp[65536];
        while (!stopping_.load()) {
            ssize_t n = ::read(conn->fd_in, tmp, sizeof(tmp));
            if (n < 0) {
                if (errno == EINTR) {
                    continue;
                }
                break;
            }
            if (n == 0) {
                break;
            }
            buf.append(tmp, (size_t) n);
            size_t pos;
            while ((pos = buf.find('\n')) != std::string::npos) {
                std::string line = buf.substr(0, pos);
                buf.erase(0, pos + 1);
                dispatch(conn, line);
            }
            if (buf.size() > (1u << 22)) {
                buf.clear();  // 一行大到不合理，丢掉
            }
        }
        if (conn->fd_in > STDERR_FILENO) {
            ::close(conn->fd_in);
        }
    }

    void dispatch(const std::shared_ptr<Conn> & conn, const std::string & line) {
        const std::string text = trim(line);
        if (text.empty() || text[0] == '#') {
            return;
        }
        json req;
        try {
            req = json::parse(text);
        } catch (const json::exception & e) {
            fprintf(stderr, "[server] 连接 #%llu 的 JSON 解析失败：%s（前 80 字节：%.80s）\n",
                    (unsigned long long) conn->id, e.what(), text.c_str());
            send(conn, json{{"type", "error"}, {"message", std::string("JSON 解析失败：") + e.what()}});
            return;
        }
        fprintf(stderr, "[server] 连接 #%llu 收到 %s\n", (unsigned long long) conn->id,
                req.is_object() ? req.value("op", "run").c_str() : "非对象");
        if (req.is_object()) {
            const std::string op = req.value("op", "run");
            if (op == "cancel") {
                std::lock_guard<std::mutex> lk(cancel_mu_);
                auto it = cancels_.find(cancel_key(conn->id, req));
                if (it != cancels_.end()) {
                    it->second->store(true);
                }
                return;
            }
            if (op == "shutdown") {
                stop();
                return;
            }
        }
        // 排队期间也要能被取消：标志在入队时就建好。
        const std::string key = cancel_key(conn->id, req);
        {
            std::lock_guard<std::mutex> lk(cancel_mu_);
            if (!cancels_.count(key)) {
                cancels_[key] = std::make_shared<std::atomic<bool>>(false);
            }
        }
        std::lock_guard<std::mutex> lk(qmu_);
        queue_.emplace_back(conn, std::move(req));
        cv_.notify_all();
    }

    void send(const std::shared_ptr<Conn> & conn, const json & ev) {
        std::string line = ev.dump();
        line.push_back('\n');
        std::lock_guard<std::mutex> lk(conn->write_mu);
        write_all(conn->fd_out, line);
    }

    void worker() {
        while (true) {
            std::pair<std::shared_ptr<Conn>, json> job;
            {
                std::unique_lock<std::mutex> lk(qmu_);
                cv_.wait(lk, [this] { return stopping_.load() || !queue_.empty(); });
                if (queue_.empty()) {
                    break;
                }
                job = std::move(queue_.front());
                queue_.pop_front();
            }
            const std::string key = cancel_key(job.first->id, job.second);
            std::shared_ptr<std::atomic<bool>> flag;
            {
                std::lock_guard<std::mutex> lk(cancel_mu_);
                auto it = cancels_.find(key);
                if (it != cancels_.end()) {
                    flag = it->second;
                } else {
                    flag = std::make_shared<std::atomic<bool>>(false);
                    cancels_[key] = flag;
                }
            }
            const std::shared_ptr<Conn> conn = job.first;
            try {
                engine_.handle(job.second, [this, conn](const json & ev) { send(conn, ev); },
                               [flag] { return flag->load(); });
            } catch (const std::exception & e) {
                send(conn, json{{"type", "error"}, {"message", std::string("引擎内部错误：") + e.what()}});
            }
            std::lock_guard<std::mutex> lk(cancel_mu_);
            cancels_.erase(key);
        }
    }

    Engine & engine_;
    std::mutex qmu_;
    std::condition_variable cv_;
    std::deque<std::pair<std::shared_ptr<Conn>, json>> queue_;
    std::mutex cancel_mu_;
    std::unordered_map<std::string, std::shared_ptr<std::atomic<bool>>> cancels_;
    std::atomic<bool> stopping_{false};
    std::atomic<uint64_t> next_conn_{1};
};

}  // namespace

int run_server(Engine & engine, const ServerConfig & cfg) {
    ::signal(SIGPIPE, SIG_IGN);
    Server server(engine);
    if (cfg.stdio) {
        server.serve_stdio();
        return 0;
    }
    if (cfg.tcp_port > 0) {
        return server.serve_tcp(cfg.tcp_port);
    }
    return server.serve_socket(cfg.socket_path);
}

}  // namespace wenyan
