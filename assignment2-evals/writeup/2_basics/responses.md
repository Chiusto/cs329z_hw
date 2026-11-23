Client:
 Version:           29.1.5
 API version:       1.52
 Go version:        go1.25.6
 Git commit:        0e6fee6
 Built:             Fri Jan 16 12:51:08 2026
 OS/Arch:           windows/amd64
 Context:           desktop-linux

Server: Docker Desktop 4.58.0 (216728)
 Engine:
  Version:          29.1.5
  API version:      1.52 (minimum version 1.44)
  Go version:       go1.25.6
  Git commit:       3b01d64
  Built:            Fri Jan 16 12:48:42 2026
  OS/Arch:          linux/amd64
  Experimental:     false
 containerd:
  Version:          v2.2.1
  GitCommit:        dea7da592f5d1d2b7755e3a161be07f43fad8f75
 runc:
  Version:          1.3.4
  GitCommit:        v1.3.4-0-gd6d73eb8
 docker-init:
  Version:          0.19.0
  GitCommit:        de40ad0

# 第 2 节：基础

## 2.2.1 Docker 保证可复现性

**题目 1（`docker-setup`）**

1. 粘贴你用于拉取 `ubuntu:22.04` 并启动交互式容器的命令，以及容器内确认其操作系统的输出（例如 `cat /etc/os-release`）。

   ```text
   PRETTY_NAME="Ubuntu 22.04.5 LTS"
   NAME="Ubuntu"
   VERSION_ID="22.04"
   VERSION="22.04.5 LTS (Jammy Jellyfish)"
   VERSION_CODENAME=jammy
   ID=ubuntu
   ID_LIKE=debian
   HOME_URL="https://www.ubuntu.com/"
   SUPPORT_URL="https://help.ubuntu.com/"
   BUG_REPORT_URL="https://bugs.launchpad.net/ubuntu/"
   PRIVACY_POLICY_URL="https://www.ubuntu.com/legal/terms-and-policies/privacy-policy"
   UBUNTU_CODENAME=jammy
   ```

## 2.2.2 Harbor 定义评测原语

**题目 2（`harbor-setup`）**

1. 粘贴 `uv run harbor --version` 和 `docker version` 的输出。

   ```text
   uv run harbor --version
   0.18.0

   docker version
   Client:
    Version:           29.1.5
    API version:       1.52
    Go version:        go1.25.6
    Git commit:        0e6fee6
    Built:             Fri Jan 16 12:51:08 2026
    OS/Arch:           windows/amd64
    Context:           desktop-linux

   Server: Docker Desktop 4.58.0 (216728)
    Engine:
     Version:          29.1.5
     API version:      1.52 (minimum version 1.44)
     Go version:       go1.25.6
     Git commit:       3b01d64
     Built:            Fri Jan 16 12:48:42 2026
     OS/Arch:          linux/amd64
     Experimental:     false
    containerd:
     Version:          v2.2.1
     GitCommit:        dea7da592f5d1d2b7755e3a161be07f43fad8f75
    runc:
     Version:          1.3.4
     GitCommit:        v1.3.4-0-gd6d73eb8
    docker-init:
     Version:          0.19.0
     GitCommit:        de40ad0
   ```
2. 根据 `uv run harbor --help`，哪些命令用于启动评测作业、哪些用于浏览已完成的结果？

   ```
   harbor run          Start a job. Alias for `harbor job start`.
   harbor view         Start web server to browse trajectory files.

   # 全局安装（uv tool install / pip install）：直接使用 harbor run
   ```
