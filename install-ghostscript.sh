#!/bin/bash
# 安装 Ghostscript 到 macOS（需要输入电脑密码）。
# 墨衡在装好 Ghostscript 后会用 tiffsep 逐版输出 PDF 专色；
# 没有 Ghostscript 时，PDF 专色会并入四色，不能用于制版。
set -euo pipefail

if command -v gs >/dev/null 2>&1; then
    echo "Ghostscript 已安装：$(command -v gs)"
    gs --version
    exit 0
fi

if ! command -v brew >/dev/null 2>&1; then
    echo "未找到 Homebrew，先安装 Homebrew（会要求输入电脑密码）..."
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
    if [ -x /opt/homebrew/bin/brew ]; then
        eval "$(/opt/homebrew/bin/brew shellenv)"
    elif [ -x /usr/local/bin/brew ]; then
        eval "$(/usr/local/bin/brew shellenv)"
    fi
fi

echo "安装 Ghostscript..."
brew install ghostscript

echo "---- 安装结果 ----"
command -v gs
gs --version
echo "完成。重新打开墨衡后，PDF 专色会按分版输出。"
