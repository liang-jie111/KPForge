#!/usr/bin/env bash
# 用一条命令起 KPForge 切分服务（18830），可切 v3（纯规则）/ v5（doc_view 语义视图）。
#
# 为什么要有这个脚本：KPForge 的 doc_view 开关是**进程级环境变量**
# （`kpforge/config.py` 在导入时就 `Config()` 求值了所有 `os.getenv`，
#  `serve` 子命令根本没做这台开关的 CLI 参数），所以只能在启动前 export。
# 这个脚本把那套 export 收进一行。
#
# **端点配置不跨项目读**：以前这里用 `PYTHONPATH=$KS_ROOT` 去 knowledge_system 的
# settings 现取 Bedrock key —— KS 换路径/改类名就断，还得靠 PYTHONPATH 注入才跑得起来。
# 现在端点落在本仓 `config/llm_endpoints.json`，由 `kpforge/llm_config.py` 读取，
# `kpforge/config.py` 已把它当默认值：**不 export 任何 key 也能起 v5**。
#
# 用法：
#   bash kpforge_serve_v5.sh                # v5：doc_view 语义视图（tags 带 doc_scope/role/block/deictic）
#   bash kpforge_serve_v5.sh --v3           # v3：纯规则视图，零模型调用
#   bash kpforge_serve_v5.sh --port 18833   # 换端口
#   bash kpforge_serve_v5.sh --doc-view-key sk-xxx                    # 临时覆盖 key
#   bash kpforge_serve_v5.sh --endpoints /path/to/llm_endpoints.json  # 换端点配置文件
#   bash kpforge_serve_v5.sh --deadline 300 --cache _cache/doc_view.json
#
# 前置：已打过 gist 补丁（scripts/patch_kpforge_drop_gist.py --apply），
#      否则即便 v5 也不会有 gist tag（但仍会白花 prompt token）。
set -euo pipefail

KP_ROOT="${KP_ROOT:-/share/decision/data/ai_decision/jie.liang03/KPForge}"

DOC_VIEW=1
PORT=18830
KEY=""
CACHE=""
DEADLINE=""
ENDPOINTS=""

while [ $# -gt 0 ]; do
  case "$1" in
    --v3)              DOC_VIEW=0 ;;
    --v5)              DOC_VIEW=1 ;;
    --port)            PORT="$2"; shift ;;
    --doc-view-key)    KEY="$2"; shift ;;
    --endpoints)       ENDPOINTS="$2"; shift ;;
    --cache)           CACHE="$2"; shift ;;
    --deadline)        DEADLINE="$2"; shift ;;
    -h|--help)         sed -n '2,25p' "$0"; exit 0 ;;
    *) echo "未知参数: $1（可用：--v3 --v5 --port --doc-view-key --endpoints --cache --deadline）" >&2; exit 2 ;;
  esac
  shift
done

cd "$KP_ROOT"

# 端点清单：本仓自己的文件（不是 KS 的）
if [ -n "$ENDPOINTS" ]; then
  export KPF_LLM_ENDPOINTS="$(cd "$(dirname "$ENDPOINTS")" && pwd)/$(basename "$ENDPOINTS")"
fi
EP_FILE="${KPF_LLM_ENDPOINTS:-$KP_ROOT/config/llm_endpoints.json}"

if [ "$DOC_VIEW" = "1" ]; then
  export KPF_DOC_VIEW_MODEL=1

  if [ ! -f "$EP_FILE" ]; then
    echo "✗ 找不到端点配置: $EP_FILE" >&2
    echo "  复制 config/llm_endpoints.example.json 为 config/llm_endpoints.json 并填 key，" >&2
    echo "  或用 --endpoints /path/to/llm_endpoints.json 指定。" >&2
    exit 2
  fi

  # 只**检查**不 export：端点/key 由 kpforge/config.py 在 import 时从文件读
  if ! python3 -c "import sys; from kpforge.llm_config import active_endpoint; sys.exit(0 if active_endpoint('bedrock') else 1)"; then
    echo "✗ $EP_FILE 里没有可用的 bedrock 端点（检查 active / api_key / base_url）" >&2
    exit 2
  fi

  # 只有手动指定时才覆盖文件里的 key
  if [ -n "$KEY" ]; then export KPF_VIEW_MODEL_KEY="$KEY"; fi

  if [ -n "$CACHE" ]; then
    mkdir -p "$(dirname "$CACHE")"
    export KPF_VIEW_MODEL_CACHE="$(cd "$(dirname "$CACHE")" && pwd)/$(basename "$CACHE")"
  fi
  if [ -n "$DEADLINE" ]; then export KPF_VIEW_MODEL_DEADLINE="$DEADLINE"; fi
else
  unset KPF_DOC_VIEW_MODEL || true
  unset KPF_VIEW_MODEL_KEY || true     # v3 不需要 key，别把它留在环境里
fi

# gist 恒关（补丁后即便误设 1 也不会进 tags，这里再系一道）
export KPF_VIEW_GIST=0

echo "KPForge serve → 端口 $PORT | doc_view=$([ "$DOC_VIEW" = 1 ] && echo 'v5（有模型调用）' || echo 'v3（纯规则，零调用）')"
[ "$DOC_VIEW" = 1 ] && echo "  端点配置: $EP_FILE"
[ -n "${KPF_VIEW_MODEL_CACHE:-}" ] && echo "  视图缓存: $KPF_VIEW_MODEL_CACHE"
[ -n "$DEADLINE" ] && echo "  模型预算: ${DEADLINE}s（KS 侧 kpforge_timeout 须更大）"
echo "  健康检查: curl -s http://127.0.0.1:$PORT/v1/healthz"

exec python3 -m kpforge.cli serve --port "$PORT"