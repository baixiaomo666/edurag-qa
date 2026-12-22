# Web框架核心
from fastapi import FastAPI, WebSocket, HTTPException, Query, Depends, Request, Response
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.websockets import WebSocketDisconnect
# 系统与工具
import os
import json
import uuid
import time
import hashlib
from typing import Optional, List, Dict, Any
# 业务层依赖
from pydantic import BaseModel
from faq_milvus import IntegratedQASystem
from base.config import config
from mysql_qa.db.mysql_client import MySQLClient
from base.logger import logger


# 应用实例化
app = FastAPI(title="问答系统API", description="集成FAQ和RAG的智能问答系统")

# 跨域配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 实例初始化
qa_system = IntegratedQASystem()
mysql_client = MySQLClient()

# 创建新会话
@app.post("/api/create_session")
async def create_session():
    session_id = str(uuid.uuid4())  # 生成唯一会话 ID
    return {"session_id": session_id}  # 返回会话 ID

# 查询历史消息
@app.get("/api/history/{session_id}")
async def get_history(session_id: str):
    try:
        # 获取指定会话的历史记录
        history = mysql_client.fetch_recent_history(session_id)
        # 获取该会话的总对话轮数
        total_count = mysql_client.get_session_count(session_id)
        # 返回会话 ID、历史记录和总数
        return {
            "session_id": session_id,
            "history": history,
            "total_count": total_count
        }
    except Exception as e:
        # 抛出 HTTP 异常，包含错误信息
        raise HTTPException(status_code=500, detail=f"获取历史记录失败: {str(e)}")

# 查询会话总数
@app.get("/api/session_count/{session_id}")
async def get_session_count(session_id: str):
    try:
        total_count = mysql_client.get_session_count(session_id)
        return {"session_id": session_id, "total_count": total_count}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取会话数失败: {str(e)}")


# 查询所有会话列表
@app.get("/api/sessions")
async def get_all_sessions(response: Response):
    try:
        sessions = mysql_client.fetch_all_sessions()
        return {"sessions": sessions, "total": len(sessions)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取会话列表失败: {str(e)}")

# 清除所有会话历史
@app.delete("/api/history")
async def clear_all_history():
    try:
        success = mysql_client.clear_all_sessions_history()
        if success:
            return {"status": "success", "message": "所有历史记录已清除"}
        else:
            raise HTTPException(status_code=500, detail="清除历史记录失败")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"清除历史记录失败: {str(e)}")

@app.websocket("/api/stream")
async def websocket_endpoint(websocket: WebSocket):
    # 接受客户端建立WebSocket长连接
    await websocket.accept()
    try:
        # 循环监听客户端消息，理论支持同一连接多次发送提问
        while True:
            # 接收前端发来的JSON字符串消息
            data = await websocket.receive_text()
            # 字符串转为字典，提取请求参数
            request_data = json.loads(data)
            # 用户提问内容
            query = request_data.get("query")
            # 知识库数据源过滤条件，用于限定检索范围
            source_filter = request_data.get("source_filter")
            # 会话ID：前端传则复用，不传自动生成UUID作为会话唯一标识
            session_id = request_data.get("session_id", str(uuid.uuid4()))
            # 记录本轮问答起始时间，用于计算整体耗时
            start_time = time.time()
            trace = {}

            # 参数校验：提问为空/全空格，返回错误并继续等待下一条消息
            if not query or not query.strip():
                await websocket.send_json({"type": "error", "error": "查询内容不能为空"})
                continue

            # 向前端发送开始标记，告知前端准备接收流式回答
            await websocket.send_json({"type": "start", "session_id": session_id})

            # 所有请求统一进入 LangGraph 主链。
            try:
                # qa_system.query 从工作线程消费 LangGraph 的流式节点输出。
                async for token, is_complete in qa_system.query(
                    query, source_filter=source_filter, session_id=session_id, trace=trace
                ):
                    # 推送单段回答分片给前端
                    await websocket.send_json({
                        "type": "token",
                        "token": token,
                        "session_id": session_id
                    })
                    # 生成器标记回答全部输出完毕，发送结束包并终止循环
                    if is_complete:
                        await websocket.send_json({
                            "type": "end",
                            "session_id": session_id,
                            "is_complete": True,
                            "processing_time": time.time() - start_time
                        })
                        # 仅记录运行指标与路由决策，避免将上下文、工具返回和答案写入日志。
                        safe_trace = {
                            key: trace[key] for key in (
                                "layer", "classification", "query_rewrite", "retrieval",
                                "scenario", "tool_called", "tool_clarification",
                                "summary_updated", "error",
                            ) if key in trace
                        }
                        rewrite_trace = safe_trace.get("query_rewrite")
                        if isinstance(rewrite_trace, dict):
                            safe_trace["query_rewrite"] = {
                                key: rewrite_trace[key] for key in (
                                    "used_fallback", "latency_ms", "sub_queries"
                                ) if key in rewrite_trace
                            }
                            safe_trace["query_rewrite"]["sub_query_count"] = len(
                                rewrite_trace.get("sub_queries", [])
                            )
                            safe_trace["query_rewrite"].pop("sub_queries", None)
                        logger.info(
                            "qa_request session_id=%s query_sha256=%s query_length=%d total_latency_ms=%.2f trace=%s",
                            session_id, hashlib.sha256(query.encode("utf-8")).hexdigest(), len(query),
                            (time.time() - start_time) * 1000,
                            json.dumps(safe_trace, ensure_ascii=False, default=str),
                        )
                        break
            # RAG检索/大模型生成过程中出现异常，向前端返回错误信息
            except Exception as query_error:
                await websocket.send_json({"type": "error", "error": f"查询处理失败: {str(query_error)}"})
                # 异常后终止本轮问答，跳出循环关闭连接
                break
    # 捕获客户端主动断开连接事件（关闭页面、刷新、手动关闭ws）
    except WebSocketDisconnect as e:
        print(f"WebSocket disconnected: code={e.code}, reason={e.reason}")
    # 捕获其余所有未知异常
    except Exception as e:
        print(f"WebSocket error: {str(e)}")
        # 尝试向前端推送错误提示；连接已断开时发送会报错，用try忽略
        try:
            await websocket.send_json({"type": "error", "error": str(e)})
        except:
            pass
    # 无论正常结束、异常、客户端断开，最终都会执行，关闭ws连接释放资源
    finally:
        try:
            await websocket.close()
        except Exception as e:
            print(f"Error closing WebSocket: {str(e)}")

# 健康检查接口
@app.get("/health")
async def health_check():
    return {"status": "healthy"}

# 获取学科类别
@app.get("/api/sources")
async def get_sources():
    return {"sources": config.VALID_SOURCES}


# 挂载静态文件服务
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
async def read_root():
    return FileResponse(
        "static/index.html",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0"
        }
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080, reload=False)
