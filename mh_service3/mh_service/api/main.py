#!/usr/bin/env python3
"""FastAPI主应用：麻将决策API服务"""

import logging
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from . import __version__
from .models import (
    DecisionRequest,
    DecisionResponse,
    Decision,
    Candidate,
    CandidateAction,
    ModelInfo,
    ErrorInfo,
    HealthResponse,
    ModelInfoResponse,
)
from .model_loader import ModelLoader, get_model_loader
from .decision_engine import DecisionEngine, get_decision_engine

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 全局实例
model_loader: Optional[ModelLoader] = None
decision_engine: Optional[DecisionEngine] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    global model_loader, decision_engine
    
    # 启动时加载模型
    logger.info("正在加载模型...")
    try:
        model_loader = get_model_loader()
        decision_engine = get_decision_engine()
        logger.info("模型加载完成")
    except Exception as e:
        logger.error(f"模型加载失败: {e}")
        raise
    
    yield
    
    # 关闭时清理资源
    logger.info("服务关闭")


# 创建FastAPI应用
app = FastAPI(
    title="麻将决策API",
    description="基于深度学习的麻将决策服务，支持出牌、副露、胡牌等决策预测",
    version=__version__,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# 添加CORS中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """记录请求日志"""
    start_time = time.time()
    
    # 处理请求
    response = await call_next(request)
    
    # 计算耗时
    process_time = (time.time() - start_time) * 1000
    
    # 记录日志
    logger.info(
        f"{request.method} {request.url.path} - "
        f"Status: {response.status_code} - "
        f"Time: {process_time:.2f}ms"
    )
    
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """全局异常处理"""
    logger.error(f"请求处理异常: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "code": "INTERNAL_ERROR",
                "message": str(exc)
            }
        }
    )


@app.get("/", tags=["基础"])
async def root():
    """API根路径"""
    return {
        "service": "麻将决策API",
        "version": __version__,
        "docs": "/docs"
    }


@app.get("/health", response_model=HealthResponse, tags=["基础"])
async def health_check():
    """健康检查"""
    return HealthResponse(
        status="healthy",
        version=__version__,
        models_loaded=model_loader is not None,
        device=str(model_loader.device) if model_loader else "unknown"
    )


@app.get("/v1/models", response_model=ModelInfoResponse, tags=["模型"])
async def get_models_info():
    """获取模型信息"""
    if model_loader is None:
        raise HTTPException(status_code=503, detail="模型未加载")
    
    return ModelInfoResponse(**model_loader.get_model_info())


@app.post("/v1/mahjong/decision", response_model=DecisionResponse, tags=["决策"])
async def make_decision(request: DecisionRequest):
    """
    麻将决策接口
    
    根据当前游戏状态，预测最佳动作
    
    - **discarding阶段**：预测应该打出哪张牌
    - **waiting_action阶段**：预测是否胡牌/副露/过
    """
    if decision_engine is None:
        raise HTTPException(status_code=503, detail="决策引擎未初始化")
    
    try:
        # 获取选项
        return_candidates = False
        max_candidates = 3
        if request.options:
            return_candidates = request.options.return_candidates
            max_candidates = request.options.max_candidates
        
        # 执行决策
        result = decision_engine.make_decision(
            request,
            return_candidates=return_candidates,
            max_candidates=max_candidates
        )
        
        # 构建响应
        decision = Decision(
            action=result.action,
            tile=result.tile,
            chi_tiles=result.chi_tiles,
            gang_type=result.gang_type,
            confidence=result.confidence
        )
        
        # 处理候选列表
        candidates = None
        if result.candidates:
            candidates = []
            for c in result.candidates:
                action_data = c["action"]
                candidate_action = CandidateAction(
                    type=action_data.get("type", ""),
                    tile=action_data.get("tile"),
                    chi_tiles=action_data.get("chi_tiles"),
                    gang_type=action_data.get("gang_type")
                )
                candidates.append(Candidate(
                    action=candidate_action,
                    score=c["score"]
                ))
        
        # 构建模型信息
        model_info = ModelInfo(
            name=result.model_name or "mahjong-v1",
            version=__version__,
            latency_ms=result.latency_ms
        )
        
        return DecisionResponse(
            request_id=request.request_id,
            game_id=request.game_id,
            turn_id=request.turn_id,
            decision=decision,
            candidates=candidates,
            model=model_info,
            error=None
        )
        
    except ValueError as e:
        logger.warning(f"请求参数错误: {e}")
        return DecisionResponse(
            request_id=request.request_id,
            game_id=request.game_id,
            turn_id=request.turn_id,
            decision=Decision(action="pass", confidence=0.0),
            candidates=None,
            model=ModelInfo(name="error", version=__version__, latency_ms=0),
            error=ErrorInfo(code="INVALID_STATE", message=str(e))
        )
        
    except TimeoutError as e:
        logger.error(f"推理超时: {e}")
        return DecisionResponse(
            request_id=request.request_id,
            game_id=request.game_id,
            turn_id=request.turn_id,
            decision=Decision(action="pass", confidence=0.0),
            candidates=None,
            model=ModelInfo(name="error", version=__version__, latency_ms=0),
            error=ErrorInfo(code="TIMEOUT", message=str(e))
        )
        
    except Exception as e:
        logger.error(f"决策异常: {e}", exc_info=True)
        return DecisionResponse(
            request_id=request.request_id,
            game_id=request.game_id,
            turn_id=request.turn_id,
            decision=Decision(action="pass", confidence=0.0),
            candidates=None,
            model=ModelInfo(name="error", version=__version__, latency_ms=0),
            error=ErrorInfo(code="MODEL_ERROR", message=str(e))
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
