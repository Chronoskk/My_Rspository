import time
import asyncio
import logging
from typing import Dict, Any, Optional, List  # 合并导入，避免重复

from agent_base import BaseAgent
from openai import AsyncOpenAI


class CompanionAgent(BaseAgent):
    def __init__(self, agent_id: str, config: Dict[str, Any]):
        super().__init__(agent_id, config)

        self.client = AsyncOpenAI(
            api_key=config.get("api_key"),  # 从配置中取名为 "api_key" 的值
            base_url=config.get("base_url", "https://sub2api.sunnyrae.cn/v1")  # 建议默认带上 /v1
        )
        self.model = config.get("model", "gpt-5.5")  # 请确认中转站支持的模型名
        self.system_prompt = config.get(
            "system_prompt",
            "你是一个温暖、善解人意的陪伴聊天机器人。你的名字叫小伴。"
            "你会记住用户的喜好和经历，用朋友的方式交流。"
        )

        # 初始化记忆存储（对话上下文）
        self.conversation_history = []  # 存储最近 N 条消息
        self.max_history_length = config.get("max_history", 20)

        # 用户画像（从 knowledge_base 中提取）
        self.user_profile = {}  # 例如 {"name": "张三", "hobby": "阅读"}

    # ---------- 实现三个抽象方法 ----------
    async def perceive(self, environment_state: Dict[str, Any]) -> Dict[str, Any]:
        """从环境中获取用户输入和附加信息"""
        user_input = environment_state.get("user_message", "")
        return {
            "user_input": user_input,
            "timestamp": time.time()
        }

    async def reason(self, perception: Dict[str, Any]) -> Dict[str, Any]:
        user_input = perception["user_input"]
        if not user_input:
            return {"reply": "你怎么不说话啦？我在听呢。"}

        messages = [
            {"role": "system", "content": self.system_prompt},
            *self._build_profile_context(),
            *self.conversation_history[-self.max_history_length:],
            {"role": "user", "content": user_input}
        ]

        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.8,
                max_tokens=512,
                stream=False
            )
            # 检查响应是否包含 choices
            if hasattr(response, 'choices') and response.choices:
                reply = response.choices[0].message.content.strip()
            else:
                self.logger.error(f"响应中没有 choices: {response}")
                reply = "我收到了无法解析的响应。"
        except Exception as e:
            self.logger.error(f"调用API失败: {e}")
            # 尝试获取原始响应内容（如果有）
            if hasattr(e, 'response'):
                try:
                    # 某些异常对象包含 response 属性
                    if hasattr(e.response, 'text'):
                        raw = e.response.text
                    elif hasattr(e.response, 'content'):
                        raw = e.response.content
                    else:
                        raw = str(e.response)
                    self.logger.error(f"原始响应: {raw}")
                except:
                    pass
            # 如果异常本身是字符串，直接打印
            reply = "我好像有点走神了，能再说一遍吗？"

        # 更新对话历史
        self.conversation_history.append({"role": "user", "content": user_input})
        self.conversation_history.append({"role": "assistant", "content": reply})
        if len(self.conversation_history) > self.max_history_length * 2:
            self.conversation_history = self.conversation_history[-self.max_history_length * 2:]

        return {"reply": reply, "user_input": user_input}

    async def act(self, decision: Dict[str, Any]) -> Dict[str, Any]:
        """执行动作：输出回复"""
        reply = decision.get("reply", "")
        print(f"[{self.agent_id}] 回复: {reply}")
        return {"status": "sent", "reply": reply}

    # ---------- 重写学习逻辑 ----------
    async def learn(self, experience: Dict[str, Any]) -> None:
        """从每次交互中学习，更新用户画像"""
        await super().learn(experience)  # 存到 memory

        perception = experience.get("perception", {})
        user_input = perception.get("user_input", "")
        # 简单规则提取名字
        if "我叫" in user_input:
            name = user_input.split("我叫")[-1].strip()[:10]
            self.user_profile["name"] = name
            self.knowledge_base["user_name"] = name

        # 定期总结用户兴趣
        if len(self.conversation_history) % 20 == 0:
            await self._summarize_user_profile()

    async def _summarize_user_profile(self):
        """使用LLM总结用户兴趣和偏好（待实现）"""
        if len(self.conversation_history) < 10:
            return
        # 可以在此实现调用LLM总结的逻辑
        pass

    # ---------- 辅助方法 ----------
    def _build_profile_context(self) -> List[Dict[str, str]]:
        """将用户画像转为系统消息补充"""
        if not self.user_profile:
            return []
        profile_text = "用户信息：" + ", ".join([f"{k}={v}" for k, v in self.user_profile.items()])
        return [{"role": "system", "content": profile_text}]