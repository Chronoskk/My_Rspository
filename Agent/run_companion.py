import sys
print(sys.path)

import asyncio
from companion_agent import CompanionAgent

config = {
    "api_key": "sk-8faf66c5ff40e5c361ea05f43e5b6319ff5e463684bd1b6abf6d4dfc1be6d149",
    "base_url": "https://sub2api.sunnyrae.cn/v1",
    "model": "gpt-5.5",
    "system_prompt": "你是一个幽默风趣的AI朋友，喜欢用轻松的语气聊天。",
    "max_history": 30
}

async def main():
    agent = CompanionAgent(agent_id="小伴", config=config)
    print("小伴已上线！输入 'exit' 退出聊天。")
    while True:
        user_msg = input("你：")
        if user_msg.lower() == "exit":
            break
        result = await agent.run_cycle({"user_message": user_msg})


if __name__ == "__main__":
    asyncio.run(main())