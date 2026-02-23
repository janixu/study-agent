import json
import dashscope
from dashscope import Generation

# ---------- 配置 ----------
dashscope.api_key = "你的通义API密钥" # 需替换为自己的KEY

# ---------- 工具函数 ----------
def get_city_weather(location):
    """模拟城市天气查询"""
    print(f"  [工具] 正在查询{location}的天气...")
    weather_data = {
        "北京": {"temperature": 22, "condition": "晴朗"},
        "上海": {"temperature": 25, "condition": "多云"},
        "杭州": {"temperature": 20, "condition": "小雨"},
    }
    city_weather = weather_data.get(location)
    if city_weather:
        return json.dumps({"location": location, "weather": city_weather})
    else:
        return json.dumps({"error": f"未找到{location}的天气信息"})

def calculator(expression):
    """执行数学计算"""
    print(f"  [工具] 正在计算：{expression}")
    try:
        result = eval(expression) # 注意：eval有安全风险，仅用于测试
        return json.dumps({"expression": expression, "result": result})
    except Exception as e:
        return json.dumps({"error": f"计算失败：{e}"})

# ---------- 工具描述（符合dashscope格式） ----------
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_city_weather",
            "description": "获取指定城市的实时天气信息",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "城市名，例如：北京"}
                },
                "required": ["location"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "执行数学四则运算。例如：'99*88'",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "要计算的数学表达式"}
                },
                "required": ["expression"]
            }
        }
    }
]

# ---------- Agent工作流程 ----------
def run_agent(user_input, conversation_history):
    """根据用户输入，按需调用工具，生成最终回答"""
    conversation_history.append({"role": "user", "content": user_input})

    # 第一次调用：请求模型决定是否需要调用工具
    response = Generation.call(
        model='qwen-turbo',
        messages=conversation_history,
        tools=tools,
        result_format='message'  # 必须指定message格式才能返回工具调用信息
    )

    if response.status_code != 200:
        print(f"千问API调用失败：{response.message}")
        return None, conversation_history

    assistant_message = response.output.choices[0].message
    conversation_history.append(assistant_message)

    # 检查是否有工具调用请求
    if assistant_message.get("tool_calls"):
        for tool_call in assistant_message["tool_calls"]:
            function_name = tool_call["function"]["name"]
            function_args = json.loads(tool_call["function"]["arguments"])
            print(f"  [决策] Agent决定调用工具：{function_name}, 参数：{function_args}")

            # 执行对应的工具函数
            if function_name == "get_city_weather":
                tool_response = get_city_weather(**function_args)
            elif function_name == "calculator":
                tool_response = calculator(**function_args)
            else:
                tool_response = json.dumps({"error": "未知工具"})

            # 将工具执行结果加入对话历史
            conversation_history.append({
                "role": "tool",
                "tool_call_id": tool_call["id"],  # dashscope要求提供tool_call_id
                "content": tool_response
            })

        # 第二次调用：将工具结果提供给模型，生成最终回答
        print("  [观察] 收到工具执行结果，正在生成最终回答...")
        second_response = Generation.call(
            model='qwen-turbo',
            messages=conversation_history,
            result_format='message'
        )

        if second_response.status_code == 200:
            final_answer = second_response.output.choices[0].message.content
            conversation_history.append({"role": "assistant", "content": final_answer})
            print(f"助手：{final_answer}\n")
            return final_answer, conversation_history
        else:
            error_msg = f"千问API调用失败：{second_response.message}"
            print(error_msg)
            return None, conversation_history
    else:
        # 无需工具，直接输出回答
        final_answer = assistant_message.content
        conversation_history.append({"role": "assistant", "content": final_answer})
        print(f"助手：{final_answer}\n")
        return final_answer, conversation_history

# ---------- 开启命令行交互 ----------
def main():
    print("=" * 60)
    print("你的AI智能体已上线！（输入'退出' 或者 'quit'结束对话）")
    print("试试问：'北京天气怎么样？' 或者 '计算一下99*88等于多少？'")
    print("=" * 60)

    conversation_history = [
        {"role": "system", "content": "你是一个智能助手，可以通过调用工具来查询天气和执行计算。"}
    ]

    while True:
        user_input = input("\n你：")
        if user_input.lower() in ["退出", "quit"]:
            print("助手：再见！")
            break

        run_agent(user_input, conversation_history)

if __name__ == "__main__":
    main()
