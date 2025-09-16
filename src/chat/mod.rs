use async_openai::types::{
    ChatCompletionRequestUserMessageArgs, CreateChatCompletionRequestArgs,
};
use async_openai::Client;
use futures::StreamExt;
use std::io::Write as _;

use crate::config::Config;

/// 负责与 OpenAI Chat API 交互
pub struct ChatRunner<'a> {
    pub client: &'a Client<async_openai::config::OpenAIConfig>,
    pub config: &'a Config,
}

impl<'a> ChatRunner<'a> {
    pub fn new(
        client: &'a Client<async_openai::config::OpenAIConfig>,
        config: &'a Config,
    ) -> Self {
        Self { client, config }
    }

    /// 流式请求，直接将内容写到 stdout。返回是否有输出。
    pub async fn run_stream(&self, prompt: &str) -> Result<bool, Box<dyn std::error::Error>> {
        let user_message = ChatCompletionRequestUserMessageArgs::default()
            .content(prompt)
            .build()?;

        let request = CreateChatCompletionRequestArgs::default()
            .model(&self.config.openai.model)
            .messages(vec![user_message.into()])
            .stream(true)
            .build()?;

        let mut stream = self.client.chat().create_stream(request).await?;

        let stdout = std::io::stdout();
        let mut handle = stdout.lock();
        let mut has_output = false;

        while let Some(result) = stream.next().await {
            match result {
                Ok(chunk) => {
                    for choice in chunk.choices {
                        if let Some(content) = choice.delta.content {
                            print!("{}", content);
                            handle.flush().ok();
                            has_output = true;
                        }
                    }
                }
                Err(e) => {
                    eprintln!("\n流式响应错误: {}", e);
                    break;
                }
            }
        }

        Ok(has_output)
    }

    /// 非流式请求回退，打印到 stdout。返回是否有输出。
    pub async fn run(&self, prompt: &str) -> Result<bool, Box<dyn std::error::Error>> {
        let user_message = ChatCompletionRequestUserMessageArgs::default()
            .content(prompt)
            .build()?;

        let request = CreateChatCompletionRequestArgs::default()
            .model(&self.config.openai.model)
            .messages(vec![user_message.into()])
            .stream(false)
            .build()?;

        let mut has_output = false;
        match self.client.chat().create(request).await {
            Ok(response) => {
                for choice in response.choices {
                    if let Some(content) = choice.message.content {
                        print!("{}", content);
                        has_output = true;
                    }
                }
            }
            Err(e) => {
                eprintln!("\n非流式请求失败: {}", e);
                return Err(e.into());
            }
        }

        Ok(has_output)
    }
}

// 预留：带 Tools 的调用入口（OpenAI tools + tool_choice 风格）
// 后续可实现：
// - 接收 Tool 规范列表，序列化到 request.tools
// - 支持 tool_choice: auto / none / required / 指定工具名
// - 解析返回的 tool_calls 并调度执行，再循环发送后续消息
pub mod tools_entry {
    use super::*;
    use crate::tools::{ToolRegistry};
    use async_openai::types::{
        ChatCompletionRequestMessage, CreateChatCompletionRequestArgs, ChatCompletionTool,
        ChatCompletionToolChoiceOption, ChatCompletionNamedToolChoice, ChatCompletionToolType,
    };

    /// 预留签名，方便后续实现 Tools 版对话循环
    pub async fn run_with_tools(
        runner: &ChatRunner<'_>,
        prompt: &str,
        registry: &ToolRegistry,
        tool_choice: Option<String>, // None=auto, Some(name)=指名调用
    ) -> Result<(), Box<dyn std::error::Error>> {
        // 初始消息
        let mut messages: Vec<ChatCompletionRequestMessage> = vec![
            ChatCompletionRequestUserMessageArgs::default().content(prompt).build()?.into(),
        ];

        // 当前有效 Tools 列表（初始仅包含 router，后续按 router 结果动态更新）
        let mut tools: Vec<ChatCompletionTool> = {
            let names = registry.list_names();
            if names.iter().any(|n| n == "route_tool") {
                registry.as_openai_tools_by_names(&vec!["route_tool".to_string()])
            } else {
                registry.as_openai_tools() // 回退：没有路由器则全量
            }
        };

        // 若用户强制指定 tool，则直接以该 tool 为工具集，跳过路由器
        if let Some(ref forced) = tool_choice {
            if forced != "route_tool" {
                tools = registry.as_openai_tools_by_names(&vec![forced.clone()]);
            }
        }

        // 首轮若存在路由器且未强制指定工具，则强制调用一次工具（只剩路由器时即会调用它）
        let mut force_router = tool_choice.is_none();

        loop {
            let mut req_builder = CreateChatCompletionRequestArgs::default();
            req_builder.model(&runner.config.openai.model);
            req_builder.messages(messages.clone());
            if !tools.is_empty() {
                req_builder.tools(tools.clone());
            }
            // 动态选择策略：
            if let Some(name) = &tool_choice {
                // 用户强制指定：固定调用该工具
                req_builder.tool_choice(ChatCompletionToolChoiceOption::Named(ChatCompletionNamedToolChoice{
                    r#type: ChatCompletionToolType::Function,
                    function: async_openai::types::FunctionName{ name: name.clone() },
                }));
            } else if force_router {
                // 首轮要求必须至少调用一个工具（此时只有路由器在 tools 中）
                req_builder.tool_choice(ChatCompletionToolChoiceOption::Required);
            } else {
                // 常规：由模型自动决定
                req_builder.tool_choice(ChatCompletionToolChoiceOption::Auto);
            }
            let req = req_builder.build()?;
            let resp = runner.client.chat().create(req).await?;


            // 输出 assistant 文本
            let mut finished = false;
            for choice in &resp.choices {
                if let Some(content) = choice.message.content.clone() {
                    println!("{}", content);
                }
                // 是否包含工具调用
                if let Some(tool_calls) = &choice.message.tool_calls {
                    if tool_calls.is_empty() {
                        finished = true;
                        continue;
                    }

                    // 追加 assistant 工具调用消息
                    let mut assistant_builder = async_openai::types::ChatCompletionRequestAssistantMessageArgs::default();
                    if let Some(c) = choice.message.content.clone() { assistant_builder.content(c); }
                    if let Some(tcalls) = choice.message.tool_calls.clone() { assistant_builder.tool_calls(tcalls); }
                    messages.push(assistant_builder.build()?.into());

                    // 执行每个工具，并将结果作为 role=tool 消息加入
                    for tc in tool_calls {
                        let name = &tc.function.name;
                        let args = tc.function.arguments.clone();
                        if name == "route_tool" {
                            // 特例：由路由器决定接下来启用哪些工具名
                            let payload: serde_json::Value = serde_json::from_str(&args).unwrap_or_default();
                            let user_text = payload.get("user_text").and_then(|x| x.as_str()).unwrap_or("");

                            let chosen = crate::tools::router::llm_select_tools(
                                &runner.client,
                                &runner.config.openai.model,
                                registry,
                                user_text,
                            ).await.unwrap_or_default();

                            // 更新下一轮可用的 tools 列表
                            if !chosen.is_empty() {
                                tools = registry.as_openai_tools_by_names(&chosen);
                            } else {
                                tools = vec![]; // 没有任何选择则清空工具
                            }

                            // 路由完成后不再强制工具调用，由模型按需选择
                            force_router = false;

                            let content = serde_json::to_string(&chosen).unwrap_or("[]".to_string());
                            let tool_msg = async_openai::types::ChatCompletionRequestToolMessageArgs::default()
                                .tool_call_id(tc.id.clone())
                                .content(content)
                                .build()?;
                            messages.push(tool_msg.into());
                            continue;
                        }

                        if let Some(tool) = registry.find(name) {
                            match tool.invoke(&args) {
                                Ok(out) => {
                                    let tool_msg = async_openai::types::ChatCompletionRequestToolMessageArgs::default()
                                        .tool_call_id(tc.id.clone())
                                        .content(out.content)
                                        .build()?;
                                    messages.push(tool_msg.into());
                                }
                                Err(e) => {
                                    let tool_msg = async_openai::types::ChatCompletionRequestToolMessageArgs::default()
                                        .tool_call_id(tc.id.clone())
                                        .content(format!("tool '{}' error: {}", name, e))
                                        .build()?;
                                    messages.push(tool_msg.into());
                                }
                            }
                        } else {
                            let tool_msg = async_openai::types::ChatCompletionRequestToolMessageArgs::default()
                                .tool_call_id(tc.id.clone())
                                .content(format!("unknown tool: {}", name))
                                .build()?;
                            messages.push(tool_msg.into());
                        }
                    }
                } else {
                    finished = true;
                }
            }

            if finished { break; }
        }

        Ok(())
    }
}
