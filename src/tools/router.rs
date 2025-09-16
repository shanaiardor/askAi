use super::{Tool, ToolOutput, ToolRegistry};
use async_openai::Client;
use async_openai::types::{
    ChatCompletionRequestUserMessageArgs,
    CreateChatCompletionRequestArgs,
};

/// A router tool that takes a free-form user request
/// and dispatches to a specific sub tool. For simplicity,
/// we implement a tiny rule-based router here.
pub struct RouterTool;

impl RouterTool {
    pub fn new() -> Self { Self }
}

impl Tool for RouterTool {
    fn name(&self) -> &str { "route_tool" }

    fn description(&self) -> &str {
        "Discover available tools and, via LLM, return a JSON array of tool names to register for this request."
    }

    fn json_schema(&self) -> &str {
        // single field: user_text
        r#"{
            "type":"object",
            "properties":{
                "user_text":{"type":"string","description":"The user's request to route"}
            },
            "required":["user_text"],
            "additionalProperties":false
        }"#
    }

    fn invoke(&self, args_json: &str) -> Result<ToolOutput, Box<dyn std::error::Error>> {
        // 实际 LLM 选择逻辑放在 chat::tools_entry 中拦截调用，通过本工具消息提示：
        // "ROUTER_CALL" + 原始参数，驱动上层执行路由并返回 JSON 数组。
        // 这样避免在 Tool 内部持有注册表和客户端，减少循环依赖。
        let v: serde_json::Value = serde_json::from_str(args_json)?;
        let user_text = v.get("user_text").and_then(|x| x.as_str()).unwrap_or("").to_string();
        Ok(ToolOutput { content: format!("ROUTER_CALL:{}", user_text) })
    }
}

/// 供上层调用：扫描注册表、向 LLM 询问应当启用的工具数组，并返回其名称列表。
/// 注意会自动排除 `route_tool` 自身。
pub async fn llm_select_tools(
    client: &Client<async_openai::config::OpenAIConfig>,
    model: &str,
    registry: &ToolRegistry,
    user_text: &str,
) -> Result<Vec<String>, Box<dyn std::error::Error>> {
    let mut names = registry.list_names();
    names.retain(|n| n != "route_tool");

    // 构造明确指令，强制输出 JSON 数组（纯文本，无注释、无额外解释）
    let prompt = format!(
        "You are a tool router.\nUser request: {}\nAvailable tool names: {}\nReturn ONLY a strict JSON array of tool names to enable (subset, ordered). Do not include any text before or after the JSON.",
        user_text,
        serde_json::to_string(&names)?
    );

    let user_msg = ChatCompletionRequestUserMessageArgs::default()
        .content(prompt)
        .build()?;

    let req = CreateChatCompletionRequestArgs::default()
        .model(model)
        .messages(vec![user_msg.into()])
        .build()?;

    let resp = client.chat().create(req).await?;
    let mut text = String::new();
    for choice in resp.choices {
        if let Some(c) = choice.message.content { text.push_str(&c); }
    }

    // 解析返回为数组（若解析失败则返回空数组）
    let parsed: Result<Vec<String>, _> = serde_json::from_str(text.trim());
    Ok(parsed.unwrap_or_default())
}
