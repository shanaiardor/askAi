use async_openai::types::{ChatCompletionTool, ChatCompletionToolType};

pub mod time;
pub mod router;

/// Tool 执行结果
pub struct ToolOutput {
    // pub name: String,
    pub content: String,
}

/// Tool 接口定义（最小可用）
pub trait Tool {
    /// 工具名（需与 OpenAI tool.name 对齐）
    fn name(&self) -> &str;

    /// 工具描述（帮助模型选择）
    fn description(&self) -> &str;

    /// 参数 JSON Schema（字符串形式，便于灵活实现）
    fn json_schema(&self) -> &str;

    /// 实际执行（入参是 JSON 字符串，返回文本结果）
    fn invoke(&self, args_json: &str) -> Result<ToolOutput, Box<dyn std::error::Error>>;
}

/// 工具注册表：集中管理 Tool
pub struct ToolRegistry {
    tools: Vec<Box<dyn Tool + Send + Sync>>, // 便于并发与动态分发
}

impl ToolRegistry {
    pub fn new() -> Self {
        Self { tools: Vec::new() }
    }

    pub fn register<T: Tool + Send + Sync + 'static>(&mut self, tool: T) {
        self.tools.push(Box::new(tool));
    }

    pub fn find(&self, name: &str) -> Option<&(dyn Tool + Send + Sync)> {
        self.tools
            .iter()
            .map(|b| &**b as &(dyn Tool + Send + Sync))
            .find(|t| t.name() == name)
    }

    /// 列出所有注册工具名
    pub fn list_names(&self) -> Vec<String> {
        self.tools.iter().map(|t| t.name().to_string()).collect()
    }

    /// 转为 OpenAI Tools 规范
    pub fn as_openai_tools(&self) -> Vec<ChatCompletionTool> {
        self.tools
            .iter()
            .map(|t| ChatCompletionTool {
                r#type: ChatCompletionToolType::Function,
                function: async_openai::types::FunctionObject {
                    name: t.name().to_string(),
                    description: Some(t.description().to_string()),
                    parameters: Some(serde_json::from_str(t.json_schema()).unwrap_or(
                        serde_json::json!({"type":"object"})
                    )),
                },
            })
            .collect()
    }

    /// 仅返回给定名称集合的 OpenAI Tools 规范
    pub fn as_openai_tools_by_names(&self, names: &[String]) -> Vec<ChatCompletionTool> {
        let set: std::collections::HashSet<&str> = names.iter().map(|s| s.as_str()).collect();
        self.tools
            .iter()
            .filter(|t| set.contains(t.name()))
            .map(|t| ChatCompletionTool {
                r#type: ChatCompletionToolType::Function,
                function: async_openai::types::FunctionObject {
                    name: t.name().to_string(),
                    description: Some(t.description().to_string()),
                    parameters: Some(serde_json::from_str(t.json_schema()).unwrap_or(
                        serde_json::json!({"type":"object"})
                    )),
                },
            })
            .collect()
    }
}
