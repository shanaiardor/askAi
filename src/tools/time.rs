use super::{Tool, ToolOutput};

/// 返回当前系统时间（本地时区）的“年月日时分秒”字符串
pub struct TimeTool;

impl TimeTool {
    pub fn new() -> Self {
        Self
    }
}

impl Tool for TimeTool {
    fn name(&self) -> &str {
        "time_now"
    }

    fn description(&self) -> &str { "Get current local date-time (YYYY-MM-DD HH:MM:SS)." }

    fn json_schema(&self) -> &str { r#"{"type":"object","properties":{},"additionalProperties":false}"# }

    fn invoke(&self, _args_json: &str) -> Result<ToolOutput, Box<dyn std::error::Error>> {
        // 使用 chrono 获取本地时区的当前时间，并格式化为 YYYY-MM-DD HH:MM:SS
        let now_local = chrono::Local::now();
        let formatted = now_local.format("%Y-%m-%d %H:%M:%S").to_string();
        Ok(ToolOutput { content: formatted })
    }
}
