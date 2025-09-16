mod config;
mod client;
mod chat;
mod tools;

use async_openai::Client;
use clap::Parser;
use config::Config;
// 保留 main 尽量精简，此处无需引入 Write trait

/// 命令行参数定义
#[derive(Parser, Debug)]
#[command(name = "askAi")]
#[command(about = "使用 OpenAI 兼容 API 的命令行工具")]
#[command(version)]
struct Args {
    /// 发送给大模型的问题或指令
    #[arg(required = false,default_value = "你好")]
    prompt: String,
    /// 是否启用 tools 模式（目前内置 time_now）
    #[arg(long, default_value_t = false)]
    not_use_tools: bool,
    /// 指定 tool 名称以强制调用（留空为 auto）
    #[arg(long)]
    tool_choice: Option<String>,
}

/// 根据配置创建 OpenAI 客户端（委托到 client 模块）
fn build_client(app_config: &Config) -> Client<async_openai::config::OpenAIConfig> {
    client::build_client(app_config)
}

/// 检查关键配置是否齐全
fn validate_config(app_config: &Config) {
    if app_config.openai.api_key.is_empty() {
        eprintln!("错误: 未设置 OpenAI API 密钥");
        eprintln!(
            "请在配置文件中设置 openai.api_key 或设置环境变量 APP__OPENAI__API_KEY"
        );
        std::process::exit(1);
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1) 解析命令行参数
    let args = Args::parse();

    // 2) 加载配置（支持环境变量覆盖），失败则给出友好提示
    let app_config = Config::from_env().unwrap_or_else(|e| {
        eprintln!("配置加载失败: {}", e);
        eprintln!("请检查 config.toml 文件或环境变量设置");
        eprintln!("示例配置请参考 config.example.toml");
        std::process::exit(1);
    });

    // 3) 配置校验
    validate_config(&app_config);

    // 4) 创建 OpenAI 客户端
    let client = build_client(&app_config);

    // 5) tools 模式：构建注册表并走 tools 循环；否则保持现有行为
    let runner = chat::ChatRunner::new(&client, &app_config);
    if !args.not_use_tools {
        let mut registry = tools::ToolRegistry::new();
        registry.register(tools::router::RouterTool::new());
        registry.register(tools::time::TimeTool::new());
        chat::tools_entry::run_with_tools(&runner, &args.prompt, &registry, args.tool_choice).await?;
        println!();
        return Ok(());
    }

    let mut has_output = runner.run_stream(&args.prompt).await?;

    // 7) 若流式失败或无内容，则回退到非流式请求
    if !has_output {
        eprintln!("\n流式响应失败，尝试非流式请求...");

        has_output = runner.run(&args.prompt).await?;
    }

    // 8) 末尾补一个换行，保证命令行整洁
    if has_output {
        println!();
    }

    Ok(())
}
