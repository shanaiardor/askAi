use async_openai::config::OpenAIConfig;
use async_openai::Client;

use crate::config::Config;

/// 构建 OpenAI 客户端
pub fn build_client(app_config: &Config) -> Client<OpenAIConfig> {
    Client::with_config(
        OpenAIConfig::new()
            .with_api_key(&app_config.openai.api_key)
            .with_api_base(&app_config.openai.api_base),
    )
}

