from pydantic_settings import BaseSettings, SettingsConfigDict

MIN_KEY_LENGTH = 24


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    adaptivelab_env: str = "local"
    database_url: str = "sqlite:///./artifacts/adaptivelab.db"
    mlflow_tracking_uri: str = "sqlite:///./artifacts/mlflow.db"
    cors_origins: str = "http://127.0.0.1:5176,http://localhost:5176"
    # Full access. Without it the API is open, which is only allowed in the local environment.
    admin_api_key: str = ""
    # May request decisions and report outcomes, nothing else. For the shop's own backend.
    serving_api_key: str = ""
    # Lets several API processes share policy state. Without it, run a single process.
    redis_url: str = ""

    def check_keys(self) -> None:
        """Refuse to start with a setup that looks protected but is not."""
        if self.adaptivelab_env != "local" and not self.admin_api_key:
            raise RuntimeError("set ADMIN_API_KEY, or ADAPTIVELAB_ENV=local for an open local API")
        if self.serving_api_key and not self.admin_api_key:
            raise RuntimeError("SERVING_API_KEY has no effect without ADMIN_API_KEY")
        for name in ("admin_api_key", "serving_api_key"):
            if 0 < len(getattr(self, name)) < MIN_KEY_LENGTH:
                raise RuntimeError(f"{name.upper()} needs at least {MIN_KEY_LENGTH} characters")
        if self.admin_api_key and self.admin_api_key == self.serving_api_key:
            raise RuntimeError("ADMIN_API_KEY and SERVING_API_KEY must differ")


settings = Settings()
