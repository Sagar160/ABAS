"""Root entrypoint that runs the src pipeline with all CLI arguments."""

from src.scripts.pipeline import main as pipeline_main


if __name__ == "__main__":
    pipeline_main()
