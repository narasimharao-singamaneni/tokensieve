"""TokenSieve CLI entry-point."""

import uvicorn


def main():
    """Run the TokenSieve server."""
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        log_level="info",
    )


if __name__ == "__main__":
    main()