"""支持通过 `python -m curio` 运行 CLI。"""

from curio.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
