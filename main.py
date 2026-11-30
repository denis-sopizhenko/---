"""Точка входу проєкту.

  python main.py make-demo            створити синтетичну демо-вибірку у demo_images/
  python main.py run                  запустити пайплайни за config.json
  python main.py game                 запустити гру «Фото-Ремонт»
"""
import argparse
import sys

from photo_repair.demo import make_demo_images
from photo_repair.runner import load_config, run_batch


def build_parser():
    """Створює парсер аргументів командного рядка."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="запуск пайплайнів")
    run.add_argument("--config", default="config.json")
    run.add_argument("--input", help="файл або тека (за замовчуванням з конфігурації)")
    run.add_argument("--output", help="тека результатів (за замовчуванням з конфігурації)")
    run.add_argument("--pipeline", default="all", help="1, 2 або all")
    run.add_argument("--scenario", action="append",
                     help="назва сценарію шуму (можна кілька разів)")

    demo = sub.add_parser("make-demo", help="створити демо-зображення")
    demo.add_argument("--dir", default="demo_images")
    demo.add_argument("--count", type=int, default=10)

    sub.add_parser("game", help="запустити гру")
    return parser


def main(argv=None):
    """Розбирає аргументи й виконує обрану команду."""
    args = build_parser().parse_args(argv)
    if args.command == "make-demo":
        paths = make_demo_images(args.dir, args.count)
        print(f"Створено {len(paths)} зображень у «{args.dir}»")
        return 0
    if args.command == "game":
        import photo_game  # pylint: disable=import-outside-toplevel
        photo_game.PhotoGame().mainloop()
        return 0
    config = load_config(args.config)
    ids = None if args.pipeline == "all" else [args.pipeline]
    result = run_batch(config, args.input or config.get("input", "images"),
                       args.output or config.get("output", "output"),
                       pipeline_ids=ids, scenario_names=args.scenario)
    print(f"Оброблено: {result['processed']}, пропущено: {len(result['skipped'])}")
    print("Метрики: metrics.csv та metrics.json у теці результатів")
    return 0


if __name__ == "__main__":
    sys.exit(main())
