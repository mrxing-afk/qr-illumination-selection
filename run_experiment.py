import argparse
from qrshadow.experiment import run
from qrshadow.files import ROOT


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["pilot", "prepare", "tune", "test", "all", "summarize"], default="all")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.stage == 'tune' or (args.stage == 'all' and not (ROOT/'configs/frozen.json').exists()):
        if not (ROOT/'data/manifest.json').exists():
            from qrshadow.data import generate
            generate()
        from retune import run as retune
        retune()
    if args.stage != 'tune':
        run(args.stage, args.resume)
