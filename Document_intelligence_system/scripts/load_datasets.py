from __future__ import annotations

import argparse
from datasets import load_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True, choices=['cuad', 'contractnli', 'ledgar'])
    args = parser.parse_args()

    if args.name == 'cuad':
        ds = load_dataset('theatticusproject/cuad')
    elif args.name == 'contractnli':
        ds = load_dataset('lexlms/contractnli')
    elif args.name == 'ledgar':
        ds = load_dataset('coastalchp/ledgar')
    else:
        raise ValueError(args.name)

    print(ds)


if __name__ == '__main__':
    main()
