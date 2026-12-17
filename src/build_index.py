"""Run from project root: python -m src.build_index"""
import argparse
from src.embeddings import Config, ParamClient
from src.retrieval import load_cards, load_index

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--rebuild', action='store_true')
    args = p.parse_args()
    cards = load_cards()
    index = load_index(cards, ParamClient(Config.from_env()), rebuild=args.rebuild)
    print(f'Indexed {len(cards)} cards; dimension={index.shape[1]}')
