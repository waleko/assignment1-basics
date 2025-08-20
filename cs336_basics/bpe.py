import argparse
import json
import os
import pathlib

import regex as re
from collections import Counter, defaultdict
from concurrent.futures.thread import ThreadPoolExecutor

from tqdm import tqdm

from cs336_basics.pretokenization_example import find_chunk_boundaries

PAT = re.compile(r"'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+")

class Tokenizer:
    def __init__(self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ):
        self.id2token = vocab
        self.token2id = {v: k for k, v in vocab.items()}
        self.merges = merges
        self.do_special = special_tokens is not None
        if not self.do_special:
            special_tokens = []
        special_tokens.sort(key=len, reverse=True)
        self.special_tokens_pattern = re.compile('(' + '|'.join(re.escape(tok) for tok in special_tokens) + ')')

    def _encode_no_special(self, text: str) -> list[int]:
        # pretokenize
        pretokenized: list[str] = re.findall(PAT, text)
        pretokenized_bytes: list[bytes] = [tok.encode(errors='ignore') for tok in pretokenized]

        buffer = [[bytes([byte]) for byte in pretok] for pretok in pretokenized_bytes]
        for first_m_bytes, second_m_bytes in self.merges:
            new_buffer: list[list[bytes]] = []
            for pretok in buffer:
                i = 0
                new_pretok: list[bytes] = []
                while i < len(pretok):
                    if i < len(pretok) - 1 and pretok[i] == first_m_bytes and pretok[i + 1] == second_m_bytes:
                        new_pretok.append(first_m_bytes + second_m_bytes)
                        i += 2
                    else:
                        new_pretok.append(pretok[i])
                        i += 1
                new_buffer.append(new_pretok)
            buffer = new_buffer
        # after all merges
        input_ids = []
        for pretok in buffer:
            for token in pretok:
                input_id = self.token2id.get(token)
                assert input_id is not None, f'{token} is not in vocab'
                input_ids.append(input_id)
        return input_ids

    def _encode_split(self, texts: list[str]) -> list[list[int]]:
        return [self._encode_no_special(text) for text in texts]

    def encode(self, text: str) -> list[int]:
        if not self.do_special:
            return self._encode_no_special(text)
        groups = re.split(self.special_tokens_pattern, text)
        assert len(groups) % 2 == 1
        input_ids_unsqueezed: list[list[int]] = [[] for _ in groups]
        for i in range(1, len(groups), 2):
            # for some reason empty sometimes, :shrug:
            if not groups[i]:
                continue

            input_id = self.token2id.get(groups[i].encode(errors='ignore'))
            assert input_id is not None, f'not found `{groups[i]}` special token in vocab'
            input_ids_unsqueezed[i] = [input_id]
        input_ids_unsqueezed[::2] = self._encode_split(groups[::2])
        input_ids = [input_id for xs in input_ids_unsqueezed for input_id in xs]
        return input_ids

    def encode_iterable(self, f):
        s = f.read() # lol
        return self.encode(s)

    def decode(self, input_ids: list[int]) -> str:
        bytestring = b''
        for input_id in input_ids:
            token_bytes = self.id2token.get(input_id)
            assert token_bytes is not None, f'unknown input_id {input_id}'
            bytestring += token_bytes
        return bytestring.decode(errors='replace')

def run_train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Given the path to an input corpus, run train a BPE tokenizer and
    output its vocabulary and merges.

    Args:
        input_path (str | os.PathLike): Path to BPE tokenizer training data.
        vocab_size (int): Total number of items in the tokenizer's vocabulary (including special tokens).
        special_tokens (list[str]): A list of string special tokens to be added to the tokenizer vocabulary.
            These strings will never be split into multiple tokens, and will always be
            kept as a single token. If these special tokens occur in the `input_path`,
            they are treated as any other string.

    Returns:
        tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
            vocab:
                The trained tokenizer vocabulary, a mapping from int (token ID in the vocabulary)
                to bytes (token bytes)
            merges:
                BPE merges. Each list item is a tuple of bytes (<token1>, <token2>),
                representing that <token1> was merged with <token2>.
                Merges are ordered by order of creation.
    """
    file = open(input_path, 'rb')
    # TODO: make parallel

    contents = file.read()
    # pretokenization
    special_tokens_pattern = re.compile('|'.join(re.escape(tok) for tok in special_tokens))

    s = contents.decode("utf-8", errors="ignore")
    s = ''.join(re.split(special_tokens_pattern, s))
    pretokenized: list[str] = re.findall(PAT, s)
    pretokenized_bytes = [tok.encode(encoding='utf-8', errors='ignore') for tok in pretokenized]
    pretokens_freq: dict[tuple[bytes], int] = Counter()
    for pretok in pretokenized_bytes:
        pretokens_freq[tuple(bytes([e]) for e in pretok)] += 1
    # merging
    vocab = {}
    # specials
    for special_tok in special_tokens:
        vocab[len(vocab)] = special_tok.encode(encoding='utf-8', errors='ignore')
    for symb in range(256):
        vocab[len(vocab)] = bytes([symb])
    merges = []
    tqdm_range = tqdm(total=vocab_size - len(vocab), desc='Vocabulary Training')
    while len(vocab) < vocab_size:
        byte_pair_freq: dict[tuple[bytes, bytes], int] = defaultdict(int)
        bp_to_pretoks = defaultdict(set)
        for pretok, cnt in pretokens_freq.items():
            for bp in zip(pretok[:-1], pretok[1:]):
                byte_pair_freq[bp] += cnt
                bp_to_pretoks[bp].add(pretok)  # massive mem usage
        _, bp_to_merge = max((v, k) for k, v in byte_pair_freq.items())
        # record merge
        merges.append(bp_to_merge)
        new_token = bp_to_merge[0] + bp_to_merge[1]
        vocab[len(vocab)] = new_token
        # retokenize
        for pretok in bp_to_pretoks[bp_to_merge]:
            new_pretok = []
            i = 0
            while i < len(pretok):
                if i < len(pretok) - 1 and pretok[i] == bp_to_merge[0] and pretok[i + 1] == bp_to_merge[1]:
                    new_pretok.append(new_token)
                    i += 2
                else:
                    new_pretok.append(pretok[i])
                    i += 1
            v = pretokens_freq.pop(pretok)
            pretokens_freq[tuple(new_pretok)] = v
        tqdm_range.update()
    return vocab, merges

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('input_path')
    parser.add_argument('vocab_size', type=int)
    parser.add_argument('out_folder', type=str)

    args = parser.parse_args()
    vocab, merges = run_train_bpe(args.input_path, args.vocab_size, special_tokens=['<|endoftext|>'])

    out_folder = pathlib.Path(args.out_folder)
    os.makedirs(out_folder, exist_ok=True)
    with open(out_folder / 'vocab.json', 'w') as f:
        serializable_vocab = {v.decode(encoding='utf-8', errors='ignore'): k for k, v in vocab.items()}
        json.dump(serializable_vocab, f)
    with open(out_folder / 'merges.txt', 'w') as f:
        for first, second in merges:
            f.write(first.decode(encoding='utf-8', errors='ignore'))
            f.write(' ')
            f.write(second.decode(encoding='utf-8', errors='ignore'))
            f.write('\n')