class BytePairEncoder:
    N_UNICODE_CHARS = 256

    def __init__(self) -> None:
        """Initializes the class."""
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {}
        self.special_tokens: dict[str, int] = {}

    def _get_stats(self, ids: list[int]) -> dict[tuple[int, int], int]:
        """Counts the number of occurrences of each bigram."""
        counts: dict[tuple[int, int], int] = {}
        for pair in zip(ids, ids[1:]):
            counts[pair] = counts.get(pair, 0) + 1
        return counts

    @staticmethod
    def _merge(ids: list[int], pair: tuple[int, int], idx: int) -> list[int]:
        """Replaces pair with idx in a list."""
        newids = []
        i = 0
        while i < len(ids):
            if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                newids.append(idx)
                i += 2
            else:
                newids.append(ids[i])
                i += 1
        return newids

    def encode(self, text: str) -> list[int]:
        """Given an input string, returns a list of tokens."""
        for tok in self.special_tokens.keys():
            text = text.replace(tok, f" {tok} ")

        tokens = list(text.encode("utf-8"))
        while True:
            stats = self._get_stats(tokens)
            valid_pairs = [p for p in stats if p in self.merges]
            if not valid_pairs:
                break
            pair = min(valid_pairs, key=lambda p: self.merges[p])
            idx = self.merges[pair]
            tokens = self._merge(tokens, pair, idx)
        return tokens

    def _get_basic_vocab(self) -> None:
        self.vocab = {idx: bytes([idx]) for idx in range(self.N_UNICODE_CHARS)}

    def decode(self, ids: list[int]) -> str:
        """Given a list of tokens, returns the corresponding text."""
        if not self.vocab:
            self._get_basic_vocab()

        tokens = b"".join(self.vocab[idx] for idx in ids)
        text = tokens.decode("utf-8", errors="replace")
        return text

    @staticmethod
    def _prepare_tokens(text: str) -> list[int]:
        """Given a text, it extracts its unicode bytes."""
        tokens = text.encode("utf-8")
        return list(map(int, tokens))

    def add_special_tokens(self, special_tokens: list[str]) -> None:
        start = max(self.vocab.keys()) + 1 if self.vocab else 0
        for i, tok in enumerate(special_tokens):
            idx = start + i
            self.vocab[idx] = tok.encode("utf-8")
            self.special_tokens[tok] = idx

        print("Special tokens added.")

    def train(
        self,
        text: str,
        vocab_size: int = 256,
        print_info: bool = False,
        special_tokens: list[str] | None = None,
    ) -> None:
        """Get tokens vocabulary and merges dict."""

        vocab_size = max(self.N_UNICODE_CHARS, vocab_size)

        tokens = self._prepare_tokens(text)

        num_merges = vocab_size - self.N_UNICODE_CHARS
        ids = list(tokens)

        for i in range(num_merges):
            stats = self._get_stats(ids)

            if len(stats) == 0:
                    break

            pair = max(stats, key=lambda k: stats[k])
            idx = (
                self.N_UNICODE_CHARS
                + i
                + (0 if not self.vocab else (max(self.vocab.keys()) + 1))
            )
            ids = self._merge(ids, pair, idx)
            self.merges[pair] = idx

        if print_info:
            print("tokens length:", len(tokens))
            print("ids length:", len(ids))
            print(f"compression ratio: {len(tokens) / len(ids):.2f}")

        self._get_basic_vocab()
        for (p0, p1), idx in self.merges.items():
            self.vocab[idx] = self.vocab[p0] + self.vocab[p1]

        if special_tokens:
            self.add_special_tokens(special_tokens)

        print("Training completed.")
