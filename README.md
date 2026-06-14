[![CI](https://github.com/davidevdt/gpt-tokenizer/actions/workflows/ci.yaml/badge.svg)](https://github.com/davidevdt/gpt-tokenizer/actions/workflows/ci.yaml) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

# bpe-tokenizer

Custom implementation of the `Byte Pair Encoding` tokenizer, emulating the GPT-2's one. Built based on Andrej Karpathy's video [Let's Build The GPT tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE&list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ). 

#### Key detail
This tokenizer is Unicode byte-based, meaning it operates on UTF-8 encoded bytes.
Because of this design, the minimum vocabulary size is 256, corresponding to the full range of byte values (0–255).

### Installation and Setup 
```{bash}
pip install uv 
uv init 
uv add git+https://github.com/davidevdt/bpe-tokenizer.git
make install  
```

### Run the tokenizer 
```{python}
from bpe_tokenizer.byte_pair_encoding import BytePairEncoder 

text = "Hello World" 
bpe = BytePairEncoder()

bpe.train(text, vocab_size=256) # min vocab size is 256
enc = bpe.encode(text) # generate tokens 
dec = bpe.decode(enc) # convert back to text 

print(dec == text)
```

For special tokens: 
```{python}
special_tokens = ["<|eos|>"]
bpe.train(..., special_tokens=special_tokens)
```


